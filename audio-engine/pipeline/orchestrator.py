"""Orchestrator for VoiceStudio LMDE audio processing jobs (Pre-Condition -> AI Restoration -> DSP -> EBU R128)."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
import uuid

import numpy as np
import pedalboard
from pydantic import BaseModel, Field
from scipy import signal
import soundfile as sf

from pipeline.analysis import (
    AudioAnalysis,
    analyze_audio_array,
    measure_integrated_lufs,
)
from pipeline.dsp_chain import (
    DspParams,
    ProgressCallback,
    _apply_soft_declip,
    _sosfilt_zero_phase,
    apply_dsp_chain,
)
from pipeline.engines.base import AiRestoreParams, AudioEnhancer, JobCancelledError
from pipeline.engines.deepfilter import DeepFilterNet3Enhancer
from pipeline.engines.fastenhancer import FastEnhancerEnhancer, apply_wpe_dereverb
from pipeline.engines.lavasr import LavaSrBweEnhancer
from pipeline.engines.mossformer2 import MossFormer2Enhancer
from pipeline.engines.resemble import ResembleEnhanceEnhancer
from pipeline.models_registry import ensure_model_downloaded

def resolve_session_dir() -> Path:
    override = os.environ.get("VOICESTUDIO_SESSION_DIR")
    if override:
        return Path(override)
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache) if xdg_cache else (Path.home() / ".cache")
    return base / "voicestudio" / "sessions"


SESSION_DIR = resolve_session_dir()
TARGET_SAMPLE_RATE = 48_000

_JOBS_LOCK = threading.Lock()
_ACTIVE_CANCEL_EVENTS: dict[str, threading.Event] = {}


def register_job_cancel(job_id: str) -> threading.Event:
    ev = threading.Event()
    with _JOBS_LOCK:
        _ACTIVE_CANCEL_EVENTS[job_id] = ev
    return ev


def cancel_job(job_id: str) -> bool:
    with _JOBS_LOCK:
        ev = _ACTIVE_CANCEL_EVENTS.get(job_id)
        if ev is not None:
            ev.set()
            return True
    return False


def unregister_job_cancel(job_id: str) -> None:
    with _JOBS_LOCK:
        _ACTIVE_CANCEL_EVENTS.pop(job_id, None)


class ProcessResponse(BaseModel):
    job_id: str
    input_path: str
    output_path: str
    before: AudioAnalysis
    after: AudioAnalysis
    processing_time_ms: int
    applied_params: DspParams
    applied_ai: AiRestoreParams = Field(default_factory=AiRestoreParams)


def _pre_condition_for_ai(audio_2d: np.ndarray, sample_rate: int) -> np.ndarray:
    """Clean <75 Hz sub-bass rumble (zero-phase), declip/tame >0.92 clipping peaks, and bring quiet audio into -20 LUFS AI sweet spot."""
    if audio_2d.size == 0:
        return audio_2d

    sos = signal.butter(4, 75.0, btype="highpass", fs=sample_rate, output="sos")
    work = _sosfilt_zero_phase(sos, _apply_soft_declip(audio_2d))

    # Softly tame remaining raw peaks > 0.92 so clipped recordings do not skew AI peak normalizers
    abs_w = np.abs(work)
    if float(np.max(abs_w)) > 0.92:
        knee = 0.85
        excess = np.maximum(0.0, abs_w - knee)
        work = np.where(
            abs_w > knee,
            np.sign(work) * (knee + 0.10 * np.tanh(excess / 0.15)),
            work,
        ).astype(np.float32)

    in_lufs = measure_integrated_lufs(work, sample_rate)
    if -55.0 < in_lufs < -20.0:
        gain_db = min(18.0, -20.0 - in_lufs)
        gain_lin = 10.0 ** (gain_db / 20.0)
        peak_after = float(np.max(np.abs(work))) * gain_lin
        if peak_after > 0.92:
            gain_lin = 0.92 / max(float(np.max(np.abs(work))), 1e-6)
        work = (work * np.float32(gain_lin)).astype(np.float32)

    return np.ascontiguousarray(work, dtype=np.float32)


def _apply_post_ai_expander(audio_2d: np.ndarray, sample_rate: int) -> np.ndarray:
    """Ultra-gentle downward expander in deep pauses (-52 dB) after AI to polish studio silence without chopping speech."""
    if audio_2d.size == 0:
        return audio_2d

    win = max(1, int(0.05 * sample_rate))
    n_wins = audio_2d.shape[0] // win
    thresh = -52.0
    if n_wins >= 4:
        usable = n_wins * win
        block_peaks = (
            np.max(np.abs(audio_2d[:usable]), axis=1)
            .reshape(n_wins, win)
            .max(axis=1)
        )
        peak_db = 20.0 * np.log10(np.maximum(block_peaks, 1e-7))
        noise_p15 = float(np.percentile(peak_db, 15))
        speech_p90 = float(np.percentile(peak_db, 90))
        # Stay at least 22 dB below speech peaks so breathing and soft consonants are never chopped
        upper_guard = max(-54.0, min(-42.0, speech_p90 - 22.0))
        thresh = min(upper_guard, max(-60.0, noise_p15 + 3.0))

    board = pedalboard.Pedalboard(
        [
            pedalboard.NoiseGate(
                threshold_db=thresh,
                ratio=1.8,
                attack_ms=10.0,
                release_ms=250.0,
            )
        ]
    )
    out_t = board(np.ascontiguousarray(audio_2d.T, dtype=np.float32), sample_rate)
    return np.ascontiguousarray(out_t.T, dtype=np.float32)


def _build_enhancer(model_id: str) -> AudioEnhancer:
    engines: dict[str, type[AudioEnhancer]] = {
        "deepfilter3": DeepFilterNet3Enhancer,
        "fastenhancer_48k": FastEnhancerEnhancer,
        "mossformer2_48k": MossFormer2Enhancer,
        "lavasr_bwe": LavaSrBweEnhancer,
        "resemble_enhance": ResembleEnhanceEnhancer,
    }
    cls = engines.get(model_id)
    if cls is None:
        raise ValueError(f"Modelo IA no soportado: {model_id}")
    return cls()


def run_dsp_pipeline(
    input_path: str | Path,
    params: DspParams,
    output_path: str | Path | None = None,
    job_id: str | None = None,
    progress_cb: ProgressCallback | None = None,
    ai_params: AiRestoreParams | None = None,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    cancel_event: threading.Event | None = None,
) -> ProcessResponse:
    """Execute optional slice extraction + AI restoration + DSP broadcast chain -> EBU R128 -> float32 WAV export."""
    started = time.perf_counter()
    jid = job_id or uuid.uuid4().hex[:12]
    ai = ai_params or AiRestoreParams()
    ev = cancel_event or register_job_cancel(jid)

    def _check_cancelled() -> None:
        if ev.is_set():
            raise JobCancelledError("Procesamiento cancelado por el usuario.")

    try:
        _check_cancelled()
        src = Path(input_path)
        if not src.is_file():
            raise FileNotFoundError(f"Archivo de entrada no encontrado: {src}")

        if progress_cb:
            progress_cb(4, "loading", "Cargando audio WAV 32-bit float")

        audio_2d, sample_rate = sf.read(str(src), dtype="float32", always_2d=True)
        sr = int(sample_rate)
        total_frames = audio_2d.shape[0]
        stamp = int(time.time() * 1000)
        stem = src.stem[:40]
        SESSION_DIR.mkdir(parents=True, exist_ok=True)

        _check_cancelled()

        # Optional fragment mode: extract & persist sample-aligned raw slice so A/B compares identically
        effective_src = src
        if start_seconds is not None and end_seconds is not None and sr > 0 and total_frames > 0:
            s0 = max(0, min(total_frames, int(round(start_seconds * sr))))
            s1 = max(s0, min(total_frames, int(round(end_seconds * sr))))
            if s1 - s0 >= max(int(0.1 * sr), 1) and (s0 > 0 or s1 < total_frames):
                audio_2d = np.ascontiguousarray(audio_2d[s0:s1], dtype=np.float32)
                slice_path = SESSION_DIR / f"raw_slice_{stamp}_{stem}.wav"
                sf.write(str(slice_path), audio_2d, sr, subtype="FLOAT")
                effective_src = slice_path

        if output_path is None:
            prefix = f"ai_{ai.model}" if ai.model != "none" else "proc"
            dst = SESSION_DIR / f"{prefix}_{stamp}_{stem}.wav"
        else:
            dst = Path(output_path)
            dst.parent.mkdir(parents=True, exist_ok=True)

        if progress_cb:
            progress_cb(12, "analyzing_input", "Analizando LUFS, True Peak y forma de onda")
        before = analyze_audio_array(audio_2d, sr)
        _check_cancelled()

        working = audio_2d
        dsp_for_chain = params
        has_neural_stage = ai.model != "none" or ai.wpe_dereverb

        if has_neural_stage:
            if ai.pre_condition_ai:
                if progress_cb:
                    progress_cb(16, "ai_precondition", "Pre-acondicionando señal (de-clipping + HPF 75 Hz cero-fase) para IA")
                working = _pre_condition_for_ai(working, sr)

            _check_cancelled()
            if ai.wpe_dereverb:
                if progress_cb:
                    progress_cb(19, "wpe_dereverb", "Dereverb NARA-WPE (eliminando eco de sala)")
                working = apply_wpe_dereverb(working, sr, cancel_event=ev)
                _check_cancelled()

            if ai.model != "none":
                ensure_model_downloaded(ai.model, progress_cb=progress_cb)
                _check_cancelled()
                engine = _build_enhancer(ai.model)
                working = engine.enhance_audio(
                    working, sr, ai, progress_cb=progress_cb, cancel_event=ev
                )
                _check_cancelled()

                if ai.bwe_post_enhance and ai.model not in ("lavasr_bwe", "resemble_enhance"):
                    if progress_cb:
                        progress_cb(68, "ai_bwe", "LavaSR v2: reconstruyendo claridad y agudos (48 kHz)…")
                    ensure_model_downloaded("lavasr_bwe", progress_cb=progress_cb)
                    _check_cancelled()
                    bwe_engine = LavaSrBweEnhancer()
                    bwe_params = ai.model_copy(
                        update={"model": "lavasr_bwe", "intensity": 0.90, "dry_wet": 0.90}
                    )
                    working = bwe_engine.enhance_audio(
                        working, sr, bwe_params, progress_cb=None, cancel_event=ev
                    )
                    _check_cancelled()

            # Never disable post-compression Soft Expander silently!
            # Avoid stacking Phase-2 STFT Wiener denoiser on top of dedicated neural denoisers,
            # while allowing denoiser if only WPE or pure BWE ran.
            updates: dict[str, object] = {}
            if ai.model in ("deepfilter3", "fastenhancer_48k", "mossformer2_48k", "resemble_enhance"):
                updates["denoise_enabled"] = False
            if ai.post_ai_expander and not params.gate_enabled:
                updates.update(
                    {
                        "gate_enabled": True,
                        "gate_auto_threshold": True,
                        "gate_ratio": 1.6,
                        "gate_range_db": 9.0,
                    }
                )
            if updates:
                dsp_for_chain = params.model_copy(update=updates)

        def _scaled_dsp_cb(pct: int, stage: str, label: str) -> None:
            if not progress_cb:
                return
            if has_neural_stage:
                mapped = min(93, max(72, 72 + int((pct / 100.0) * 21)))
                progress_cb(mapped, stage, label)
            else:
                progress_cb(pct, stage, label)

        processed = apply_dsp_chain(
            audio_2d=working,
            sample_rate=sr,
            params=dsp_for_chain,
            progress_cb=_scaled_dsp_cb,
            cancel_event=ev,
        )
        _check_cancelled()

        if progress_cb:
            progress_cb(94, "analyzing_output", "Verificando métricas de salida EBU R128")
        after = analyze_audio_array(processed, sr)

        if progress_cb:
            progress_cb(97, "saving", "Guardando WAV 32-bit float (pcm_f32le)")
        sf.write(str(dst), processed, sr, subtype="FLOAT")

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        if progress_cb:
            progress_cb(
                100,
                "completed",
                f"Completado ({after.integrated_lufs:.1f} LUFS · {after.true_peak_dbtp:.1f} dBTP)",
            )

        return ProcessResponse(
            job_id=jid,
            input_path=str(effective_src),
            output_path=str(dst),
            before=before,
            after=after,
            processing_time_ms=elapsed_ms,
            applied_params=dsp_for_chain,
            applied_ai=ai,
        )
    finally:
        if cancel_event is None:
            unregister_job_cancel(jid)
