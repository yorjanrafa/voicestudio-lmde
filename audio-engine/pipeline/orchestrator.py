"""Orchestrator for VoiceStudio LMDE audio processing jobs (Pre-Condition -> AI Restoration -> DSP -> EBU R128)."""

from __future__ import annotations

from pathlib import Path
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
from pipeline.dsp_chain import DspParams, ProgressCallback, apply_dsp_chain
from pipeline.engines.base import AiRestoreParams
from pipeline.engines.deepfilter import DeepFilterNet3Enhancer
from pipeline.engines.resemble import ResembleEnhanceEnhancer
from pipeline.models_registry import ensure_model_downloaded

SESSION_DIR = Path("/tmp/voicestudio_session")
TARGET_SAMPLE_RATE = 48_000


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
    """Clean <75 Hz sub-bass rumble, tame >0.92 clipping peaks, and bring quiet audio into -20 LUFS AI sweet spot."""
    if audio_2d.size == 0:
        return audio_2d

    sos = signal.butter(4, 75.0, btype="highpass", fs=sample_rate, output="sos")
    work = signal.sosfilt(sos, audio_2d, axis=0).astype(np.float32)

    # Softly tame raw peaks > 0.88 so clipped recordings do not skew AI peak normalizers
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


def run_dsp_pipeline(
    input_path: str | Path,
    params: DspParams,
    output_path: str | Path | None = None,
    job_id: str | None = None,
    progress_cb: ProgressCallback | None = None,
    ai_params: AiRestoreParams | None = None,
) -> ProcessResponse:
    """Execute optional AI pre-conditioning & restoration -> DSP broadcast chain -> EBU R128 -> float32 WAV export."""
    started = time.perf_counter()
    jid = job_id or uuid.uuid4().hex[:12]
    ai = ai_params or AiRestoreParams()

    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Archivo de entrada no encontrado: {src}")

    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        stamp = int(time.time() * 1000)
        stem = src.stem[:40]
        prefix = f"ai_{ai.model}" if ai.model != "none" else "proc"
        dst = SESSION_DIR / f"{prefix}_{stamp}_{stem}.wav"
    else:
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(4, "loading", "Cargando audio WAV 32-bit float")

    audio_2d, sample_rate = sf.read(str(src), dtype="float32", always_2d=True)
    sr = int(sample_rate)

    if progress_cb:
        progress_cb(12, "analyzing_input", "Analizando LUFS, True Peak y forma de onda")
    before = analyze_audio_array(audio_2d, sr)

    working = audio_2d
    dsp_for_chain = params

    if ai.model in ("deepfilter3", "resemble_enhance"):
        if ai.pre_condition_ai:
            if progress_cb:
                progress_cb(16, "ai_precondition", "Pre-acondicionando señal (HPF 75 Hz y picos) para IA")
            working = _pre_condition_for_ai(working, sr)

        ensure_model_downloaded(ai.model, progress_cb=progress_cb)
        engine = (
            DeepFilterNet3Enhancer()
            if ai.model == "deepfilter3"
            else ResembleEnhanceEnhancer()
        )
        working = engine.enhance_audio(working, sr, ai, progress_cb=progress_cb)

        if ai.post_ai_expander:
            if progress_cb:
                progress_cb(71, "post_ai_expander", "Pulido suave de pausas post-IA")
            working = _apply_post_ai_expander(working, sr)

        # Avoid stacking Phase-2 classical STFT Wiener / NoiseGate on top of neural restoration
        dsp_for_chain = params.model_copy(
            update={
                "denoise_enabled": False,
                "gate_enabled": False if ai.post_ai_expander else params.gate_enabled,
            }
        )

    def _scaled_dsp_cb(pct: int, stage: str, label: str) -> None:
        if not progress_cb:
            return
        if ai.model != "none":
            mapped = min(93, max(72, 72 + int((pct / 100.0) * 21)))
            progress_cb(mapped, stage, label)
        else:
            progress_cb(pct, stage, label)

    processed = apply_dsp_chain(
        audio_2d=working,
        sample_rate=sr,
        params=dsp_for_chain,
        progress_cb=_scaled_dsp_cb,
    )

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
        input_path=str(src),
        output_path=str(dst),
        before=before,
        after=after,
        processing_time_ms=elapsed_ms,
        applied_params=dsp_for_chain,
        applied_ai=ai,
    )
