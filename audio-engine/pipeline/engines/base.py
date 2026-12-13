"""Abstract AI AudioEnhancer interface, phase-aware overlap-add chunking, and Dry/Wet mixing."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
import threading
from typing import Callable, Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy import signal

AiModelId = Literal[
    "none",
    "deepfilter3",
    "fastenhancer_48k",
    "mossformer2_48k",
    "lavasr_bwe",
    "resemble_enhance",
]
ProgressCallback = Callable[[int, str, str], None]


class JobCancelledError(Exception):
    """Raised cleanly when the active processing job is cancelled cooperatively."""


class AiRestoreParams(BaseModel):
    """Configuration for multi-model neural speech restoration (Phase 3 / v2 CPU-first)."""

    model: AiModelId = "none"
    dry_wet: float = Field(default=0.95, ge=0.0, le=1.0)
    intensity: float = Field(default=0.92, ge=0.0, le=1.0)

    # Pre-conditioning & post-AI noise floor finishing (all toggleable)
    pre_condition_ai: bool = True
    post_ai_expander: bool = True

    # Modular CPU-fast dereverb (NARA-WPE) & high-band extension (LavaSR v2)
    wpe_dereverb: bool = False
    bwe_post_enhance: bool = False
    lavasr_cutoff_hz: float = Field(default=3800.0, ge=2000.0, le=8000.0)

    # DeepFilterNet 3 options
    deepfilter_post_filter: bool = True

    # Resemble Enhance critical hyperparameters
    resemble_denoise_only: bool = True
    resemble_nfe: int = Field(default=16, ge=8, le=64)
    resemble_tau: float = Field(default=0.30, ge=0.0, le=1.0)

    # Overlap-add chunking for multi-hour podcasts without exhausting RAM/VRAM
    chunk_seconds: float = Field(default=15.0, ge=10.0, le=30.0)
    overlap_seconds: float = Field(default=1.0, ge=0.25, le=2.0)


def mix_dry_wet_phase_aligned(
    dry_2d: np.ndarray,
    wet_2d: np.ndarray,
    dry_wet: float,
    sample_rate: int,
    preserves_phase: bool = True,
) -> np.ndarray:
    """Blend Dry and Wet cleanly: time-domain lag alignment for phase-preserving models,
    or STFT magnitude blending with wet phase for generative vocoders (no comb filtering)."""
    mix = float(max(0.0, min(1.0, dry_wet)))
    if mix <= 1e-6:
        return np.ascontiguousarray(dry_2d, dtype=np.float32)

    n_frames, n_channels = dry_2d.shape
    wet = np.ascontiguousarray(wet_2d[:n_frames], dtype=np.float32)
    if wet.shape[0] < n_frames:
        pad = np.zeros((n_frames - wet.shape[0], wet.shape[1]), dtype=np.float32)
        wet = np.concatenate([wet, pad], axis=0)

    if mix >= 1.0 - 1e-6:
        return wet

    if not preserves_phase:
        # Generative vocoders (e.g. UnivNet) synthesize independent phase, so summing time-domain
        # waveforms causes comb filtering / metallic timbre. Blend STFT magnitudes on wet's phase instead.
        nperseg = 1024
        noverlap = 768
        if n_frames >= nperseg:
            blended_cols: list[np.ndarray] = []
            for ch in range(n_channels):
                d_col = dry_2d[:, ch]
                w_col = wet[:, ch]
                _, _, z_dry = signal.stft(
                    d_col, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap
                )
                _, _, z_wet = signal.stft(
                    w_col, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap
                )
                mag_wet = np.abs(z_wet)
                mag_dry = np.abs(z_dry)
                mag_mix = mix * mag_wet + (1.0 - mix) * mag_dry
                phase_wet = z_wet / np.maximum(mag_wet, 1e-12)
                _, rec = signal.istft(
                    mag_mix * phase_wet,
                    fs=sample_rate,
                    window="hann",
                    nperseg=nperseg,
                    noverlap=noverlap,
                )
                out_col = rec[:n_frames].astype(np.float32)
                if out_col.shape[0] < n_frames:
                    out_col = np.pad(out_col, (0, n_frames - out_col.shape[0]))
                blended_cols.append(out_col)
            return np.ascontiguousarray(np.stack(blended_cols, axis=1), dtype=np.float32)
        return wet

    # Time-domain phase alignment within ±5 ms for phase-preserving mask models (DeepFilterNet3 / Denoiser)
    max_lag = min(int(0.005 * sample_rate), max(0, n_frames // 4))
    if max_lag >= 2 and n_frames >= sample_rate // 4:
        dry_m = np.mean(dry_2d, axis=1)
        wet_m = np.mean(wet, axis=1)
        win_len = min(n_frames, 4 * sample_rate)
        step = max(1, (n_frames - win_len) // 3)
        best_start = 0
        best_energy = -1.0
        for s in range(0, max(1, n_frames - win_len + 1), step):
            e = float(np.mean(dry_m[s : s + win_len] ** 2))
            if e > best_energy:
                best_energy = e
                best_start = s

        d_seg = dry_m[best_start : best_start + win_len]
        w_seg = wet_m[best_start : best_start + win_len]
        if float(np.std(d_seg)) > 1e-6 and float(np.std(w_seg)) > 1e-6:
            corr = signal.correlate(w_seg, d_seg, mode="full", method="fft")
            mid = len(d_seg) - 1
            sub = corr[mid - max_lag : mid + max_lag + 1]
            lag = int(np.argmax(sub)) - max_lag
            if 2 <= abs(lag) <= max_lag:
                shifted = np.empty_like(wet)
                if lag > 0:
                    shifted[:-lag] = wet[lag:]
                    shifted[-lag:] = 0.0
                else:
                    pad_n = -lag
                    shifted[:pad_n] = wet[0] * np.linspace(
                        0.0, 1.0, pad_n, dtype=np.float32
                    )[:, np.newaxis]
                    shifted[pad_n:] = wet[: n_frames - pad_n]
                wet = shifted

    blended = wet * np.float32(mix) + dry_2d * np.float32(1.0 - mix)
    return np.ascontiguousarray(blended, dtype=np.float32)


def _rms_envelope_lag(prev_ov: np.ndarray, curr_ov: np.ndarray, sample_rate: int) -> int:
    """Estimate gross macro-timing offset (±15 ms) via 2 ms RMS envelopes without relying on phase."""
    hop = max(1, int(0.002 * sample_rate))
    n_blocks = min(prev_ov.shape[0], curr_ov.shape[0]) // hop
    if n_blocks < 25:
        return 0
    usable = n_blocks * hop
    e_prev_raw = np.sqrt(
        np.mean(np.mean(prev_ov[:usable], axis=1).reshape(n_blocks, hop) ** 2, axis=1)
    )
    e_curr_raw = np.sqrt(
        np.mean(np.mean(curr_ov[:usable], axis=1).reshape(n_blocks, hop) ** 2, axis=1)
    )
    mean_prev = float(np.mean(e_prev_raw))
    mean_curr = float(np.mean(e_curr_raw))
    if mean_prev <= 1e-6 or mean_curr <= 1e-6:
        return 0

    e_prev = e_prev_raw - mean_prev
    e_curr = e_curr_raw - mean_curr
    # Only align macro-timing when genuine envelope modulation is present (>=8% CV),
    # so steady/flat segments never get shifted by numerical ripple.
    if float(np.std(e_prev)) < 0.08 * mean_prev or float(np.std(e_curr)) < 0.08 * mean_curr:
        return 0

    norm_denom = float(np.linalg.norm(e_prev) * np.linalg.norm(e_curr))
    if norm_denom <= 1e-12:
        return 0

    max_env_lag = min(8, n_blocks // 5)  # up to ±16 ms
    corr_norm = signal.correlate(e_curr, e_prev, mode="full") / norm_denom
    mid = len(e_prev) - 1
    sub = corr_norm[mid - max_env_lag : mid + max_env_lag + 1]
    env_lag = int(np.argmax(sub)) - max_env_lag
    r_best = float(np.max(sub))
    r_zero = float(corr_norm[mid])
    if abs(env_lag) > 0 and r_best >= 0.70 and r_best >= r_zero + 0.08:
        return env_lag * hop
    return 0


class AudioEnhancer(ABC):
    """Base contract for chunked local neural speech restoration engines."""

    model_id: str
    display_name: str
    native_sample_rate: int = 48_000

    def preserves_phase_for(self, params: AiRestoreParams) -> bool:
        """Whether wet output shares coherent phase with the dry input."""
        return True

    @abstractmethod
    def process_chunk(
        self,
        chunk_2d: np.ndarray,
        sample_rate: int,
        params: AiRestoreParams,
    ) -> np.ndarray:
        """Process a single 2D float32 audio window (samples, channels) preserving shape."""

    def enhance_audio(
        self,
        audio_2d: np.ndarray,
        sample_rate: int,
        params: AiRestoreParams,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        """Run overlap-add windowed inference (10-30s chunks, 1s crossfade) over arbitrarily long audio."""
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Procesamiento cancelado por el usuario.")

        if audio_2d.ndim == 1:
            audio_2d = audio_2d[:, np.newaxis]

        dry = np.ascontiguousarray(audio_2d, dtype=np.float32)
        total_frames, channels = dry.shape
        if total_frames == 0:
            return dry

        phase_coherent = self.preserves_phase_for(params)
        chunk_frames = max(sample_rate, int(round(params.chunk_seconds * sample_rate)))
        overlap_frames = min(
            chunk_frames // 3,
            max(1, int(round(params.overlap_seconds * sample_rate))),
        )
        hop_frames = max(1, chunk_frames - overlap_frames)

        if total_frames <= chunk_frames:
            if progress_cb:
                progress_cb(
                    32,
                    "ai_restore",
                    f"Ejecutando {self.display_name} (ventana única)…",
                )
            wet = self.process_chunk(dry, sample_rate, params)
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Procesamiento cancelado por el usuario.")
            return mix_dry_wet_phase_aligned(
                dry, wet, params.dry_wet, sample_rate, preserves_phase=phase_coherent
            )

        starts = list(range(0, total_frames, hop_frames))
        if len(starts) > 1 and starts[-1] + overlap_frames >= total_frames:
            starts.pop()

        acc = np.zeros((total_frames, channels), dtype=np.float64)
        weight_norm = np.zeros((total_frames, 1), dtype=np.float64)

        t_fade = np.linspace(0.0, 1.0, overlap_frames, endpoint=False, dtype=np.float64)
        if phase_coherent:
            # Constant-sum Hann/cosine weights for phase-coherent signals (w_in + w_out == 1)
            fade_in = (0.5 * (1.0 - np.cos(math.pi * t_fade)))[:, np.newaxis]
            fade_out = 1.0 - fade_in
        else:
            # Equal-power sine/cosine weights for incoherent vocoder chunks (w_in^2 + w_out^2 == 1)
            fade_in = np.sin(0.5 * math.pi * t_fade)[:, np.newaxis]
            fade_out = np.cos(0.5 * math.pi * t_fade)[:, np.newaxis]

        total_chunks = len(starts)
        for idx, start in enumerate(starts):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Procesamiento cancelado por el usuario.")

            end = min(total_frames, start + chunk_frames)
            chunk = dry[start:end]
            chunk_len = end - start

            if progress_cb:
                pct_start = 22 + int((idx / total_chunks) * 46)
                progress_cb(
                    pct_start,
                    "ai_restore",
                    f"{self.display_name}: procesando bloque {idx + 1}/{total_chunks}…",
                )

            wet_chunk = self.process_chunk(chunk, sample_rate, params)
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Procesamiento cancelado por el usuario.")

            if progress_cb:
                pct_done = 22 + int(((idx + 1) / total_chunks) * 46)
                progress_cb(
                    pct_done,
                    "ai_restore",
                    f"{self.display_name}: bloque {idx + 1}/{total_chunks} completado",
                )
            if wet_chunk.shape[0] > chunk_len:
                wet_chunk = wet_chunk[:chunk_len]
            elif wet_chunk.shape[0] < chunk_len:
                pad = np.zeros((chunk_len - wet_chunk.shape[0], channels), dtype=np.float32)
                wet_chunk = np.concatenate([wet_chunk, pad], axis=0)

            write_start = start
            if idx > 0 and not phase_coherent:
                ov_align = min(overlap_frames, chunk_len)
                prev_ov = acc[start : start + ov_align] / np.maximum(
                    weight_norm[start : start + ov_align], 1e-8
                )
                lag = _rms_envelope_lag(prev_ov, wet_chunk[:ov_align], sample_rate)
                if lag != 0:
                    max_shift = min(abs(lag), int(0.015 * sample_rate))
                    write_start = max(0, min(total_frames - chunk_len, start - int(math.copysign(max_shift, lag))))

            write_end = min(total_frames, write_start + chunk_len)
            usable_len = write_end - write_start
            if usable_len <= 0:
                continue

            wet_use = wet_chunk[:usable_len]
            w = np.ones((usable_len, 1), dtype=np.float64)
            if idx > 0:
                ov = min(overlap_frames, usable_len)
                w[:ov] *= fade_in[:ov]
            if idx < total_chunks - 1:
                ov = min(overlap_frames, usable_len)
                w[-ov:] *= fade_out[-ov:]

            acc[write_start:write_end] += wet_use.astype(np.float64) * w
            if phase_coherent:
                weight_norm[write_start:write_end] += w
            else:
                weight_norm[write_start:write_end] += w * w

        if phase_coherent:
            denom = np.maximum(weight_norm, 1e-8)
        else:
            # Normalize by sqrt(sum(w^2)) so incoherent equal-power overlap preserves exact RMS energy
            denom = np.sqrt(np.maximum(weight_norm, 1e-8))

        wet_full = (acc / denom).astype(np.float32)
        if progress_cb:
            progress_cb(70, "ai_mix", f"Mezcla Dry/Wet ({int(round(params.dry_wet * 100))}%)")
        return mix_dry_wet_phase_aligned(
            dry, wet_full, params.dry_wet, sample_rate, preserves_phase=phase_coherent
        )
