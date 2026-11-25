"""Configurable Broadcast DSP chain: HPF -> Spectral Denoise & Expander -> De-Esser -> 4-band EQ -> Compressor -> True-Peak & EBU R128."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pedalboard
from pydantic import BaseModel, Field
from scipy import signal

from pipeline.analysis import (
    LUFS_SILENCE_FLOOR,
    measure_integrated_lufs,
    measure_true_peak_dbtp,
)

ProgressCallback = Callable[[int, str, str], None]


class DspParams(BaseModel):
    """Broadcast DSP configuration parameters."""

    # Pre-leveling keeps quiet microphones in the dynamic sweet spot before compression.
    auto_input_level: bool = True

    # 1. High-Pass Filter (HPF)
    hpf_enabled: bool = True
    hpf_freq_hz: float = Field(default=85.0, ge=50.0, le=120.0)
    hpf_slope_db: int = Field(default=24, ge=18, le=24)

    # 2. Pure-DSP Stationary Noise Reduction + Smooth Downward Expander
    # Off by default on broadcast/natural presets to avoid STFT artifacts; enable in noisy-room presets.
    denoise_enabled: bool = False
    denoise_strength_db: float = Field(default=8.0, ge=0.0, le=24.0)
    gate_enabled: bool = False
    gate_auto_threshold: bool = True
    gate_threshold_db: float = Field(default=-42.0, ge=-65.0, le=-20.0)
    gate_ratio: float = Field(default=1.6, ge=1.2, le=8.0)

    # 3. Dynamic De-Esser (5.5 - 8.0 kHz)
    deesser_enabled: bool = True
    deesser_low_hz: float = Field(default=5500.0, ge=4000.0, le=7500.0)
    deesser_high_hz: float = Field(default=8000.0, ge=6000.0, le=12000.0)
    deesser_threshold_db: float = Field(default=-28.0, ge=-45.0, le=-6.0)
    deesser_ratio: float = Field(default=3.5, ge=1.5, le=10.0)
    deesser_max_reduction_db: float = Field(default=10.0, ge=1.0, le=18.0)

    # 4. 4-Band Parametric EQ
    eq_enabled: bool = True
    eq_low_shelf_hz: float = Field(default=110.0, ge=60.0, le=250.0)
    eq_low_shelf_db: float = Field(default=-1.5, ge=-12.0, le=12.0)
    eq_mud_cut_hz: float = Field(default=240.0, ge=150.0, le=500.0)
    eq_mud_cut_db: float = Field(default=-3.5, ge=-12.0, le=6.0)
    eq_mud_cut_q: float = Field(default=1.0, ge=0.4, le=4.0)
    eq_presence_hz: float = Field(default=3000.0, ge=1500.0, le=6000.0)
    eq_presence_db: float = Field(default=2.0, ge=-12.0, le=12.0)
    eq_presence_q: float = Field(default=0.9, ge=0.4, le=4.0)
    eq_high_shelf_hz: float = Field(default=9500.0, ge=6000.0, le=16000.0)
    eq_high_shelf_db: float = Field(default=0.0, ge=-12.0, le=12.0)

    # 5. Vocal Compressor
    compressor_enabled: bool = True
    compressor_threshold_db: float = Field(default=-17.0, ge=-40.0, le=-2.0)
    compressor_ratio: float = Field(default=2.4, ge=1.2, le=12.0)
    compressor_attack_ms: float = Field(default=8.0, ge=1.0, le=80.0)
    compressor_release_ms: float = Field(default=110.0, ge=20.0, le=500.0)

    # 6. True-Peak Limiter & EBU R128 Target
    target_lufs: float = Field(default=-16.0, ge=-24.0, le=-9.0)
    true_peak_ceiling_dbtp: float = Field(default=-1.0, ge=-3.0, le=-0.5)


def _apply_hpf(audio_2d: np.ndarray, sample_rate: int, params: DspParams) -> np.ndarray:
    """Apply 18 or 24 dB/oct Butterworth high-pass filter."""
    order = 3 if params.hpf_slope_db <= 18 else 4
    sos = signal.butter(
        order,
        params.hpf_freq_hz,
        btype="highpass",
        fs=sample_rate,
        output="sos",
    )
    return signal.sosfilt(sos, audio_2d, axis=0).astype(np.float32)


def _apply_spectral_denoise(
    audio_2d: np.ndarray, sample_rate: int, strength_db: float
) -> np.ndarray:
    """Zero-phase 2D-smoothed STFT Wiener noise reducer designed to minimize musical-noise artifacts."""
    n_frames = audio_2d.shape[0]
    nperseg = 1024
    noverlap = 768
    if n_frames < nperseg or strength_db <= 0.1:
        return audio_2d

    # Cap pure-DSP floor depth to 12 dB and avoid aggressive oversubtraction inside voice formants.
    effective_strength = min(12.0, strength_db)
    min_gain = 10.0 ** (-effective_strength / 20.0)
    oversub = 1.0 + (effective_strength / 24.0) * 0.55

    kt = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)[None, :]
    kf = np.array([0.15, 0.7, 0.15], dtype=np.float64)[:, None]
    ktf = kf * kt

    channels_out: list[np.ndarray] = []
    for ch in range(audio_2d.shape[1]):
        x = audio_2d[:, ch]
        freqs, _, zxx = signal.stft(
            x, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap
        )
        if zxx.shape[1] < 6:
            channels_out.append(x)
            continue

        mag2 = (np.abs(zxx) ** 2).astype(np.float64)
        noise_psd = np.percentile(mag2, 10, axis=1, keepdims=True)
        noise_psd = signal.convolve2d(noise_psd, kf, mode="same", boundary="symm")

        # Symmetric 2D smoothing preserves speech transients without causal phase smear.
        sig_psd = signal.convolve2d(mag2, kt, mode="same", boundary="symm")
        freq_protect = np.where(freqs[:, None] < 350.0, 0.6, 1.0)
        snr_gain = np.maximum(
            sig_psd - (oversub * freq_protect) * noise_psd, 0.0
        ) / (sig_psd + 1e-12)
        gain = np.maximum(min_gain, snr_gain)
        gain = signal.convolve2d(gain, ktf, mode="same", boundary="symm")

        _, x_rec = signal.istft(
            zxx * gain, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap
        )
        channels_out.append(x_rec[:n_frames].astype(np.float32))

    return np.stack(channels_out, axis=1)


def _apply_soft_expander(
    audio_2d: np.ndarray, sample_rate: int, params: DspParams
) -> np.ndarray:
    """Gentle downward expander using Pedalboard NoiseGate with conservative threshold to avoid pumping."""
    thresh = params.gate_threshold_db
    if params.gate_auto_threshold:
        win = max(1, int(0.05 * sample_rate))
        n_wins = audio_2d.shape[0] // win
        if n_wins >= 4:
            usable = n_wins * win
            block_peaks = (
                np.max(np.abs(audio_2d[:usable]), axis=1)
                .reshape(n_wins, win)
                .max(axis=1)
            )
            peak_db = 20.0 * np.log10(np.maximum(block_peaks, 1e-7))
            noise_peak_p15 = float(np.percentile(peak_db, 15))
            speech_peak_p90 = float(np.percentile(peak_db, 90))
            upper_guard = max(-48.0, min(-32.0, speech_peak_p90 - 18.0))
            thresh = min(upper_guard, max(-56.0, noise_peak_p15 + 2.5))

    return _run_pedalboard(
        audio_2d,
        sample_rate,
        [
            pedalboard.NoiseGate(
                threshold_db=thresh,
                ratio=params.gate_ratio,
                attack_ms=12.0,
                release_ms=260.0,
            )
        ],
    )


def _apply_dynamic_deesser(
    audio_2d: np.ndarray, sample_rate: int, params: DspParams
) -> np.ndarray:
    """Split-band dynamic de-esser targeting 5.5-8 kHz sibilance."""
    nyquist = sample_rate * 0.45
    low_hz = min(params.deesser_low_hz, nyquist - 500.0)
    high_hz = min(max(params.deesser_high_hz, low_hz + 300.0), nyquist)

    sos = signal.butter(
        4,
        [low_hz, high_hz],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )
    sibilance = signal.sosfilt(sos, audio_2d, axis=0)

    # Smooth peak-calibrated RMS envelope (~12 ms) in C via lfilter.
    sib_sq = np.max(np.square(sibilance), axis=1).astype(np.float64)
    tau_sec = 0.012
    alpha = math.exp(-1.0 / max(1.0, tau_sec * sample_rate))
    envelope = np.sqrt(
        np.maximum(0.0, signal.lfilter([1.0 - alpha], [1.0, -alpha], sib_sq) * 2.0)
    )

    env_db = 20.0 * np.log10(np.maximum(envelope, 1e-7))
    overshoot = np.maximum(0.0, env_db - params.deesser_threshold_db)
    slope = 1.0 - (1.0 / max(1.0, params.deesser_ratio))
    reduction_db = np.minimum(params.deesser_max_reduction_db, overshoot * slope)
    gain_lin = (10.0 ** (-reduction_db / 20.0)).astype(np.float32)[:, np.newaxis]

    rest = audio_2d - sibilance.astype(np.float32)
    return (rest + sibilance.astype(np.float32) * gain_lin).astype(np.float32)


def _run_pedalboard(
    audio_2d: np.ndarray, sample_rate: int, plugins: list[pedalboard.Plugin]
) -> np.ndarray:
    """Execute a list of Pedalboard plugins on (samples, channels) float32 audio."""
    if not plugins:
        return audio_2d
    board = pedalboard.Pedalboard(plugins)
    processed_t = board(np.ascontiguousarray(audio_2d.T, dtype=np.float32), sample_rate)
    return np.ascontiguousarray(processed_t.T, dtype=np.float32)


def _apply_parametric_eq(
    audio_2d: np.ndarray, sample_rate: int, params: DspParams
) -> np.ndarray:
    """Apply 4-band broadcast vocal EQ via Spotify Pedalboard."""
    return _run_pedalboard(
        audio_2d,
        sample_rate,
        [
            pedalboard.LowShelfFilter(
                cutoff_frequency_hz=params.eq_low_shelf_hz,
                gain_db=params.eq_low_shelf_db,
                q=0.707,
            ),
            pedalboard.PeakFilter(
                cutoff_frequency_hz=params.eq_mud_cut_hz,
                gain_db=params.eq_mud_cut_db,
                q=params.eq_mud_cut_q,
            ),
            pedalboard.PeakFilter(
                cutoff_frequency_hz=params.eq_presence_hz,
                gain_db=params.eq_presence_db,
                q=params.eq_presence_q,
            ),
            pedalboard.HighShelfFilter(
                cutoff_frequency_hz=params.eq_high_shelf_hz,
                gain_db=params.eq_high_shelf_db,
                q=0.707,
            ),
        ],
    )


def _apply_compressor(
    audio_2d: np.ndarray, sample_rate: int, params: DspParams
) -> np.ndarray:
    """Apply vocal dynamics compressor via Spotify Pedalboard."""
    return _run_pedalboard(
        audio_2d,
        sample_rate,
        [
            pedalboard.Compressor(
                threshold_db=params.compressor_threshold_db,
                ratio=params.compressor_ratio,
                attack_ms=params.compressor_attack_ms,
                release_ms=params.compressor_release_ms,
            )
        ],
    )


def _apply_true_peak_limiter(
    audio_2d: np.ndarray, sample_rate: int, ceiling_dbtp: float
) -> np.ndarray:
    """Lookahead 4x-oversampled True-Peak BrickwallLimiter without automatic makeup gain."""
    safe_ceiling = ceiling_dbtp - 0.15
    return _run_pedalboard(
        audio_2d,
        sample_rate,
        [
            pedalboard.BrickwallLimiter(
                ceiling_db=safe_ceiling,
                release_ms=80.0,
                lookahead_ms=5.0,
                true_peak=True,
            )
        ],
    )


def _normalize_ebu_r128_and_limit(
    audio_2d: np.ndarray, sample_rate: int, params: DspParams
) -> np.ndarray:
    """Closed-loop gain scaling + 4x oversampled True-Peak limiter to hit exact LUFS & dBTP ceiling."""
    current = np.ascontiguousarray(audio_2d, dtype=np.float32)
    initial_lufs = measure_integrated_lufs(current, sample_rate)
    if initial_lufs <= LUFS_SILENCE_FLOOR + 5.0:
        return current

    target = float(params.target_lufs)
    ceiling = float(params.true_peak_ceiling_dbtp)

    for idx in range(10):
        curr_lufs = measure_integrated_lufs(current, sample_rate)
        if curr_lufs <= LUFS_SILENCE_FLOOR + 5.0:
            break

        raw_delta = target - curr_lufs
        # Compensate for limiter peak-shaving when pushing dynamic speech up to loud targets (-14 LUFS).
        step_mult = 1.6 if idx > 0 and 0.1 < raw_delta < 3.0 else 1.0
        delta_db = max(-36.0, min(36.0, raw_delta * step_mult))
        current = (current * (10.0 ** (delta_db / 20.0))).astype(np.float32)
        current = _apply_true_peak_limiter(current, sample_rate, ceiling)

        post_lufs = measure_integrated_lufs(current, sample_rate)
        post_tp = measure_true_peak_dbtp(current, sample_rate)
        if abs(post_lufs - target) <= 0.06 and post_tp <= ceiling:
            break

    final_tp = measure_true_peak_dbtp(current, sample_rate)
    if final_tp > ceiling:
        trim_db = ceiling - final_tp - 0.02
        current = (current * (10.0 ** (trim_db / 20.0))).astype(np.float32)

    return current


def apply_dsp_chain(
    audio_2d: np.ndarray,
    sample_rate: int,
    params: DspParams,
    progress_cb: ProgressCallback | None = None,
) -> np.ndarray:
    """Execute the broadcast DSP chain in exact order on 32-bit float audio."""
    if audio_2d.ndim == 1:
        audio_2d = audio_2d[:, np.newaxis]

    work = np.ascontiguousarray(audio_2d, dtype=np.float32)

    # 1. Remove sub-bass rumble first so input leveling and noise estimation ignore <80 Hz hum.
    if progress_cb:
        progress_cb(
            22,
            "hpf",
            f"Filtro Paso Alto ({params.hpf_freq_hz:.0f} Hz, {params.hpf_slope_db} dB/oct)",
        )
    if params.hpf_enabled:
        work = _apply_hpf(work, sample_rate, params)

    if params.auto_input_level:
        in_lufs = measure_integrated_lufs(work, sample_rate)
        if -55.0 < in_lufs < -20.0:
            pre_gain_db = min(24.0, -20.0 - in_lufs)
            work = (work * (10.0 ** (pre_gain_db / 20.0))).astype(np.float32)

    if progress_cb:
        progress_cb(34, "denoise", "Limpieza de ruido estacionario DSP")
    if params.denoise_enabled and params.denoise_strength_db > 0.0:
        work = _apply_spectral_denoise(work, sample_rate, params.denoise_strength_db)

    if progress_cb:
        progress_cb(48, "deesser", "De-Esser dinámico (5.5–8 kHz)")
    if params.deesser_enabled:
        work = _apply_dynamic_deesser(work, sample_rate, params)

    if progress_cb:
        progress_cb(62, "eq", "Ecualizador paramétrico (4 bandas)")
    if params.eq_enabled:
        work = _apply_parametric_eq(work, sample_rate, params)

    if progress_cb:
        progress_cb(
            74, "compressor", f"Compresor vocal ({params.compressor_ratio:.1f}:1)"
        )
    if params.compressor_enabled:
        work = _apply_compressor(work, sample_rate, params)

    # Apply soft expander AFTER compression so compressor makeup does not pump pause noise up.
    if progress_cb:
        progress_cb(82, "expander", "Expander suave en pausas")
    if params.gate_enabled:
        work = _apply_soft_expander(work, sample_rate, params)

    if progress_cb:
        progress_cb(
            88,
            "loudness",
            f"Limitador True-Peak & EBU R128 ({params.target_lufs:.1f} LUFS / {params.true_peak_ceiling_dbtp:.1f} dBTP)",
        )
    work = _normalize_ebu_r128_and_limit(work, sample_rate, params)

    return work
