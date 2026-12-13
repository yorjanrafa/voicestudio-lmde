"""Configurable Broadcast DSP chain: HPF -> De-Plosive -> De-Click -> Spectral Denoise -> Dynamic Anti-Box EQ -> De-Esser -> 4-band EQ -> Warmth -> Compressor -> Parallel Comp -> Aural Exciter -> Downward Expander -> True-Peak & EBU R128."""

from __future__ import annotations

import math
import threading
from typing import Callable, Literal

import numpy as np
import pedalboard
from pydantic import BaseModel, Field
from scipy import signal

from pipeline.analysis import (
    LUFS_SILENCE_FLOOR,
    measure_integrated_lufs,
    measure_true_peak_dbtp,
)
from pipeline.engines.base import JobCancelledError
from pipeline.vad import (
    compute_vad_probabilities,
    extract_active_speech_audio,
    smooth_vad_mask,
)

ProgressCallback = Callable[[int, str, str], None]


class DspParams(BaseModel):
    """Broadcast & Mastering DSP configuration parameters."""

    # Pre-leveling keeps quiet microphones in the dynamic sweet spot before dynamics.
    auto_input_level: bool = True

    # 0b. VAD-guided dynamic Vocal Rider (evens level swings across long podcasts before compression)
    vocal_rider_enabled: bool = True
    vocal_rider_range_db: float = Field(default=7.5, ge=0.0, le=12.0)

    # 0c. 4-stage All-Pass Phase Rotator (symmetrizes vocal peaks for +2 dB headroom before saturation/limiting)
    phase_rotator_enabled: bool = True

    # 1. High-Pass Filter (HPF)
    hpf_enabled: bool = True
    hpf_freq_hz: float = Field(default=90.0, ge=50.0, le=120.0)
    hpf_slope_db: int = Field(default=24, ge=18, le=24)

    # 1b. Dynamic De-Plosive (< 130 Hz burst attenuation)
    deplosive_enabled: bool = True
    deplosive_freq_hz: float = Field(default=125.0, ge=75.0, le=180.0)
    deplosive_strength_db: float = Field(default=7.5, ge=0.0, le=15.0)

    # 1c. De-Mouth-Click (Saliva/lip transient tamer)
    declick_enabled: bool = True
    declick_sensitivity: float = Field(default=0.55, ge=0.0, le=1.0)

    # 2. Pure-DSP Stationary Noise Reduction + Smooth Downward Expander
    denoise_enabled: bool = False
    denoise_strength_db: float = Field(default=8.0, ge=0.0, le=24.0)
    gate_enabled: bool = False
    gate_auto_threshold: bool = True
    gate_threshold_db: float = Field(default=-42.0, ge=-65.0, le=-20.0)
    gate_ratio: float = Field(default=1.6, ge=1.2, le=8.0)
    gate_range_db: float = Field(default=9.0, ge=3.0, le=24.0)

    # 2b. Dynamic EQ (Proximity Boom + Anti-Boxy / Efecto Cajon 200-560 Hz)
    dynamic_eq_enabled: bool = True
    dynamic_eq_box_freq_hz: float = Field(default=350.0, ge=200.0, le=600.0)
    dynamic_eq_box_max_db: float = Field(default=6.5, ge=0.0, le=12.0)
    dynamic_eq_boom_max_db: float = Field(default=5.0, ge=0.0, le=12.0)

    # 2c. Adaptive Spectral Balance (LTAS-guided anti-cajon & presence clarity recovery)
    adaptive_eq_enabled: bool = True
    adaptive_eq_strength: float = Field(default=0.65, ge=0.0, le=1.0)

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
    eq_mud_cut_hz: float = Field(default=300.0, ge=150.0, le=550.0)
    eq_mud_cut_db: float = Field(default=-3.5, ge=-12.0, le=6.0)
    eq_mud_cut_q: float = Field(default=0.85, ge=0.4, le=4.0)
    eq_presence_hz: float = Field(default=3000.0, ge=1500.0, le=6000.0)
    eq_presence_db: float = Field(default=2.0, ge=-12.0, le=12.0)
    eq_presence_q: float = Field(default=0.9, ge=0.4, le=4.0)
    eq_high_shelf_hz: float = Field(default=9500.0, ge=6000.0, le=16000.0)
    eq_high_shelf_db: float = Field(default=0.0, ge=-12.0, le=12.0)

    # 4b. Selectable Analog Warmth (Tape / Tube Saturation, 2x oversampled)
    warmth_enabled: bool = False
    warmth_mode: Literal["tape", "tube"] = "tape"
    warmth_drive: float = Field(default=0.35, ge=0.0, le=1.0)

    # 5. Vocal Compressor
    compressor_enabled: bool = True
    compressor_threshold_db: float = Field(default=-17.0, ge=-40.0, le=-2.0)
    compressor_ratio: float = Field(default=2.4, ge=1.2, le=12.0)
    compressor_attack_ms: float = Field(default=8.0, ge=1.0, le=80.0)
    compressor_release_ms: float = Field(default=110.0, ge=20.0, le=500.0)

    # 5b. Parallel Compression (Radio NY density blend underneath voice)
    parallel_comp_enabled: bool = False
    parallel_comp_mix: float = Field(default=0.18, ge=0.0, le=0.45)

    # 5c. Aural Exciter (harmonic upper-band air without lifting background noise)
    exciter_enabled: bool = False
    exciter_freq_hz: float = Field(default=6500.0, ge=4000.0, le=10000.0)
    exciter_amount: float = Field(default=0.28, ge=0.0, le=1.0)

    # 6. True-Peak Limiter & EBU R128 Target
    target_lufs: float = Field(default=-16.0, ge=-24.0, le=-9.0)
    true_peak_ceiling_dbtp: float = Field(default=-1.0, ge=-3.0, le=-0.5)


def _sosfilt_zero_phase(sos: np.ndarray, audio_2d: np.ndarray) -> np.ndarray:
    """Apply zero-phase IIR filtering safely even on very short clips."""
    n = audio_2d.shape[0]
    if n < 32:
        return signal.sosfilt(sos, audio_2d, axis=0).astype(np.float32)
    padlen = min(3 * (sos.shape[0] * 2 + 1), n - 1)
    return signal.sosfiltfilt(sos, audio_2d, axis=0, padlen=padlen).astype(np.float32)


def _smooth_block_envelope_db(
    audio_2d: np.ndarray,
    sample_rate: int,
    block_ms: float,
    attack_ms: float,
    release_ms: float,
) -> tuple[np.ndarray, int]:
    """Compute asymmetric attack/release block RMS envelope (dBFS) and upsample cleanly."""
    n_frames = audio_2d.shape[0]
    hop = max(1, int(round(block_ms * 0.001 * sample_rate)))
    n_blocks = max(1, (n_frames + hop - 1) // hop)
    padded_len = n_blocks * hop

    mono_sq = np.max(np.square(audio_2d), axis=1).astype(np.float64)
    if padded_len > n_frames:
        mono_sq = np.pad(mono_sq, (0, padded_len - n_frames))
    blk_rms = np.sqrt(np.mean(mono_sq.reshape(n_blocks, hop), axis=1))

    dt = hop / max(1.0, float(sample_rate))
    a_att = math.exp(-dt / max(1e-4, attack_ms * 0.001))
    a_rel = math.exp(-dt / max(1e-4, release_ms * 0.001))

    env = np.empty(n_blocks, dtype=np.float64)
    cur = float(blk_rms[0])
    for i in range(n_blocks):
        x = float(blk_rms[i])
        coeff = a_att if x > cur else a_rel
        cur = coeff * cur + (1.0 - coeff) * x
        env[i] = cur

    env_db = 20.0 * np.log10(np.maximum(env, 1e-7))
    return env_db, hop


def _upsample_block_gain(gain_blocks: np.ndarray, hop: int, n_frames: int) -> np.ndarray:
    """Linearly interpolate per-block linear gains to exact sample rate for clickless modulation."""
    centers = (np.arange(len(gain_blocks), dtype=np.float64) + 0.5) * hop
    sample_idx = np.arange(n_frames, dtype=np.float64)
    gain_1d = np.interp(sample_idx, centers, gain_blocks).astype(np.float32)
    return gain_1d[:, np.newaxis]


def _apply_soft_declip(audio_2d: np.ndarray) -> np.ndarray:
    """Repair short digital flat-top clipping (>=0.992) via local cubic interpolation + gentle peak trim."""
    if audio_2d.size == 0:
        return audio_2d
    max_abs = float(np.max(np.abs(audio_2d)))
    if max_abs <= 0.985:
        return audio_2d

    out = audio_2d.copy()
    n = out.shape[0]
    for ch in range(out.shape[1]):
        col = out[:, ch].astype(np.float64)
        clipped = np.abs(col) >= 0.992
        if np.any(clipped):
            padded = np.concatenate(([False], clipped, [False]))
            starts = np.where(~padded[:-1] & padded[1:])[0]
            ends = np.where(padded[:-1] & ~padded[1:])[0]
            for s, e in zip(starts, ends):
                run_len = e - s
                if 1 <= run_len <= 24 and s >= 2 and e + 1 < n:
                    xs = np.array([0.0, 1.0, float(run_len + 2), float(run_len + 3)], dtype=np.float64)
                    ys = np.array([col[s - 2], col[s - 1], col[e], col[e + 1]], dtype=np.float64)
                    coeffs = np.polyfit(xs, ys, 3)
                    t_mid = np.arange(2, 2 + run_len, dtype=np.float64)
                    interp = np.polyval(coeffs, t_mid)
                    sign_ref = float(np.sign(col[s])) or 1.0
                    # Keep reconstructed crest above clip ceiling monotonically bounded
                    col[s:e] = sign_ref * np.clip(np.abs(interp), 0.98, 1.35)
        out[:, ch] = col.astype(np.float32)

    peak_after = float(np.max(np.abs(out)))
    if peak_after > 0.96:
        out = (out * np.float32(0.95 / peak_after)).astype(np.float32)
    return out


def _apply_hpf(audio_2d: np.ndarray, sample_rate: int, params: DspParams) -> np.ndarray:
    """Apply zero-phase 18 or 24 dB/oct Butterworth high-pass filter."""
    order = 2 if params.hpf_slope_db <= 18 else 3
    sos = signal.butter(
        order,
        params.hpf_freq_hz,
        btype="highpass",
        fs=sample_rate,
        output="sos",
    )
    return _sosfilt_zero_phase(sos, audio_2d)


def _apply_deplosive(
    audio_2d: np.ndarray, sample_rate: int, params: DspParams
) -> np.ndarray:
    """Split-band dynamic attenuation of abrupt sub-130 Hz P/B/T plosive blasts without thinning steady bass voice."""
    if audio_2d.shape[0] < 64 or params.deplosive_strength_db <= 0.1:
        return audio_2d

    cutoff = min(float(params.deplosive_freq_hz), sample_rate * 0.4)
    sos_sub = signal.butter(4, cutoff, btype="lowpass", fs=sample_rate, output="sos")
    sos_mid = signal.butter(
        4,
        [min(220.0, cutoff + 60.0), min(2400.0, sample_rate * 0.4)],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )
    sub = _sosfilt_zero_phase(sos_sub, audio_2d)
    mid = _sosfilt_zero_phase(sos_mid, audio_2d)
    rest = audio_2d - sub

    sub_fast_db, hop = _smooth_block_envelope_db(sub, sample_rate, 3.0, 2.5, 28.0)
    sub_slow_db, _ = _smooth_block_envelope_db(sub, sample_rate, 3.0, 45.0, 90.0)
    mid_db, _ = _smooth_block_envelope_db(mid, sample_rate, 3.0, 12.0, 60.0)

    # Trigger strongly when sub energy bursts past sustained sub OR dominates vocal mids (characteristic of air thuds)
    burst_excess = np.maximum(0.0, (sub_fast_db - sub_slow_db) - 4.0)
    dominance_excess = np.maximum(0.0, (sub_fast_db - mid_db) - 2.0)
    level_gate = (sub_fast_db > -30.0).astype(np.float64)
    excess = level_gate * np.maximum(burst_excess, dominance_excess)

    atten_db = np.minimum(float(params.deplosive_strength_db), excess * 1.4)
    gain_blocks = 10.0 ** (-atten_db / 20.0)
    gain_2d = _upsample_block_gain(gain_blocks, hop, audio_2d.shape[0])
    return np.ascontiguousarray(rest + sub * gain_2d, dtype=np.float32)


def _lpc_interpolate_segment(
    sig: np.ndarray, start: int, end: int, order: int = 8
) -> np.ndarray | None:
    """Reconstruct corrupted click samples via forward/backward autoregressive LPC interpolation."""
    burst = end - start
    ctx = min(256, max(48, order * 8))
    if start < ctx or end + ctx >= sig.shape[0] or burst <= 0 or burst > 400:
        return None

    left = sig[start - ctx : start].astype(np.float64)
    right = sig[end : end + ctx].astype(np.float64)
    rms_ctx = math.sqrt(0.5 * (float(np.mean(left**2)) + float(np.mean(right**2))))
    if rms_ctx <= 1e-6:
        return None

    def _fit_ar(x: np.ndarray, p: int) -> np.ndarray:
        n = len(x)
        if n <= p + 2:
            return np.zeros(p, dtype=np.float64)
        # Autocorrelation + Levinson-safe regularized Toeplitz solve
        r = np.correlate(x, x, mode="full")[n - 1 : n + p]
        r[0] += 1e-8 * (r[0] + 1.0)
        mat = np.empty((p, p), dtype=np.float64)
        for i in range(p):
            for j in range(p):
                mat[i, j] = r[abs(i - j)]
        try:
            return np.linalg.solve(mat, r[1 : p + 1])
        except np.linalg.LinAlgError:
            return np.zeros(p, dtype=np.float64)

    a_fwd = _fit_ar(left, order)
    a_bwd = _fit_ar(right[::-1], order)

    fwd_buf = np.concatenate([left[-order:], np.zeros(burst, dtype=np.float64)])
    for k in range(burst):
        pred = float(np.dot(a_fwd, fwd_buf[order + k - 1 : k - 1 if k > 0 else None : -1][:order]))
        fwd_buf[order + k] = pred
    pred_fwd = fwd_buf[order:]

    bwd_buf = np.concatenate([right[:order][::-1], np.zeros(burst, dtype=np.float64)])
    for k in range(burst):
        hist = bwd_buf[order + k - order : order + k][::-1]
        bwd_buf[order + k] = float(np.dot(a_bwd, hist))
    pred_bwd = bwd_buf[order:][::-1]

    alpha = np.linspace(0.0, 1.0, burst, dtype=np.float64)
    blended = (1.0 - alpha) * pred_fwd + alpha * pred_bwd
    max_allowed = float(max(np.max(np.abs(left)), np.max(np.abs(right)))) * 1.45 + 1e-4
    if not np.all(np.isfinite(blended)) or float(np.max(np.abs(blended))) > max_allowed:
        return None
    return blended.astype(np.float32)


def _apply_declick(
    audio_2d: np.ndarray, sample_rate: int, params: DspParams
) -> np.ndarray:
    """Suppress & LPC-reconstruct short saliva/mouth-click impulses (1.6-11 kHz, <=15 ms) preserving 'S' fricatives."""
    sens = float(max(0.0, min(1.0, params.declick_sensitivity)))
    if audio_2d.shape[0] < 256 or sens <= 0.01:
        return audio_2d

    hi_hz = min(11_000.0, sample_rate * 0.44)
    sos_hf = signal.butter(4, [1600.0, hi_hz], btype="bandpass", fs=sample_rate, output="sos")
    hf = _sosfilt_zero_phase(sos_hf, audio_2d)
    rest = audio_2d - hf

    hop = max(1, int(0.001 * sample_rate))  # 1 ms ticks to resolve 1-12 ms wet clicks
    n_frames = hf.shape[0]
    n_blocks = max(1, (n_frames + hop - 1) // hop)
    padded_len = n_blocks * hop
    mono_abs = np.max(np.abs(hf), axis=1).astype(np.float64)
    if padded_len > n_frames:
        mono_abs = np.pad(mono_abs, (0, padded_len - n_frames))
    fast_peak = np.max(mono_abs.reshape(n_blocks, hop), axis=1)

    win_ctx = 31
    pad_half = win_ctx // 2
    padded_b = np.pad(fast_peak, pad_half, mode="edge")
    strides = (padded_b.strides[0], padded_b.strides[0])
    ctx_wins = np.lib.stride_tricks.as_strided(
        padded_b, shape=(n_blocks, win_ctx), strides=strides
    )
    local_base = np.median(ctx_wins, axis=1)

    ratio_thresh = 4.6 - sens * 2.1
    min_click_amp = 0.0035 * (1.4 - 0.6 * sens)
    is_spike = (fast_peak > local_base * ratio_thresh) & (fast_peak > min_click_amp)

    from scipy.ndimage import uniform_filter1d

    sustained_frac = uniform_filter1d(is_spike.astype(np.float64), size=20, mode="nearest")
    true_clicks = is_spike & (sustained_frac < 0.55)

    # First perform sample-level LPC autoregressive repair on crisp short impulse runs (<= 8 ms)
    hf_repaired = hf.copy()
    padded_c = np.concatenate(([False], true_clicks, [False]))
    c_starts = np.where(~padded_c[:-1] & padded_c[1:])[0]
    c_ends = np.where(padded_c[:-1] & ~padded_c[1:])[0]
    for bs, be in zip(c_starts, c_ends):
        if be - bs > 8:
            continue
        s0 = max(0, bs * hop)
        s1 = min(n_frames, be * hop)
        for ch_idx in range(hf_repaired.shape[1]):
            rep = _lpc_interpolate_segment(hf_repaired[:, ch_idx], s0, s1, order=8)
            if rep is not None:
                hf_repaired[s0:s1, ch_idx] = rep

    # Apply smooth envelope attenuation fallback for wider/unreconstructed transients
    target_gain = np.where(
        true_clicks,
        np.clip((local_base * 1.4) / np.maximum(fast_peak, 1e-6), 0.14, 1.0),
        1.0,
    )
    smooth_gain = np.minimum(1.0, uniform_filter1d(target_gain, size=3, mode="nearest"))
    gain_2d = _upsample_block_gain(smooth_gain, hop, n_frames)
    # Only attenuate blocks where LPC repair was skipped or residuals exceed baseline
    blended_hf = 0.5 * hf_repaired + 0.5 * (hf_repaired * gain_2d)
    return np.ascontiguousarray(rest + blended_hf, dtype=np.float32)


def _apply_dynamic_band_cut(
    audio_2d: np.ndarray,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    threshold_db: float,
    ratio: float,
    max_cut_db: float,
    attack_ms: float,
    release_ms: float,
    adapt_to_active_speech: bool = False,
) -> np.ndarray:
    """Apply phase-coherent dynamic attenuation to a resonant frequency band when energy exceeds threshold."""
    if audio_2d.shape[0] < 64 or max_cut_db <= 0.05:
        return audio_2d

    nyq = sample_rate * 0.45
    lo = max(25.0, min(low_hz, nyq - 80.0))
    hi = max(lo + 40.0, min(high_hz, nyq))
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sample_rate, output="sos")
    band = _sosfilt_zero_phase(sos, audio_2d)
    rest = audio_2d - band

    env_db, hop = _smooth_block_envelope_db(band, sample_rate, 3.0, attack_ms, release_ms)
    eff_thresh = float(threshold_db)
    if adapt_to_active_speech:
        active = env_db[env_db > -45.0]
        if active.size >= 30:
            active_med = float(np.percentile(active, 50))
            eff_thresh = min(eff_thresh, max(-31.0, active_med - 1.5))

    overshoot = np.maximum(0.0, env_db - eff_thresh)
    slope = 1.0 - (1.0 / max(1.0, ratio))
    atten_db = np.minimum(max_cut_db, overshoot * slope)
    gain_blocks = 10.0 ** (-atten_db / 20.0)
    gain_2d = _upsample_block_gain(gain_blocks, hop, audio_2d.shape[0])
    return np.ascontiguousarray(rest + band * gain_2d, dtype=np.float32)


def _apply_dynamic_eq(
    audio_2d: np.ndarray, sample_rate: int, params: DspParams
) -> np.ndarray:
    """Two-zone Dynamic EQ controlling close-mic proximity boom (80-205 Hz) & room boxiness / cajon (220-560 Hz)."""
    out = audio_2d
    if params.dynamic_eq_boom_max_db > 0.05:
        out = _apply_dynamic_band_cut(
            out,
            sample_rate,
            low_hz=80.0,
            high_hz=205.0,
            threshold_db=-21.0,
            ratio=2.6,
            max_cut_db=params.dynamic_eq_boom_max_db,
            attack_ms=12.0,
            release_ms=95.0,
            adapt_to_active_speech=True,
        )
    if params.dynamic_eq_box_max_db > 0.05:
        center = float(params.dynamic_eq_box_freq_hz)
        out = _apply_dynamic_band_cut(
            out,
            sample_rate,
            low_hz=center * 0.62,
            high_hz=center * 1.60,
            threshold_db=-23.5,
            ratio=3.0,
            max_cut_db=params.dynamic_eq_box_max_db,
            attack_ms=12.0,
            release_ms=110.0,
            adapt_to_active_speech=True,
        )
    return out


def _compute_adaptive_filters_for_segment(
    seg_2d: np.ndarray,
    sample_rate: int,
    strength: float,
    vad_seg_probs: np.ndarray | None = None,
    vad_hop_s: float = 0.032,
) -> list[pedalboard.Plugin]:
    n_frames = seg_2d.shape[0]
    if n_frames < int(1.2 * sample_rate):
        return []

    mono = np.mean(seg_2d, axis=1).astype(np.float64)
    hop = max(1, int(0.02 * sample_rate))
    n_blocks = n_frames // hop
    if n_blocks < 20:
        return []
    blocks = mono[: n_blocks * hop].reshape(n_blocks, hop)
    blk_db = 20.0 * np.log10(np.sqrt(np.mean(blocks**2, axis=1) + 1e-12) + 1e-12)
    p80 = float(np.percentile(blk_db, 80))
    if p80 < -52.0:
        return []

    speech_audio: np.ndarray | None = None
    if vad_seg_probs is not None and vad_seg_probs.size > 0:
        ext = extract_active_speech_audio(
            seg_2d, sample_rate, probs=vad_seg_probs, hop_seconds=vad_hop_s, threshold=0.40
        )
        if ext is not None:
            speech_audio = np.mean(ext, axis=1).astype(np.float64)

    speech_mask = blk_db >= max(-48.0, p80 - 15.0)
    pause_mask = blk_db <= float(np.percentile(blk_db, 25))
    if speech_audio is None:
        if int(np.sum(speech_mask)) < 12:
            return []
        speech_audio = blocks[speech_mask].reshape(-1)

    nperseg = min(4096, len(speech_audio))
    if nperseg < 512:
        return []

    f, p_sp = signal.welch(speech_audio, fs=sample_rate, nperseg=nperseg)
    if int(np.sum(pause_mask)) >= 6:
        pause_audio = blocks[pause_mask].reshape(-1)
        _, p_pa = signal.welch(pause_audio, fs=sample_rate, nperseg=min(nperseg, len(pause_audio)))
    else:
        p_pa = np.full_like(p_sp, 1e-14)

    def _band_dens_db(psd: np.ndarray, lo: float, hi: float) -> float:
        m = (f >= lo) & (f <= hi)
        if not np.any(m):
            return -120.0
        return 10.0 * math.log10(float(np.mean(psd[m])) + 1e-16)

    d_low = _band_dens_db(p_sp, 90.0, 190.0)
    d_box = _band_dens_db(p_sp, 210.0, 520.0)
    d_mid = _band_dens_db(p_sp, 580.0, 1400.0)
    d_pres = _band_dens_db(p_sp, 1800.0, 5000.0)
    d_air = _band_dens_db(p_sp, 5500.0, 11000.0)
    active_bands = sum(1 for val in (d_low, d_box, d_mid, d_pres) if val > d_mid - 35.0)
    if active_bands < 3 or d_mid < -80.0:
        return []

    pres_snr = d_pres - _band_dens_db(p_pa, 1800.0, 5000.0)
    air_snr = d_air - _band_dens_db(p_pa, 5500.0, 11000.0)

    filters: list[pedalboard.Plugin] = []

    boom_excess = (d_low - d_mid) - 4.0
    if boom_excess > 0.8:
        boom_cut = -min(5.0, boom_excess * 0.65) * strength
        filters.append(pedalboard.LowShelfFilter(cutoff_frequency_hz=155.0, gain_db=boom_cut, q=0.707))

    box_excess = (d_box - d_mid) - 1.2
    if box_excess > 0.6:
        box_mask = (f >= 220.0) & (f <= 480.0)
        peak_box_hz = float(f[box_mask][int(np.argmax(p_sp[box_mask]))]) if np.any(box_mask) else 340.0
        box_cut = -min(7.5, box_excess * 0.90) * strength
        filters.append(pedalboard.PeakFilter(cutoff_frequency_hz=peak_box_hz, gain_db=box_cut, q=1.0))

    pres_deficit = -10.5 - (d_pres - d_mid)
    if pres_deficit > 2.5 and pres_snr >= 4.0:
        safe_boost = min(6.5, pres_deficit * 0.42, max(0.0, (pres_snr - 2.0) * 0.55)) * strength
        if safe_boost > 0.4:
            filters.append(pedalboard.PeakFilter(cutoff_frequency_hz=3100.0, gain_db=safe_boost, q=0.65))

    air_deficit = -16.0 - (d_air - d_mid)
    if air_deficit > 3.5 and air_snr >= 4.5:
        air_boost = min(4.0, air_deficit * 0.30, max(0.0, (air_snr - 2.5) * 0.45)) * strength
        if air_boost > 0.4:
            filters.append(pedalboard.HighShelfFilter(cutoff_frequency_hz=6200.0, gain_db=air_boost, q=0.707))

    return filters


def _apply_adaptive_spectral_balance(
    audio_2d: np.ndarray,
    sample_rate: int,
    params: DspParams,
    vad_probs: np.ndarray | None = None,
    vad_hop_s: float = 0.032,
) -> np.ndarray:
    """Measure VAD-active speech LTAS in moving 8 s windows (for multi-speaker podcasts) and tame boxiness / highs."""
    strength = float(max(0.0, min(1.0, params.adaptive_eq_strength)))
    if not params.adaptive_eq_enabled or strength <= 0.01 or sample_rate < 24_000:
        return audio_2d

    n_frames, n_ch = audio_2d.shape
    if n_frames < int(1.5 * sample_rate):
        return audio_2d

    if vad_probs is None:
        vad_probs, vad_hop_s = compute_vad_probabilities(audio_2d, sample_rate)

    global_filters = _compute_adaptive_filters_for_segment(
        audio_2d, sample_rate, strength, vad_seg_probs=vad_probs, vad_hop_s=vad_hop_s
    )
    win_frames = int(8.0 * sample_rate)
    if n_frames <= int(12.0 * sample_rate):
        return _run_pedalboard(audio_2d, sample_rate, global_filters) if global_filters else audio_2d

    # Multi-speaker/posture podcasts: evaluate smooth overlapping 8 s windows and crossfade seamlessly
    ov_frames = int(1.5 * sample_rate)
    hop_frames = max(sample_rate, win_frames - ov_frames)
    acc = np.zeros((n_frames, n_ch), dtype=np.float64)
    wnorm = np.zeros((n_frames, 1), dtype=np.float64)
    t_f = np.linspace(0.0, 1.0, ov_frames, endpoint=False, dtype=np.float64)
    fade_in = (0.5 * (1.0 - np.cos(math.pi * t_f)))[:, np.newaxis]
    fade_out = 1.0 - fade_in

    starts = list(range(0, n_frames, hop_frames))
    if len(starts) > 1 and starts[-1] + ov_frames >= n_frames:
        starts.pop()

    for idx, s0 in enumerate(starts):
        s1 = min(n_frames, s0 + win_frames)
        seg = audio_2d[s0:s1]
        v0 = int(round((s0 / sample_rate) / max(vad_hop_s, 1e-4)))
        v1 = int(round((s1 / sample_rate) / max(vad_hop_s, 1e-4)))
        seg_vad = vad_probs[v0:v1] if vad_probs.size > 0 and v1 > v0 else None
        seg_filters = _compute_adaptive_filters_for_segment(
            seg, sample_rate, strength, vad_seg_probs=seg_vad, vad_hop_s=vad_hop_s
        )
        eff_filters = seg_filters if seg_filters else global_filters
        proc_seg = _run_pedalboard(seg, sample_rate, eff_filters) if eff_filters else seg

        ul = proc_seg.shape[0]
        w = np.ones((ul, 1), dtype=np.float64)
        if idx > 0:
            k = min(ov_frames, ul)
            w[:k] *= fade_in[:k]
        if idx < len(starts) - 1:
            k = min(ov_frames, ul)
            w[-k:] *= fade_out[-k:]
        acc[s0:s1] += proc_seg.astype(np.float64) * w
        wnorm[s0:s1] += w

    return np.ascontiguousarray((acc / np.maximum(wnorm, 1e-8)).astype(np.float32), dtype=np.float32)


def _apply_spectral_denoise(
    audio_2d: np.ndarray, sample_rate: int, strength_db: float
) -> np.ndarray:
    """Zero-phase 2D-smoothed STFT Wiener noise reducer designed to minimize musical-noise artifacts."""
    n_frames = audio_2d.shape[0]
    nperseg = 1024
    noverlap = 768
    if n_frames < nperseg or strength_db <= 0.1:
        return audio_2d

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


def _apply_phase_rotator(audio_2d: np.ndarray, sample_rate: int) -> np.ndarray:
    """Smart 4-stage All-Pass Phase Rotator: symmetrizes asymmetric vocal peaks while auto-bypassing channels whose crest factor is already optimal."""
    if audio_2d.shape[0] < 32 or sample_rate <= 0:
        return audio_2d

    out = audio_2d.astype(np.float32, copy=True)
    coeffs: list[tuple[np.ndarray, np.ndarray]] = []
    for fc in (180.0, 420.0, 950.0, 2100.0):
        if fc >= sample_rate * 0.42:
            continue
        tan_w = math.tan(math.pi * fc / float(sample_rate))
        k = (tan_w - 1.0) / (tan_w + 1.0)
        coeffs.append((np.array([k, 1.0], dtype=np.float64), np.array([1.0, k], dtype=np.float64)))

    if not coeffs:
        return out

    for ch in range(out.shape[1]):
        col_in = out[:, ch].astype(np.float64)
        rms_in = float(np.sqrt(np.mean(col_in * col_in)))
        if rms_in <= 1e-7:
            continue
        col_rot = col_in.copy()
        for b, a in coeffs:
            col_rot = signal.lfilter(b, a, col_rot)
        # Keep phase rotation only when it genuinely improves (reduces) top crest percentile / peak without inflating peaks
        p_in = float(np.percentile(np.abs(col_in), 99.9))
        p_rot = float(np.percentile(np.abs(col_rot), 99.9))
        max_in = float(np.max(np.abs(col_in)))
        max_rot = float(np.max(np.abs(col_rot)))
        if p_rot < p_in * 0.99 and max_rot <= max_in * 1.02:
            out[:, ch] = col_rot.astype(np.float32)

    return np.ascontiguousarray(out, dtype=np.float32)


def _apply_vocal_rider(
    audio_2d: np.ndarray,
    sample_rate: int,
    params: DspParams,
    vad_probs: np.ndarray | None = None,
    vad_hop_s: float = 0.032,
) -> np.ndarray:
    """VAD-guided sliding Vocal Rider (AGC) leveling distance/speaker swaps smoothly without lifting noise in pauses."""
    max_swing_db = float(max(0.0, min(12.0, params.vocal_rider_range_db)))
    n_frames = audio_2d.shape[0]
    if n_frames < int(0.8 * sample_rate) or max_swing_db <= 0.1 or sample_rate <= 0:
        return audio_2d

    if vad_probs is None:
        vad_probs, vad_hop_s = compute_vad_probabilities(audio_2d, sample_rate)
    if vad_probs.size == 0:
        return audio_2d

    hop_s = 0.04  # 40 ms riding control ticks
    hop = max(1, int(round(hop_s * sample_rate)))
    n_blocks = max(1, (n_frames + hop - 1) // hop)
    padded_len = n_blocks * hop

    mono_sq = np.mean(np.square(audio_2d.astype(np.float64)), axis=1)
    if padded_len > n_frames:
        mono_sq = np.pad(mono_sq, (0, padded_len - n_frames))
    blk_rms = np.sqrt(np.mean(mono_sq.reshape(n_blocks, hop), axis=1) + 1e-12)
    blk_db = 20.0 * np.log10(np.maximum(blk_rms, 1e-6))

    t_vad = (np.arange(vad_probs.size, dtype=np.float64) + 0.5) * vad_hop_s
    t_blk = (np.arange(n_blocks, dtype=np.float64) + 0.5) * hop_s
    vad_on_blk = np.interp(t_blk, t_vad, vad_probs.astype(np.float64))

    speech_mask = (vad_on_blk >= 0.42) & (blk_db > -48.0)
    if int(np.sum(speech_mask)) < 8:
        return audio_2d

    speech_med_db = float(np.percentile(blk_db[speech_mask], 55))
    target_speech_db = max(-22.0, min(-16.0, speech_med_db))

    a_track = math.exp(-hop_s / 0.30)
    a_move = math.exp(-hop_s / 0.22)
    a_pause_boost_decay = math.exp(-hop_s / 0.14)  # Rapidly release positive boost inside silence pauses
    a_pause_cut_decay = math.exp(-hop_s / 1.40)

    gain_blocks_db = np.zeros(n_blocks, dtype=np.float64)
    env_speech_db = speech_med_db
    cur_gain_db = 0.0

    for i in range(n_blocks):
        if speech_mask[i]:
            env_speech_db = a_track * env_speech_db + (1.0 - a_track) * blk_db[i]
            desired = max(-max_swing_db, min(max_swing_db, target_speech_db - env_speech_db))
            cur_gain_db = a_move * cur_gain_db + (1.0 - a_move) * desired
        else:
            # Never carry large positive make-up gain into quiet silence/room-tone pauses!
            cur_gain_db *= a_pause_boost_decay if cur_gain_db > 0.0 else a_pause_cut_decay
        gain_blocks_db[i] = cur_gain_db

    gain_blocks = 10.0 ** (gain_blocks_db / 20.0)
    gain_2d = _upsample_block_gain(gain_blocks, hop, n_frames)
    return np.ascontiguousarray(audio_2d * gain_2d, dtype=np.float32)


def _apply_soft_expander(
    audio_2d: np.ndarray,
    sample_rate: int,
    params: DspParams,
    vad_probs: np.ndarray | None = None,
    vad_hop_s: float = 0.032,
) -> np.ndarray:
    """VAD-aware, lookahead + hold-hysteresis downward expander (-6 to -12 dB) preventing onset clipping & chatter."""
    n_frames = audio_2d.shape[0]
    if n_frames < 64:
        return audio_2d

    thresh = params.gate_threshold_db
    if params.gate_auto_threshold:
        win = max(1, int(0.05 * sample_rate))
        n_wins = n_frames // win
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

    env_db, hop = _smooth_block_envelope_db(audio_2d, sample_rate, 4.0, 8.0, 220.0)

    # 4 ms lookahead: take max of current & next block so initial consonants never get chopped
    if env_db.size >= 2:
        env_look = env_db.copy()
        env_look[:-1] = np.maximum(env_db[:-1], env_db[1:])
    else:
        env_look = env_db

    # ~64 ms hold hysteresis prevents chattering around syllable tails
    from scipy.ndimage import maximum_filter1d

    hold_blocks = max(1, int(round(0.064 / max(1e-4, hop / float(sample_rate)))))
    env_held = maximum_filter1d(env_look, size=hold_blocks)

    deficit = np.maximum(0.0, thresh - env_held)
    slope = max(0.0, 1.0 - (1.0 / max(1.05, params.gate_ratio)))
    atten_db = np.minimum(float(params.gate_range_db), deficit * slope)

    # Protect weak consonants/breaths when Silero VAD confirms active speech
    if vad_probs is not None and vad_probs.size > 0:
        t_vad = (np.arange(vad_probs.size, dtype=np.float64) + 0.5) * vad_hop_s
        t_blk = (np.arange(len(atten_db), dtype=np.float64) + 0.5) * (hop / float(sample_rate))
        vad_blk = np.interp(t_blk, t_vad, vad_probs.astype(np.float64))
        speech_protect = np.clip((vad_blk - 0.30) / 0.25, 0.0, 1.0)
        atten_db = atten_db * (1.0 - 0.85 * speech_protect)

    gain_blocks = 10.0 ** (-atten_db / 20.0)
    gain_2d = _upsample_block_gain(gain_blocks, hop, n_frames)
    return np.ascontiguousarray(audio_2d * gain_2d, dtype=np.float32)


def _apply_dynamic_deesser(
    audio_2d: np.ndarray, sample_rate: int, params: DspParams
) -> np.ndarray:
    """Phase-coherent zero-phase split-band dynamic de-esser targeting 5.5-8 kHz sibilance."""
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
    sibilance = _sosfilt_zero_phase(sos, audio_2d)
    rest = audio_2d - sibilance

    env_db, hop = _smooth_block_envelope_db(sibilance, sample_rate, 1.5, 2.0, 35.0)
    overshoot = np.maximum(0.0, env_db - params.deesser_threshold_db)
    slope = 1.0 - (1.0 / max(1.0, params.deesser_ratio))
    reduction_db = np.minimum(params.deesser_max_reduction_db, overshoot * slope)
    gain_blocks = 10.0 ** (-reduction_db / 20.0)
    gain_2d = _upsample_block_gain(gain_blocks, hop, audio_2d.shape[0])

    return np.ascontiguousarray(rest + sibilance * gain_2d, dtype=np.float32)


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


def _apply_warmth(
    audio_2d: np.ndarray, sample_rate: int, params: DspParams
) -> np.ndarray:
    """2x oversampled subtle Tape/Tube analog harmonic warmth matched in RMS."""
    drive_amt = float(max(0.0, min(1.0, params.warmth_drive)))
    if audio_2d.size == 0 or drive_amt <= 0.01:
        return audio_2d

    rms_in = float(np.sqrt(np.mean(audio_2d.astype(np.float64) ** 2)))
    if rms_in <= 1e-7:
        return audio_2d

    # Normalize operating level around 0.25 RMS so drive behaves consistently across recordings
    scale_in = 0.25 / rms_in
    normed = audio_2d * np.float32(scale_in)
    up = signal.resample_poly(normed, up=2, down=1, axis=0)

    k = 0.8 + 2.8 * drive_amt
    if params.warmth_mode == "tube":
        # Asymmetric triode curve emphasizes warm 2nd harmonic
        bias = 0.16 * drive_amt
        sat = (np.tanh(k * up + bias) - math.tanh(bias)) / k
    else:
        # Symmetrical magnetic tape soft-clip + subtle transformer HF rolloff damping
        sat = np.tanh(k * up) / k

    down = signal.resample_poly(sat, up=1, down=2, axis=0)[: audio_2d.shape[0]].astype(
        np.float32
    )
    # Remove any sub-bass intermodulation distortion generated below active HPF cutoff
    clean_hp_hz = max(45.0, float(params.hpf_freq_hz) if params.hpf_enabled else 45.0)
    sos_sub = signal.butter(2, clean_hp_hz, btype="highpass", fs=sample_rate, output="sos")
    down = _sosfilt_zero_phase(sos_sub, down)
    if params.warmth_mode == "tape":
        down = _run_pedalboard(
            down,
            sample_rate,
            [pedalboard.HighShelfFilter(cutoff_frequency_hz=14_000.0, gain_db=-1.2 * drive_amt, q=0.707)],
        )

    rms_out = float(np.sqrt(np.mean(down.astype(np.float64) ** 2)))
    if rms_out > 1e-7:
        down = (down * np.float32(rms_in / rms_out)).astype(np.float32)
    # Blend subtly (25% dry / 75% warm) so transients stay alive while harmonics enrich tone
    blended = audio_2d * np.float32(0.25) + down * np.float32(0.75)
    rms_final = float(np.sqrt(np.mean(blended.astype(np.float64) ** 2)))
    if rms_final > 1e-7:
        blended = (blended * np.float32(rms_in / rms_final)).astype(np.float32)
    return np.ascontiguousarray(blended, dtype=np.float32)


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


def _apply_parallel_compression(
    audio_2d: np.ndarray, sample_rate: int, params: DspParams
) -> np.ndarray:
    """Clean New York parallel vocal compressor (HPF 120 Hz + pause-guarded crushed branch for mid-voice density without lifting mud/noise)."""
    mix = float(max(0.0, min(0.45, params.parallel_comp_mix)))
    if audio_2d.size == 0 or mix <= 0.01:
        return audio_2d

    rms_in = float(np.sqrt(np.mean(audio_2d.astype(np.float64) ** 2)))
    if rms_in <= 1e-7:
        return audio_2d

    crushed = _run_pedalboard(
        audio_2d,
        sample_rate,
        [
            pedalboard.HighpassFilter(cutoff_frequency_hz=120.0),
            pedalboard.Compressor(
                threshold_db=-30.0,
                ratio=6.0,
                attack_ms=3.0,
                release_ms=95.0,
            ),
        ],
    )
    rms_crushed = float(np.sqrt(np.mean(crushed.astype(np.float64) ** 2)))
    if rms_crushed > 1e-7:
        makeup = min(4.5, rms_in / rms_crushed)
        crushed = (crushed * np.float32(makeup)).astype(np.float32)

    # Suppress parallel branch inside quiet noise/pauses (<-40 dBFS) so room noise never pumps up
    env_db, hop = _smooth_block_envelope_db(audio_2d, sample_rate, 6.0, 5.0, 90.0)
    gate_gain = np.clip((env_db - (-40.0)) / 7.5, 0.0, 1.0)
    gate_2d = _upsample_block_gain(gate_gain, hop, audio_2d.shape[0])

    blended = audio_2d * np.float32(1.0 - 0.35 * mix) + (crushed * gate_2d) * np.float32(mix)
    return np.ascontiguousarray(blended, dtype=np.float32)


def _apply_aural_exciter(
    audio_2d: np.ndarray, sample_rate: int, params: DspParams
) -> np.ndarray:
    """Gated 2x-oversampled presence & air harmonic exciter (lifts dull mics 4-14 kHz without raising pause hiss)."""
    amt = float(max(0.0, min(1.0, params.exciter_amount)))
    if audio_2d.shape[0] < 64 or amt <= 0.01:
        return audio_2d

    cutoff = min(float(params.exciter_freq_hz), sample_rate * 0.35)
    # Tap articulation mids+highs (>= 0.52 * cutoff, min 2.8 kHz) so dark mics still generate presence harmonics
    src_hp = min(max(2800.0, cutoff * 0.52), sample_rate * 0.30)
    sos_src = signal.butter(4, src_hp, btype="highpass", fs=sample_rate, output="sos")
    highs = _sosfilt_zero_phase(sos_src, audio_2d)

    in_hi_rms = float(np.sqrt(np.mean(highs.astype(np.float64) ** 2)))
    if in_hi_rms <= 1e-7:
        return audio_2d

    normed_highs = (highs / np.float32(max(in_hi_rms, 1e-4) / 0.35)).astype(np.float32)
    up = signal.resample_poly(normed_highs, up=2, down=1, axis=0)
    harm_up = 0.65 * np.tanh(3.0 * np.abs(up)) + 0.45 * np.tanh(3.5 * up)
    harm = signal.resample_poly(harm_up, up=1, down=2, axis=0)[: audio_2d.shape[0]].astype(
        np.float32
    )
    overtone_hz = min(max(cutoff * 0.90, 5200.0), sample_rate * 0.40)
    sos_over = signal.butter(4, overtone_hz, btype="highpass", fs=sample_rate, output="sos")
    harm = _sosfilt_zero_phase(sos_over, harm)

    # Require active broadband level above pause floor so pure pause noise is never brightened
    env_db, hop = _smooth_block_envelope_db(audio_2d, sample_rate, 6.0, 5.0, 60.0)
    gate_gain = np.clip((env_db - (-42.0)) / 8.0, 0.0, 1.0)
    gate_2d = _upsample_block_gain(gate_gain, hop, audio_2d.shape[0])

    harm_rms = float(np.sqrt(np.mean(harm.astype(np.float64) ** 2)))
    norm_h = (in_hi_rms * 0.95) / max(harm_rms, 1e-6)

    added = harm * gate_2d * np.float32(norm_h * amt)
    return np.ascontiguousarray(audio_2d + added, dtype=np.float32)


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
    audio_2d: np.ndarray,
    sample_rate: int,
    params: DspParams,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Fast 3-pass closed-loop gain scaling + 4x oversampled True-Peak limiter to hit exact LUFS & dBTP ceiling."""
    current = np.ascontiguousarray(audio_2d, dtype=np.float32)
    initial_lufs = measure_integrated_lufs(current, sample_rate)
    if initial_lufs <= LUFS_SILENCE_FLOOR + 5.0:
        return current

    target = float(params.target_lufs)
    ceiling = float(params.true_peak_ceiling_dbtp)

    for idx in range(3):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Procesamiento cancelado por el usuario.")
        curr_lufs = initial_lufs if idx == 0 else measure_integrated_lufs(current, sample_rate)
        if curr_lufs <= LUFS_SILENCE_FLOOR + 5.0:
            break

        raw_delta = target - curr_lufs
        step_mult = 1.45 if idx > 0 and 0.08 < raw_delta < 3.0 else 1.0
        delta_db = max(-36.0, min(36.0, raw_delta * step_mult))
        current = (current * (10.0 ** (delta_db / 20.0))).astype(np.float32)
        current = _apply_true_peak_limiter(current, sample_rate, ceiling)

        post_lufs = measure_integrated_lufs(current, sample_rate)
        post_tp = measure_true_peak_dbtp(current, sample_rate)
        if abs(post_lufs - target) <= 0.08 and post_tp <= ceiling:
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
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Execute the broadcast + pro mastering DSP chain in proper phase/dynamic order on 32-bit float audio."""
    if audio_2d.ndim == 1:
        audio_2d = audio_2d[:, np.newaxis]

    def _chk() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Procesamiento cancelado por el usuario.")

    _chk()
    work = _apply_soft_declip(np.ascontiguousarray(audio_2d, dtype=np.float32))

    # Compute neural VAD probabilities once per run (~0.004x RT) to guide Rider, Adaptive EQ, and Expander
    vad_probs, vad_hop_s = compute_vad_probabilities(work, sample_rate)

    if progress_cb:
        progress_cb(
            20,
            "hpf",
            f"Filtro Paso Alto cero-fase ({params.hpf_freq_hz:.0f} Hz, {params.hpf_slope_db} dB/oct)",
        )
    if params.hpf_enabled:
        work = _apply_hpf(work, sample_rate, params)
    _chk()

    if params.auto_input_level:
        in_lufs = measure_integrated_lufs(work, sample_rate)
        if -55.0 < in_lufs < -20.0:
            pre_gain_db = min(24.0, -20.0 - in_lufs)
            work = (work * (10.0 ** (pre_gain_db / 20.0))).astype(np.float32)

    if params.vocal_rider_enabled and params.vocal_rider_range_db > 0.1:
        work = _apply_vocal_rider(work, sample_rate, params, vad_probs=vad_probs, vad_hop_s=vad_hop_s)
    _chk()

    if progress_cb:
        progress_cb(26, "deplosive", "De-Plosive dinámico (<130 Hz)")
    if params.deplosive_enabled:
        work = _apply_deplosive(work, sample_rate, params)
    _chk()

    if progress_cb:
        progress_cb(32, "declick", "De-Mouth-Click LPC (anti-chasquidos)")
    if params.declick_enabled:
        work = _apply_declick(work, sample_rate, params)
    _chk()

    if progress_cb:
        progress_cb(38, "denoise", "Limpieza de ruido estacionario DSP")
    if params.denoise_enabled and params.denoise_strength_db > 0.0:
        work = _apply_spectral_denoise(work, sample_rate, params.denoise_strength_db)
    _chk()

    if progress_cb:
        progress_cb(43, "adaptive_eq", "Balance espectral adaptativo por ventanas VAD")
    if params.adaptive_eq_enabled and params.adaptive_eq_strength > 0.01:
        work = _apply_adaptive_spectral_balance(work, sample_rate, params, vad_probs=vad_probs, vad_hop_s=vad_hop_s)
    _chk()

    if progress_cb:
        progress_cb(48, "dynamic_eq", "EQ Dinámica Anti-Cajón & Proximidad")
    if params.dynamic_eq_enabled:
        work = _apply_dynamic_eq(work, sample_rate, params)
    _chk()

    if progress_cb:
        progress_cb(53, "deesser", "De-Esser cero-fase (5.5–8 kHz)")
    if params.deesser_enabled:
        work = _apply_dynamic_deesser(work, sample_rate, params)
    _chk()

    if progress_cb:
        progress_cb(58, "eq", "Ecualizador paramétrico (4 bandas)")
    if params.eq_enabled:
        work = _apply_parametric_eq(work, sample_rate, params)
    _chk()

    if params.phase_rotator_enabled:
        work = _apply_phase_rotator(work, sample_rate)
    _chk()

    if progress_cb:
        progress_cb(65, "warmth", f"Saturación analógica ({params.warmth_mode})")
    if params.warmth_enabled:
        work = _apply_warmth(work, sample_rate, params)
    _chk()

    if progress_cb:
        progress_cb(
            72, "compressor", f"Compresor vocal ({params.compressor_ratio:.1f}:1)"
        )
    if params.compressor_enabled:
        work = _apply_compressor(work, sample_rate, params)
    _chk()

    if progress_cb:
        progress_cb(77, "parallel_comp", "Compresión paralela limpia")
    if params.parallel_comp_enabled:
        work = _apply_parallel_compression(work, sample_rate, params)
    _chk()

    if progress_cb:
        progress_cb(82, "exciter", "Excitador armónico (claridad y aire)")
    if params.exciter_enabled:
        work = _apply_aural_exciter(work, sample_rate, params)
    _chk()

    # Post-saturation subsonic guard prevents any IMD boom created by warmth/parallel compression
    if params.hpf_enabled and (params.warmth_enabled or params.parallel_comp_enabled):
        guard_hz = max(55.0, float(params.hpf_freq_hz) * 0.85)
        sos_guard = signal.butter(2, guard_hz, btype="highpass", fs=sample_rate, output="sos")
        work = _sosfilt_zero_phase(sos_guard, work)

    if progress_cb:
        progress_cb(86, "expander", f"Expansor lookahead post-compresión (-{params.gate_range_db:.0f} dB)")
    if params.gate_enabled:
        work = _apply_soft_expander(work, sample_rate, params, vad_probs=vad_probs, vad_hop_s=vad_hop_s)
    _chk()

    if progress_cb:
        progress_cb(
            90,
            "loudness",
            f"Limitador True-Peak & EBU R128 ({params.target_lufs:.1f} LUFS / {params.true_peak_ceiling_dbtp:.1f} dBTP)",
        )
    work = _normalize_ebu_r128_and_limit(
        work, sample_rate, params, cancel_event=cancel_event
    )

    return work
