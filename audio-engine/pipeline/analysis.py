"""Audio loudness, True Peak, silence, and downsampled waveform analysis."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from pydantic import BaseModel
import pyloudnorm as pyln
from scipy import signal
import soundfile as sf

LUFS_SILENCE_FLOOR = -70.0
TRUE_PEAK_SILENCE_FLOOR = -96.0


class AudioAnalysis(BaseModel):
    """Acoustic telemetry and downsampled waveform envelope for a WAV file."""

    sample_rate: int
    channels: int
    duration_seconds: float
    integrated_lufs: float
    short_term_lufs_max: float
    short_term_lufs_mean: float
    lra: float
    true_peak_dbtp: float
    sample_peak_db: float
    silence_ratio: float
    peak_linear: float
    waveform_peaks: list[float]


def _sanitize_db(value: float, floor: float = LUFS_SILENCE_FLOOR) -> float:
    if not math.isfinite(value):
        return floor
    return round(max(floor, float(value)), 2)


def measure_true_peak_dbtp(audio_2d: np.ndarray, sample_rate: int) -> float:
    """Measure ITU-R BS.1770-4 4x oversampled True Peak in dBTP."""
    if audio_2d.size == 0 or sample_rate <= 0:
        return TRUE_PEAK_SILENCE_FLOOR

    sample_peak = float(np.max(np.abs(audio_2d)))
    oversampled = signal.resample_poly(audio_2d, up=4, down=1, axis=0)
    oversampled_peak = float(np.max(np.abs(oversampled)))
    peak = max(sample_peak, oversampled_peak)

    if peak <= 1e-12:
        return TRUE_PEAK_SILENCE_FLOOR
    return round(20.0 * math.log10(peak), 2)


def measure_integrated_lufs(audio_2d: np.ndarray, sample_rate: int) -> float:
    """Measure ITU-R BS.1770-4 Integrated LUFS, safely handling clips under 400 ms."""
    if audio_2d.size == 0 or sample_rate <= 0:
        return LUFS_SILENCE_FLOOR

    min_samples = int(math.ceil(0.45 * sample_rate))
    buf = audio_2d
    if buf.shape[0] < min_samples:
        pad = np.zeros((min_samples - buf.shape[0], buf.shape[1]), dtype=np.float32)
        buf = np.concatenate([buf, pad], axis=0)

    meter = pyln.Meter(sample_rate)
    lufs = float(meter.integrated_loudness(buf))
    return _sanitize_db(lufs, LUFS_SILENCE_FLOOR)


def measure_short_term_and_lra(
    audio_2d: np.ndarray, sample_rate: int
) -> tuple[float, float, float]:
    """Compute Short-Term LUFS (max/mean over 3s windows) and EBU Tech 3342 LRA."""
    if audio_2d.size == 0 or sample_rate <= 0:
        return LUFS_SILENCE_FLOOR, LUFS_SILENCE_FLOOR, 0.0

    # Ensure length exceeds the 3.0s short-term window used by loudness_range.
    min_samples = int(math.ceil(3.2 * sample_rate))
    buf = audio_2d
    if buf.shape[0] < min_samples:
        pad = np.zeros((min_samples - buf.shape[0], buf.shape[1]), dtype=np.float32)
        buf = np.concatenate([buf, pad], axis=0)

    meter = pyln.Meter(sample_rate)
    lra_raw = float(meter.loudness_range(buf))
    lra = 0.0 if not math.isfinite(lra_raw) else round(max(0.0, lra_raw), 2)

    blocks = [
        float(b)
        for b in getattr(meter, "blockwise_loudness", [])
        if math.isfinite(b) and b > LUFS_SILENCE_FLOOR
    ]
    if not blocks:
        # Short or quiet audio fallback: fall back to integrated loudness as representative window.
        integ = measure_integrated_lufs(audio_2d, sample_rate)
        return integ, integ, lra

    st_max = round(max(blocks), 2)
    st_mean = round(float(np.mean(blocks)), 2)
    return st_max, st_mean, lra


def compute_waveform_peaks(
    audio_2d: np.ndarray, num_points: int = 2400
) -> tuple[list[float], float]:
    """Downsample audio envelope into 2000-4000 normalized peak points in [0.0, 1.0]."""
    points = max(2000, min(4000, int(num_points)))
    if audio_2d.size == 0:
        return [0.0] * points, 0.0

    mono_env = np.max(np.abs(audio_2d), axis=1)
    total_frames = mono_env.shape[0]
    global_peak = float(np.max(mono_env))

    if global_peak <= 1e-12:
        return [0.0] * points, 0.0

    if total_frames >= points:
        edges = np.linspace(0, total_frames, points + 1, dtype=np.int64)
        # reduceat expects strictly increasing indices within [0, total_frames - 1]
        starts = np.minimum(edges[:-1], total_frames - 1)
        peaks = np.maximum.reduceat(mono_env, starts)
    else:
        idx = np.linspace(0, total_frames - 1, points, dtype=np.int64)
        peaks = mono_env[idx]

    normalized = np.clip(peaks / global_peak, 0.0, 1.0)
    return [round(float(v), 4) for v in normalized], round(global_peak, 6)


def detect_silence_ratio(
    audio_2d: np.ndarray, sample_rate: int, threshold_db: float = -50.0
) -> float:
    """Estimate fraction of 50 ms windows falling below silence threshold."""
    if audio_2d.size == 0 or sample_rate <= 0:
        return 1.0

    win = max(1, int(0.05 * sample_rate))
    n_wins = max(1, audio_2d.shape[0] // win)
    usable = n_wins * win
    mono = np.mean(audio_2d[:usable], axis=1).reshape(n_wins, win)
    rms_per_win = np.sqrt(np.mean(np.square(mono), axis=1))
    thresh_lin = 10.0 ** (threshold_db / 20.0)
    silent = int(np.sum(rms_per_win < thresh_lin))
    return round(silent / n_wins, 3)


def analyze_audio_array(
    audio_2d: np.ndarray, sample_rate: int, num_points: int = 2400
) -> AudioAnalysis:
    """Run full EBU R128 loudness, True Peak, silence, and waveform analysis on a 2D float32 array."""
    if audio_2d.ndim == 1:
        audio_2d = audio_2d[:, np.newaxis]

    frames, channels = audio_2d.shape
    duration = round(frames / sample_rate, 3) if sample_rate > 0 else 0.0
    sample_peak_lin = float(np.max(np.abs(audio_2d))) if audio_2d.size > 0 else 0.0
    sample_peak_db = (
        TRUE_PEAK_SILENCE_FLOOR
        if sample_peak_lin <= 1e-12
        else round(20.0 * math.log10(sample_peak_lin), 2)
    )

    integrated_lufs = measure_integrated_lufs(audio_2d, sample_rate)
    st_max, st_mean, lra = measure_short_term_and_lra(audio_2d, sample_rate)
    true_peak_dbtp = measure_true_peak_dbtp(audio_2d, sample_rate)
    silence_ratio = detect_silence_ratio(audio_2d, sample_rate)
    waveform_peaks, peak_linear = compute_waveform_peaks(audio_2d, num_points=num_points)

    return AudioAnalysis(
        sample_rate=int(sample_rate),
        channels=int(channels),
        duration_seconds=duration,
        integrated_lufs=integrated_lufs,
        short_term_lufs_max=st_max,
        short_term_lufs_mean=st_mean,
        lra=lra,
        true_peak_dbtp=true_peak_dbtp,
        sample_peak_db=sample_peak_db,
        silence_ratio=silence_ratio,
        peak_linear=peak_linear,
        waveform_peaks=waveform_peaks,
    )


def analyze_wav_file(path: str | Path, num_points: int = 2400) -> AudioAnalysis:
    """Load an audio file as float32 and compute full acoustic analysis."""
    audio_2d, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    return analyze_audio_array(audio_2d, int(sample_rate), num_points=num_points)
