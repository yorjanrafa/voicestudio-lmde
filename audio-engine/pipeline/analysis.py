"""Audio loudness, True Peak, silence, and downsampled waveform analysis."""

from __future__ import annotations

import base64
import math
from pathlib import Path

import numpy as np
from pydantic import BaseModel
import pyloudnorm as pyln
from scipy import signal
import soundfile as sf

from pipeline.vad import measure_active_speech_lufs

LUFS_SILENCE_FLOOR = -70.0
TRUE_PEAK_SILENCE_FLOOR = -96.0


class AudioAnalysis(BaseModel):
    """Acoustic telemetry and downsampled waveform envelope for a WAV file."""

    sample_rate: int
    channels: int
    duration_seconds: float
    integrated_lufs: float
    active_speech_lufs: float = LUFS_SILENCE_FLOOR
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
    active_speech_lufs = measure_active_speech_lufs(audio_2d, sample_rate)
    st_max, st_mean, lra = measure_short_term_and_lra(audio_2d, sample_rate)
    true_peak_dbtp = measure_true_peak_dbtp(audio_2d, sample_rate)
    silence_ratio = detect_silence_ratio(audio_2d, sample_rate)
    waveform_peaks, peak_linear = compute_waveform_peaks(audio_2d, num_points=num_points)

    return AudioAnalysis(
        sample_rate=int(sample_rate),
        channels=int(channels),
        duration_seconds=duration,
        integrated_lufs=integrated_lufs,
        active_speech_lufs=active_speech_lufs,
        short_term_lufs_max=st_max,
        short_term_lufs_mean=st_mean,
        lra=lra,
        true_peak_dbtp=true_peak_dbtp,
        sample_peak_db=sample_peak_db,
        silence_ratio=silence_ratio,
        peak_linear=peak_linear,
        waveform_peaks=waveform_peaks,
    )


class SpectrogramData(BaseModel):
    """Compact log-frequency (20 Hz - 20 kHz) quantized spectrogram image buffer."""

    width: int
    height: int
    min_freq_hz: float
    max_freq_hz: float
    min_db: float
    max_db: float
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    freq_ticks_hz: list[float]
    bins_b64: str


def compute_log_spectrogram(
    path: str | Path,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    width: int = 360,
    height: int = 128,
) -> SpectrogramData:
    """Compute a fast log-frequency spectrogram (20 Hz..20 kHz) over O(width) windows without sending raw PCM."""
    w = max(120, min(720, int(width)))
    h = max(64, min(256, int(height)))
    min_freq = 20.0
    max_freq = 20_000.0
    min_db = -90.0
    max_db = 0.0

    with sf.SoundFile(str(path), "r") as sf_obj:
        sr_int = max(1, int(sf_obj.samplerate))
        total_frames = int(sf_obj.frames)
        total_dur = total_frames / sr_int

        s_sec = max(0.0, float(start_seconds)) if start_seconds is not None else 0.0
        e_sec = min(total_dur, float(end_seconds)) if end_seconds is not None else total_dur
        if e_sec <= s_sec + 0.02:
            s_sec = 0.0
            e_sec = total_dur

        s_idx = min(total_frames, int(round(s_sec * sr_int)))
        e_idx = min(total_frames, max(s_idx + 1, int(round(e_sec * sr_int))))
        read_len = max(0, e_idx - s_idx)

        if total_frames > 0 and read_len > 0:
            sf_obj.seek(s_idx)
            chunk_2d = sf_obj.read(read_len, dtype="float32", always_2d=True)
            mono = np.mean(chunk_2d, axis=1).astype(np.float32)
        else:
            mono = np.zeros(0, dtype=np.float32)

    nfft = 4096
    max_nyq_freq = min(max_freq, 0.49 * sr_int)

    if mono.size == 0:
        grid = np.zeros((h, w), dtype=np.uint8)
    else:
        win = np.hanning(nfft).astype(np.float32)
        win_norm = float(np.sum(win)) * 0.5
        if mono.shape[0] < nfft:
            mono = np.pad(mono, (0, nfft - mono.shape[0]))

        max_start = max(0, mono.shape[0] - nfft)
        starts = np.linspace(0, max_start, w, dtype=np.int64)
        idx_mat = starts[:, np.newaxis] + np.arange(nfft, dtype=np.int64)[np.newaxis, :]
        frames = mono[idx_mat] * win[np.newaxis, :]
        spec_mag = np.abs(np.fft.rfft(frames, axis=1)) / max(win_norm, 1e-9)

        fft_freqs = np.fft.rfftfreq(nfft, d=1.0 / sr_int)
        target_freqs = np.geomspace(min_freq, max_nyq_freq, h)
        edges = np.sqrt(target_freqs[:-1] * target_freqs[1:])
        band_lo = np.concatenate([[min_freq * (target_freqs[0] / edges[0])], edges])
        band_hi = np.concatenate([edges, [max_nyq_freq * (edges[-1] / target_freqs[-1])]])

        log_fft = np.log10(np.maximum(fft_freqs[1:], 1.0))
        log_tgt = np.log10(target_freqs)
        mag_no_dc = spec_mag[:, 1:]

        idx_hi = np.clip(np.searchsorted(log_fft, log_tgt, side="right"), 1, len(log_fft) - 1)
        idx_lo = idx_hi - 1
        denom = np.maximum(log_fft[idx_hi] - log_fft[idx_lo], 1e-12)
        alpha = np.clip((log_tgt - log_fft[idx_lo]) / denom, 0.0, 1.0).astype(np.float32)[:, np.newaxis]
        interp_cols = ((1.0 - alpha) * mag_no_dc[:, idx_lo].T + alpha * mag_no_dc[:, idx_hi].T).astype(
            np.float32
        )

        k0_rows = np.maximum(1, np.searchsorted(fft_freqs, band_lo, side="left"))
        k1_rows = np.minimum(
            spec_mag.shape[1],
            np.maximum(k0_rows, np.searchsorted(fft_freqs, band_hi, side="right")),
        )
        for r in range(h):
            k0 = int(k0_rows[r])
            k1 = int(k1_rows[r])
            if k1 > k0:
                band_max = np.max(spec_mag[:, k0:k1], axis=1)
                interp_cols[r] = np.maximum(interp_cols[r], band_max)

        db = 20.0 * np.log10(np.maximum(interp_cols, 1e-9))
        norm = np.clip((db - min_db) / (max_db - min_db), 0.0, 1.0)
        grid = np.round(norm * 255.0).astype(np.uint8)

    ticks = [50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0]
    ticks = [t for t in ticks if min_freq <= t <= max_nyq_freq]
    b64 = base64.b64encode(grid.tobytes()).decode("ascii")

    return SpectrogramData(
        width=w,
        height=h,
        min_freq_hz=min_freq,
        max_freq_hz=round(max_nyq_freq, 1),
        min_db=min_db,
        max_db=max_db,
        start_seconds=round(s_sec, 4),
        end_seconds=round(e_sec, 4),
        duration_seconds=round(total_dur, 4),
        freq_ticks_hz=ticks,
        bins_b64=b64,
    )


def analyze_wav_file(path: str | Path, num_points: int = 2400) -> AudioAnalysis:
    """Load an audio file as float32 and compute full acoustic analysis."""
    audio_2d, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    return analyze_audio_array(audio_2d, int(sample_rate), num_points=num_points)
