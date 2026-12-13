"""Neural Voice Activity Detection (Silero VAD ONNX) for speech-guided DSP & active-speech LUFS."""

from __future__ import annotations

import math
from pathlib import Path
import threading

import numpy as np
import pyloudnorm as pyln
from scipy import signal

from pipeline.onnx_runtime import create_ort_session

_VAD_LOCK = threading.Lock()
_VAD_SESSION = None

VAD_SAMPLE_RATE = 16_000
VAD_WINDOW_SAMPLES = 512  # 32 ms @ 16 kHz
LUFS_SILENCE_FLOOR = -70.0


def _resolve_silero_onnx_path() -> Path:
    import silero_vad

    data_dir = Path(silero_vad.__file__).resolve().parent / "data"
    candidate = data_dir / "silero_vad.onnx"
    if candidate.is_file():
        return candidate
    fallback = data_dir / "silero_vad_16k_op15.onnx"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"No se encontró el modelo ONNX de Silero VAD en {data_dir}")


def _get_vad_session():
    global _VAD_SESSION
    with _VAD_LOCK:
        if _VAD_SESSION is None:
            onnx_path = _resolve_silero_onnx_path()
            # Low-overhead CPU EP runs 10s of audio in ~0.04s (RTF ~0.004) without per-frame dispatch tax.
            _VAD_SESSION = create_ort_session(
                onnx_path, mode="cpu_low_overhead", intra_threads=2
            )
        return _VAD_SESSION


def _to_mono_16k(audio_2d: np.ndarray, sample_rate: int) -> np.ndarray:
    if audio_2d.ndim == 1:
        mono = audio_2d.astype(np.float32)
    else:
        mono = np.mean(audio_2d, axis=1, dtype=np.float32)

    if sample_rate == VAD_SAMPLE_RATE or mono.size == 0:
        return np.ascontiguousarray(mono, dtype=np.float32)

    gcd = math.gcd(int(sample_rate), VAD_SAMPLE_RATE)
    up = VAD_SAMPLE_RATE // gcd
    down = int(sample_rate) // gcd
    res = signal.resample_poly(mono, up=up, down=down).astype(np.float32)
    return np.ascontiguousarray(res, dtype=np.float32)


def compute_vad_probabilities(
    audio_2d: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, float]:
    """Return frame-level Silero VAD speech probabilities [0.0..1.0] and frame hop in seconds."""
    hop_seconds = VAD_WINDOW_SAMPLES / float(VAD_SAMPLE_RATE)
    if audio_2d.size == 0 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float32), hop_seconds

    mono_16k = _to_mono_16k(audio_2d, sample_rate)
    if mono_16k.shape[0] < VAD_WINDOW_SAMPLES:
        mono_16k = np.pad(mono_16k, (0, VAD_WINDOW_SAMPLES - mono_16k.shape[0]))

    n_windows = mono_16k.shape[0] // VAD_WINDOW_SAMPLES
    if mono_16k.shape[0] % VAD_WINDOW_SAMPLES != 0:
        pad_tail = VAD_WINDOW_SAMPLES - (mono_16k.shape[0] % VAD_WINDOW_SAMPLES)
        mono_16k = np.pad(mono_16k, (0, pad_tail))
        n_windows += 1

    # Normalize extreme quiet or hot signals mildly into VAD training range without destroying silence.
    peak = float(np.max(np.abs(mono_16k)))
    if 1e-4 < peak < 0.05:
        mono_16k = (mono_16k * np.float32(min(8.0, 0.25 / peak))).astype(np.float32)
    elif peak > 1.0:
        mono_16k = np.clip(mono_16k / peak, -1.0, 1.0).astype(np.float32)

    sess = _get_vad_session()
    state = np.zeros((2, 1, 128), dtype=np.float32)
    sr_arr = np.array(VAD_SAMPLE_RATE, dtype=np.int64)
    probs = np.empty(n_windows, dtype=np.float32)

    frames = mono_16k.reshape(n_windows, VAD_WINDOW_SAMPLES)
    # Silero VAD LSTM state mutates sequentially, so serialize concurrent callers safely on state logic only;
    # ORT InferenceSession.run itself with independent `state` tensors per call is thread-safe.
    for i in range(n_windows):
        out, state = sess.run(
            None,
            {
                "input": frames[i : i + 1],
                "state": state,
                "sr": sr_arr,
            },
        )
        probs[i] = float(out[0, 0])

    return probs, hop_seconds


def smooth_vad_mask(
    probs: np.ndarray,
    n_frames: int,
    sample_rate: int,
    hop_seconds: float = 0.032,
    threshold: float = 0.36,
    attack_ms: float = 12.0,
    release_ms: float = 160.0,
) -> np.ndarray:
    """Convert raw VAD frame probabilities into a clickless sample-rate envelope in [0.0, 1.0]."""
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    if probs.size == 0 or sample_rate <= 0:
        return np.ones(n_frames, dtype=np.float32)

    # Expand 1 frame before speech onset to protect weak plosives/consonants ("f", "s", "t", "p")
    binary = (probs >= threshold).astype(np.float64)
    if binary.size >= 2:
        binary[:-1] = np.maximum(binary[:-1], binary[1:])

    dt = max(1e-4, float(hop_seconds))
    a_att = math.exp(-dt / max(1e-3, attack_ms * 0.001))
    a_rel = math.exp(-dt / max(1e-3, release_ms * 0.001))

    env = np.empty_like(binary)
    cur = float(binary[0])
    for i in range(len(binary)):
        target = max(float(binary[i]), float(probs[i]))
        coeff = a_att if target > cur else a_rel
        cur = coeff * cur + (1.0 - coeff) * target
        env[i] = cur

    hop_samples = hop_seconds * sample_rate
    centers = (np.arange(len(env), dtype=np.float64) + 0.5) * hop_samples
    sample_idx = np.arange(n_frames, dtype=np.float64)
    return np.clip(np.interp(sample_idx, centers, env), 0.0, 1.0).astype(np.float32)


def extract_active_speech_audio(
    audio_2d: np.ndarray,
    sample_rate: int,
    probs: np.ndarray | None = None,
    hop_seconds: float = 0.032,
    threshold: float = 0.40,
) -> np.ndarray | None:
    """Concatenate VAD-active speech segments (with ±1 frame collar) for speech-only LTAS/LUFS."""
    if audio_2d.ndim == 1:
        audio_2d = audio_2d[:, np.newaxis]
    n_frames = audio_2d.shape[0]
    if n_frames == 0 or sample_rate <= 0:
        return None

    if probs is None:
        probs, hop_seconds = compute_vad_probabilities(audio_2d, sample_rate)
    if probs.size == 0:
        return None

    active = probs >= threshold
    if active.size >= 3:
        expanded = active.copy()
        expanded[1:] |= active[:-1]
        expanded[:-1] |= active[1:]
        active = expanded

    hop_samples = max(1, int(round(hop_seconds * sample_rate)))
    chunks: list[np.ndarray] = []
    for i, flag in enumerate(active):
        if not flag:
            continue
        s0 = i * hop_samples
        s1 = min(n_frames, s0 + hop_samples)
        if s1 > s0:
            chunks.append(audio_2d[s0:s1])

    if not chunks:
        return None
    joined = np.concatenate(chunks, axis=0)
    if joined.shape[0] < int(0.45 * sample_rate):
        return None
    return np.ascontiguousarray(joined, dtype=np.float32)


def measure_active_speech_lufs(
    audio_2d: np.ndarray,
    sample_rate: int,
    probs: np.ndarray | None = None,
    hop_seconds: float = 0.032,
) -> float:
    """Measure ITU-R BS.1770-4 loudness restricted strictly to VAD-active speech regions."""
    if audio_2d.size == 0 or sample_rate <= 0:
        return LUFS_SILENCE_FLOOR

    speech = extract_active_speech_audio(
        audio_2d, sample_rate, probs=probs, hop_seconds=hop_seconds
    )
    if speech is None:
        # Fallback cleanly to standard BS.1770 gated integrated loudness if clip has <450 ms detected speech
        buf = audio_2d if audio_2d.ndim == 2 else audio_2d[:, np.newaxis]
        min_samples = int(math.ceil(0.45 * sample_rate))
        if buf.shape[0] < min_samples:
            pad = np.zeros((min_samples - buf.shape[0], buf.shape[1]), dtype=np.float32)
            buf = np.concatenate([buf, pad], axis=0)
        val = float(pyln.Meter(sample_rate).integrated_loudness(buf))
    else:
        val = float(pyln.Meter(sample_rate).integrated_loudness(speech))

    if not math.isfinite(val):
        return LUFS_SILENCE_FLOOR
    return round(max(LUFS_SILENCE_FLOOR, val), 2)
