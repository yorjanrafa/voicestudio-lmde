"""FastEnhancer-M (48 kHz ConvSTFT ONNX) + optional NARA-WPE dereverberation frontend."""

from __future__ import annotations

import math
from pathlib import Path
import threading

import numpy as np
from scipy import signal

from pipeline.engines.base import (
    AiRestoreParams,
    AudioEnhancer,
    JobCancelledError,
    ProgressCallback,
)
from pipeline.models_registry import ensure_model_downloaded, fastenhancer_path
from pipeline.onnx_runtime import create_ort_session

_FE_LOCK = threading.Lock()
_CACHED_FE: tuple[str, object] | None = None

FE_N_FFT = 1024
FE_HOP_SIZE = 320
FE_DELAY_SAMPLES = FE_N_FFT - FE_HOP_SIZE  # 704 samples causal STFT alignment


def _load_fastenhancer_session(onnx_path: Path):
    global _CACHED_FE
    with _FE_LOCK:
        key = str(onnx_path.resolve())
        if _CACHED_FE is not None and _CACHED_FE[0] == key:
            return _CACHED_FE[1]
        # Per-hop 320-sample recurrent loop runs fastest on 1-thread CPUExecutionProvider (~0.5x RT)
        sess = create_ort_session(onnx_path, mode="cpu_low_overhead", intra_threads=1)
        _CACHED_FE = (key, sess)
        return sess


def apply_wpe_dereverb(
    audio_2d: np.ndarray,
    sample_rate: int,
    taps: int = 8,
    delay: int = 3,
    iterations: int = 2,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Fast linear-prediction room dereverberation (NARA-WPE) preserving natural vocal timbre (~0.05x RT)."""
    if audio_2d.size == 0 or sample_rate <= 0:
        return audio_2d
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Procesamiento cancelado por el usuario.")

    n_frames, n_channels = audio_2d.shape
    nfft = 1024 if sample_rate >= 32_000 else 512
    hop = nfft // 4
    if n_frames < nfft * (taps + delay + 2):
        return np.ascontiguousarray(audio_2d, dtype=np.float32)

    from nara_wpe.utils import istft, stft
    from nara_wpe.wpe import wpe

    channels_out: list[np.ndarray] = []
    for ch in range(n_channels):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Procesamiento cancelado por el usuario.")
        sig = np.ascontiguousarray(audio_2d[:, ch], dtype=np.float64)
        rms_in = float(np.sqrt(np.mean(sig * sig)))
        if rms_in <= 1e-7:
            channels_out.append(sig.astype(np.float32))
            continue

        # stft -> [Frames, FreqBins] -> transpose to (FreqBins, 1, Frames) required by nara_wpe.wpe
        spec = stft(sig, size=nfft, shift=hop)
        spec_ft = np.transpose(spec)[:, np.newaxis, :]
        spec_clean = wpe(spec_ft, taps=taps, delay=delay, iterations=iterations)
        rec = istft(np.transpose(spec_clean[:, 0, :]), size=nfft, shift=hop)

        if rec.shape[0] > n_frames:
            rec = rec[:n_frames]
        elif rec.shape[0] < n_frames:
            rec = np.pad(rec, (0, n_frames - rec.shape[0]))

        # Guard against NaN/Inf on strictly stationary tones & restore exact active scale
        if not np.all(np.isfinite(rec)):
            channels_out.append(sig.astype(np.float32))
            continue
        rms_out = float(np.sqrt(np.mean(rec * rec)))
        if rms_out > 1e-7 and rms_out > rms_in * 1.35:
            rec = rec * (rms_in / rms_out)
        channels_out.append(np.clip(rec, -1.5, 1.5).astype(np.float32))

    return np.ascontiguousarray(np.stack(channels_out, axis=1), dtype=np.float32)


class FastEnhancerEnhancer(AudioEnhancer):
    """FastEnhancer-M streaming neural speech enhancer (48 kHz native, pure ONNX Runtime CPU)."""

    model_id = "fastenhancer_48k"
    display_name = "FastEnhancer-M (48k ONNX)"
    native_sample_rate = 48_000

    def preserves_phase_for(self, params: AiRestoreParams) -> bool:
        return True

    def ensure_ready(self, progress_cb: ProgressCallback | None = None) -> Path:
        return ensure_model_downloaded("fastenhancer_48k", progress_cb=progress_cb)

    def process_chunk(
        self,
        chunk_2d: np.ndarray,
        sample_rate: int,
        params: AiRestoreParams,
    ) -> np.ndarray:
        if params.intensity <= 0.01 or chunk_2d.size == 0:
            return np.ascontiguousarray(chunk_2d, dtype=np.float32)

        model_file = fastenhancer_path()
        if not model_file.is_file():
            self.ensure_ready()
        sess = _load_fastenhancer_session(model_file)

        in_names = {x.name: x for x in sess.get_inputs()}
        in_sz = int(in_names["wav_in"].shape[-1])
        cache_specs = [
            (x.name, tuple(int(d) for d in x.shape))
            for x in sess.get_inputs()
            if x.name.startswith("cache_in_")
        ]

        orig_len, n_channels = chunk_2d.shape
        out_channels: list[np.ndarray] = []

        for ch_idx in range(n_channels):
            ch = np.ascontiguousarray(chunk_2d[:, ch_idx], dtype=np.float32)
            if sample_rate != self.native_sample_rate:
                gcd = math.gcd(sample_rate, self.native_sample_rate)
                ch_48k = signal.resample_poly(
                    ch,
                    up=self.native_sample_rate // gcd,
                    down=sample_rate // gcd,
                ).astype(np.float32)
            else:
                ch_48k = ch

            len_48k = ch_48k.shape[0]
            # Scale smoothly below clipping before fixed-range ConvSTFT ONNX inference
            peak = float(np.max(np.abs(ch_48k)))
            scale = 1.0
            if peak > 0.95:
                scale = peak / 0.95
                ch_work = (ch_48k / np.float32(scale)).astype(np.float32)
            else:
                ch_work = ch_48k

            left_pad = FE_N_FFT - FE_HOP_SIZE if in_sz == FE_N_FFT else 0
            tail_hops = (FE_HOP_SIZE - (len_48k % FE_HOP_SIZE)) % FE_HOP_SIZE
            right_pad = tail_hops + FE_N_FFT
            wav_padded = np.pad(ch_work, (left_pad, right_pad), mode="constant").reshape(1, -1)

            caches = {name: np.zeros(shape, dtype=np.float32) for name, shape in cache_specs}
            hop_outputs: list[np.ndarray] = []
            max_start = wav_padded.shape[1] - in_sz
            for idx in range(0, max_start + 1, FE_HOP_SIZE):
                caches["wav_in"] = wav_padded[:, idx : idx + in_sz]
                outs = sess.run(None, caches)
                hop_outputs.append(outs[0][0])
                for j, c_arr in enumerate(outs[1:]):
                    caches[f"cache_in_{j}"] = c_arr

            if hop_outputs:
                full_out = np.concatenate(hop_outputs, axis=0)
                start_offset = FE_DELAY_SAMPLES if in_sz == FE_HOP_SIZE else 0
                out_48k = full_out[start_offset : start_offset + len_48k]
                if out_48k.shape[0] < len_48k:
                    out_48k = np.pad(out_48k, (0, len_48k - out_48k.shape[0]))
            else:
                out_48k = ch_work

            if scale != 1.0:
                out_48k = (out_48k * np.float32(scale)).astype(np.float32)

            if sample_rate != self.native_sample_rate:
                gcd = math.gcd(sample_rate, self.native_sample_rate)
                out_ch = signal.resample_poly(
                    out_48k,
                    up=sample_rate // gcd,
                    down=self.native_sample_rate // gcd,
                ).astype(np.float32)
            else:
                out_ch = out_48k

            if out_ch.shape[0] > orig_len:
                out_ch = out_ch[:orig_len]
            elif out_ch.shape[0] < orig_len:
                out_ch = np.pad(out_ch, (0, orig_len - out_ch.shape[0]))

            # Intensity blends clean FastEnhancer prediction smoothly against input chunk
            atten_mix = float(max(0.0, min(1.0, params.intensity)))
            if atten_mix < 0.999:
                out_ch = (out_ch * np.float32(atten_mix) + ch * np.float32(1.0 - atten_mix)).astype(
                    np.float32
                )
            out_channels.append(out_ch)

        return np.ascontiguousarray(np.stack(out_channels, axis=1), dtype=np.float32)
