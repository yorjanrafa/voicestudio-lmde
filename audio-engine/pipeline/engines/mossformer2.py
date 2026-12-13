"""MossFormer2_SE_48K ONNX engine (OpenVINO CPU/iGPU EP) following official ClearerVoice 48 kHz frontend."""

from __future__ import annotations

import math
from pathlib import Path
import threading

import numpy as np
from scipy import signal

from pipeline.engines.base import AiRestoreParams, AudioEnhancer, ProgressCallback
from pipeline.models_registry import ensure_model_downloaded, mossformer2_path
from pipeline.onnx_runtime import create_ort_session

_MF_LOCK = threading.Lock()
_CACHED_MF: tuple[str, object] | None = None

MF_SAMPLE_RATE = 48_000
MF_WINDOW_SAMPLES = 720_000  # 15.0 s exact fixed window of mossformer2_se_48k.onnx
MF_WIN_LEN = 1920
MF_WIN_INC = 384
MF_FFT_LEN = 1920
MF_NUM_MELS = 60
MF_SCALE_IN = 32768.0


def _load_mossformer2_session(onnx_path: Path):
    global _CACHED_MF
    with _MF_LOCK:
        key = str(onnx_path.resolve())
        if _CACHED_MF is not None and _CACHED_MF[0] == key:
            return _CACHED_MF[1]
        sess = create_ort_session(onnx_path, mode="openvino_heavy")
        _CACHED_MF = (key, sess)
        return sess


def extract_mossformer2_features_and_stft(wave_48k_720k):
    """Build exact Kaldi 60-fbank+deltas [1, 1871, 180] and symmetric Hamming STFT per MANIFEST.json."""
    import torch
    import torchaudio

    # Shape [1, 720000] scaled by 32768.0 per ClearerVoice MossFormer2_SE_48K training contract
    scaled_1d = wave_48k_720k * MF_SCALE_IN
    scaled_2d = scaled_1d.unsqueeze(0)

    fbank = torchaudio.compliance.kaldi.fbank(
        scaled_2d,
        frame_length=40.0,
        frame_shift=8.0,
        num_mel_bins=MF_NUM_MELS,
        sample_frequency=float(MF_SAMPLE_RATE),
        window_type="hamming",
        snip_edges=True,
        remove_dc_offset=True,
        preemphasis_coefficient=0.97,
        round_to_power_of_two=True,
        low_freq=20.0,
        high_freq=0.0,
        use_log_fbank=True,
        use_power=True,
        energy_floor=0.0,
        dither=0.0,
    )  # [1871, 60]

    # torchaudio.functional.compute_deltas expects (..., freq, time)
    fbank_ft = fbank.transpose(0, 1).unsqueeze(0)
    delta1_ft = torchaudio.functional.compute_deltas(fbank_ft, win_length=5, mode="replicate")
    delta2_ft = torchaudio.functional.compute_deltas(delta1_ft, win_length=5, mode="replicate")

    delta1 = delta1_ft.squeeze(0).transpose(0, 1)
    delta2 = delta2_ft.squeeze(0).transpose(0, 1)
    features = torch.cat([fbank, delta1, delta2], dim=-1).unsqueeze(0).numpy().astype(np.float32)

    hamming_win = torch.hamming_window(
        MF_WIN_LEN, periodic=False, dtype=torch.float32, device=scaled_1d.device
    )
    spec = torch.stft(
        scaled_1d,
        n_fft=MF_FFT_LEN,
        hop_length=MF_WIN_INC,
        win_length=MF_WIN_LEN,
        window=hamming_win,
        center=False,
        onesided=True,
        return_complex=True,
    )  # [961, 1871]
    return features, spec, hamming_win


class MossFormer2Enhancer(AudioEnhancer):
    """MossFormer2_SE_48K (Apache 2.0) running via ONNX Runtime + OpenVINO on 48 kHz audio."""

    model_id = "mossformer2_48k"
    display_name = "MossFormer2 SE 48K (OpenVINO)"
    native_sample_rate = MF_SAMPLE_RATE

    def preserves_phase_for(self, params: AiRestoreParams) -> bool:
        return True

    def ensure_ready(self, progress_cb: ProgressCallback | None = None) -> Path:
        return ensure_model_downloaded("mossformer2_48k", progress_cb=progress_cb)

    def _run_15s_window(self, sess, wave_1d: np.ndarray) -> np.ndarray:
        import torch

        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        seg_len = wave_1d.shape[0]
        if seg_len < MF_WINDOW_SAMPLES:
            padded = np.pad(wave_1d, (0, MF_WINDOW_SAMPLES - seg_len))
        else:
            padded = wave_1d[:MF_WINDOW_SAMPLES]

        t_wave = torch.from_numpy(np.ascontiguousarray(padded, dtype=np.float32))
        features, spec, hamming_win = extract_mossformer2_features_and_stft(t_wave)

        mask = sess.run([out_name], {in_name: features})[0]  # [1, 1871, 961]
        t_mask = torch.from_numpy(mask[0].T.copy())  # [961, 1871]
        masked_spec = spec * t_mask

        rec = (
            torch.istft(
                masked_spec,
                n_fft=MF_FFT_LEN,
                hop_length=MF_WIN_INC,
                win_length=MF_WIN_LEN,
                window=hamming_win,
                center=False,
                onesided=True,
                length=MF_WINDOW_SAMPLES,
            )
            / MF_SCALE_IN
        )
        return rec[:seg_len].detach().cpu().numpy().astype(np.float32)

    def process_chunk(
        self,
        chunk_2d: np.ndarray,
        sample_rate: int,
        params: AiRestoreParams,
    ) -> np.ndarray:
        if params.intensity <= 0.01 or chunk_2d.size == 0:
            return np.ascontiguousarray(chunk_2d, dtype=np.float32)

        onnx_file = mossformer2_path()
        if not onnx_file.is_file():
            self.ensure_ready()
        sess = _load_mossformer2_session(onnx_file)

        orig_len, n_channels = chunk_2d.shape
        out_channels: list[np.ndarray] = []

        for ch_idx in range(n_channels):
            ch = np.ascontiguousarray(chunk_2d[:, ch_idx], dtype=np.float32)
            if sample_rate != MF_SAMPLE_RATE:
                gcd = math.gcd(sample_rate, MF_SAMPLE_RATE)
                ch_48k = signal.resample_poly(
                    ch,
                    up=MF_SAMPLE_RATE // gcd,
                    down=sample_rate // gcd,
                ).astype(np.float32)
            else:
                ch_48k = ch

            len_48k = ch_48k.shape[0]
            if len_48k <= MF_WINDOW_SAMPLES:
                out_48k = self._run_15s_window(sess, ch_48k)
            else:
                # Sub-window safety with 1.0 s Hann overlap-add if caller requests >15s chunks
                ov = MF_SAMPLE_RATE
                hop = MF_WINDOW_SAMPLES - ov
                acc = np.zeros(len_48k, dtype=np.float64)
                wnorm = np.zeros(len_48k, dtype=np.float64)
                t_f = np.linspace(0.0, 1.0, ov, endpoint=False, dtype=np.float64)
                f_in = 0.5 * (1.0 - np.cos(math.pi * t_f))
                f_out = 1.0 - f_in
                starts = list(range(0, len_48k, hop))
                if len(starts) > 1 and starts[-1] + ov >= len_48k:
                    starts.pop()
                for si, s0 in enumerate(starts):
                    s1 = min(len_48k, s0 + MF_WINDOW_SAMPLES)
                    sub_out = self._run_15s_window(sess, ch_48k[s0:s1])
                    ul = len(sub_out)
                    w = np.ones(ul, dtype=np.float64)
                    if si > 0:
                        k = min(ov, ul)
                        w[:k] *= f_in[:k]
                    if si < len(starts) - 1:
                        k = min(ov, ul)
                        w[-k:] *= f_out[-k:]
                    acc[s0 : s0 + ul] += sub_out * w
                    wnorm[s0 : s0 + ul] += w
                out_48k = (acc / np.maximum(wnorm, 1e-8)).astype(np.float32)

            if sample_rate != MF_SAMPLE_RATE:
                gcd = math.gcd(sample_rate, MF_SAMPLE_RATE)
                out_ch = signal.resample_poly(
                    out_48k,
                    up=sample_rate // gcd,
                    down=MF_SAMPLE_RATE // gcd,
                ).astype(np.float32)
            else:
                out_ch = out_48k

            if out_ch.shape[0] > orig_len:
                out_ch = out_ch[:orig_len]
            elif out_ch.shape[0] < orig_len:
                out_ch = np.pad(out_ch, (0, orig_len - out_ch.shape[0]))

            atten_mix = float(max(0.0, min(1.0, params.intensity)))
            if atten_mix < 0.999:
                out_ch = (out_ch * np.float32(atten_mix) + ch * np.float32(1.0 - atten_mix)).astype(
                    np.float32
                )
            out_channels.append(out_ch)

        return np.ascontiguousarray(np.stack(out_channels, axis=1), dtype=np.float32)
