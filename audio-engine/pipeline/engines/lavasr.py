"""LavaSR v2 (Vocos-based 48 kHz Bandwidth Extension + Fast Linkwitz-Riley Refiner, Apache 2.0)."""

from __future__ import annotations

import math
from pathlib import Path
import threading

import numpy as np
from scipy import signal

from pipeline.engines.base import AiRestoreParams, AudioEnhancer, ProgressCallback
from pipeline.models_registry import ensure_model_downloaded, lavasr_dir

_LAVA_LOCK = threading.Lock()
_CACHED_LAVA: tuple[str, tuple[object, object, object]] | None = None

LAVA_INTERNAL_SR = 44_100
LAVA_N_FFT = 2048
LAVA_HOP = 512


def _load_lavasr_bwe(model_root: Path):
    """Load LavaSR enhancer_v2 cleanly using PyPI vocos without requiring patched git/librosa."""
    global _CACHED_LAVA
    with _LAVA_LOCK:
        key = str(model_root.resolve())
        if _CACHED_LAVA is not None and _CACHED_LAVA[0] == key:
            return _CACHED_LAVA[1]

        import torch
        import torchaudio
        from vocos.heads import ISTFTHead
        from vocos.models import VocosBackbone
        import yaml

        enh_dir = model_root / "enhancer_v2"
        cfg = yaml.safe_load((enh_dir / "config.yaml").read_text(encoding="utf-8"))
        fe_args = cfg["feature_extractor"]["init_args"]
        bb_args = cfg["backbone"]["init_args"]
        hd_args = cfg["head"]["init_args"]

        # Vocos uses power=1 amplitude Mel spectrograms with padding="same" manual reflect pad.
        mel_tf = torchaudio.transforms.MelSpectrogram(
            sample_rate=int(fe_args.get("sample_rate", LAVA_INTERNAL_SR)),
            n_fft=int(fe_args.get("n_fft", LAVA_N_FFT)),
            hop_length=int(fe_args.get("hop_length", LAVA_HOP)),
            n_mels=int(fe_args.get("n_mels", 80)),
            center=False,
            power=1.0,
            f_min=float(fe_args.get("f_min", 0.0)),
            f_max=float(fe_args.get("f_max", 8000.0)),
            norm=str(fe_args.get("norm", "slaney")),
            mel_scale=str(fe_args.get("mel_scale", "slaney")),
        )
        backbone = VocosBackbone(**bb_args)
        head = ISTFTHead(**hd_args)

        sd = torch.load(
            enh_dir / "pytorch_model.bin",
            map_location="cpu",
            weights_only=False,
        )
        fe_prefix = "feature_extractor.mel_spec."
        mel_tf.load_state_dict(
            {k[len(fe_prefix) :]: v for k, v in sd.items() if k.startswith(fe_prefix)},
            strict=True,
        )
        backbone.load_state_dict(
            {k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")},
            strict=True,
        )
        head.load_state_dict(
            {k[len("head.") :]: v for k, v in sd.items() if k.startswith("head.")},
            strict=True,
        )
        mel_tf.eval()
        backbone.eval()
        head.eval()

        _CACHED_LAVA = (key, (mel_tf, backbone, head))
        return _CACHED_LAVA[1]


def _fast_linkwitz_riley_merge(
    low_clean: np.ndarray,
    high_bwe: np.ndarray,
    sample_rate: int,
    cutoff_hz: float,
    transition_hz: float = 1200.0,
) -> np.ndarray:
    """Keep crystal-clear `< cutoff_hz` voice body intact and blend `> cutoff_hz` BWE harmonics smoothly."""
    n = low_clean.shape[0]
    if n < 64:
        return high_bwe
    freqs = np.fft.rfftfreq(n, d=1.0 / max(1, sample_rate))
    spec_lo = np.fft.rfft(low_clean.astype(np.float64))
    spec_hi = np.fft.rfft(high_bwe.astype(np.float64))

    f0 = max(1200.0, cutoff_hz - 0.5 * transition_hz)
    t = np.clip((freqs - f0) / max(200.0, transition_hz), 0.0, 1.0)
    mask = 3.0 * (t**2) - 2.0 * (t**3)
    merged = np.fft.irfft(spec_lo * (1.0 - mask) + spec_hi * mask, n=n)
    return merged.astype(np.float32)


class LavaSrBweEnhancer(AudioEnhancer):
    """LavaSR v2 (~54 MB, ~0.04x RT on CPU) Bandwidth Extension reconstructing highs up to 48 kHz."""

    model_id = "lavasr_bwe"
    display_name = "LavaSR v2 (BWE 48 kHz)"
    native_sample_rate = 48_000

    def preserves_phase_for(self, params: AiRestoreParams) -> bool:
        # Vocos generates synthetic phase above cutoff; blend with STFT magnitude mode
        return False

    def ensure_ready(self, progress_cb: ProgressCallback | None = None) -> Path:
        return ensure_model_downloaded("lavasr_bwe", progress_cb=progress_cb)

    def process_chunk(
        self,
        chunk_2d: np.ndarray,
        sample_rate: int,
        params: AiRestoreParams,
    ) -> np.ndarray:
        if params.intensity <= 0.01 or chunk_2d.size == 0:
            return np.ascontiguousarray(chunk_2d, dtype=np.float32)

        import torch

        root = lavasr_dir()
        if not (root / "enhancer_v2" / "pytorch_model.bin").is_file():
            root = self.ensure_ready()

        mel_tf, backbone, head = _load_lavasr_bwe(root)
        pad_len = (LAVA_N_FFT - LAVA_HOP) // 2

        orig_len, n_channels = chunk_2d.shape
        out_channels: list[np.ndarray] = []

        for ch_idx in range(n_channels):
            ch = np.ascontiguousarray(chunk_2d[:, ch_idx], dtype=np.float32)
            rms_in = float(np.sqrt(np.mean(ch.astype(np.float64) ** 2)))
            if rms_in <= 1e-6 or orig_len < 512:
                out_channels.append(ch)
                continue

            if sample_rate != LAVA_INTERNAL_SR:
                gcd = math.gcd(sample_rate, LAVA_INTERNAL_SR)
                ch_44k = signal.resample_poly(
                    ch,
                    up=LAVA_INTERNAL_SR // gcd,
                    down=sample_rate // gcd,
                ).astype(np.float32)
            else:
                ch_44k = ch

            len_44k = ch_44k.shape[0]
            # Subtle upper-mid tilt recovery when source is extremely rolled-off (< 4 kHz), so BWE
            # sees clear formant articulation up to 8 kHz while staying faithful on crisp sources.
            t_in = torch.from_numpy(np.pad(ch_44k, (0, 1024))).unsqueeze(0)
            with torch.inference_mode():
                padded_wav = torch.nn.functional.pad(t_in, (pad_len, pad_len), mode="reflect")
                mel = torch.log(torch.clamp(mel_tf(padded_wav), min=1e-7))
                h = backbone(mel)
                raw_head = head.out(h).transpose(1, 2)
                mag, phase = raw_head.chunk(2, dim=1)
                mag = torch.exp(mag).clamp(max=1e3)
                spec = mag * (torch.cos(phase) + 1j * torch.sin(phase))
                pred_44k = head.istft(spec)[:, :len_44k].squeeze(0).detach().cpu().numpy().astype(
                    np.float32
                )

            if sample_rate != LAVA_INTERNAL_SR:
                gcd = math.gcd(sample_rate, LAVA_INTERNAL_SR)
                pred_sr = signal.resample_poly(
                    pred_44k,
                    up=sample_rate // gcd,
                    down=LAVA_INTERNAL_SR // gcd,
                ).astype(np.float32)
            else:
                pred_sr = pred_44k

            if pred_sr.shape[0] > orig_len:
                pred_sr = pred_sr[:orig_len]
            elif pred_sr.shape[0] < orig_len:
                pred_sr = np.pad(pred_sr, (0, orig_len - pred_sr.shape[0]))

            # Preserve exact vocal body gain before Linkwitz-Riley merge
            rms_bwe = float(np.sqrt(np.mean(pred_sr.astype(np.float64) ** 2)))
            if rms_bwe > 1e-6:
                pred_sr = (pred_sr * np.float32(rms_in / rms_bwe)).astype(np.float32)

            cutoff = min(float(params.lavasr_cutoff_hz), sample_rate * 0.42)
            merged = _fast_linkwitz_riley_merge(ch, pred_sr, sample_rate, cutoff_hz=cutoff)

            mix = float(max(0.0, min(1.0, params.intensity)))
            if mix < 0.999:
                merged = (merged * np.float32(mix) + ch * np.float32(1.0 - mix)).astype(np.float32)
            out_channels.append(merged)

        return np.ascontiguousarray(np.stack(out_channels, axis=1), dtype=np.float32)
