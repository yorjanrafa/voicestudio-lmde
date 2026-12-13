"""Resemble Enhance local AI generative speech restoration (Denoiser + CFM/UnivNet Enhancer)."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import types

import numpy as np
from scipy import signal

from pipeline.engines.base import AiRestoreParams, AudioEnhancer, ProgressCallback
from pipeline.hardware import detect_hardware
from pipeline.models_registry import ensure_model_downloaded, resemble_dir

_RE_LOCK = threading.Lock()
_CACHED_RE: tuple[str, str, object] | None = None


class _TrainingStubModule(types.ModuleType):
    """Lightweight stub for unused training/Gradio imports inside resemble_enhance."""

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)

        class _Dummy:
            def __init__(self, *args, **kwargs):
                pass

            def __call__(self, *args, **kwargs):
                return self

            def __getattr__(self, _attr: str):
                return self

        return _Dummy


def _ensure_resemble_inference_stubs() -> None:
    import torch  # noqa: F401 - ensure torch loads before any inspectable stubs exist in sys.modules

    stub_names = (
        "deepspeed",
        "deepspeed.accelerator",
        "deepspeed.runtime",
        "deepspeed.runtime.engine",
        "deepspeed.runtime.utils",
        "celluloid",
        "ptflops",
        "matplotlib",
        "matplotlib.pyplot",
        "pandas",
        "librosa",
        "resampy",
        "tabulate",
        "gradio",
    )
    for mod_name in stub_names:
        if mod_name not in sys.modules:
            sys.modules[mod_name] = _TrainingStubModule(mod_name)


def _load_resemble_enhancer(run_dir: Path, device: str):
    global _CACHED_RE
    with _RE_LOCK:
        cache_key = str(run_dir.resolve())
        if (
            _CACHED_RE is not None
            and _CACHED_RE[0] == cache_key
            and _CACHED_RE[1] == device
        ):
            return _CACHED_RE[2]

        import torch

        _ensure_resemble_inference_stubs()
        from resemble_enhance.enhancer.hparams import HParams
        from resemble_enhance.enhancer.train import Enhancer
        from resemble_enhance.inference import remove_weight_norm_recursively

        hp = HParams.load(run_dir)
        enhancer = Enhancer(hp)
        ckpt_path = run_dir / "ds" / "G" / "default" / "mp_rank_00_model_states.pt"
        state_dict = torch.load(ckpt_path, map_location="cpu")["module"]
        enhancer.load_state_dict(state_dict)
        remove_weight_norm_recursively(enhancer)
        enhancer.eval()
        enhancer.to(device)

        _CACHED_RE = (cache_key, device, enhancer)
        return enhancer


def _soft_cap_outliers(arr: np.ndarray) -> np.ndarray:
    """Prevent isolated transient spikes (>99.8th pct) from crushing abs_max scaling inside Resemble."""
    abs_arr = np.abs(arr)
    p998 = float(np.percentile(abs_arr, 99.8))
    max_val = float(np.max(abs_arr))
    if p998 > 1e-4 and max_val > p998 * 1.4:
        knee = p998 * 1.2
        excess = np.maximum(0.0, abs_arr - knee)
        capped = np.where(
            abs_arr > knee,
            np.sign(arr) * (knee + 0.25 * knee * np.tanh(excess / (0.5 * knee))),
            arr,
        )
        return capped.astype(np.float32)
    return arr


class ResembleEnhanceEnhancer(AudioEnhancer):
    """Resemble Enhance full generative restoration (denoise_only, nfe, tau)."""

    model_id = "resemble_enhance"
    display_name = "Resemble Enhance"
    native_sample_rate = 44_100

    def preserves_phase_for(self, params: AiRestoreParams) -> bool:
        # Stage-1 Denoiser preserves input phase; full Enhancer regenerates phase via UnivNet.
        return bool(params.resemble_denoise_only)

    def ensure_ready(self, progress_cb: ProgressCallback | None = None) -> Path:
        return ensure_model_downloaded("resemble_enhance", progress_cb=progress_cb)

    def process_chunk(
        self,
        chunk_2d: np.ndarray,
        sample_rate: int,
        params: AiRestoreParams,
    ) -> np.ndarray:
        if chunk_2d.size == 0:
            return np.ascontiguousarray(chunk_2d, dtype=np.float32)

        import torch

        _ensure_resemble_inference_stubs()
        from resemble_enhance.inference import inference_chunk

        hw = detect_hardware()
        device = hw.torch_device
        model_dir = resemble_dir()
        if not (model_dir / "hparams.yaml").is_file():
            model_dir = self.ensure_ready()

        enhancer = _load_resemble_enhancer(model_dir, device)
        target_sr = int(enhancer.hp.wav_rate)

        # In full Enhancer mode, keep Stage-1 denoiser guidance strong (>=0.80 -> lambd=1.0)
        # so raw background noise does not leak into the CFM mel conditioning.
        lambd = 1.0 if params.intensity >= 0.80 else float(max(0.0, params.intensity / 0.80))
        enhancer.configurate_(
            nfe=int(params.resemble_nfe),
            solver="midpoint",
            lambd=lambd,
            tau=float(params.resemble_tau),
        )
        active_model = enhancer.denoiser if params.resemble_denoise_only else enhancer

        orig_len, n_channels = chunk_2d.shape
        out_channels: list[np.ndarray] = []

        for ch_idx in range(n_channels):
            ch_arr = _soft_cap_outliers(
                np.ascontiguousarray(chunk_2d[:, ch_idx], dtype=np.float32)
            )
            if sample_rate != target_sr:
                if sample_rate == 48_000 and target_sr == 44_100:
                    ch_44k = signal.resample_poly(ch_arr, up=147, down=160).astype(
                        np.float32
                    )
                else:
                    ch_44k = signal.resample_poly(
                        ch_arr, up=target_sr, down=sample_rate
                    ).astype(np.float32)
            else:
                ch_44k = ch_arr

            t_in = torch.from_numpy(np.ascontiguousarray(ch_44k, dtype=np.float32))
            with torch.inference_mode():
                t_out = inference_chunk(active_model, t_in, target_sr, device)
            out_44k = t_out.detach().cpu().numpy().astype(np.float32)

            if sample_rate != target_sr:
                if sample_rate == 48_000 and target_sr == 44_100:
                    ch_out = signal.resample_poly(out_44k, up=160, down=147).astype(
                        np.float32
                    )
                else:
                    ch_out = signal.resample_poly(
                        out_44k, up=sample_rate, down=target_sr
                    ).astype(np.float32)
            else:
                ch_out = out_44k

            # In full generative mode, prevent hard -100 dB black-hole drops between words
            # by preserving 1.5% smooth ambient continuity from pre-conditioned audio.
            if not params.resemble_denoise_only and ch_out.shape[0] > 0:
                ref = chunk_2d[: min(orig_len, ch_out.shape[0]), ch_idx]
                floor_rms = float(np.sqrt(np.mean(ref.astype(np.float64) ** 2)))
                if floor_rms > 1e-6:
                    # Only blend tiny dry bed where generated output goes deeply silent (< -68 dBFS)
                    hop_s = max(1, int(0.01 * sample_rate))
                    n_b = len(ch_out) // hop_s
                    if n_b >= 2:
                        usable = n_b * hop_s
                        blk_rms = np.sqrt(
                            np.mean(ch_out[:usable].reshape(n_b, hop_s) ** 2, axis=1) + 1e-12
                        )
                        silence_weight = np.clip((0.0005 - blk_rms) / 0.0005, 0.0, 1.0)
                        w_full = np.repeat(silence_weight, hop_s)
                        if len(w_full) < len(ch_out):
                            w_full = np.pad(w_full, (0, len(ch_out) - len(w_full)))
                        ch_out = (ch_out + np.float32(0.015) * ref * w_full.astype(np.float32)).astype(np.float32)

            if ch_out.shape[0] > orig_len:
                ch_out = ch_out[:orig_len]
            elif ch_out.shape[0] < orig_len:
                ch_out = np.pad(ch_out, (0, orig_len - ch_out.shape[0]))
            out_channels.append(ch_out)

        return np.ascontiguousarray(np.stack(out_channels, axis=1), dtype=np.float32)
