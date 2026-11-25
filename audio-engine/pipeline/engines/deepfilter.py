"""DeepFilterNet 3 local AI speech denoising engine (48 kHz native, CPU/CUDA)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import types

import numpy as np
from scipy import signal

from pipeline.engines.base import AiRestoreParams, AudioEnhancer, ProgressCallback
from pipeline.models_registry import deepfilter3_dir, ensure_model_downloaded

_DF_LOCK = threading.Lock()
_CACHED_DF_KEY: tuple[str, bool] | None = None
_CACHED_DF_VAL: tuple[object, object] | None = None


def _ensure_torchaudio_compat_shim() -> None:
    """Provide torchaudio.backend.common.AudioMetaData needed by deepfilternet 0.5.6 on torchaudio 2.5+."""
    import torchaudio

    try:
        from torchaudio.backend.common import AudioMetaData as _  # noqa: F401
        return
    except Exception:
        pass

    backend_mod = sys.modules.get("torchaudio.backend") or types.ModuleType("torchaudio.backend")
    common_mod = types.ModuleType("torchaudio.backend.common")

    real_meta = getattr(torchaudio, "AudioMetaData", None)
    if real_meta is None:

        @dataclass
        class AudioMetaData:  # type: ignore[no-redef]
            sample_rate: int = 48_000
            num_frames: int = 0
            num_channels: int = 1
            bits_per_sample: int = 32
            encoding: str = "PCM_F"

        real_meta = AudioMetaData

    common_mod.AudioMetaData = real_meta  # type: ignore[attr-defined]
    backend_mod.common = common_mod  # type: ignore[attr-defined]
    sys.modules["torchaudio.backend"] = backend_mod
    sys.modules["torchaudio.backend.common"] = common_mod


def _load_deepfilter_model(model_dir: Path, post_filter: bool):
    global _CACHED_DF_KEY, _CACHED_DF_VAL
    with _DF_LOCK:
        cache_key = (str(model_dir.resolve()), bool(post_filter))
        if _CACHED_DF_KEY == cache_key and _CACHED_DF_VAL is not None:
            return _CACHED_DF_VAL

        _ensure_torchaudio_compat_shim()
        from df.enhance import init_df

        model, df_state, _ = init_df(
            model_base_dir=cache_key[0],
            post_filter=cache_key[1],
            log_level="WARNING",
            config_allow_defaults=True,
        )
        _CACHED_DF_KEY = cache_key
        _CACHED_DF_VAL = (model, df_state)
        return model, df_state


class DeepFilterNet3Enhancer(AudioEnhancer):
    """DeepFilterNet 3 neural denoiser running cleanly on CPU/GPU at 48 kHz."""

    model_id = "deepfilter3"
    display_name = "DeepFilterNet 3"
    native_sample_rate = 48_000

    def preserves_phase_for(self, params: AiRestoreParams) -> bool:
        return True

    def ensure_ready(self, progress_cb: ProgressCallback | None = None) -> Path:
        return ensure_model_downloaded("deepfilter3", progress_cb=progress_cb)

    def process_chunk(
        self,
        chunk_2d: np.ndarray,
        sample_rate: int,
        params: AiRestoreParams,
    ) -> np.ndarray:
        if params.intensity <= 0.01 or chunk_2d.size == 0:
            return np.ascontiguousarray(chunk_2d, dtype=np.float32)

        import torch

        _ensure_torchaudio_compat_shim()
        from df.enhance import enhance as df_enhance

        model_dir = (
            self.ensure_ready()
            if not (deepfilter3_dir() / "config.ini").is_file()
            else deepfilter3_dir()
        )
        model, df_state = _load_deepfilter_model(
            model_dir, post_filter=params.deepfilter_post_filter
        )
        target_sr = int(df_state.sr())

        orig_len, n_channels = chunk_2d.shape
        work = chunk_2d
        if sample_rate != target_sr:
            work = signal.resample_poly(work, up=target_sr, down=sample_rate, axis=0).astype(
                np.float32
            )

        # Avoid saturation inside ERB features if raw audio exceeds 0 dBFS
        peak = float(np.max(np.abs(work)))
        norm_scale = 0.90 / peak if peak > 0.95 else 1.0
        if norm_scale != 1.0:
            work = (work * np.float32(norm_scale)).astype(np.float32)

        # Intensity >= 0.80 unlocks full neural suppression (atten_lim_db=None) without ceiling cap
        atten_lim_db: float | None
        if params.intensity >= 0.80:
            atten_lim_db = None
        else:
            atten_lim_db = float(6.0 + (params.intensity / 0.80) * 30.0)

        audio_tensor = torch.from_numpy(np.ascontiguousarray(work.T, dtype=np.float32))
        with torch.inference_mode():
            enhanced_t = df_enhance(
                model,
                df_state,
                audio_tensor,
                pad=True,
                atten_lim_db=atten_lim_db,
            )

        out = enhanced_t.detach().cpu().numpy().T.astype(np.float32)
        if norm_scale != 1.0:
            out = (out / np.float32(norm_scale)).astype(np.float32)

        if sample_rate != target_sr:
            out = signal.resample_poly(out, up=sample_rate, down=target_sr, axis=0).astype(
                np.float32
            )

        if out.shape[0] > orig_len:
            out = out[:orig_len]
        elif out.shape[0] < orig_len:
            pad = np.zeros((orig_len - out.shape[0], n_channels), dtype=np.float32)
            out = np.concatenate([out, pad], axis=0)

        return np.ascontiguousarray(out, dtype=np.float32)
