"""On-demand downloader and local cache registry for AI speech restoration models."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import threading
from typing import Callable, Literal
import urllib.request
import zipfile

from pydantic import BaseModel

MODELS_ROOT = Path.home() / ".local" / "share" / "voicestudio" / "models"

DEEPFILTER3_URL = "https://github.com/Rikorose/DeepFilterNet/raw/main/models/DeepFilterNet3.zip"
FASTENHANCER_URL = (
    "https://github.com/aask1357/fastenhancer/releases/download/onnx-48khz-convstft-v0.1.0/m.onnx"
)
MOSSFORMER2_URL = (
    "https://huggingface.co/mhavo/mossformer2-se-48k-onnx/resolve/main/mossformer2_se_48k.onnx"
)
MOSSFORMER2_SHA256 = "aae40fc53171d0f35f3b433283a58c1ee03d8a51ba330490d8961b8c7143e7c1"
LAVASR_BASE_URL = "https://huggingface.co/YatharthS/LavaSR/resolve/main"
LAVASR_FILES: tuple[tuple[str, int], ...] = (
    ("enhancer_v2/config.yaml", 526),
    ("enhancer_v2/pytorch_model.bin", 56_316_591),
    ("denoiser/denoiser.bin", 803_042),
)
RESEMBLE_BASE_URL = "https://huggingface.co/ResembleAI/resemble-enhance/resolve/main/enhancer_stage2"
RESEMBLE_FILES: tuple[tuple[str, int], ...] = (
    ("hparams.yaml", 717),
    ("ds/G/latest", 7),
    ("ds/G/default/mp_rank_00_model_states.pt", 713_176_232),
)

ProgressCallback = Callable[[int, str, str], None]
ModelKey = Literal[
    "deepfilter3",
    "fastenhancer_48k",
    "mossformer2_48k",
    "lavasr_bwe",
    "resemble_enhance",
]

_DOWNLOAD_LOCK = threading.Lock()


class AiModelInfo(BaseModel):
    """Availability status and metadata for an on-demand local AI model."""

    id: ModelKey
    name: str
    description: str
    estimated_size_mb: float
    downloaded: bool
    local_dir: str
    supports_cpu_fast: bool


def get_models_root() -> Path:
    MODELS_ROOT.mkdir(parents=True, exist_ok=True)
    return MODELS_ROOT


def deepfilter3_dir() -> Path:
    return get_models_root() / "DeepFilterNet3"


def fastenhancer_path() -> Path:
    return get_models_root() / "FastEnhancerM" / "m.onnx"


def mossformer2_path() -> Path:
    return get_models_root() / "MossFormer2_SE_48K" / "mossformer2_se_48k.onnx"


def lavasr_dir() -> Path:
    return get_models_root() / "LavaSR"


def resemble_dir() -> Path:
    return get_models_root() / "resemble-enhance" / "enhancer_stage2"


def is_model_downloaded(model_id: str) -> bool:
    if model_id == "deepfilter3":
        base = deepfilter3_dir()
        ckpt = base / "checkpoints" / "model_120.ckpt.best"
        cfg = base / "config.ini"
        return ckpt.is_file() and ckpt.stat().st_size > 1_000_000 and cfg.is_file()
    if model_id == "fastenhancer_48k":
        onnx_file = fastenhancer_path()
        return onnx_file.is_file() and onnx_file.stat().st_size > 4_000_000
    if model_id == "mossformer2_48k":
        onnx_file = mossformer2_path()
        return onnx_file.is_file() and onnx_file.stat().st_size > 150_000_000
    if model_id == "lavasr_bwe":
        base = lavasr_dir()
        ckpt = base / "enhancer_v2" / "pytorch_model.bin"
        cfg = base / "enhancer_v2" / "config.yaml"
        return ckpt.is_file() and ckpt.stat().st_size > 40_000_000 and cfg.is_file()
    if model_id == "resemble_enhance":
        base = resemble_dir()
        ckpt = base / "ds" / "G" / "default" / "mp_rank_00_model_states.pt"
        hp = base / "hparams.yaml"
        return ckpt.is_file() and ckpt.stat().st_size > 500_000_000 and hp.is_file()
    return False


def list_ai_models() -> list[AiModelInfo]:
    """Return status of all supported Phase 3 / v2 AI models."""
    return [
        AiModelInfo(
            id="deepfilter3",
            name="DeepFilterNet 3",
            description="Limpieza rápida y ultranatural de ruido estacionario/no estacionario (48 kHz nativo, ~0.10x RT en CPU).",
            estimated_size_mb=8.7,
            downloaded=is_model_downloaded("deepfilter3"),
            local_dir=str(deepfilter3_dir()),
            supports_cpu_fast=True,
        ),
        AiModelInfo(
            id="fastenhancer_48k",
            name="FastEnhancer-M (ONNX 48k)",
            description="Streaming RNNFormer 48 kHz sin PyTorch (~0.5x RT CPU): supresión profunda de ruido y sala en una pasada.",
            estimated_size_mb=6.0,
            downloaded=is_model_downloaded("fastenhancer_48k"),
            local_dir=str(fastenhancer_path().parent),
            supports_cpu_fast=True,
        ),
        AiModelInfo(
            id="mossformer2_48k",
            name="MossFormer2 SE 48K (OpenVINO)",
            description="Transformador ONNX 48 kHz de alta fidelidad (ClearerVoice Apache-2.0) acelerado con Intel OpenVINO para ruido complejo y eco.",
            estimated_size_mb=216.9,
            downloaded=is_model_downloaded("mossformer2_48k"),
            local_dir=str(mossformer2_path().parent),
            supports_cpu_fast=True,
        ),
        AiModelInfo(
            id="lavasr_bwe",
            name="LavaSR v2 (Super-Resolution 48k)",
            description="Reconstrucción de agudos/claridad (BWE ~0.04x RT en CPU) para micrófonos oscuros, Zoom o grabaciones limitadas de ancho de banda.",
            estimated_size_mb=54.5,
            downloaded=is_model_downloaded("lavasr_bwe"),
            local_dir=str(lavasr_dir()),
            supports_cpu_fast=True,
        ),
        AiModelInfo(
            id="resemble_enhance",
            name="Resemble Enhance (Solo GPU / Legacy)",
            description="Restauración generativa CFM + UnivNet. Alta calidad de reconstrucción pero ~12x RT lento en CPU sin GPU.",
            estimated_size_mb=680.1,
            downloaded=is_model_downloaded("resemble_enhance"),
            local_dir=str(resemble_dir()),
            supports_cpu_fast=False,
        ),
    ]


def _stream_download(
    url: str,
    dest_path: Path,
    base_bytes: int,
    total_expected_bytes: int,
    label_prefix: str,
    progress_cb: ProgressCallback | None,
) -> int:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "VoiceStudio-LMDE/0.3 (+local-audio-sidecar)"},
    )
    downloaded_this = 0
    last_reported_pct = -1

    with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as fh:
        content_len = resp.headers.get("Content-Length")
        effective_total = total_expected_bytes
        if content_len and content_len.isdigit() and effective_total <= 0:
            effective_total = int(content_len)

        chunk_size = 256 * 1024
        while True:
            buf = resp.read(chunk_size)
            if not buf:
                break
            fh.write(buf)
            downloaded_this += len(buf)
            if progress_cb and effective_total > 0:
                overall = base_bytes + downloaded_this
                pct = min(98, max(2, int((overall / effective_total) * 95)))
                if pct != last_reported_pct:
                    last_reported_pct = pct
                    mb_done = overall / (1024 * 1024)
                    mb_tot = effective_total / (1024 * 1024)
                    progress_cb(
                        pct,
                        "downloading_model",
                        f"{label_prefix}: {mb_done:.1f} / {mb_tot:.1f} MB",
                    )

    shutil.move(str(tmp_path), str(dest_path))
    return downloaded_this


def _verify_sha256(path: Path, expected_hex: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected_hex.lower():
        path.unlink(missing_ok=True)
        raise ValueError(
            f"Verificación SHA-256 fallida para {path.name}: esperado {expected_hex[:12]}…, recibido {actual[:12]}…"
        )


def ensure_model_downloaded(
    model_id: str,
    progress_cb: ProgressCallback | None = None,
) -> Path:
    """Download weights into ~/.local/share/voicestudio/models/ on first use."""
    supported = (
        "deepfilter3",
        "fastenhancer_48k",
        "mossformer2_48k",
        "lavasr_bwe",
        "resemble_enhance",
    )
    if model_id == "none":
        return get_models_root()
    if model_id not in supported:
        raise ValueError(f"Modelo IA desconocido: {model_id}")

    with _DOWNLOAD_LOCK:
        if is_model_downloaded(model_id):
            return {
                "deepfilter3": deepfilter3_dir,
                "fastenhancer_48k": lambda: fastenhancer_path().parent,
                "mossformer2_48k": lambda: mossformer2_path().parent,
                "lavasr_bwe": lavasr_dir,
                "resemble_enhance": resemble_dir,
            }[model_id]()

        if model_id == "deepfilter3":
            target = deepfilter3_dir()
            zip_tmp = get_models_root() / "DeepFilterNet3.zip"
            if progress_cb:
                progress_cb(4, "downloading_model", "Descargando DeepFilterNet 3 (~8.7 MB)…")
            _stream_download(
                DEEPFILTER3_URL,
                zip_tmp,
                base_bytes=0,
                total_expected_bytes=8_800_000,
                label_prefix="Descargando DeepFilterNet 3",
                progress_cb=progress_cb,
            )
            if progress_cb:
                progress_cb(96, "downloading_model", "Extrayendo pesos de DeepFilterNet 3…")
            extract_tmp = get_models_root() / "_extract_df3"
            shutil.rmtree(extract_tmp, ignore_errors=True)
            with zipfile.ZipFile(zip_tmp, "r") as zf:
                zf.extractall(extract_tmp)
            zip_tmp.unlink(missing_ok=True)
            shutil.rmtree(target, ignore_errors=True)
            src_inner = extract_tmp / "DeepFilterNet3"
            shutil.move(str(src_inner if src_inner.is_dir() else extract_tmp), str(target))
            shutil.rmtree(extract_tmp, ignore_errors=True)
            if progress_cb:
                progress_cb(100, "downloading_model", "DeepFilterNet 3 listo en local")
            return target

        if model_id == "fastenhancer_48k":
            dest = fastenhancer_path()
            if progress_cb:
                progress_cb(4, "downloading_model", "Descargando FastEnhancer-M ONNX (~6.0 MB)…")
            _stream_download(
                FASTENHANCER_URL,
                dest,
                base_bytes=0,
                total_expected_bytes=6_294_195,
                label_prefix="Descargando FastEnhancer-M 48k",
                progress_cb=progress_cb,
            )
            if progress_cb:
                progress_cb(100, "downloading_model", "FastEnhancer-M listo en local")
            return dest.parent

        if model_id == "mossformer2_48k":
            dest = mossformer2_path()
            if progress_cb:
                progress_cb(3, "downloading_model", "Descargando MossFormer2_SE_48K ONNX (~217 MB)…")
            _stream_download(
                MOSSFORMER2_URL,
                dest,
                base_bytes=0,
                total_expected_bytes=227_418_161,
                label_prefix="Descargando MossFormer2 48K",
                progress_cb=progress_cb,
            )
            if progress_cb:
                progress_cb(97, "downloading_model", "Verificando integridad SHA-256 de MossFormer2…")
            _verify_sha256(dest, MOSSFORMER2_SHA256)
            if progress_cb:
                progress_cb(100, "downloading_model", "MossFormer2 48K listo en local")
            return dest.parent

        if model_id == "lavasr_bwe":
            target = lavasr_dir()
            total_bytes = sum(sz for _, sz in LAVASR_FILES)
            accum = 0
            if progress_cb:
                progress_cb(3, "downloading_model", "Descargando LavaSR v2 (~54.5 MB)…")
            for rel_path, approx_size in LAVASR_FILES:
                dest_file = target / rel_path
                if dest_file.is_file() and dest_file.stat().st_size >= int(approx_size * 0.9):
                    accum += dest_file.stat().st_size
                    continue
                url = f"{LAVASR_BASE_URL}/{rel_path}"
                accum += _stream_download(
                    url,
                    dest_file,
                    base_bytes=accum,
                    total_expected_bytes=total_bytes,
                    label_prefix="Descargando LavaSR v2",
                    progress_cb=progress_cb,
                )
            if progress_cb:
                progress_cb(100, "downloading_model", "LavaSR v2 listo en local")
            return target

        # resemble_enhance
        target = resemble_dir()
        total_bytes = sum(sz for _, sz in RESEMBLE_FILES)
        accum = 0
        if progress_cb:
            progress_cb(2, "downloading_model", "Descargando Resemble Enhance (~680 MB)…")
        for rel_path, approx_size in RESEMBLE_FILES:
            dest_file = target / rel_path
            if dest_file.is_file() and dest_file.stat().st_size >= int(approx_size * 0.9):
                accum += dest_file.stat().st_size
                continue
            url = f"{RESEMBLE_BASE_URL}/{rel_path}"
            accum += _stream_download(
                url,
                dest_file,
                base_bytes=accum,
                total_expected_bytes=total_bytes,
                label_prefix="Descargando Resemble Enhance",
                progress_cb=progress_cb,
            )
        if progress_cb:
            progress_cb(100, "downloading_model", "Resemble Enhance listo en local")
        return target
