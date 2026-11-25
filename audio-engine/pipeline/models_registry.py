"""On-demand downloader and local cache registry for AI speech restoration models."""

from __future__ import annotations

import io
from pathlib import Path
import shutil
import threading
from typing import Callable, Literal
import urllib.request
import zipfile

from pydantic import BaseModel

MODELS_ROOT = Path.home() / ".local" / "share" / "voicestudio" / "models"

DEEPFILTER3_URL = "https://github.com/Rikorose/DeepFilterNet/raw/main/models/DeepFilterNet3.zip"
RESEMBLE_BASE_URL = "https://huggingface.co/ResembleAI/resemble-enhance/resolve/main/enhancer_stage2"
RESEMBLE_FILES: tuple[tuple[str, int], ...] = (
    ("hparams.yaml", 717),
    ("ds/G/latest", 7),
    ("ds/G/default/mp_rank_00_model_states.pt", 713_176_232),
)

ProgressCallback = Callable[[int, str, str], None]
ModelKey = Literal["deepfilter3", "resemble_enhance"]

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


def resemble_dir() -> Path:
    return get_models_root() / "resemble-enhance" / "enhancer_stage2"


def is_model_downloaded(model_id: str) -> bool:
    if model_id == "deepfilter3":
        base = deepfilter3_dir()
        ckpt = base / "checkpoints" / "model_120.ckpt.best"
        cfg = base / "config.ini"
        return ckpt.is_file() and ckpt.stat().st_size > 1_000_000 and cfg.is_file()
    if model_id == "resemble_enhance":
        base = resemble_dir()
        ckpt = base / "ds" / "G" / "default" / "mp_rank_00_model_states.pt"
        hp = base / "hparams.yaml"
        return ckpt.is_file() and ckpt.stat().st_size > 500_000_000 and hp.is_file()
    return False


def list_ai_models() -> list[AiModelInfo]:
    """Return status of all supported Phase 3 AI models."""
    return [
        AiModelInfo(
            id="deepfilter3",
            name="DeepFilterNet 3",
            description="Limpieza rápida y ultranatural de ruido estacionario/no estacionario (48 kHz nativo, muy fluido en CPU).",
            estimated_size_mb=8.7,
            downloaded=is_model_downloaded("deepfilter3"),
            local_dir=str(deepfilter3_dir()),
            supports_cpu_fast=True,
        ),
        AiModelInfo(
            id="resemble_enhance",
            name="Resemble Enhance",
            description="Restauración generativa completa (Denoiser + Enhancer): elimina eco de habitación y reconstruye agudos.",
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


def ensure_model_downloaded(
    model_id: str,
    progress_cb: ProgressCallback | None = None,
) -> Path:
    """Download weights into ~/.local/share/voicestudio/models/ on first use."""
    if model_id == "none":
        return get_models_root()
    if model_id not in ("deepfilter3", "resemble_enhance"):
        raise ValueError(f"Modelo IA desconocido: {model_id}")

    with _DOWNLOAD_LOCK:
        if is_model_downloaded(model_id):
            return deepfilter3_dir() if model_id == "deepfilter3" else resemble_dir()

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
