"""Phase 5 multi-format broadcast audio exporter (WAV 16/24/32f, FLAC, MP3, Opus + ID3/Vorbis tags) and session cleanup."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
import soundfile as sf

from pipeline.analysis import measure_true_peak_dbtp

ExportFormat = Literal[
    "wav_24",
    "wav_16",
    "wav_32f",
    "flac",
    "mp3_320",
    "mp3_192",
    "opus_160",
    "opus_96",
]


class ExportMetadata(BaseModel):
    title: str = ""
    artist: str = ""
    album: str = ""
    comment: str = ""


class ExportRequest(BaseModel):
    input_path: str
    output_path: str
    format: ExportFormat = "wav_24"
    lossy_safe_headroom: bool = True
    metadata: ExportMetadata = Field(default_factory=ExportMetadata)


class ExportResponse(BaseModel):
    input_path: str
    output_path: str
    format: ExportFormat
    file_size_bytes: int
    applied_headroom_trim_db: float = 0.0


class SessionCleanupResponse(BaseModel):
    deleted_count: int
    freed_bytes: int


def _metadata_ffmpeg_args(meta: ExportMetadata) -> list[str]:
    args: list[str] = []
    mapping = {
        "title": meta.title.strip(),
        "artist": meta.artist.strip(),
        "album": meta.album.strip(),
        "comment": meta.comment.strip(),
    }
    for key, val in mapping.items():
        if val:
            args.extend(["-metadata", f"{key}={val}"])
    return args


def export_audio_file(req: ExportRequest) -> ExportResponse:
    """Export processed 48 kHz float32 audio into commercial broadcast formats with metadata & safe headroom."""
    src = Path(req.input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Archivo de audio no encontrado: {src}")

    dst = Path(req.output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    is_lossy = req.format.startswith(("mp3_", "opus_"))
    trim_db = 0.0
    effective_src = src
    tmp_wav: Path | None = None

    try:
        if is_lossy and req.lossy_safe_headroom:
            audio_2d, sr = sf.read(str(src), dtype="float32", always_2d=True)
            tp = measure_true_peak_dbtp(audio_2d, int(sr))
            # Prevent MDCT / perceptual encoder inter-sample overshoots (> -1.0 dBTP)
            if tp > -1.5:
                trim_db = round(-1.5 - tp, 3)
                scaled = (audio_2d * np.float32(10.0 ** (trim_db / 20.0))).astype(
                    np.float32
                )
                fd, tmp_name = tempfile.mkstemp(prefix="vs_exp_", suffix=".wav")
                import os

                os.close(fd)
                tmp_wav = Path(tmp_name)
                sf.write(str(tmp_wav), scaled, int(sr), subtype="FLOAT")
                effective_src = tmp_wav

        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(effective_src), "-vn"]

        if req.format == "wav_32f":
            cmd.extend(["-acodec", "pcm_f32le", "-ar", "48000", "-f", "wav"])
        elif req.format == "wav_24":
            cmd.extend(["-acodec", "pcm_s24le", "-ar", "48000", "-f", "wav"])
        elif req.format == "wav_16":
            cmd.extend(
                [
                    "-af",
                    "aresample=48000:dither_method=triangular",
                    "-acodec",
                    "pcm_s16le",
                    "-f",
                    "wav",
                ]
            )
        elif req.format == "flac":
            cmd.extend(["-c:a", "flac", "-compression_level", "8", "-sample_fmt", "s32", "-ar", "48000"])
        elif req.format == "mp3_320":
            cmd.extend(["-c:a", "libmp3lame", "-b:a", "320k", "-ar", "48000", "-id3v2_version", "3"])
        elif req.format == "mp3_192":
            cmd.extend(["-c:a", "libmp3lame", "-b:a", "192k", "-ar", "48000", "-id3v2_version", "3"])
        elif req.format == "opus_160":
            cmd.extend(["-c:a", "libopus", "-b:a", "160k", "-vbr", "on", "-application", "audio"])
        elif req.format == "opus_96":
            cmd.extend(["-c:a", "libopus", "-b:a", "96k", "-vbr", "on", "-application", "voip"])

        cmd.extend(_metadata_ffmpeg_args(req.metadata))
        cmd.append(str(dst))

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg falló al exportar ({req.format}): {proc.stderr.strip()}")

        size_bytes = dst.stat().st_size if dst.is_file() else 0
        return ExportResponse(
            input_path=str(src),
            output_path=str(dst),
            format=req.format,
            file_size_bytes=size_bytes,
            applied_headroom_trim_db=trim_db,
        )
    finally:
        if tmp_wav is not None and tmp_wav.exists():
            try:
                tmp_wav.unlink()
            except OSError:
                pass


def cleanup_session_directory(
    session_dir: Path, keep_paths: set[str] | None = None
) -> SessionCleanupResponse:
    """Remove unused temporary WAV files inside the session cache without touching active UI clips."""
    if not session_dir.is_dir():
        return SessionCleanupResponse(deleted_count=0, freed_bytes=0)

    resolved_keep: set[Path] = set()
    for p in keep_paths or set():
        try:
            resolved_keep.add(Path(p).resolve())
        except OSError:
            pass

    deleted = 0
    freed = 0
    for item in session_dir.iterdir():
        if not item.is_file() or item.suffix.lower() != ".wav":
            continue
        try:
            if item.resolve() in resolved_keep:
                continue
            size = item.stat().st_size
            item.unlink()
            deleted += 1
            freed += size
        except OSError:
            pass

    return SessionCleanupResponse(deleted_count=deleted, freed_bytes=freed)
