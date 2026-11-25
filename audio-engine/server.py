"""VoiceStudio LMDE Python audio engine sidecar (FastAPI + WebSocket progress)."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import platform
import time
import uuid

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
import uvicorn

from pipeline.analysis import AudioAnalysis, analyze_wav_file
from pipeline.dsp_chain import DspParams
from pipeline.engines.base import AiRestoreParams
from pipeline.hardware import HardwareInfo, configure_torch_runtime, detect_hardware
from pipeline.models_registry import (
    AiModelInfo,
    ModelKey,
    ensure_model_downloaded,
    list_ai_models,
)
from pipeline.orchestrator import ProcessResponse, run_dsp_pipeline

SESSION_DIR = Path("/tmp/voicestudio_session")
PRESETS_PATH = Path(__file__).resolve().parent / "presets" / "dsp_presets.json"
START_TIME = time.monotonic()


class ProgressHub:
    """Manages active WebSocket progress subscribers safely from worker threads."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)

    async def broadcast(self, payload: dict[str, object]) -> None:
        async with self._lock:
            targets = list(self._clients)

        stale: list[WebSocket] = []
        for client in targets:
            try:
                await client.send_json(payload)
            except Exception:
                stale.append(client)

        if stale:
            async with self._lock:
                for client in stale:
                    self._clients.discard(client)


progress_hub = ProgressHub()
_HARDWARE_INFO: HardwareInfo | None = None


def _get_hardware_info() -> HardwareInfo:
    global _HARDWARE_INFO
    if _HARDWARE_INFO is None:
        _HARDWARE_INFO = detect_hardware()
        configure_torch_runtime(_HARDWARE_INFO)
    return _HARDWARE_INFO


def _make_ws_progress_reporter(job_id: str, loop: asyncio.AbstractEventLoop):
    pending_tasks: set[asyncio.Task[None]] = set()

    def _dispatch(msg: dict[str, object]) -> None:
        task = asyncio.create_task(progress_hub.broadcast(msg))
        pending_tasks.add(task)
        task.add_done_callback(pending_tasks.discard)

    def report_progress(percent: int, stage: str, label: str) -> None:
        message: dict[str, object] = {
            "type": "progress",
            "job_id": job_id,
            "percent": percent,
            "stage": stage,
            "label": label,
        }
        loop.call_soon_threadsafe(_dispatch, message)

    return report_progress


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize temporary session workspace and hardware runtime on startup."""
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(_get_hardware_info)
    yield


app = FastAPI(
    title="VoiceStudio Audio Engine",
    version="0.3.0",
    lifespan=lifespan,
)


class AnalyzeRequest(BaseModel):
    input_path: str
    num_points: int = Field(default=2400, ge=2000, le=4000)


class ProcessRequest(BaseModel):
    input_path: str
    output_path: str | None = None
    job_id: str | None = None
    params: DspParams = Field(default_factory=DspParams)
    ai: AiRestoreParams = Field(default_factory=AiRestoreParams)


class DownloadModelRequest(BaseModel):
    model_id: ModelKey
    job_id: str | None = None


@app.get("/health")
async def health() -> dict[str, object]:
    """Report sidecar readiness, runtime metadata, and active AI compute hardware."""
    hw = _get_hardware_info()
    return {
        "status": "ok",
        "service": "voicestudio-audio-engine",
        "version": app.version,
        "python_version": platform.python_version(),
        "pid": os.getpid(),
        "uptime_seconds": round(time.monotonic() - START_TIME, 2),
        "session_dir": str(SESSION_DIR),
        "hardware": hw.model_dump(),
    }


@app.get("/presets")
async def list_presets() -> list[dict[str, object]]:
    """Return factory broadcast DSP presets."""
    if not PRESETS_PATH.is_file():
        return []
    return json.loads(PRESETS_PATH.read_text(encoding="utf-8"))


@app.get("/ai/models", response_model=list[AiModelInfo])
async def get_ai_models() -> list[AiModelInfo]:
    """Return availability status of on-demand neural speech restoration models."""
    return await asyncio.to_thread(list_ai_models)


@app.post("/ai/models/download", response_model=AiModelInfo)
async def download_ai_model(req: DownloadModelRequest) -> AiModelInfo:
    """Download an AI model into ~/.local/share/voicestudio/models/ with live WS progress."""
    job_id = req.job_id or f"dl_{req.model_id}_{uuid.uuid4().hex[:8]}"
    loop = asyncio.get_running_loop()
    report_progress = _make_ws_progress_reporter(job_id, loop)

    try:
        await asyncio.to_thread(ensure_model_downloaded, req.model_id, report_progress)
        models = await asyncio.to_thread(list_ai_models)
        for m in models:
            if m.id == req.model_id:
                return m
        raise HTTPException(status_code=404, detail=f"Modelo no encontrado: {req.model_id}")
    except HTTPException:
        raise
    except Exception as exc:
        report_progress(0, "error", f"Error descargando {req.model_id}: {exc}")
        raise HTTPException(
            status_code=500, detail=f"Error descargando modelo '{req.model_id}': {exc}"
        ) from exc


@app.post("/analyze", response_model=AudioAnalysis)
async def analyze_endpoint(req: AnalyzeRequest) -> AudioAnalysis:
    """Analyze LUFS, True Peak, LRA, silence ratio, and normalized waveform peaks off the event loop."""
    path = Path(req.input_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Archivo no encontrado: {path}")
    try:
        return await asyncio.to_thread(analyze_wav_file, path, req.num_points)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error analizando audio: {exc}") from exc


@app.post("/process", response_model=ProcessResponse)
async def process_endpoint(req: ProcessRequest) -> ProcessResponse:
    """Run optional AI restoration + DSP broadcast chain + EBU R128 normalization off event loop."""
    path = Path(req.input_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Archivo no encontrado: {path}")

    job_id = req.job_id or uuid.uuid4().hex[:12]
    loop = asyncio.get_running_loop()
    report_progress = _make_ws_progress_reporter(job_id, loop)

    try:
        return await asyncio.to_thread(
            run_dsp_pipeline,
            path,
            req.params,
            req.output_path,
            job_id,
            report_progress,
            req.ai,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        report_progress(0, "error", f"Error procesando audio: {exc}")
        raise HTTPException(status_code=500, detail=f"Error procesando audio: {exc}") from exc


@app.websocket("/ws/progress")
async def progress_ws(websocket: WebSocket) -> None:
    """Stream real-time AI download, AI inference, and DSP progress events to clients."""
    await progress_hub.connect(websocket)
    await websocket.send_json(
        {
            "type": "ready",
            "service": "voicestudio-audio-engine",
            "pid": os.getpid(),
        }
    )
    try:
        while True:
            message = await websocket.receive_text()
            if message == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        await progress_hub.disconnect(websocket)
    except Exception:
        await progress_hub.disconnect(websocket)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VoiceStudio Audio Engine Sidecar")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=8765, help="Local TCP port to bind")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        access_log=False,
    )


if __name__ == "__main__":
    main()
