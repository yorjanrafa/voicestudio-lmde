"""Runtime hardware detection (NVIDIA CUDA, AMD ROCm, CPU + RAM/VRAM telemetry)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Literal

from pydantic import BaseModel, Field

from pipeline.onnx_runtime import probe_onnx_runtime


class HardwareInfo(BaseModel):
    """Active compute backend and memory telemetry exposed via /health."""

    backend: Literal["cuda", "rocm", "cpu"]
    torch_device: str
    device_name: str
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    system_ram_total_mb: int
    system_ram_available_mb: int
    cpu_threads: int
    hardware_accel_detected: bool
    note: str | None = None
    onnx_providers: list[str] = Field(default_factory=list)
    openvino_available: bool = False
    simd_flags: list[str] = Field(default_factory=list)


def _read_cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "CPU"


def _read_meminfo_mb() -> tuple[int, int]:
    total_kb = 0
    avail_kb = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    except (OSError, ValueError):
        pass
    return total_kb // 1024, avail_kb // 1024


def _probe_unaccelerated_gpu_note() -> str | None:
    if Path("/dev/kfd").exists():
        return "GPU AMD ROCm detectada en /dev/kfd; entorno actual usando PyTorch CPU."
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            gpu_desc = res.stdout.strip().splitlines()[0]
            return f"GPU NVIDIA ({gpu_desc}) detectada; entorno actual usando PyTorch CPU."
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def configure_torch_runtime(hardware: HardwareInfo) -> None:
    """Tune PyTorch CPU thread count so inference utilizes cores without starving FastAPI."""
    try:
        import torch

        if hardware.backend == "cpu":
            # Avoid excessive OpenMP synchronization on hybrid CPUs while maximizing throughput.
            target_threads = max(2, min(8, hardware.cpu_threads))
            torch.set_num_threads(target_threads)
    except Exception:
        pass


def detect_hardware() -> HardwareInfo:
    """Detect NVIDIA CUDA, AMD ROCm, OpenVINO/ONNX, and CPU capabilities."""
    cpu_threads = os.cpu_count() or 1
    cpu_name = _read_cpu_model()
    ram_total_mb, ram_avail_mb = _read_meminfo_mb()
    ort_caps = probe_onnx_runtime()
    onnx_providers: list[str] = list(ort_caps["onnx_providers"])
    openvino_available = bool(ort_caps["openvino_available"])
    simd_flags: list[str] = list(ort_caps["simd_flags"])

    try:
        import torch

        if torch.cuda.is_available():
            is_rocm = bool(getattr(torch.version, "hip", None))
            backend: Literal["cuda", "rocm"] = "rocm" if is_rocm else "cuda"
            dev_idx = 0
            dev_name = str(torch.cuda.get_device_name(dev_idx))
            vram_free_mb: int | None = None
            vram_total_mb: int | None = None
            try:
                free_b, total_b = torch.cuda.mem_get_info(dev_idx)
                vram_free_mb = int(free_b // (1024 * 1024))
                vram_total_mb = int(total_b // (1024 * 1024))
            except Exception:
                props = torch.cuda.get_device_properties(dev_idx)
                vram_total_mb = int(getattr(props, "total_memory", 0) // (1024 * 1024)) or None

            return HardwareInfo(
                backend=backend,
                torch_device=f"cuda:{dev_idx}",
                device_name=dev_name,
                vram_total_mb=vram_total_mb,
                vram_free_mb=vram_free_mb,
                system_ram_total_mb=ram_total_mb,
                system_ram_available_mb=ram_avail_mb,
                cpu_threads=cpu_threads,
                hardware_accel_detected=True,
                note=None,
                onnx_providers=onnx_providers,
                openvino_available=openvino_available,
                simd_flags=simd_flags,
            )
    except Exception:
        pass

    gpu_note = _probe_unaccelerated_gpu_note()
    if gpu_note is None and openvino_available:
        simd_desc = "/".join(simd_flags[:3]).upper() if simd_flags else "CPU"
        gpu_note = f"ONNX Runtime + Intel OpenVINO ({simd_desc}) activos para IA rápida en CPU."

    return HardwareInfo(
        backend="cpu",
        torch_device="cpu",
        device_name=cpu_name,
        vram_total_mb=None,
        vram_free_mb=None,
        system_ram_total_mb=ram_total_mb,
        system_ram_available_mb=ram_avail_mb,
        cpu_threads=cpu_threads,
        hardware_accel_detected=False,
        note=gpu_note,
        onnx_providers=onnx_providers,
        openvino_available=openvino_available,
        simd_flags=simd_flags,
    )
