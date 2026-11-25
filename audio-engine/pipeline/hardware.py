"""Runtime hardware detection (NVIDIA CUDA, AMD ROCm, CPU + RAM/VRAM telemetry)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Literal

from pydantic import BaseModel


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
    """Detect NVIDIA CUDA, AMD ROCm, or CPU capabilities and available memory."""
    cpu_threads = os.cpu_count() or 1
    cpu_name = _read_cpu_model()
    ram_total_mb, ram_avail_mb = _read_meminfo_mb()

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
            )
    except Exception:
        pass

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
        note=_probe_unaccelerated_gpu_note(),
    )
