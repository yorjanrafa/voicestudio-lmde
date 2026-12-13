"""Shared ONNX Runtime + Intel OpenVINO Execution Provider helper & CPU SIMD probe."""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any, Literal

_PROBE_LOCK = threading.Lock()
_CACHED_PROBE: dict[str, Any] | None = None


def _read_cpu_simd_flags() -> list[str]:
    flags: list[str] = []
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("flags") and ":" in line:
                raw = set(line.split(":", 1)[1].strip().split())
                for cand in ("avx2", "fma", "avx_vnni", "avx512f", "avx512_vnni"):
                    if cand in raw:
                        flags.append(cand)
                break
    except OSError:
        pass
    return flags


def _has_opencl_gpu_driver() -> bool:
    if not Path("/dev/dri/renderD128").exists():
        return False
    vendors_dir = Path("/etc/OpenCL/vendors")
    if not vendors_dir.is_dir():
        return False
    return any(p.suffix == ".icd" for p in vendors_dir.iterdir())


def probe_onnx_runtime() -> dict[str, Any]:
    """Return available ORT providers, OpenVINO availability, and host SIMD flags."""
    global _CACHED_PROBE
    with _PROBE_LOCK:
        if _CACHED_PROBE is not None:
            return _CACHED_PROBE

        providers: list[str] = []
        openvino_available = False
        try:
            import onnxruntime as ort

            providers = list(ort.get_available_providers())
            openvino_available = "OpenVINOExecutionProvider" in providers
        except Exception:
            providers = []
            openvino_available = False

        _CACHED_PROBE = {
            "onnx_providers": providers,
            "openvino_available": openvino_available,
            "opencl_gpu_ready": _has_opencl_gpu_driver(),
            "simd_flags": _read_cpu_simd_flags(),
        }
        return _CACHED_PROBE


def create_ort_session(
    model_path: str | Path,
    mode: Literal["cpu_low_overhead", "openvino_heavy"] = "cpu_low_overhead",
    intra_threads: int | None = None,
):
    """Create a tuned ONNX Runtime InferenceSession with safe OpenVINO/CPU fallback.

    - `cpu_low_overhead`: uses `CPUExecutionProvider` directly for tight per-frame recurrent loops
      (Silero VAD, ConvSTFT streaming) where per-hop OpenVINO bridge dispatch adds latency.
    - `openvino_heavy`: prefers `OpenVINOExecutionProvider` (iGPU if OpenCL ICD present else CPU)
      for multi-second Conv/Transformer blocks (e.g. MossFormer2).
    """
    import onnxruntime as ort

    caps = probe_onnx_runtime()
    avail = set(caps["onnx_providers"])

    sess_opts = ort.SessionOptions()
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    cpu_count = os.cpu_count() or 4
    if intra_threads is None:
        intra_threads = 2 if mode == "cpu_low_overhead" else max(2, min(8, cpu_count))
    sess_opts.intra_op_num_threads = int(max(1, intra_threads))
    sess_opts.inter_op_num_threads = 1

    providers: list[Any] = []
    if mode == "openvino_heavy" and "OpenVINOExecutionProvider" in avail:
        dev_type = "GPU" if caps["opencl_gpu_ready"] else "CPU"
        providers.append(("OpenVINOExecutionProvider", {"device_type": dev_type}))
    if "CPUExecutionProvider" in avail:
        providers.append("CPUExecutionProvider")
    if not providers and avail:
        providers = list(avail)

    try:
        return ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
    except Exception:
        return ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
