"""Global CUDA memory preflight for safe model startup."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Final, override

import pynvml

from stt_mcp.errors import SttMcpError
from stt_mcp.runtime_policy import GIBIBYTE, MINIMUM_FREE_VRAM_BYTES

CUDA_DEVICE_INDEX: Final = 0


@dataclass(eq=False)
class CudaCapacityError(SttMcpError):
    """Raised when another workload leaves too little memory for model startup."""

    free_bytes: int

    @override
    def __str__(self) -> str:
        available_gib = self.free_bytes / GIBIBYTE
        required_gib = MINIMUM_FREE_VRAM_BYTES / GIBIBYTE
        return (
            f"CUDA device 0 has {available_gib:.1f} GiB free; STT-MCP enforces an "
            f"{required_gib:.1f} GiB startup safety floor. Pause other GPU workloads and try again."
        )


@dataclass(eq=False)
class CudaInspectionError(SttMcpError):
    """Raised when NVML cannot inspect the required CUDA device."""

    detail: str

    @override
    def __str__(self) -> str:
        return f"could not inspect CUDA device 0 with NVML: {self.detail}"


@dataclass(eq=False)
class CudaDeviceSelectionError(SttMcpError):
    """Raised when CUDA and NVML device identities cannot be matched safely."""

    device_count: int
    visible_devices: str | None

    @override
    def __str__(self) -> str:
        return (
            "STT-MCP currently requires exactly one NVIDIA GPU and no "
            f"CUDA_VISIBLE_DEVICES override; found device_count={self.device_count}, "
            f"CUDA_VISIBLE_DEVICES={self.visible_devices!r}"
        )


def require_unambiguous_cuda_device(*, device_count: int, visible_devices: str | None) -> None:
    """Require one physical GPU whose CUDA and NVML index are both zero."""
    if device_count != 1 or visible_devices not in (None, "0"):
        raise CudaDeviceSelectionError(
            device_count=device_count,
            visible_devices=visible_devices,
        )


def require_cuda_capacity(free_bytes: int) -> None:
    """Reject model startup when global free memory is below the observed safe floor."""
    if free_bytes < MINIMUM_FREE_VRAM_BYTES:
        raise CudaCapacityError(free_bytes=free_bytes)


def ensure_cuda_capacity() -> None:
    """Require exactly one CUDA device with sufficient model-startup headroom."""
    require_cuda_capacity(_free_cuda_bytes())


def _free_cuda_bytes() -> int:
    """Read global device memory through NVML rather than a process-local allocator."""
    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        require_unambiguous_cuda_device(
            device_count=pynvml.nvmlDeviceGetCount(),
            visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
        handle = pynvml.nvmlDeviceGetHandleByIndex(CUDA_DEVICE_INDEX)
        return pynvml.nvmlDeviceGetMemoryInfo(handle).free
    except pynvml.NVMLError as error:
        raise CudaInspectionError(detail=str(error)) from error
    finally:
        if initialized:
            pynvml.nvmlShutdown()
