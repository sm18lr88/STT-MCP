"""Granite's pinned model identity and CUDA host policy, importable without Torch or NVML."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, override

from stt_mcp.errors import SttMcpError

MODEL_ID: Final = "ibm-granite/granite-speech-4.1-2b-nar"
MODEL_REVISION: Final = "2a43cb08122f9ec35ecfa12f67dc7d8a242dae6d"
GIBIBYTE: Final = 1024**3
MINIMUM_FREE_VRAM_BYTES: Final = 8 * GIBIBYTE
SUPPORTED_PLATFORMS: Final = frozenset({"win32", "linux"})
SUPPORTED_MACHINES: Final = frozenset({"amd64", "x86_64"})


@dataclass(eq=False)
class UnsupportedRuntimeError(SttMcpError):
    """Raised when Granite cannot run on the current host."""

    platform: str
    machine: str

    @override
    def __str__(self) -> str:
        return f"unsupported Granite runtime: platform={self.platform}, machine={self.machine}"


def supports_granite(*, platform: str, machine: str) -> bool:
    """Report whether Granite has a CUDA runtime for this host."""
    return platform in SUPPORTED_PLATFORMS and machine.casefold() in SUPPORTED_MACHINES


def require_granite_host(*, platform: str, machine: str) -> None:
    """Reject hosts without a Granite CUDA runtime."""
    if not supports_granite(platform=platform, machine=machine):
        raise UnsupportedRuntimeError(platform=platform, machine=machine)
