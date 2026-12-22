"""Failures raised while owning the persistent Granite worker."""

from dataclasses import dataclass
from typing import Final, override

import anyio

from stt_mcp.errors import SttMcpError
from stt_mcp.worker_protocol import WorkerProtocolError

WORKER_COMMUNICATION_EXCEPTIONS: Final[tuple[type[Exception], ...]] = (
    anyio.BrokenResourceError,
    anyio.ClosedResourceError,
    ConnectionResetError,
    WorkerProtocolError,
)


@dataclass(eq=False)
class WorkerFailureError(SttMcpError):
    """Raised when the worker cannot satisfy a request."""

    detail: str

    @override
    def __str__(self) -> str:
        return self.detail
