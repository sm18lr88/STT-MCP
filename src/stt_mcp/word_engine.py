"""Optional speech-engine capability for forced-aligned word timestamps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, override, runtime_checkable

from stt_mcp.errors import SttMcpError

if TYPE_CHECKING:
    from pathlib import Path

    from stt_mcp.backend import AudioChunk, Backend
    from stt_mcp.contracts import TranscriptWord


@dataclass(eq=False)
class WordTimestampsUnsupportedError(SttMcpError):
    """Raised when word timestamps are requested from a backend that cannot align."""

    backend: Backend

    @override
    def __str__(self) -> str:
        return (
            f"word timestamps are not supported by the {self.backend.value} backend; "
            "configure the Granite backend or omit word timestamps"
        )


@dataclass(frozen=True, slots=True)
class AlignmentWindow:
    """Chunk bounds on the source clock within the full normalized WAV; aligners pad them."""

    audio_path: Path
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True, slots=True)
class WordTranscription:
    """Chunk text plus one forced-aligned word per whitespace token."""

    text: str
    words: tuple[TranscriptWord, ...]


@runtime_checkable
class WordTimestampEngine(Protocol):
    """Engines that can return forced-aligned word timings alongside chunk text."""

    async def transcribe_words(
        self, chunk: AudioChunk, window: AlignmentWindow
    ) -> WordTranscription:
        """Transcribe one chunk and align its words inside the padded source window."""
        ...
