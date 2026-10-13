"""Shared transcription application service."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar, Protocol, final

import anyio
from pydantic import BaseModel, ConfigDict

from stt_mcp.artifacts import publish_artifacts
from stt_mcp.backend import SpeechEngine, TranscriptionBusyError
from stt_mcp.contracts import (
    ArtifactFormat,
    ArtifactRecord,
    TimingQuality,
    TranscriptDocument,
    TranscriptSegment,
)
from stt_mcp.media import NormalizedChunk, normalize_full_audio, normalize_media
from stt_mcp.word_engine import (
    AlignmentWindow,
    WordTimestampEngine,
    WordTimestampsUnsupportedError,
)
from stt_mcp.word_timing import monotonic_segments


@dataclass(frozen=True, slots=True)
class TranscriptionRequest:
    """Canonical inputs for one transcription operation."""

    source_path: Path
    output_directory: Path
    formats: tuple[ArtifactFormat, ...]
    word_timestamps: bool = False


class ProgressReporter(Protocol):
    """Receive durable transcription progress snapshots."""

    async def __call__(
        self,
        phase: str,
        completed_chunks: int,
        total_chunks: int | None,
        message: str,
        /,
    ) -> None:
        """Store one progress update."""
        ...


class TranscriptionResult(BaseModel):
    """Complete transcription response shared by CLI and MCP."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    document: TranscriptDocument
    artifacts: tuple[ArtifactRecord, ...]


@final
class TranscriptionService:
    """Orchestrate media normalization, inference, and artifact publication."""

    def __init__(self, engine: SpeechEngine) -> None:
        self._engine = engine
        self._request_lock = anyio.Lock()

    async def transcribe(
        self,
        request: TranscriptionRequest,
        progress: ProgressReporter | None = None,
    ) -> TranscriptionResult:
        """Transcribe one media file and publish all requested artifacts."""
        try:
            self._request_lock.acquire_nowait()
        except anyio.WouldBlock:
            raise TranscriptionBusyError from None
        try:
            return await self._transcribe_owned(
                request=request,
                progress=progress,
            )
        finally:
            self._request_lock.release()

    async def _transcribe_owned(
        self,
        request: TranscriptionRequest,
        progress: ProgressReporter | None,
    ) -> TranscriptionResult:
        word_engine = self._word_engine(request)
        await _report(progress, "starting_engine", 0, None, "Starting speech engine")
        await self._engine.start()
        await _report(progress, "normalizing", 0, None, "Normalizing source media")
        with TemporaryDirectory(prefix="stt-mcp-") as temporary_directory:
            workspace = Path(temporary_directory)
            chunks = await normalize_media(
                source_path=request.source_path,
                output_directory=workspace,
            )
            alignment_audio = (
                await normalize_full_audio(
                    source_path=request.source_path,
                    output_path=workspace / "alignment-source.wav",
                )
                if word_engine is not None
                else None
            )
            segment_list: list[TranscriptSegment] = []
            await _report(progress, "transcribing", 0, len(chunks), "Transcribing audio chunks")
            for chunk in chunks:
                segment_list.append(await self._segment(chunk, word_engine, alignment_audio))
                await _report(
                    progress,
                    "transcribing",
                    chunk.index + 1,
                    len(chunks),
                    "Transcribing audio chunks",
                )
        document = TranscriptDocument(
            source_path=request.source_path,
            backend=self._engine.backend,
            duration_seconds=chunks[-1].end_seconds,
            timing_quality=(
                TimingQuality.COARSE_SOURCE_WINDOW if word_engine is None else TimingQuality.WORD
            ),
            segments=(
                tuple(segment_list) if word_engine is None else monotonic_segments(segment_list)
            ),
        )
        await _report(
            progress,
            "publishing",
            len(chunks),
            len(chunks),
            "Publishing transcript artifacts",
        )
        artifacts = publish_artifacts(
            document=document,
            formats=request.formats,
            output_directory=request.output_directory,
        )
        return TranscriptionResult(document=document, artifacts=artifacts)

    def _word_engine(self, request: TranscriptionRequest) -> WordTimestampEngine | None:
        if not request.word_timestamps:
            return None
        if isinstance(self._engine, WordTimestampEngine):
            return self._engine
        raise WordTimestampsUnsupportedError(backend=self._engine.backend)

    async def _segment(
        self,
        chunk: NormalizedChunk,
        word_engine: WordTimestampEngine | None,
        alignment_audio: Path | None,
    ) -> TranscriptSegment:
        if word_engine is None or alignment_audio is None:
            return TranscriptSegment(
                index=chunk.index,
                start_seconds=chunk.start_seconds,
                end_seconds=chunk.end_seconds,
                text=await self._engine.transcribe(chunk),
            )
        window = AlignmentWindow(
            audio_path=alignment_audio,
            start_seconds=chunk.start_seconds,
            end_seconds=chunk.end_seconds,
        )
        transcription = await word_engine.transcribe_words(chunk, window)
        return TranscriptSegment(
            index=chunk.index,
            start_seconds=chunk.start_seconds,
            end_seconds=chunk.end_seconds,
            text=transcription.text,
            words=transcription.words,
        )


async def _report(
    progress: ProgressReporter | None,
    phase: str,
    completed_chunks: int,
    total_chunks: int | None,
    message: str,
) -> None:
    if progress is not None:
        await progress(phase, completed_chunks, total_chunks, message)
