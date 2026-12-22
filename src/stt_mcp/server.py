"""MCP stdio server for local transcription."""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID  # noqa: TC003 - MCPServer resolves tool annotations at runtime

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from stt_mcp.contracts import ArtifactFormat
from stt_mcp.engine_factory import create_configured_engine
from stt_mcp.errors import SttMcpError
from stt_mcp.job_contracts import TranscriptionJobStatus, TranscriptionPhase
from stt_mcp.jobs import TranscriptionJobManager
from stt_mcp.service import (
    ProgressReporter,
    TranscriptionRequest,
    TranscriptionResult,
    TranscriptionService,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator


@asynccontextmanager
async def _lifespan(
    _: MCPServer[TranscriptionJobManager],
) -> AsyncGenerator[TranscriptionJobManager]:
    engine = create_configured_engine()
    async with anyio.create_task_group() as task_group:
        jobs = TranscriptionJobManager(TranscriptionService(engine), task_group)
        try:
            yield jobs
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await jobs.aclose()
                finally:
                    await engine.aclose()


mcp = MCPServer[TranscriptionJobManager](
    "STT-MCP",
    instructions=(
        "Transcribe local audio or video files with the configured speech backend. Use "
        "start_transcription and get_transcription_status for recordings longer than a few minutes."
    ),
    version=version("stt-mcp"),
    lifespan=_lifespan,
)


@mcp.tool(structured_output=True)
async def transcribe(
    source_path: str,
    ctx: Context[TranscriptionJobManager],
    output_directory: str | None = None,
    formats: list[ArtifactFormat] | None = None,
    *,
    word_timestamps: bool = False,
) -> TranscriptionResult:
    """Transcribe local media and return the transcript plus published artifact paths.

    Set word_timestamps to add forced-aligned word timings (Granite backend only).
    """
    request = await _request(
        source_path, output_directory, formats, word_timestamps=word_timestamps
    )
    with _visible_errors():
        return await _jobs(ctx).transcribe(request, _progress_reporter(ctx))


@mcp.tool(structured_output=True)
async def start_transcription(  # noqa: PLR0913 - MCP tool parameters are the public schema
    job_id: UUID,
    source_path: str,
    ctx: Context[TranscriptionJobManager],
    output_directory: str | None = None,
    formats: list[ArtifactFormat] | None = None,
    *,
    word_timestamps: bool = False,
) -> TranscriptionJobStatus:
    """Start a process-lifetime transcription job and return immediately.

    Set word_timestamps to add forced-aligned word timings (Granite backend only).
    """
    request = await _request(
        source_path, output_directory, formats, word_timestamps=word_timestamps
    )
    with _visible_errors():
        return _jobs(ctx).start(job_id, request)


@mcp.tool(structured_output=True)
async def get_transcription_status(
    job_id: UUID,
    ctx: Context[TranscriptionJobManager],
) -> TranscriptionJobStatus:
    """Return current progress, result, or terminal error for a job."""
    with _visible_errors():
        return _jobs(ctx).status(job_id)


@mcp.tool(structured_output=True)
async def cancel_transcription(
    job_id: UUID,
    ctx: Context[TranscriptionJobManager],
) -> TranscriptionJobStatus:
    """Request cancellation and return without waiting for cleanup."""
    with _visible_errors():
        return _jobs(ctx).cancel(job_id)


def _jobs(ctx: Context[TranscriptionJobManager]) -> TranscriptionJobManager:
    return ctx.request_context.lifespan_context


@contextmanager
def _visible_errors() -> Generator[None]:
    """Keep anticipated failure messages; the SDK hides the text of every other exception."""
    try:
        yield
    except SttMcpError as error:
        raise ToolError(str(error)) from error


def _progress_reporter(ctx: Context[TranscriptionJobManager]) -> ProgressReporter:
    """Report finished chunks so clients that extend timeouts on progress keep waiting."""

    async def report(
        phase: str, completed_chunks: int, total_chunks: int | None, message: str, /
    ) -> None:
        if phase == TranscriptionPhase.TRANSCRIBING and completed_chunks:
            await ctx.report_progress(completed_chunks, total_chunks, message)

    return report


async def _request(
    source_path: str,
    output_directory: str | None,
    formats: list[ArtifactFormat] | None,
    *,
    word_timestamps: bool,
) -> TranscriptionRequest:
    source = await _resolve_path(source_path)
    return TranscriptionRequest(
        source_path=source,
        output_directory=(
            source.parent if output_directory is None else await _resolve_path(output_directory)
        ),
        formats=tuple(ArtifactFormat) if formats is None else tuple(formats),
        word_timestamps=word_timestamps,
    )


async def _resolve_path(raw_path: str) -> Path:
    expanded = await anyio.Path(raw_path).expanduser()
    return Path(await expanded.resolve())


def main() -> None:
    """Run the MCP server over stdio."""
    mcp.run()


if __name__ == "__main__":
    main()
