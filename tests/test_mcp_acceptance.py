from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import final, override
from uuid import uuid4

import anyio
import pytest
from anyio.lowlevel import checkpoint
from mcp.client import Client
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel

import stt_mcp.server as server_module
from stt_mcp.backend import AudioChunk, Backend
from stt_mcp.job_contracts import TranscriptionJobStatus
from stt_mcp.server import mcp
from stt_mcp.service import TranscriptionResult

REFERENCE_MEDIA_PATH = Path(__file__).parent.parent / "assets" / "test-audio.mp3"
REFERENCE_MEDIA_SHA256 = "dfb6ef4cc9ad03ba54e24026ab734a56bf7e3251751e634e88f6f384402bff45"


class JobEnvelope(BaseModel):
    result: TranscriptionJobStatus


class JobResponse(BaseModel):
    structured_content: JobEnvelope


class TranscriptionResponse(BaseModel):
    structured_content: TranscriptionResult


class ControlledEngine:
    mode: str
    entered: anyio.Event
    cleanup_entered: anyio.Event
    cleanup_release: anyio.Event

    def __init__(self) -> None:
        self.mode = "complete"
        self.entered = anyio.Event()
        self.cleanup_entered = anyio.Event()
        self.cleanup_release = anyio.Event()

    @property
    def backend(self) -> Backend:
        return Backend.GRANITE

    async def start(self) -> None:
        return

    async def transcribe(self, chunk: AudioChunk) -> str:
        self.entered.set()
        if self.mode == "fail":
            msg = "controlled inference failure"
            raise RuntimeError(msg)
        if self.mode == "block":
            try:
                await anyio.sleep_forever()
            except anyio.get_cancelled_exc_class():
                self.cleanup_entered.set()
                with anyio.CancelScope(shield=True):
                    await self.cleanup_release.wait()
                raise
        return f"controlled chunk {chunk.index + 1}"

    async def aclose(self) -> None:
        return


@final
class ClosingEngine(ControlledEngine):
    def __init__(self) -> None:
        super().__init__()
        self.mode = "block"
        self.closed = anyio.Event()

    @override
    async def aclose(self) -> None:
        self.closed.set()


def job_status(response: CallToolResult) -> TranscriptionJobStatus:
    assert response.is_error is False
    return JobResponse.model_validate_json(response.model_dump_json()).structured_content.result


async def poll_terminal(session: Client, job_id: str) -> TranscriptionJobStatus:
    while True:
        status = job_status(await session.call_tool("get_transcription_status", {"job_id": job_id}))
        if status.status in {"completed", "failed", "cancelled"}:
            return status
        await checkpoint()


def test_reference_media_matches_pinned_checksum() -> None:
    """Keep the checked-in acceptance media stable and reproducible."""
    # Given
    assert REFERENCE_MEDIA_PATH.is_file()

    # When
    with REFERENCE_MEDIA_PATH.open("rb") as media:
        digest = hashlib.file_digest(media, "sha256").hexdigest()

    # Then
    assert digest == REFERENCE_MEDIA_SHA256


def configured_media_path() -> Path:
    configured = os.environ.get("STT_MCP_TEST_MEDIA")
    if configured is None:
        pytest.skip("set STT_MCP_TEST_MEDIA to run the configured backend acceptance test")
    assert configured is not None
    source = Path(configured).expanduser().resolve()
    if not source.is_file():
        pytest.fail(f"STT_MCP_TEST_MEDIA is not a readable file: {source}")
    return source


@pytest.mark.anyio
async def test_mcp_schema_uses_supported_json_schema_formats() -> None:
    # Given / When
    async with Client(
        mcp,
        raise_exceptions=True,
    ) as session:
        result = await session.list_tools()

    tool = next(item for item in result.tools if item.name == "transcribe")
    schema = json.dumps(
        {"input": tool.input_schema, "output": tool.output_schema},
        sort_keys=True,
    )

    # Then
    assert '"format": "path"' not in schema


@pytest.mark.anyio
async def test_mcp_lists_durable_transcription_job_tools() -> None:
    # Given / When
    async with Client(
        mcp,
        raise_exceptions=True,
    ) as session:
        result = await session.list_tools()

    # Then
    names = {tool.name for tool in result.tools}
    assert {
        "start_transcription",
        "get_transcription_status",
        "cancel_transcription",
    } <= names


@pytest.mark.anyio
async def test_mcp_durable_job_round_trip_and_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    engine = ControlledEngine()
    monkeypatch.setattr(server_module, "create_configured_engine", lambda: engine)
    job_id = str(uuid4())
    arguments = {
        "job_id": job_id,
        "source_path": str(REFERENCE_MEDIA_PATH),
        "output_directory": str(tmp_path),
        "formats": ["txt"],
    }

    async with Client(mcp, raise_exceptions=True) as session:
        # When
        accepted = await session.call_tool("start_transcription", arguments)
        repeated = await session.call_tool("start_transcription", arguments)
        completed = await poll_terminal(session, job_id)
        conflict = await session.call_tool(
            "start_transcription",
            arguments | {"source_path": str(tmp_path / "other.mp3")},
        )

    # Then
    assert job_status(accepted).status == "queued"
    assert repeated.is_error is False
    assert completed.status == "completed"
    assert (tmp_path / "test-audio.txt").is_file()
    assert conflict.is_error is True
    conflict_content = conflict.content[0]
    assert isinstance(conflict_content, TextContent)
    assert "different inputs" in conflict_content.text


@pytest.mark.anyio
async def test_mcp_retains_failure_and_finishes_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    engine = ControlledEngine()
    monkeypatch.setattr(server_module, "create_configured_engine", lambda: engine)

    async with Client(mcp, raise_exceptions=True) as session:
        engine.mode = "fail"
        failed_id = str(uuid4())
        failed_arguments = {
            "job_id": failed_id,
            "source_path": str(REFERENCE_MEDIA_PATH),
            "output_directory": str(tmp_path),
            "formats": ["txt"],
        }
        _ = await session.call_tool("start_transcription", failed_arguments)
        failed = await poll_terminal(session, failed_id)

        engine.mode = "block"
        engine.entered = anyio.Event()
        cancelled_id = str(uuid4())
        _ = await session.call_tool(
            "start_transcription",
            failed_arguments | {"job_id": cancelled_id},
        )
        await engine.entered.wait()
        cancelling = await session.call_tool(
            "cancel_transcription",
            {"job_id": cancelled_id},
        )
        await engine.cleanup_entered.wait()
        engine.cleanup_release.set()
        cancelled = await poll_terminal(session, cancelled_id)

    # Then
    assert failed.status == "failed"
    assert failed.error.message == "controlled inference failure"
    assert job_status(cancelling).status == "cancelling"
    assert cancelled.status == "cancelled"


@pytest.mark.anyio
async def test_mcp_shows_anticipated_failures_to_the_model() -> None:
    async with Client(mcp, raise_exceptions=True) as session:
        response = await session.call_tool("get_transcription_status", {"job_id": str(uuid4())})

    assert response.is_error is True
    content = response.content[0]
    assert isinstance(content, TextContent)
    assert "transcription job not found" in content.text


@pytest.mark.anyio
async def test_mcp_transcribe_reports_progress_for_every_chunk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server_module, "create_configured_engine", ControlledEngine)
    updates: list[tuple[float, float | None]] = []

    async def record(progress: float, total: float | None, message: str | None) -> None:
        assert message == "Transcribing audio chunks"
        updates.append((progress, total))

    async with Client(mcp, raise_exceptions=True) as session:
        response = await session.call_tool(
            "transcribe",
            {
                "source_path": str(REFERENCE_MEDIA_PATH),
                "output_directory": str(tmp_path),
                "formats": ["txt"],
            },
            progress_callback=record,
        )

    assert response.is_error is False
    assert len(updates) > 1
    assert updates == [(index, len(updates)) for index in range(1, len(updates) + 1)]


@pytest.mark.anyio
async def test_mcp_lifespan_parent_cancellation_closes_active_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    engine = ClosingEngine()
    monkeypatch.setattr(server_module, "create_configured_engine", lambda: engine)
    arguments = {
        "job_id": str(uuid4()),
        "source_path": str(REFERENCE_MEDIA_PATH),
        "output_directory": str(tmp_path),
        "formats": ["txt"],
    }

    # When
    async with anyio.create_task_group() as tasks:

        async def use_server() -> None:
            async with Client(
                mcp,
                raise_exceptions=True,
            ) as session:
                _ = await session.call_tool("start_transcription", arguments)
                await engine.entered.wait()
                engine.cleanup_release.set()
                tasks.cancel_scope.cancel()

        _ = tasks.start_soon(use_server)

    # Then
    assert engine.closed.is_set()


@pytest.mark.anyio
async def test_mcp_transcribes_configured_media(tmp_path: Path) -> None:
    # Given
    source = configured_media_path()
    arguments: dict[str, str | list[str]] = {
        "source_path": str(source),
        "output_directory": str(tmp_path),
        "formats": ["srt", "vtt"],
    }

    # When
    async with Client(
        mcp,
        raise_exceptions=True,
    ) as session:
        result = await session.call_tool("transcribe", arguments)

    # Then
    assert result.is_error is False
    transcription = TranscriptionResponse.model_validate_json(
        result.model_dump_json()
    ).structured_content
    assert transcription.document.backend in {Backend.GRANITE, Backend.PARAKEET}
    assert (tmp_path / f"{source.stem}.srt").is_file()
    assert (tmp_path / f"{source.stem}.vtt").is_file()
