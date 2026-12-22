from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, final
from uuid import uuid4

import pytest
from anyio.lowlevel import checkpoint
from mcp.client import Client
from pydantic import BaseModel
from typer.testing import CliRunner

import stt_mcp.cli as cli_module
import stt_mcp.server as server_module
from stt_mcp.backend import AudioChunk, Backend, ParakeetDevice
from stt_mcp.configuration import ParakeetSettings
from stt_mcp.contracts import (
    ArtifactFormat,
    TimingQuality,
    TranscriptJsonPayload,
    TranscriptWord,
)
from stt_mcp.job_contracts import CompletedJob, TranscriptionJobStatus
from stt_mcp.media import NormalizedChunk
from stt_mcp.parakeet import ParakeetEngine
from stt_mcp.server import mcp
from stt_mcp.service import TranscriptionRequest, TranscriptionService
from stt_mcp.supervisor import WorkerSupervisor
from stt_mcp.word_engine import (
    AlignmentWindow,
    WordTimestampEngine,
    WordTimestampsUnsupportedError,
    WordTranscription,
)
from stt_mcp.worker_protocol import (
    AlignmentRequest,
    ResultEvent,
    TranscribeCommand,
    decode_command,
    decode_event,
    encode_message,
)

if TYPE_CHECKING:
    from stt_mcp.worker_protocol import WorkerCommand

REFERENCE_MEDIA_PATH = Path(__file__).parent.parent / "assets" / "test-audio.mp3"


class JobEnvelope(BaseModel):
    result: TranscriptionJobStatus


class JobResponse(BaseModel):
    structured_content: JobEnvelope


@final
class WordEngine:
    """Fake aligning engine: one word per chunk, placed one second into the chunk window."""

    def __init__(self) -> None:
        self.windows: list[AlignmentWindow] = []
        self.plain_calls = 0
        self.started = False

    @property
    def backend(self) -> Backend:
        return Backend.GRANITE

    async def start(self) -> None:
        self.started = True

    async def transcribe(self, chunk: AudioChunk) -> str:
        self.plain_calls += 1
        return f"chunk {chunk.index}"

    async def transcribe_words(
        self, chunk: AudioChunk, window: AlignmentWindow
    ) -> WordTranscription:
        assert window.audio_path.is_file()
        self.windows.append(window)
        start = window.start_seconds + 1.0
        word = TranscriptWord(text=f"w{chunk.index}", start_seconds=start, end_seconds=start + 0.4)
        return WordTranscription(text=word.text, words=(word,))

    async def aclose(self) -> None:
        return


@final
class PlainEngine:
    def __init__(self) -> None:
        self.started = False

    @property
    def backend(self) -> Backend:
        return Backend.PARAKEET

    async def start(self) -> None:
        self.started = True

    async def transcribe(self, chunk: AudioChunk) -> str:
        return str(chunk.index)

    async def aclose(self) -> None:
        return


def test_only_granite_supervisor_exposes_word_capability(tmp_path: Path) -> None:
    supervisor = WorkerSupervisor()
    parakeet = ParakeetEngine(
        ParakeetSettings(
            executable=tmp_path / "p.exe", model=tmp_path / "m", device=ParakeetDevice.CPU
        )
    )

    assert isinstance(supervisor, WordTimestampEngine)
    assert not isinstance(parakeet, WordTimestampEngine)


@pytest.mark.anyio
async def test_service_rejects_word_timestamps_before_starting_plain_engine(tmp_path: Path) -> None:
    engine = PlainEngine()
    request = TranscriptionRequest(
        source_path=REFERENCE_MEDIA_PATH,
        output_directory=tmp_path,
        formats=(ArtifactFormat.JSON,),
        word_timestamps=True,
    )

    with pytest.raises(WordTimestampsUnsupportedError, match="parakeet backend"):
        _ = await TranscriptionService(engine).transcribe(request)

    assert engine.started is False


@pytest.mark.anyio
async def test_service_aligns_every_chunk_against_full_source_audio(tmp_path: Path) -> None:
    # Given
    engine = WordEngine()
    request = TranscriptionRequest(
        source_path=REFERENCE_MEDIA_PATH,
        output_directory=tmp_path,
        formats=(ArtifactFormat.SRT,),
        word_timestamps=True,
    )

    # When
    result = await TranscriptionService(engine).transcribe(request)

    # Then
    document = result.document
    assert document.timing_quality is TimingQuality.WORD
    assert engine.plain_calls == 0
    assert [(w.start_seconds, w.end_seconds) for w in engine.windows] == [
        (segment.start_seconds, segment.end_seconds) for segment in document.segments
    ]
    assert len({window.audio_path for window in engine.windows}) == 1
    second = document.segments[1]
    assert second.words[0].start_seconds == pytest.approx(second.start_seconds + 1.0, abs=0.001)
    srt = (tmp_path / "test-audio.srt").read_text(encoding="utf-8")
    assert "00:00:01,000 --> 00:00:01,400" in srt


def test_cli_word_timestamps_flag_is_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    engines: list[WordEngine] = []

    def make_engine() -> WordEngine:
        engines.append(WordEngine())
        return engines[-1]

    monkeypatch.setattr(cli_module, "create_configured_engine", make_engine)
    base = ["transcribe", str(REFERENCE_MEDIA_PATH), "--output", str(tmp_path), "--format", "json"]

    # When
    plain = CliRunner().invoke(cli_module.app, base)
    plain_json = TranscriptJsonPayload.model_validate_json(
        (tmp_path / "test-audio.json").read_bytes()
    )
    aligned = CliRunner().invoke(cli_module.app, [*base, "--word-timestamps"])
    aligned_json = TranscriptJsonPayload.model_validate_json(
        (tmp_path / "test-audio.json").read_bytes()
    )

    # Then
    assert plain.exit_code == 0, plain.output
    assert aligned.exit_code == 0, aligned.output
    assert plain_json.timing_quality is TimingQuality.COARSE_SOURCE_WINDOW
    assert plain_json.segments[0].words == ()
    assert engines[0].windows == []
    assert aligned_json.timing_quality is TimingQuality.WORD
    assert aligned_json.segments[0].words[0].text == "w0"
    assert engines[1].plain_calls == 0


@pytest.mark.anyio
async def test_mcp_start_transcription_forwards_word_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = WordEngine()
    monkeypatch.setattr(server_module, "create_configured_engine", lambda: engine)
    job_id = str(uuid4())
    arguments = {
        "job_id": job_id,
        "source_path": str(REFERENCE_MEDIA_PATH),
        "output_directory": str(tmp_path),
        "formats": ["json"],
        "word_timestamps": True,
    }

    async with Client(mcp, raise_exceptions=True) as session:
        accepted = await session.call_tool("start_transcription", arguments)
        while True:
            response = await session.call_tool("get_transcription_status", {"job_id": job_id})
            status = JobResponse.model_validate_json(
                response.model_dump_json()
            ).structured_content.result
            if status.status not in {"queued", "running"}:
                break
            await checkpoint()

    assert accepted.is_error is False
    assert isinstance(status, CompletedJob)
    assert status.result.document.timing_quality is TimingQuality.WORD
    assert engine.windows


@pytest.mark.anyio
async def test_supervisor_sends_alignment_window_and_returns_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    supervisor = WorkerSupervisor()
    commands: list[WorkerCommand] = []
    word = TranscriptWord(text="hello", start_seconds=181.0, end_seconds=181.4)

    async def fake_ensure_started(_supervisor: WorkerSupervisor) -> None:
        return

    async def fake_send(_supervisor: WorkerSupervisor, command: WorkerCommand) -> None:
        commands.append(command)

    async def fake_receive(_supervisor: WorkerSupervisor) -> ResultEvent:
        command = commands[-1]
        assert isinstance(command, TranscribeCommand)
        return ResultEvent(
            request_id=command.request_id,
            chunk_index=command.chunk_index,
            text="hello",
            words=(word,),
        )

    monkeypatch.setattr(WorkerSupervisor, "_ensure_started", fake_ensure_started)
    monkeypatch.setattr(WorkerSupervisor, "_send", fake_send)
    monkeypatch.setattr(WorkerSupervisor, "_receive", fake_receive)
    chunk = NormalizedChunk(
        index=6, path=tmp_path / "c.wav", start_seconds=180.0, end_seconds=210.0
    )
    window = AlignmentWindow(
        audio_path=tmp_path / "full.wav", start_seconds=180.0, end_seconds=210.0
    )

    result = await supervisor.transcribe_words(chunk, window)

    sent = commands[-1]
    assert isinstance(sent, TranscribeCommand)
    assert sent.alignment == AlignmentRequest(
        audio_path=tmp_path / "full.wav", start_seconds=180.0, end_seconds=210.0
    )
    assert result == WordTranscription(text="hello", words=(word,))


def test_protocol_round_trips_alignment_and_words_and_accepts_legacy_results() -> None:
    command = TranscribeCommand(
        request_id=uuid4(),
        chunk_index=1,
        audio_path=Path("D:/a/chunk.wav"),
        alignment=AlignmentRequest(
            audio_path=Path("D:/a/full.wav"), start_seconds=30, end_seconds=60
        ),
    )
    event = ResultEvent(
        request_id=command.request_id,
        chunk_index=1,
        text="hi",
        words=(TranscriptWord(text="hi", start_seconds=31.0, end_seconds=31.2),),
    )
    legacy = (
        b'{"protocol":"stt-worker","version":1,"type":"result",'
        b'"request_id":"550e8400-e29b-41d4-a716-446655440000","chunk_index":0,"text":"x"}\n'
    )

    assert decode_command(encode_message(command)) == command
    assert decode_event(encode_message(event)) == event
    legacy_event = decode_event(legacy)
    assert isinstance(legacy_event, ResultEvent)
    assert legacy_event.words == ()
