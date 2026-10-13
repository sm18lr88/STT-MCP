from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING
from uuid import UUID

from stt_mcp.aligner import WordAligner
from stt_mcp.aligner_assets import AlignerAssetError
from stt_mcp.contracts import TranscriptWord
from stt_mcp.model import MODEL_ID, MODEL_REVISION, GraniteTranscriber
from stt_mcp.runtime_policy import AttentionImplementation
from stt_mcp.worker import run_worker
from stt_mcp.worker_protocol import (
    AlignmentRequest,
    ErrorEvent,
    InitializeCommand,
    ModelSpec,
    ResultEvent,
    RuntimeSpec,
    ShutdownCommand,
    TranscribeCommand,
    WorkerErrorCode,
    WorkerEvent,
    decode_event,
    encode_message,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

INITIALIZE_COMMAND = InitializeCommand(
    model=ModelSpec(model_id=MODEL_ID, revision=MODEL_REVISION),
    runtime=RuntimeSpec(device="cuda", attention=AttentionImplementation.SDPA),
)


def _command(tmp_path: Path, index: int, *, aligned: bool) -> TranscribeCommand:
    alignment = AlignmentRequest(
        audio_path=tmp_path / "full.wav",
        start_seconds=30.0 * index,
        end_seconds=30.0 * (index + 1),
    )
    return TranscribeCommand(
        request_id=UUID("550e8400-e29b-41d4-a716-446655440000"),
        chunk_index=index,
        audio_path=tmp_path / f"chunk-{index}.wav",
        alignment=alignment if aligned else None,
    )


def _run(monkeypatch: pytest.MonkeyPatch, commands: list[TranscribeCommand]) -> list[WorkerEvent]:
    transcriber = object.__new__(GraniteTranscriber)

    def fake_load(*, device: str, attention: AttentionImplementation) -> GraniteTranscriber:
        _ = (device, attention)
        return transcriber

    def fake_transcribe(_transcriber: GraniteTranscriber, audio_path: Path) -> str:
        return f"hello {audio_path.stem}"

    monkeypatch.setattr(GraniteTranscriber, "load", staticmethod(fake_load))
    monkeypatch.setattr(GraniteTranscriber, "transcribe", fake_transcribe)
    payload = encode_message(INITIALIZE_COMMAND)
    for command in commands:
        payload += encode_message(command)
    output = BytesIO()
    run_worker(BytesIO(payload + encode_message(ShutdownCommand())), output)
    return [decode_event(line) for line in output.getvalue().splitlines(keepends=True)]


def test_worker_loads_aligner_once_and_returns_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    aligner = object.__new__(WordAligner)
    loads: list[str] = []

    def fake_load(*, directory: Path, device: str) -> WordAligner:
        _ = directory
        loads.append(device)
        return aligner

    def fake_align(
        _aligner: WordAligner,
        *,
        audio_path: Path,
        start_seconds: float,
        end_seconds: float,
        text: str,
    ) -> tuple[TranscriptWord, ...]:
        assert audio_path == tmp_path / "full.wav"
        assert end_seconds - start_seconds == 30.0
        return tuple(
            TranscriptWord(
                text=token, start_seconds=start_seconds + i, end_seconds=start_seconds + i + 0.5
            )
            for i, token in enumerate(text.split())
        )

    monkeypatch.setattr(WordAligner, "load", staticmethod(fake_load))
    monkeypatch.setattr(WordAligner, "align", fake_align)

    # When
    events = _run(
        monkeypatch, [_command(tmp_path, 0, aligned=True), _command(tmp_path, 1, aligned=True)]
    )

    # Then
    results = [event for event in events if isinstance(event, ResultEvent)]
    assert loads == ["cuda"]
    assert [word.text for word in results[1].words] == ["hello", "chunk-1"]
    assert results[1].words[0].start_seconds == 30.0


def test_worker_skips_aligner_when_not_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_load(*, directory: Path, device: str) -> WordAligner:
        message = f"aligner must not load: {directory} {device}"
        raise AssertionError(message)

    monkeypatch.setattr(WordAligner, "load", staticmethod(forbidden_load))

    events = _run(monkeypatch, [_command(tmp_path, 0, aligned=False)])

    assert isinstance(events[1], ResultEvent)
    assert events[1].words == ()


def test_worker_reports_missing_aligner_weights_as_reusable_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_load(*, directory: Path, device: str) -> WordAligner:
        _ = device
        raise AlignerAssetError(path=directory, detail="are missing")

    monkeypatch.setattr(WordAligner, "load", staticmethod(missing_load))

    events = _run(monkeypatch, [_command(tmp_path, 0, aligned=True)])

    error = events[1]
    assert isinstance(error, ErrorEvent)
    assert error.code is WorkerErrorCode.ALIGNMENT_UNAVAILABLE
    assert error.worker_reusable is True
    assert "stt-mcp setup aligner" in error.message
    assert len(events) == 3
