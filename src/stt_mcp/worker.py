"""Persistent CUDA inference worker entry point."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, BinaryIO, ClassVar, final

import torch

from stt_mcp.aligner import WordAligner
from stt_mcp.aligner_assets import AlignerAssetError, aligner_directory
from stt_mcp.model import GraniteTranscriber, ModelContractError
from stt_mcp.runtime_policy import MODEL_ID, MODEL_REVISION
from stt_mcp.worker_protocol import (
    AlignmentRequest,
    ErrorEvent,
    InitializeCommand,
    ReadyEvent,
    ResultEvent,
    ShutdownCommand,
    ShutdownCompleteEvent,
    TranscribeCommand,
    WorkerCommand,
    WorkerErrorCode,
    WorkerEvent,
    decode_command,
    encode_message,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from stt_mcp.contracts import TranscriptWord


@dataclass(frozen=True, slots=True)
class _TranscriptionFailure:
    code: WorkerErrorCode
    error: Exception
    worker_reusable: bool


@dataclass(frozen=True, slots=True)
class _ChunkOutput:
    text: str
    words: tuple[TranscriptWord, ...] = ()


@final
class _WorkerSession:
    """Mutable protocol state for one worker process."""

    __slots__: ClassVar[tuple[str, ...]] = (
        "_aligner",
        "_device",
        "_output_stream",
        "_transcriber",
    )

    _output_stream: BinaryIO
    _transcriber: GraniteTranscriber | None
    _aligner: WordAligner | None
    _device: str

    def __init__(self, output_stream: BinaryIO) -> None:
        self._output_stream = output_stream
        self._transcriber = None
        self._aligner = None
        self._device = "cuda"

    def run(self, input_stream: BinaryIO) -> None:
        for line in input_stream:
            if not self._dispatch(decode_command(line)):
                return

    def _dispatch(self, command: WorkerCommand) -> bool:
        """Handle one command and report whether the worker can accept another."""
        match command:
            case InitializeCommand():
                return self._initialize(command)
            case TranscribeCommand():
                return self._transcribe(command)
            case ShutdownCommand():
                self._emit(ShutdownCompleteEvent())
                return False

    def _initialize(self, command: InitializeCommand) -> bool:
        if command.model.model_id != MODEL_ID or command.model.revision != MODEL_REVISION:
            return self._reject_initialization("worker model identity is not pinned")
        try:
            self._transcriber = GraniteTranscriber.load(
                device=command.runtime.device,
            )
        except (OSError, RuntimeError, ValueError, ModelContractError) as error:
            return self._reject_initialization(str(error))
        self._device = command.runtime.device
        self._emit(ReadyEvent())
        return True

    def _reject_initialization(self, message: str) -> bool:
        self._emit(
            ErrorEvent(
                code=WorkerErrorCode.INITIALIZATION_FAILED,
                message=message,
                worker_reusable=False,
            )
        )
        return False

    def _transcribe(self, command: TranscribeCommand) -> bool:
        transcriber = self._transcriber
        if transcriber is None:
            return self._reject_initialization("worker is not initialized")
        result = _guarded(lambda: _ChunkOutput(text=transcriber.transcribe(command.audio_path)))
        if isinstance(result, _ChunkOutput) and command.alignment is not None:
            result = self._aligned(result.text, command.alignment)
        if isinstance(result, _TranscriptionFailure):
            self._emit(
                ErrorEvent(
                    request_id=command.request_id,
                    chunk_index=command.chunk_index,
                    code=result.code,
                    message=str(result.error),
                    worker_reusable=result.worker_reusable,
                )
            )
            return result.worker_reusable
        self._emit(
            ResultEvent(
                request_id=command.request_id,
                chunk_index=command.chunk_index,
                text=result.text,
                words=result.words,
            )
        )
        return True

    def _aligned(
        self, text: str, request: AlignmentRequest
    ) -> _ChunkOutput | _TranscriptionFailure:
        def align() -> _ChunkOutput:
            words = self._loaded_aligner().align(
                audio_path=request.audio_path,
                start_seconds=request.start_seconds,
                end_seconds=request.end_seconds,
                text=text,
            )
            return _ChunkOutput(text=text, words=words)

        return _guarded(align)

    def _loaded_aligner(self) -> WordAligner:
        if self._aligner is None:
            self._aligner = WordAligner.load(directory=aligner_directory(), device=self._device)
        return self._aligner

    def _emit(self, event: WorkerEvent) -> None:
        _ = self._output_stream.write(encode_message(event))
        self._output_stream.flush()


def run_worker(input_stream: BinaryIO, output_stream: BinaryIO) -> None:
    """Run one worker protocol session over binary streams."""
    _WorkerSession(output_stream).run(input_stream)


def _guarded(operation: Callable[[], _ChunkOutput]) -> _ChunkOutput | _TranscriptionFailure:
    try:
        return operation()
    except AlignerAssetError as error:
        return _TranscriptionFailure(
            code=WorkerErrorCode.ALIGNMENT_UNAVAILABLE,
            error=error,
            worker_reusable=True,
        )
    except torch.OutOfMemoryError as error:
        return _TranscriptionFailure(
            code=WorkerErrorCode.CUDA_OUT_OF_MEMORY,
            error=error,
            worker_reusable=False,
        )
    except ModelContractError as error:
        return _TranscriptionFailure(
            code=WorkerErrorCode.INVALID_AUDIO,
            error=error,
            worker_reusable=True,
        )
    except RuntimeError as error:
        return _TranscriptionFailure(
            code=WorkerErrorCode.INFERENCE_FAILED,
            error=error,
            worker_reusable=False,
        )


def main() -> None:
    """Read commands from stdin and emit protocol events on stdout."""
    run_worker(sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    main()
