"""Persistent CUDA inference worker entry point."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import singledispatchmethod
from typing import TYPE_CHECKING, BinaryIO, ClassVar, final

import torch

from stt_mcp.aligner import WordAligner
from stt_mcp.aligner_assets import AlignerAssetError, aligner_directory
from stt_mcp.model import MODEL_ID, MODEL_REVISION, GraniteTranscriber, ModelContractError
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
    WorkerProtocolError,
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

    @singledispatchmethod
    def _dispatch(self, command: WorkerCommand) -> bool:
        raise WorkerProtocolError(detail=f"unsupported command type: {type(command).__name__}")

    @_dispatch.register
    def dispatch_initialize(self, command: InitializeCommand) -> bool:
        return self._initialize(command)

    @_dispatch.register
    def dispatch_transcribe(self, command: TranscribeCommand) -> bool:
        return self._transcribe(command)

    @_dispatch.register
    def dispatch_shutdown(self, _command: ShutdownCommand) -> bool:
        self._emit(ShutdownCompleteEvent())
        return False

    def _initialize(self, command: InitializeCommand) -> bool:
        if command.model.model_id != MODEL_ID or command.model.revision != MODEL_REVISION:
            self._emit(
                ErrorEvent(
                    code=WorkerErrorCode.INITIALIZATION_FAILED,
                    message="worker model identity is not pinned",
                    worker_reusable=False,
                )
            )
            return False
        try:
            self._transcriber = GraniteTranscriber.load(
                device=command.runtime.device,
                attention=command.runtime.attention,
            )
        except (OSError, RuntimeError, ValueError, ModelContractError) as error:
            self._emit(
                ErrorEvent(
                    code=WorkerErrorCode.INITIALIZATION_FAILED,
                    message=str(error),
                    worker_reusable=False,
                )
            )
            return False
        self._device = command.runtime.device
        self._emit(
            ReadyEvent(
                worker_pid=os.getpid(),
                model=command.model,
                runtime=command.runtime,
            )
        )
        return True

    def _transcribe(self, command: TranscribeCommand) -> bool:
        transcriber = self._transcriber
        if transcriber is None:
            self._emit(
                ErrorEvent(
                    request_id=command.request_id,
                    chunk_index=command.chunk_index,
                    code=WorkerErrorCode.INITIALIZATION_FAILED,
                    message="worker is not initialized",
                    worker_reusable=False,
                )
            )
            return False
        result = _guarded(lambda: _ChunkOutput(text=transcriber.transcribe(command.audio_path)))
        if isinstance(result, _ChunkOutput) and command.alignment is not None:
            result = self._aligned(result.text, command.alignment)
        return self._emit_transcription_result(result, command)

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

    @singledispatchmethod
    def _emit_transcription_result(
        self,
        result: _ChunkOutput | _TranscriptionFailure,
        _command: TranscribeCommand,
    ) -> bool:
        detail = f"unsupported transcription result: {type(result).__name__}"
        raise WorkerProtocolError(detail=detail)

    @_emit_transcription_result.register
    def emit_output(self, output: _ChunkOutput, command: TranscribeCommand) -> bool:
        self._emit(
            ResultEvent(
                request_id=command.request_id,
                chunk_index=command.chunk_index,
                text=output.text,
                words=output.words,
            )
        )
        return True

    @_emit_transcription_result.register
    def emit_transcription_failure(
        self,
        failure: _TranscriptionFailure,
        command: TranscribeCommand,
    ) -> bool:
        self._emit_failure(command, failure)
        return failure.worker_reusable

    def _emit_failure(
        self,
        command: TranscribeCommand,
        failure: _TranscriptionFailure,
    ) -> None:
        self._emit(
            ErrorEvent(
                request_id=command.request_id,
                chunk_index=command.chunk_index,
                code=failure.code,
                message=str(failure.error),
                worker_reusable=failure.worker_reusable,
            )
        )

    def _emit(self, event: ReadyEvent | ResultEvent | ErrorEvent | ShutdownCompleteEvent) -> None:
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
