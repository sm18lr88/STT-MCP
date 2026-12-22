"""Lazy ownership and cancellation of the persistent CUDA worker."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import suppress
from tempfile import TemporaryFile
from typing import IO, TYPE_CHECKING, ClassVar, Final, final
from uuid import uuid4

import anyio
from anyio.streams.buffered import BufferedByteReceiveStream

from stt_mcp.backend import Backend, TranscriptionBusyError
from stt_mcp.cuda_capacity import ensure_cuda_capacity
from stt_mcp.platform_support import HIDDEN_WINDOW_FLAGS
from stt_mcp.runtime_policy import MODEL_ID, MODEL_REVISION
from stt_mcp.word_engine import WordTranscription
from stt_mcp.worker_errors import WORKER_COMMUNICATION_EXCEPTIONS, WorkerFailureError
from stt_mcp.worker_protocol import (
    MAX_LINE_BYTES,
    AlignmentRequest,
    ErrorEvent,
    InitializeCommand,
    ModelSpec,
    ProtocolLineTooLargeError,
    ReadyEvent,
    ResultEvent,
    RuntimeSpec,
    ShutdownCommand,
    TranscribeCommand,
    WorkerCommand,
    WorkerEvent,
    decode_event,
    encode_message,
)
from stt_mcp.worker_state import OpenWorker, PendingRequest

if TYPE_CHECKING:
    from anyio.abc import Process

    from stt_mcp.backend import AudioChunk
    from stt_mcp.word_engine import AlignmentWindow

WORKER_COMMAND: Final = (sys.executable, "-m", "stt_mcp.worker")
STDERR_TAIL_BYTES: Final = 4096


@final
class WorkerSupervisor:
    """Stateful lazy supervisor for exactly one CUDA worker process."""

    __slots__: ClassVar[tuple[str, ...]] = (
        "_lock",
        "_process",
        "_reader",
        "_stderr",
    )

    _lock: anyio.Lock
    _process: Process | None
    _reader: BufferedByteReceiveStream | None
    _stderr: IO[bytes] | None

    def __init__(self) -> None:
        self._lock = anyio.Lock()
        self._process = None
        self._reader = None
        self._stderr = None

    @property
    def backend(self) -> Backend:
        """Return Granite for transcript provenance."""
        return Backend.GRANITE

    async def start(self) -> None:
        """Lazily initialize the worker before source preprocessing begins."""
        self._acquire()
        try:
            await self._ensure_started()
        except WORKER_COMMUNICATION_EXCEPTIONS as error:
            await self._invalidate()
            raise WorkerFailureError(detail=f"worker communication failed: {error}") from error
        finally:
            self._lock.release()

    async def transcribe(self, chunk: AudioChunk) -> str:
        """Transcribe one chunk or reject immediately when already occupied."""
        return (await self._transcribe_locked(chunk, None)).text

    async def transcribe_words(
        self, chunk: AudioChunk, window: AlignmentWindow
    ) -> WordTranscription:
        """Transcribe one chunk and force-align its words inside the source window."""
        alignment = AlignmentRequest(
            audio_path=window.audio_path,
            start_seconds=window.start_seconds,
            end_seconds=window.end_seconds,
        )
        result = await self._transcribe_locked(chunk, alignment)
        return WordTranscription(text=result.text, words=result.words)

    async def _transcribe_locked(
        self, chunk: AudioChunk, alignment: AlignmentRequest | None
    ) -> ResultEvent:
        self._acquire()
        try:
            return await self._transcribe_owned(chunk, alignment)
        except anyio.get_cancelled_exc_class():
            await self._invalidate()
            raise
        finally:
            self._lock.release()

    def _acquire(self) -> None:
        try:
            self._lock.acquire_nowait()
        except anyio.WouldBlock:
            raise TranscriptionBusyError from None

    async def _transcribe_owned(
        self, chunk: AudioChunk, alignment: AlignmentRequest | None
    ) -> ResultEvent:
        try:
            await self._ensure_started()
            pending = PendingRequest(request_id=uuid4(), chunk_index=chunk.index)
            await self._send(
                TranscribeCommand(
                    request_id=pending.request_id,
                    chunk_index=pending.chunk_index,
                    audio_path=chunk.path,
                    alignment=alignment,
                )
            )
            return await self._result_from_event(await self._receive(), pending)
        except WORKER_COMMUNICATION_EXCEPTIONS as error:
            await self._invalidate()
            raise WorkerFailureError(detail=f"worker communication failed: {error}") from error

    async def _result_from_event(self, event: WorkerEvent, pending: PendingRequest) -> ResultEvent:
        if isinstance(event, ErrorEvent):
            if not event.worker_reusable:
                await self._invalidate()
            raise WorkerFailureError(detail=event.message)
        if (
            isinstance(event, ResultEvent)
            and event.request_id == pending.request_id
            and event.chunk_index == pending.chunk_index
        ):
            return event
        await self._invalidate()
        raise WorkerFailureError(detail="worker returned an unexpected event")

    async def aclose(self) -> None:
        """Gracefully stop the owned worker, then release all process handles."""
        with anyio.CancelScope(shield=True):
            if self._process is None:
                return
            try:
                with (
                    suppress(*WORKER_COMMUNICATION_EXCEPTIONS, WorkerFailureError),
                    anyio.move_on_after(5, shield=True),
                ):
                    await self._send(ShutdownCommand())
                    _ = await self._receive()
            finally:
                await self._invalidate()

    async def _ensure_started(self) -> None:
        if self._process is not None:
            return
        ensure_cuda_capacity()
        opened = await self._open_process()
        self._process = opened.process
        self._reader = BufferedByteReceiveStream(opened.stdout)
        self._stderr = opened.stderr
        initialized = False
        try:
            await self._send(
                InitializeCommand(
                    model=ModelSpec(model_id=MODEL_ID, revision=MODEL_REVISION),
                    runtime=RuntimeSpec(device="cuda"),
                )
            )
            _confirm_started(await self._receive())
            initialized = True
        finally:
            if not initialized:
                await self._invalidate()

    async def _open_process(self) -> OpenWorker:
        environment = dict(os.environ)
        environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_VERBOSITY"] = "error"
        # A file, not a pipe: nobody reads stderr while the worker runs, and a full pipe blocks it.
        stderr = TemporaryFile()  # noqa: SIM115 - closed when the worker is invalidated
        try:
            process = await anyio.open_process(
                WORKER_COMMAND,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr,
                env=environment,
                creationflags=HIDDEN_WINDOW_FLAGS,
            )
        except BaseException:
            stderr.close()
            raise
        if process.stdout is None:
            process.kill()
            _ = await process.wait()
            stderr.close()
            raise WorkerFailureError(detail="worker stdout pipe was not created")
        return OpenWorker(process=process, stdout=process.stdout, stderr=stderr)

    async def _send(self, command: WorkerCommand) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise WorkerFailureError(detail="worker is not running")
        await process.stdin.send(encode_message(command))

    async def _receive(self) -> WorkerEvent:
        if self._reader is None:
            raise WorkerFailureError(detail="worker output is unavailable")
        try:
            line = await self._reader.receive_until(b"\n", MAX_LINE_BYTES)
        except anyio.IncompleteRead as error:
            detail = await self._closed_worker_detail()
            raise WorkerFailureError(detail=detail) from error
        except anyio.DelimiterNotFound as error:
            detail = f"worker protocol line exceeded {MAX_LINE_BYTES} bytes"
            raise ProtocolLineTooLargeError(detail=detail) from error
        return decode_event(line)

    async def _closed_worker_detail(self) -> str:
        process = self._process
        if process is None:
            return "worker stdout closed unexpectedly"
        try:
            returncode = await process.wait()
            message = _tail(self._stderr)
            suffix = f": {message}" if message else ""
            return f"worker exited with code {returncode}{suffix}"
        finally:
            await self._invalidate()

    async def _invalidate(self) -> None:
        process, stderr = self._process, self._stderr
        if process is None:
            return
        with anyio.CancelScope(shield=True):
            try:
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.kill()
                _ = await process.wait()
                await process.aclose()
            finally:
                if stderr is not None:
                    stderr.close()
                if self._process is process:
                    self._process = None
                    self._reader = None
                    self._stderr = None


def _confirm_started(event: WorkerEvent) -> None:
    if isinstance(event, ErrorEvent):
        raise WorkerFailureError(detail=event.message)
    if not isinstance(event, ReadyEvent):
        raise WorkerFailureError(detail="worker did not confirm initialization")


def _tail(stderr: IO[bytes] | None) -> str:
    if stderr is None:
        return ""
    size = stderr.seek(0, os.SEEK_END)
    _ = stderr.seek(max(0, size - STDERR_TAIL_BYTES))
    return stderr.read().decode("utf-8", errors="replace").strip()
