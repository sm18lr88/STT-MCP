"""Cancellable FFmpeg decoding into normalized WAV audio and chunks cut at pauses."""

from __future__ import annotations

import subprocess
import wave
from array import array
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, override

import anyio
import anyio.to_thread

from stt_mcp.errors import SttMcpError
from stt_mcp.platform_support import HIDDEN_WINDOW_FLAGS

if TYPE_CHECKING:
    from pathlib import Path

SAMPLE_RATE: Final = 16_000
SAMPLE_WIDTH: Final = 2
MAXIMUM_CHUNK_FRAMES: Final = 30 * SAMPLE_RATE
CUT_SEARCH_FRAMES: Final = 3 * SAMPLE_RATE
LOUDNESS_FRAMES: Final = SAMPLE_RATE // 100
PAUSE_BLOCKS: Final = 10
# FFmpeg 6.1 stops at damaged audio under -xerror but still exits 0, leaving a truncated file.
DECODE_FAILURE: Final = b"Error processing packet in decoder"


@dataclass(frozen=True, slots=True)
class NormalizedChunk:
    """One normalized WAV chunk and its position on the source clock."""

    index: int
    path: Path
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True, slots=True)
class NormalizedAudio:
    """The whole source as one WAV plus the consecutive chunks cut from it."""

    path: Path
    chunks: tuple[NormalizedChunk, ...]


@dataclass(eq=False)
class MediaToolError(SttMcpError):
    """Raised when FFmpeg cannot turn the source into speech audio."""

    source_path: Path
    detail: str

    @override
    def __str__(self) -> str:
        return f"could not read audio from {self.source_path}: {self.detail}"


async def normalize_media(*, source_path: Path, output_directory: Path) -> NormalizedAudio:
    """Decode the first audio stream to 16 kHz mono PCM and cut it into chunks of at most 30 s."""
    if not await anyio.Path(source_path).is_file():
        raise MediaToolError(source_path=source_path, detail="source file does not exist")
    await anyio.Path(output_directory).mkdir(parents=True, exist_ok=True)
    audio_path = output_directory / "source.wav"
    await _decode_pcm16_mono(source_path, audio_path)
    chunks = await anyio.to_thread.run_sync(_split_chunks, audio_path)
    if not chunks:
        raise MediaToolError(source_path=source_path, detail="the audio stream is empty")
    return NormalizedAudio(path=audio_path, chunks=chunks)


async def _decode_pcm16_mono(source_path: Path, audio_path: Path) -> None:
    try:
        completed = await anyio.run_process(
            (
                "ffmpeg",
                "-xerror",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(source_path),
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-c:a",
                "pcm_s16le",
                str(audio_path),
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            creationflags=HIDDEN_WINDOW_FLAGS,
        )
    except FileNotFoundError as error:
        raise MediaToolError(source_path=source_path, detail="ffmpeg is not on PATH") from error
    if completed.returncode != 0 or DECODE_FAILURE in completed.stderr:
        raise MediaToolError(
            source_path=source_path,
            detail=completed.stderr.decode("utf-8", errors="replace").strip(),
        )


def _split_chunks(audio_path: Path) -> tuple[NormalizedChunk, ...]:
    chunks: list[NormalizedChunk] = []
    with wave.open(str(audio_path), "rb") as source:
        total_frames = source.getnframes()
        first_frame = 0
        while first_frame < total_frames:
            source.setpos(first_frame)
            audio = source.readframes(MAXIMUM_CHUNK_FRAMES)
            if first_frame + MAXIMUM_CHUNK_FRAMES < total_frames:
                audio = audio[: _quietest_cut(audio) * SAMPLE_WIDTH]
            end_frame = first_frame + len(audio) // SAMPLE_WIDTH
            path = audio_path.with_name(f"chunk-{len(chunks):06d}.wav")
            with wave.open(str(path), "wb") as chunk:
                chunk.setparams(source.getparams())
                chunk.writeframes(audio)
            chunks.append(
                NormalizedChunk(
                    index=len(chunks),
                    path=path,
                    start_seconds=first_frame / SAMPLE_RATE,
                    end_seconds=end_frame / SAMPLE_RATE,
                )
            )
            first_frame = end_frame
    return tuple(chunks)


def _quietest_cut(audio: bytes) -> int:
    """Return the frame at the middle of the quietest 100 ms near the end of a full window.

    Granite can drop the last several words of a chunk that ends in the middle of a word.
    """
    samples = array("h", audio[-CUT_SEARCH_FRAMES * SAMPLE_WIDTH :])
    loudness = [
        sum(map(abs, samples[start : start + LOUDNESS_FRAMES]))
        for start in range(0, CUT_SEARCH_FRAMES, LOUDNESS_FRAMES)
    ]
    pause = min(
        range(len(loudness) - PAUSE_BLOCKS + 1),
        key=lambda block: sum(loudness[block : block + PAUSE_BLOCKS]),
    )
    search_start = MAXIMUM_CHUNK_FRAMES - CUT_SEARCH_FRAMES
    return search_start + (pause + PAUSE_BLOCKS // 2) * LOUDNESS_FRAMES
