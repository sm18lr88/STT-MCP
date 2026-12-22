from __future__ import annotations

import shutil
import subprocess
import wave
from itertools import pairwise
from typing import TYPE_CHECKING

import pytest

from stt_mcp.media import MediaToolError, normalize_media

if TYPE_CHECKING:
    from pathlib import Path

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="FFmpeg is not installed"
)


def _ffmpeg(*arguments: str) -> None:
    _ = subprocess.run(("ffmpeg", "-v", "error", *arguments), check=True)  # noqa: S603, S607


def _tone(seconds: int) -> tuple[str, ...]:
    return ("-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}")


@requires_ffmpeg
@pytest.mark.anyio
async def test_normalize_media_cuts_contiguous_16khz_mono_chunks(tmp_path: Path) -> None:
    source = tmp_path / "source tone.mp4"
    _ffmpeg(*_tone(65), "-ac", "2", "-ar", "44100", "-c:a", "aac", str(source))

    audio = await normalize_media(source_path=source, output_directory=tmp_path / "chunks")

    chunks = audio.chunks
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
    assert chunks[0].start_seconds == 0.0
    assert all(left.end_seconds == right.start_seconds for left, right in pairwise(chunks))
    assert all(chunk.end_seconds - chunk.start_seconds <= 30.0 for chunk in chunks)
    assert chunks[-1].end_seconds == pytest.approx(65.0, abs=0.1)
    frames = b""
    for item in chunks:
        with wave.open(str(item.path), "rb") as chunk:
            assert (chunk.getframerate(), chunk.getnchannels()) == (16_000, 1)
            frames += chunk.readframes(chunk.getnframes())
    with wave.open(str(audio.path), "rb") as whole:
        assert frames == whole.readframes(whole.getnframes())


@requires_ffmpeg
@pytest.mark.anyio
async def test_normalize_media_cuts_at_the_pause_before_the_limit(tmp_path: Path) -> None:
    source = tmp_path / "paused.wav"
    speech = "aevalsrc='if(between(t,28,28.5),0,0.3*sin(2764*t))':d=40"
    _ffmpeg("-f", "lavfi", "-i", speech, str(source))

    audio = await normalize_media(source_path=source, output_directory=tmp_path / "chunks")

    assert len(audio.chunks) == 2
    assert 28.0 < audio.chunks[0].end_seconds < 28.5


@requires_ffmpeg
@pytest.mark.anyio
async def test_normalize_media_accepts_audio_shorter_than_video(tmp_path: Path) -> None:
    source = tmp_path / "short-audio.mp4"
    video = ("-f", "lavfi", "-i", "color=c=black:s=64x64:r=5:d=61")
    _ffmpeg(*video, *_tone(55), "-c:v", "mpeg4", "-c:a", "aac", str(source))

    audio = await normalize_media(source_path=source, output_directory=tmp_path / "chunks")

    assert len(audio.chunks) == 2
    assert audio.chunks[-1].end_seconds == pytest.approx(55.0, abs=0.1)


@requires_ffmpeg
@pytest.mark.anyio
async def test_normalize_media_accepts_recordings_without_a_stored_duration(tmp_path: Path) -> None:
    source = tmp_path / "live.webm"
    _ffmpeg(*_tone(2), "-c:a", "libopus", "-f", "webm", "-live", "1", str(source))

    audio = await normalize_media(source_path=source, output_directory=tmp_path / "chunks")

    assert audio.chunks[0].end_seconds == pytest.approx(2.0, abs=0.1)


@requires_ffmpeg
@pytest.mark.anyio
async def test_normalize_media_rejects_damaged_audio(tmp_path: Path) -> None:
    source = tmp_path / "damaged.mp3"
    _ffmpeg(*_tone(5), str(source))
    content = bytearray(source.read_bytes())
    middle = len(content) // 2
    content[middle : middle + 2_000] = b"\xff" * 2_000
    _ = source.write_bytes(content)

    with pytest.raises(MediaToolError, match=r"damaged\.mp3"):
        _ = await normalize_media(source_path=source, output_directory=tmp_path / "chunks")


@pytest.mark.anyio
async def test_normalize_media_explains_missing_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "speech.wav"
    source.touch()

    async def missing(*_arguments: object, **_options: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr("stt_mcp.media.anyio.run_process", missing)

    with pytest.raises(MediaToolError, match="ffmpeg is not on PATH"):
        _ = await normalize_media(source_path=source, output_directory=tmp_path / "chunks")
