from __future__ import annotations

import hashlib
import wave
from typing import TYPE_CHECKING

import pytest
import torch
from typer.testing import CliRunner

import stt_mcp.setup_cli as setup_cli_module
from stt_mcp.aligner import WordAligner
from stt_mcp.aligner_assets import (
    ALIGNER_DIRECTORY_ENVIRONMENT_VARIABLE,
    ALIGNER_MODEL_FILENAME,
    AlignerAssetError,
    aligner_directory,
    download_aligner_asset,
    verify_aligner_asset,
)
from stt_mcp.cli import app

if TYPE_CHECKING:
    from pathlib import Path

LABELS = {"-": 0, "|": 1, "H": 2, "I": 3}
FRAMES = 50


class PeakedModel:
    """Fake CTC model: blank everywhere except H at frames 10-12 and I at 13-15."""

    def __call__(self, waveforms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert waveforms.shape[0] == 1
        logits = torch.full((1, FRAMES, len(LABELS)), -10.0)
        logits[0, :, 0] = 10.0
        logits[0, 10:13, 0] = -10.0
        logits[0, 10:13, 2] = 10.0
        logits[0, 13:16, 0] = -10.0
        logits[0, 13:16, 3] = 10.0
        return logits, None


def _write_silence(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16_000)
        audio.writeframes(b"\x00\x00" * int(seconds * 16_000))
    return path


# torchaudio 2.9.1 (pinned) warns that forced_align is deprecated; behavior is what we test.
@pytest.mark.filterwarnings("ignore:torchaudio\\.functional.*deprecated:UserWarning")
def test_aligner_maps_forced_alignment_frames_to_absolute_word_times(tmp_path: Path) -> None:
    # Given: a 1 s file, so the padded window is clipped to [0, 1] s at 0.02 s per frame.
    audio = _write_silence(tmp_path / "source.wav", 1.0)
    aligner = WordAligner(model=PeakedModel(), dictionary=LABELS, device="cpu")

    # When
    words = aligner.align(audio_path=audio, start_seconds=0.0, end_seconds=1.0, text="hi 42")

    # Then
    assert [word.text for word in words] == ["hi", "42"]
    assert (words[0].start_seconds, words[0].end_seconds) == (0.2, 0.32)
    assert words[1].start_seconds == 0.32
    assert words[1].end_seconds == pytest.approx(0.82)


def test_aligner_returns_no_words_for_empty_text(tmp_path: Path) -> None:
    aligner = WordAligner(model=PeakedModel(), dictionary=LABELS, device="cpu")

    assert (
        aligner.align(audio_path=tmp_path / "x.wav", start_seconds=0, end_seconds=1, text="") == ()
    )


def test_aligner_load_fails_closed_when_weights_are_missing(tmp_path: Path) -> None:
    with pytest.raises(AlignerAssetError, match="are missing"):
        _ = WordAligner.load(directory=tmp_path, device="cpu")


def test_verify_rejects_checksum_mismatch(tmp_path: Path) -> None:
    _ = (tmp_path / ALIGNER_MODEL_FILENAME).write_bytes(b"tampered")

    with pytest.raises(AlignerAssetError, match="SHA-256") as raised:
        _ = verify_aligner_asset(tmp_path)

    assert "stt-mcp setup aligner" in str(raised.value)


def test_download_publishes_only_verified_weights(tmp_path: Path) -> None:
    # Given
    source = tmp_path / "upstream.pth"
    _ = source.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    destination = tmp_path / "aligner"

    # When
    path = download_aligner_asset(destination, url=source.as_uri(), expected_sha256=digest)

    # Then
    assert verify_aligner_asset(destination, expected_sha256=digest) == path
    assert tuple(destination.glob("*.staging")) == ()


def test_download_rejects_mismatch_without_leaving_files(tmp_path: Path) -> None:
    source = tmp_path / "upstream.pth"
    _ = source.write_bytes(b"weights")
    destination = tmp_path / "aligner"

    with pytest.raises(AlignerAssetError, match="download failed"):
        _ = download_aligner_asset(destination, url=source.as_uri(), expected_sha256="0" * 64)

    assert tuple(destination.iterdir()) == ()


def test_aligner_directory_honors_environment_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ALIGNER_DIRECTORY_ENVIRONMENT_VARIABLE, str(tmp_path))

    assert aligner_directory() == tmp_path


def test_setup_aligner_downloads_only_when_verification_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    downloads: list[Path] = []

    def fake_download(directory: Path) -> Path:
        downloads.append(directory)
        return directory / ALIGNER_MODEL_FILENAME

    monkeypatch.setattr(setup_cli_module, "download_aligner_asset", fake_download)

    # When
    result = CliRunner().invoke(app, ["setup", "aligner", "--directory", str(tmp_path)])

    # Then
    assert result.exit_code == 0, result.output
    assert downloads == [tmp_path]
    assert result.stdout.strip() == str(tmp_path / ALIGNER_MODEL_FILENAME)
