"""Pinned word-aligner weights: location, checksum verification, and explicit download."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override
from uuid import uuid4

if TYPE_CHECKING:
    from http.client import HTTPResponse

ALIGNER_MODEL_FILENAME: Final = "wav2vec2_fairseq_base_ls960_asr_ls960.pth"
ALIGNER_MODEL_URL: Final = (
    f"https://download.pytorch.org/torchaudio/models/{ALIGNER_MODEL_FILENAME}"
)
ALIGNER_MODEL_SHA256: Final = "488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d"
ALIGNER_DIRECTORY_ENVIRONMENT_VARIABLE: Final = "STT_MCP_ALIGNER_DIR"
SETUP_HINT: Final = "run `uv run stt-mcp setup aligner` to download and verify it"


@dataclass(frozen=True, slots=True)
class AlignerAssetError(Exception):
    """Raised when the pinned aligner weights are missing or fail verification."""

    path: Path
    detail: str

    @override
    def __str__(self) -> str:
        return f"Word aligner weights {self.detail}: {self.path}; {SETUP_HINT}"


def default_aligner_directory() -> Path:
    """Return the per-user directory that holds the pinned aligner weights."""
    if sys.platform == "win32":
        root = _absolute_environment_path(
            "LOCALAPPDATA",
            fallback=Path.home() / "AppData" / "Local",
        )
    else:
        root = _absolute_environment_path(
            "XDG_DATA_HOME",
            fallback=Path.home() / ".local" / "share",
        )
    return root / "stt-mcp" / "aligner"


def aligner_directory() -> Path:
    """Return the environment override or the default aligner directory."""
    configured = os.environ.get(ALIGNER_DIRECTORY_ENVIRONMENT_VARIABLE)
    return Path(configured) if configured else default_aligner_directory()


def verify_aligner_asset(directory: Path, *, expected_sha256: str = ALIGNER_MODEL_SHA256) -> Path:
    """Return the verified weights path or fail closed without downloading."""
    path = directory / ALIGNER_MODEL_FILENAME
    if not path.is_file():
        raise AlignerAssetError(path=path, detail="are missing")
    if _sha256(path) != expected_sha256:
        raise AlignerAssetError(path=path, detail="failed SHA-256 verification")
    return path


def download_aligner_asset(
    directory: Path,
    *,
    url: str = ALIGNER_MODEL_URL,
    expected_sha256: str = ALIGNER_MODEL_SHA256,
) -> Path:
    """Download the pinned weights during explicit setup and publish them only if verified."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ALIGNER_MODEL_FILENAME
    staging = directory / f".{ALIGNER_MODEL_FILENAME}.{uuid4().hex}.staging"
    try:
        with (
            cast(
                "HTTPResponse",
                urllib.request.urlopen(url),  # noqa: S310 - pinned URL, checksum verified
            ) as response,
            staging.open("wb") as output,
        ):
            shutil.copyfileobj(response, output)
        if _sha256(staging) != expected_sha256:
            raise AlignerAssetError(path=staging, detail="download failed SHA-256 verification")
        _ = staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return path


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _absolute_environment_path(name: str, *, fallback: Path) -> Path:
    configured = os.environ.get(name)
    if not configured:
        return fallback
    candidate = Path(configured)
    return candidate if candidate.is_absolute() else fallback
