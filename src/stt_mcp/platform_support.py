"""Host conventions shared by configuration, client registration, and child processes."""

import os
import sys
from pathlib import Path
from typing import Final

# subprocess.CREATE_NO_WINDOW exists only on Windows; without it a GUI host flashes a console.
HIDDEN_WINDOW_FLAGS: Final = 0x08000000 if sys.platform == "win32" else 0


def absolute_environment_path(name: str) -> Path | None:
    """Return an environment path, ignoring unset, empty, and relative values."""
    candidate = Path(os.environ.get(name, ""))
    return candidate if candidate.is_absolute() else None


def user_directory(*, xdg_variable: str, posix_fallback: Path) -> Path:
    """Return STT-MCP's per-user directory: LOCALAPPDATA on Windows, an XDG base elsewhere."""
    if sys.platform == "win32":
        root = absolute_environment_path("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    else:
        root = absolute_environment_path(xdg_variable) or Path.home() / posix_fallback
    return root / "stt-mcp"
