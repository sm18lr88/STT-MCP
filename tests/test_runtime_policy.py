from __future__ import annotations

import pytest

from stt_mcp.runtime_policy import UnsupportedRuntimeError, require_granite_host


@pytest.mark.parametrize(("platform", "machine"), [("win32", "AMD64"), ("linux", "x86_64")])
def test_cuda_hosts_are_accepted(platform: str, machine: str) -> None:
    require_granite_host(platform=platform, machine=machine)


@pytest.mark.parametrize(("platform", "machine"), [("darwin", "x86_64"), ("linux", "arm64")])
def test_unsupported_hosts_are_rejected(platform: str, machine: str) -> None:
    with pytest.raises(UnsupportedRuntimeError, match=f"{platform}.*{machine}"):
        require_granite_host(platform=platform, machine=machine)
