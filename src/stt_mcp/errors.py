"""Base type for anticipated failures.

The MCP server and CLI show these messages to the caller; every other exception is treated as a
crash. Subclasses must stay mutable: Python assigns `__traceback__` while an exception leaves a
context manager, and a frozen dataclass rejects that assignment and masks the original failure.
"""


class SttMcpError(Exception):
    """Failure whose message tells the caller what went wrong and how to fix it."""
