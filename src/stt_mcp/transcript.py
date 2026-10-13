"""Source-window planning and transcript rendering."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from stt_mcp.contracts import (
    ArtifactFormat,
    TimingQuality,
    TranscriptDocument,
    TranscriptJsonPayload,
    TranscriptSegment,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

WINDOW_SECONDS: Final = 30.0
TIMING_NOTES: Final[Mapping[TimingQuality, str]] = MappingProxyType(
    {
        TimingQuality.COARSE_SOURCE_WINDOW: (
            "Timing is coarse source-window timing, not word- or sentence-level timing."
        ),
        TimingQuality.WORD: "Timing comes from forced word alignment of the source audio.",
    }
)


@dataclass(frozen=True, slots=True)
class SourceWindow:
    """A coarse source-time interval sent to the speech model."""

    index: int
    start_seconds: float
    end_seconds: float


def plan_source_windows(*, duration_seconds: float) -> tuple[SourceWindow, ...]:
    """Split media duration into fixed 30-second source windows."""
    count = math.ceil(duration_seconds / WINDOW_SECONDS)
    return tuple(
        SourceWindow(
            index=index,
            start_seconds=index * WINDOW_SECONDS,
            end_seconds=min((index + 1) * WINDOW_SECONDS, duration_seconds),
        )
        for index in range(count)
    )


def render_transcript(document: TranscriptDocument, artifact_format: ArtifactFormat) -> str:
    """Render one transcript artifact without publishing it."""
    return TRANSCRIPT_RENDERERS[artifact_format](document)


def _render_text(document: TranscriptDocument) -> str:
    return f"{document.text}\n"


def _render_json(document: TranscriptDocument) -> str:
    payload = TranscriptJsonPayload(
        source_path=document.source_path,
        backend=document.backend,
        duration_seconds=document.duration_seconds,
        timing_quality=document.timing_quality,
        segments=document.segments,
        text=document.text,
    )
    return f"{json.dumps(payload.model_dump(mode='json'), ensure_ascii=False, indent=2)}\n"


def _render_markdown(document: TranscriptDocument) -> str:
    lines = [
        f"# Transcript: {document.source_path.name}",
        "",
        f"> {TIMING_NOTES[document.timing_quality]}",
        "",
    ]
    for segment in document.segments:
        start_seconds, end_seconds = _cue_bounds(segment)
        lines.extend(
            (
                "## "
                + _format_timestamp(start_seconds, separator=".")
                + " - "
                + _format_timestamp(end_seconds, separator="."),
                "",
                segment.text.strip(),
                "",
            )
        )
    return "\n".join(lines).rstrip() + "\n"


def _render_srt(document: TranscriptDocument) -> str:
    cues = [
        "\n".join(
            (
                str(segment.index + 1),
                _format_cue_range(segment, separator=","),
                segment.text.strip(),
            )
        )
        for segment in document.segments
    ]
    return "\n\n".join(cues) + "\n"


def _render_vtt(document: TranscriptDocument) -> str:
    cues = [
        "\n".join(
            (
                _format_cue_range(segment, separator="."),
                segment.text.strip(),
            )
        )
        for segment in document.segments
    ]
    header = f"WEBVTT\n\nNOTE {VTT_TIMING_NOTES[document.timing_quality]}"
    body = "\n\n".join(cues)
    return f"{header}\n\n{body}\n"


TRANSCRIPT_RENDERERS: Final[Mapping[ArtifactFormat, Callable[[TranscriptDocument], str]]] = (
    MappingProxyType(
        {
            ArtifactFormat.TEXT: _render_text,
            ArtifactFormat.MARKDOWN: _render_markdown,
            ArtifactFormat.JSON: _render_json,
            ArtifactFormat.SRT: _render_srt,
            ArtifactFormat.VTT: _render_vtt,
        }
    )
)


VTT_TIMING_NOTES: Final[Mapping[TimingQuality, str]] = MappingProxyType(
    {
        TimingQuality.COARSE_SOURCE_WINDOW: (
            "Timing is coarse source-window timing, not word timing."
        ),
        TimingQuality.WORD: "Cue timing spans the first and last forced-aligned word.",
    }
)


def _cue_bounds(segment: TranscriptSegment) -> tuple[float, float]:
    if not segment.words:
        return segment.start_seconds, segment.end_seconds
    return segment.words[0].start_seconds, segment.words[-1].end_seconds


def _format_cue_range(segment: TranscriptSegment, *, separator: str) -> str:
    start_seconds, end_seconds = _cue_bounds(segment)
    return (
        _format_timestamp(start_seconds, separator=separator)
        + " --> "
        + _format_timestamp(end_seconds, separator=separator)
    )


def _format_timestamp(seconds: float, *, separator: str) -> str:
    total_milliseconds = round(seconds * 1000)
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02}{separator}{milliseconds:03}"
