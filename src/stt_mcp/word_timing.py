"""Torch-free post-processing that turns CTC character spans into word timings."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final

from stt_mcp.contracts import TranscriptSegment, TranscriptWord

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

ALIGNMENT_PAD_SECONDS: Final = 1.0
MAX_INTERPOLATED_TOKEN_SECONDS: Final = 0.5
BASE_WORD_SECONDS: Final = 0.3
SECONDS_PER_LETTER: Final = 0.08
MIN_WORD_SECONDS: Final = 0.001
WORD_SEPARATOR: Final = "|"
_NON_LABEL: Final = re.compile(r"[^A-Z']")

type Span = tuple[float, float]
type FrameSpan = tuple[int, int]


def label_characters(token: str) -> str:
    """Return the uppercase letters and apostrophes the acoustic model can align."""
    return _NON_LABEL.sub("", token.upper())


def build_targets(
    tokens: Sequence[str], dictionary: Mapping[str, int]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return target label ids with separators and the token index owning each id (-1 = gap)."""
    ids: list[int] = []
    owners: list[int] = []
    for index, token in enumerate(tokens):
        characters = label_characters(token)
        if not characters:
            continue
        if ids:
            ids.append(dictionary[WORD_SEPARATOR])
            owners.append(-1)
        ids.extend(dictionary[character] for character in characters)
        owners.extend([index] * len(characters))
    return tuple(ids), tuple(owners)


def token_spans(
    frame_spans: Sequence[FrameSpan],
    owners: Sequence[int],
    *,
    token_count: int,
    seconds_per_frame: float,
) -> list[Span | None]:
    """Merge per-character frame spans into window-relative token spans."""
    spans: list[Span | None] = [None] * token_count
    for (start_frame, end_frame), owner in zip(frame_spans, owners, strict=True):
        if owner < 0:
            continue
        previous = spans[owner]
        start = start_frame * seconds_per_frame if previous is None else previous[0]
        spans[owner] = (start, end_frame * seconds_per_frame)
    return spans


def cap_durations(spans: Sequence[Span | None], tokens: Sequence[str]) -> list[Span | None]:
    """Bound each word by its length, anchored on its end, against CTC smearing into silence."""
    capped: list[Span | None] = []
    for span, token in zip(spans, tokens, strict=True):
        if span is None:
            capped.append(None)
            continue
        limit = BASE_WORD_SECONDS + SECONDS_PER_LETTER * len(label_characters(token))
        capped.append((max(span[0], span[1] - limit), span[1]))
    return capped


def fill_gaps(spans: Sequence[Span | None], *, low: float, high: float) -> list[Span]:
    """Spread unalignable tokens evenly between aligned neighbours, each at most 0.5 s."""
    filled: list[Span] = []
    index = 0
    while index < len(spans):
        span = spans[index]
        if span is not None:
            filled.append(span)
            index += 1
            continue
        stop = _gap_end(spans, index)
        left = filled[-1][1] if filled else low
        following = spans[stop] if stop < len(spans) else None
        right = following[0] if following is not None else high
        step = min(max(right - left, 0.0) / (stop - index), MAX_INTERPOLATED_TOKEN_SECONDS)
        filled.extend(
            (left + offset * step, left + (offset + 1) * step) for offset in range(stop - index)
        )
        index = stop
    return filled


def _gap_end(spans: Sequence[Span | None], start: int) -> int:
    stop = start
    while stop < len(spans) and spans[stop] is None:
        stop += 1
    return stop


def make_monotonic(spans: Sequence[Span], *, floor: float) -> tuple[list[Span], float]:
    """Clamp spans so starts never precede the previous end and every word has duration."""
    ordered: list[Span] = []
    for raw_start, raw_end in spans:
        start = max(raw_start, floor)
        end = max(raw_end, start + MIN_WORD_SECONDS)
        ordered.append((start, end))
        floor = end
    return ordered, floor


def words_from_frames(  # noqa: PLR0913 - one call carries the complete alignment result
    tokens: Sequence[str],
    frame_spans: Sequence[FrameSpan],
    owners: Sequence[int],
    *,
    seconds_per_frame: float,
    window_start: float,
    window_seconds: float,
) -> tuple[TranscriptWord, ...]:
    """Convert one window's character frame spans into absolute, monotonic word timings."""
    relative = token_spans(
        frame_spans,
        owners,
        token_count=len(tokens),
        seconds_per_frame=seconds_per_frame,
    )
    filled = fill_gaps(cap_durations(relative, tokens), low=0.0, high=window_seconds)
    absolute = [(start + window_start, end + window_start) for start, end in filled]
    ordered, _ = make_monotonic(absolute, floor=window_start)
    return _words(tokens, ordered)


def monotonic_segments(segments: Sequence[TranscriptSegment]) -> tuple[TranscriptSegment, ...]:
    """Enforce non-decreasing word times across consecutive segments."""
    floor = 0.0
    result: list[TranscriptSegment] = []
    for segment in segments:
        spans = [(word.start_seconds, word.end_seconds) for word in segment.words]
        ordered, floor = make_monotonic(spans, floor=floor)
        tokens = [word.text for word in segment.words]
        result.append(segment.model_copy(update={"words": _words(tokens, ordered)}))
    return tuple(result)


def _words(tokens: Sequence[str], spans: Sequence[Span]) -> tuple[TranscriptWord, ...]:
    return tuple(
        TranscriptWord(text=token, start_seconds=round(start, 3), end_seconds=round(end, 3))
        for token, (start, end) in zip(tokens, spans, strict=True)
    )
