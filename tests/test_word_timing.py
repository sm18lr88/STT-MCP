from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from stt_mcp.backend import Backend
from stt_mcp.contracts import (
    ArtifactFormat,
    TimingQuality,
    TranscriptDocument,
    TranscriptJsonPayload,
    TranscriptSegment,
    TranscriptWord,
)
from stt_mcp.transcript import render_transcript
from stt_mcp.word_timing import (
    build_targets,
    cap_durations,
    fill_gaps,
    make_monotonic,
    monotonic_segments,
    words_from_frames,
)

DICTIONARY = {"-": 0, "|": 1, "H": 2, "I": 3, "T": 4, "'": 5, "S": 6}


def _word(text: str, start: float, end: float) -> TranscriptWord:
    return TranscriptWord(text=text, start_seconds=start, end_seconds=end)


def _word_document() -> TranscriptDocument:
    return TranscriptDocument(
        source_path=Path("D:/media/source.wav"),
        backend=Backend.GRANITE,
        duration_seconds=60.0,
        timing_quality=TimingQuality.WORD,
        segments=(
            TranscriptSegment(
                index=0,
                start_seconds=0.0,
                end_seconds=30.0,
                text="hi there",
                words=(_word("hi", 1.25, 1.5), _word("there", 1.6, 2.0)),
            ),
            TranscriptSegment(
                index=1,
                start_seconds=30.0,
                end_seconds=60.0,
                text="bye",
                words=(_word("bye", 31.0, 31.4),),
            ),
        ),
    )


def test_segment_words_default_to_empty_and_old_json_stays_valid() -> None:
    # Given
    legacy = '{"index": 0, "start_seconds": 0.0, "end_seconds": 30.0, "text": "First"}'

    # When
    segment = TranscriptSegment.model_validate_json(legacy)

    # Then
    assert segment.words == ()


def test_word_document_round_trips_through_json_payload() -> None:
    # Given
    document = _word_document()

    # When
    payload = TranscriptJsonPayload.model_validate_json(
        render_transcript(document, ArtifactFormat.JSON)
    )

    # Then
    assert payload.timing_quality is TimingQuality.WORD
    assert payload.segments == document.segments
    assert payload.segments[0].words[1] == _word("there", 1.6, 2.0)


def test_word_rejects_end_before_start() -> None:
    with pytest.raises(ValidationError, match="must not precede"):
        _ = _word("late", 2.0, 1.0)


def test_srt_and_vtt_cues_span_first_and_last_word() -> None:
    # Given
    document = _word_document()

    # When
    srt = render_transcript(document, ArtifactFormat.SRT)
    vtt = render_transcript(document, ArtifactFormat.VTT)

    # Then
    assert "00:00:01,250 --> 00:00:02,000" in srt
    assert "00:00:31,000 --> 00:00:31,400" in srt
    assert "00:00:01.250 --> 00:00:02.000" in vtt
    assert "Timing is coarse" not in vtt


def test_build_targets_skips_unlabelled_tokens_and_marks_separators() -> None:
    ids, owners = build_targets(["Hi,", "42", "it's"], DICTIONARY)

    assert ids == (2, 3, 1, 3, 4, 5, 6)
    assert owners == (0, 0, -1, 2, 2, 2, 2)


def test_cap_durations_anchors_on_word_end() -> None:
    # "hi" may last at most 0.3 + 2 * 0.08 = 0.46 s.
    capped = cap_durations([(0.0, 2.0), None, (3.0, 3.1)], ["hi", "42", "hi"])

    assert capped[0] == pytest.approx((1.54, 2.0))
    assert capped[1] is None
    assert capped[2] == (3.0, 3.1)


def test_fill_gaps_interpolates_and_caps_each_token_at_half_a_second() -> None:
    filled = fill_gaps([(0.0, 1.0), None, None, (1.6, 2.0), None], low=0.0, high=10.0)

    assert filled[1] == pytest.approx((1.0, 1.3))
    assert filled[2] == pytest.approx((1.3, 1.6))
    assert filled[4] == pytest.approx((2.0, 2.5))


def test_make_monotonic_clamps_overlaps_and_zero_durations() -> None:
    ordered, floor = make_monotonic([(1.0, 2.0), (1.5, 1.5), (0.5, 3.0)], floor=1.2)

    bounds = [bound for span in ordered for bound in span]
    assert bounds == pytest.approx([1.2, 2.0, 2.0, 2.001, 2.001, 3.0])
    assert floor == 3.0


def test_words_from_frames_converts_fake_emission_spans_to_absolute_words() -> None:
    # Given: "hi 42 hi" over a 2 s window at 0.02 s per frame; frames 10-30 smear "h".
    tokens = ["hi", "42", "hi"]
    ids, owners = build_targets(tokens, DICTIONARY)
    frame_spans = [(10, 40), (40, 45), (60, 61), (70, 73), (73, 76)]
    assert len(frame_spans) == len(ids)

    # When
    words = words_from_frames(
        tokens,
        frame_spans,
        owners,
        seconds_per_frame=0.02,
        window_start=99.0,
        window_seconds=2.0,
    )

    # Then
    assert [word.text for word in words] == tokens
    assert (words[0].start_seconds, words[0].end_seconds) == (99.44, 99.9)
    assert (words[1].start_seconds, words[1].end_seconds) == (99.9, 100.4)
    assert (words[2].start_seconds, words[2].end_seconds) == (100.4, 100.52)


def test_words_from_frames_interpolates_everything_without_alignable_text() -> None:
    words = words_from_frames(
        ["42", "%"],
        (),
        (),
        seconds_per_frame=0.0,
        window_start=10.0,
        window_seconds=32.0,
    )

    assert [(word.start_seconds, word.end_seconds) for word in words] == [
        (10.0, 10.5),
        (10.5, 11.0),
    ]


def test_monotonic_segments_enforces_order_across_padded_windows() -> None:
    # Given: padding lets segment 1's first word start before segment 0's last word ends.
    segments = (
        TranscriptSegment(
            index=0,
            start_seconds=0.0,
            end_seconds=30.0,
            text="a b",
            words=(_word("a", 28.0, 29.0), _word("b", 29.5, 30.4)),
        ),
        TranscriptSegment(
            index=1,
            start_seconds=30.0,
            end_seconds=60.0,
            text="c",
            words=(_word("c", 30.1, 30.6),),
        ),
    )

    # When
    ordered = monotonic_segments(segments)

    # Then
    starts = [word.start_seconds for segment in ordered for word in segment.words]
    ends = [word.end_seconds for segment in ordered for word in segment.words]
    assert ordered[1].words[0] == _word("c", 30.4, 30.6)
    assert all(start >= end for start, end in zip(starts[1:], ends[:-1], strict=True))
