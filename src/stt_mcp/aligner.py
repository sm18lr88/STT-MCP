"""CUDA forced word alignment with the pinned torchaudio wav2vec2 CTC model."""

from __future__ import annotations

import sys
import wave
from array import array
from typing import TYPE_CHECKING, ClassVar, Final, Protocol, final

import torch
from torch.nn import functional
from torchaudio import functional as audio_functional
from torchaudio import pipelines

from stt_mcp.aligner_assets import verify_aligner_asset
from stt_mcp.model import EXPECTED_SAMPLE_RATE, PCM16_SAMPLE_WIDTH, ModelContractError
from stt_mcp.word_timing import ALIGNMENT_PAD_SECONDS, build_targets, words_from_frames

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from stt_mcp.contracts import TranscriptWord
    from stt_mcp.word_timing import FrameSpan

MINIMUM_WINDOW_SAMPLES: Final = 1_600
CTC_BLANK: Final = 0


class AcousticModel(Protocol):
    """CTC acoustic model returning per-frame label logits."""

    def __call__(self, waveforms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return emissions and optional frame lengths for a batch of waveforms."""
        ...


@final
class WordAligner:
    """Stateful owner of one loaded CTC acoustic model used for forced alignment."""

    __slots__: ClassVar[tuple[str, ...]] = ("_device", "_dictionary", "_model")

    _model: AcousticModel
    _dictionary: Mapping[str, int]
    _device: str

    def __init__(self, *, model: AcousticModel, dictionary: Mapping[str, int], device: str) -> None:
        self._model = model
        self._dictionary = dictionary
        self._device = device

    @classmethod
    def load(cls, *, directory: Path, device: str) -> WordAligner:
        """Load verified local weights; never downloads because the file must already exist."""
        _ = verify_aligner_asset(directory)
        bundle = pipelines.WAV2VEC2_ASR_BASE_960H
        if bundle.sample_rate != EXPECTED_SAMPLE_RATE:
            raise ModelContractError(detail="aligner sample rate does not match 16 kHz audio")
        model = bundle.get_model(
            dl_kwargs={
                "model_dir": str(directory),
                "progress": False,
                "check_hash": False,
                "weights_only": True,
            }
        )
        dictionary = {label: index for index, label in enumerate(bundle.get_labels())}
        return cls(model=model.to(device).eval(), dictionary=dictionary, device=device)

    def align(
        self, *, audio_path: Path, start_seconds: float, end_seconds: float, text: str
    ) -> tuple[TranscriptWord, ...]:
        """Align each whitespace token of `text` inside the window padded by one second."""
        tokens = text.split()
        if not tokens:
            return ()
        waveform, window_start = _read_window(
            audio_path,
            max(0.0, start_seconds - ALIGNMENT_PAD_SECONDS),
            end_seconds + ALIGNMENT_PAD_SECONDS,
        )
        window_seconds = waveform.shape[0] / EXPECTED_SAMPLE_RATE
        ids, owners = build_targets(tokens, self._dictionary)
        frame_spans, seconds_per_frame = self._frame_spans(waveform, ids, window_seconds)
        if not frame_spans:
            owners = ()
        return words_from_frames(
            tokens,
            frame_spans,
            owners,
            seconds_per_frame=seconds_per_frame,
            window_start=window_start,
            window_seconds=window_seconds,
        )

    def _frame_spans(
        self, waveform: torch.Tensor, ids: tuple[int, ...], window_seconds: float
    ) -> tuple[tuple[FrameSpan, ...], float]:
        if not ids:
            return (), 0.0
        if waveform.shape[0] < MINIMUM_WINDOW_SAMPLES:
            waveform = functional.pad(waveform, (0, MINIMUM_WINDOW_SAMPLES - waveform.shape[0]))
        with torch.inference_mode():
            emission, _ = self._model(waveform.to(self._device)[None])
            emission = torch.log_softmax(emission, dim=-1)
        frame_count = emission.shape[1]
        if len(ids) > frame_count:
            return (), 0.0
        targets = torch.tensor([ids], dtype=torch.int32, device=emission.device)
        aligned, scores = audio_functional.forced_align(emission, targets, blank=CTC_BLANK)
        spans = audio_functional.merge_tokens(aligned[0], scores[0].exp())
        return tuple((span.start, span.end) for span in spans), window_seconds / frame_count


def _read_window(audio_path: Path, start: float, end: float) -> tuple[torch.Tensor, float]:
    try:
        with wave.open(str(audio_path), "rb") as audio_file:
            if (
                audio_file.getframerate() != EXPECTED_SAMPLE_RATE
                or audio_file.getnchannels() != 1
                or audio_file.getsampwidth() != PCM16_SAMPLE_WIDTH
            ):
                raise ModelContractError(
                    detail=f"expected 16 kHz mono PCM16 WAV input: {audio_path}"
                )
            total = audio_file.getnframes()
            first = min(int(start * EXPECTED_SAMPLE_RATE), max(total - 1, 0))
            count = max(1, min(total, int(end * EXPECTED_SAMPLE_RATE)) - first)
            audio_file.setpos(first)
            frames = audio_file.readframes(count)
    except (OSError, EOFError, wave.Error) as error:
        raise ModelContractError(detail=f"could not read alignment WAV: {audio_path}") from error
    samples = array("h")
    samples.frombytes(frames)
    if sys.byteorder == "big":
        samples.byteswap()
    return torch.tensor(samples, dtype=torch.float32) / 32_768.0, first / EXPECTED_SAMPLE_RATE
