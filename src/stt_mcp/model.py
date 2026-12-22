"""Pinned IBM Granite Speech model loading and inference."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Final,
    Protocol,
    TypedDict,
    final,
    override,
    runtime_checkable,
)

import torch
from torch.nn import functional
from transformers import AutoModel, AutoProcessor

from stt_mcp.errors import SttMcpError
from stt_mcp.runtime_policy import MODEL_ID, MODEL_REVISION

if TYPE_CHECKING:
    from pathlib import Path

    from transformers import PreTrainedModel


EXPECTED_SAMPLE_RATE: Final = 16_000
PCM16_SAMPLE_WIDTH: Final = 2
MINIMUM_WAVEFORM_SAMPLES: Final = 320


class GraniteInputs(TypedDict):
    """Tensor inputs produced by the pinned Granite processor."""

    input_features: torch.Tensor
    attention_mask: torch.Tensor


class GraniteOutput(Protocol):
    """Inference output exposed by the pinned remote model code."""

    @property
    def preds(self) -> list[torch.Tensor] | None:
        """Return decoded token tensors when inference succeeds."""
        ...


@runtime_checkable
class GraniteModel(Protocol):
    """Runtime-checked custom model capability."""

    def transcribe(
        self, *, input_features: torch.Tensor, attention_mask: torch.Tensor
    ) -> GraniteOutput:
        """Run non-autoregressive transcription."""
        ...


class GraniteProcessor(Protocol):
    """Runtime-checked custom processor capability."""

    def __call__(self, audios: list[torch.Tensor], *, device: str) -> GraniteInputs:
        """Extract model-ready audio features."""
        ...

    def batch_decode(self, token_ids_list: list[torch.Tensor]) -> list[str]:
        """Decode model token predictions."""
        ...


@dataclass(eq=False)
class ModelContractError(SttMcpError):
    """Raised when the pinned model or audio violates its expected contract."""

    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


@final
class GraniteTranscriber:
    """Stateful owner of one loaded Granite model and processor."""

    __slots__: ClassVar[tuple[str, ...]] = ("_device", "_model", "_processor")

    _model: GraniteModel
    _processor: GraniteProcessor
    _device: str

    def __init__(
        self,
        *,
        model: GraniteModel,
        processor: GraniteProcessor,
        device: str,
    ) -> None:
        self._model = model
        self._processor = processor
        self._device = device

    @classmethod
    def load(cls, *, device: str) -> GraniteTranscriber:
        """Load the exact reviewed model revision on the selected CUDA backend."""
        try:
            loaded_model = AutoModel.from_pretrained(
                MODEL_ID,
                revision=MODEL_REVISION,
                trust_remote_code=True,
                attn_implementation="sdpa",
                device_map=device,
                dtype=torch.bfloat16,
                # Transformers otherwise downloads and runs unpinned kernels from the Hub.
                use_kernels=False,
            ).eval()
            loaded_processor = AutoProcessor.from_pretrained(
                MODEL_ID,
                revision=MODEL_REVISION,
                trust_remote_code=True,
            )
        except OSError as error:
            raise ModelContractError(
                detail=(
                    "could not load the pinned Granite model from the Hugging Face cache; run "
                    f"`uv run hf download {MODEL_ID} --revision {MODEL_REVISION}` ({error})"
                )
            ) from error
        _require_cuda_weights(loaded_model)
        if not isinstance(loaded_model, GraniteModel):
            raise ModelContractError(detail="pinned Granite model has no transcribe capability")
        return cls(model=loaded_model, processor=loaded_processor, device=device)

    def transcribe(self, audio_path: Path) -> str:
        """Transcribe one normalized 16 kHz mono WAV file."""
        waveform, _ = load_pcm16_mono(audio_path)
        if waveform.shape[0] < MINIMUM_WAVEFORM_SAMPLES:
            waveform = functional.pad(
                waveform,
                (0, MINIMUM_WAVEFORM_SAMPLES - waveform.shape[0]),
            )
        inputs = self._processor([waveform], device=self._device)
        with torch.inference_mode():
            output = self._model.transcribe(
                input_features=inputs["input_features"],
                attention_mask=inputs["attention_mask"],
            )
        if output.preds is None:
            raise ModelContractError(detail="Granite model returned no predictions")
        decoded = self._processor.batch_decode(output.preds)
        if len(decoded) != 1:
            raise ModelContractError(
                detail=f"Granite model returned {len(decoded)} transcripts for one chunk"
            )
        return decoded[0].strip()


def _require_cuda_weights(model: PreTrainedModel) -> None:
    """Refuse a model that was offloaded or silently placed on the CPU."""
    devices = {parameter.device.type for parameter in model.parameters()}
    if devices != {"cuda"}:
        raise ModelContractError(
            detail=f"Granite must run entirely on CUDA; its weights are on {sorted(devices)}"
        )


def load_pcm16_mono(
    audio_path: Path, *, start_seconds: float = 0.0, end_seconds: float | None = None
) -> tuple[torch.Tensor, float]:
    """Read a window of a 16 kHz mono WAV and return it with its actual start time."""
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
            if total == 0:
                raise ModelContractError(detail=f"normalized WAV has no audio: {audio_path}")
            first = min(int(start_seconds * EXPECTED_SAMPLE_RATE), total - 1)
            last = total if end_seconds is None else int(end_seconds * EXPECTED_SAMPLE_RATE)
            audio_file.setpos(first)
            frames = audio_file.readframes(max(1, min(total, last) - first))
    except (OSError, EOFError, wave.Error) as error:
        raise ModelContractError(detail=f"could not read normalized WAV: {audio_path}") from error
    samples = torch.frombuffer(bytearray(frames), dtype=torch.int16)
    return samples.to(torch.float32) / 32_768.0, first / EXPECTED_SAMPLE_RATE
