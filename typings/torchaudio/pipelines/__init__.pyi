from typing import Self, TypedDict

from torch import Tensor

class _DownloadKwargs(TypedDict, total=False):
    model_dir: str
    progress: bool
    check_hash: bool
    weights_only: bool

class Wav2Vec2Model:
    def to(self, device: str) -> Self: ...
    def eval(self) -> Self: ...
    def __call__(self, waveforms: Tensor) -> tuple[Tensor, Tensor | None]: ...

class Wav2Vec2ASRBundle:
    @property
    def sample_rate(self) -> float: ...
    def get_model(self, *, dl_kwargs: _DownloadKwargs | None = None) -> Wav2Vec2Model: ...
    def get_labels(self, *, blank: str = "-") -> tuple[str, ...]: ...

WAV2VEC2_ASR_BASE_960H: Wav2Vec2ASRBundle
