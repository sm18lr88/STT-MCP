from torch import Tensor

class TokenSpan:
    token: int
    start: int
    end: int
    score: float

def forced_align(
    log_probs: Tensor,
    targets: Tensor,
    input_lengths: Tensor | None = None,
    target_lengths: Tensor | None = None,
    blank: int = 0,
) -> tuple[Tensor, Tensor]: ...
def merge_tokens(tokens: Tensor, scores: Tensor, blank: int = 0) -> list[TokenSpan]: ...
