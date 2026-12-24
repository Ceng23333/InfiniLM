"""Small request-local contract for grammar-constrained token selection."""

from dataclasses import dataclass
from typing import Callable, Iterable, Protocol


class ConstraintError(ValueError):
    """A request cannot continue under its decoding constraint."""


class UnsupportedConstraintError(ConstraintError):
    """The request asks for a schema feature without an implementation."""


class PrefixValidator(Protocol):
    def __call__(self, text: str) -> bool: ...


class CompletionValidator(Protocol):
    def __call__(self, text: str) -> bool: ...


@dataclass(frozen=True)
class ConstraintState:
    """Immutable state that can travel with a request across cache modes.

    ``token_text`` is supplied by the tokenizer owner. The state deliberately
    contains no request slot, page, cache row or device object. A future batched
    scheduler can keep one instance per request and call the same methods.
    """

    text: str
    prefix_validator: PrefixValidator
    completion_validator: CompletionValidator

    @classmethod
    def empty(
        cls,
        prefix_validator: PrefixValidator,
        completion_validator: CompletionValidator,
    ) -> "ConstraintState":
        return cls("", prefix_validator, completion_validator)

    def clone(self) -> "ConstraintState":
        return self

    def advance(self, token_text: str) -> "ConstraintState":
        if not isinstance(token_text, str):
            raise TypeError("token_text must be a string")
        candidate = self.text + token_text
        if not self.prefix_validator(candidate):
            raise ConstraintError("token violates the active decoding constraint")
        return ConstraintState(
            candidate, self.prefix_validator, self.completion_validator
        )

    def is_complete(self) -> bool:
        return self.completion_validator(self.text)

    def allowed_token_ids(
        self, token_texts: Iterable[tuple[int, str]]
    ) -> frozenset[int]:
        """Return token IDs whose text preserves a valid prefix.

        The first implementation keeps this CPU-side and request-local. The
        engine can replace the iterable with a tokenizer-backed vocabulary
        cache without changing the state contract.
        """
        return frozenset(
            token_id
            for token_id, token_text in token_texts
            if self.prefix_validator(self.text + token_text)
        )


def mask_logits(logits, allowed_token_ids: Iterable[int]):
    """Mask a logits vector before greedy selection.

    This is the small engine seam used by the serial QY path. It accepts a
    vocabulary vector or a batch of vectors and returns a new tensor, leaving
    the model output untouched. Empty or out-of-range allow-lists fail closed.
    """
    import torch

    if getattr(logits, "ndim", None) not in (1, 2):
        raise ValueError("mask_logits expects one or more logits vectors")
    values = tuple(allowed_token_ids)
    if logits.ndim == 2 and any(value is None or not isinstance(value, int) for value in values):
        if len(values) != logits.shape[0]:
            raise ValueError("per-row allow-list count must match logits rows")
        rows = []
        for row, row_allowed in zip(logits, values):
            rows.append(
                row
                if row_allowed is None
                else mask_logits(row, row_allowed)
            )
        return torch.stack(rows)
    allowed = tuple(dict.fromkeys(int(token_id) for token_id in values))
    if not allowed:
        raise ConstraintError("constraint produced no allowed tokens")
    vocabulary_size = logits.shape[-1]
    valid = [token_id for token_id in allowed if 0 <= token_id < vocabulary_size]
    if not valid:
        raise ConstraintError("constraint produced no in-range tokens")
    masked = logits.new_full(logits.shape, float("-inf"))
    indices = torch.tensor(valid, dtype=torch.long, device=logits.device)
    if logits.ndim == 1:
        masked.index_copy_(0, indices, logits.index_select(0, indices))
    else:
        masked.index_copy_(1, indices, logits.index_select(1, indices))
    return masked
