"""Tokenizer-facing request runtime for the serial JSON milestone."""

from __future__ import annotations

from collections.abc import Iterable

from .json_prefix import JsonObjectConstraint
from .protocol import ConstraintError, ConstraintState, UnsupportedConstraintError


class JsonConstraintRuntime:
    """Keep tokenizer and request state outside cache and device objects."""

    def __init__(self, tokenizer, eos_token_ids: Iterable[int] = ()):
        self.tokenizer = tokenizer
        self.eos_token_ids = frozenset(int(token_id) for token_id in eos_token_ids)
        self._token_texts: tuple[str, ...] | None = None
        self._allow_cache: dict[str, frozenset[int]] = {}

    @property
    def token_texts(self) -> tuple[str, ...]:
        if self._token_texts is None:
            vocab_size = getattr(self.tokenizer, "vocab_size", None)
            if vocab_size is None:
                vocab_size = len(self.tokenizer)
            texts = []
            for token_id in range(int(vocab_size)):
                try:
                    text = self.tokenizer.decode(
                        [token_id],
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                except TypeError:
                    text = self.tokenizer.decode([token_id], skip_special_tokens=False)
                texts.append(text if isinstance(text, str) else "")
            self._token_texts = tuple(texts)
        return self._token_texts

    def create(self, response_format: dict | None) -> ConstraintState | None:
        if response_format is None:
            return None
        if not isinstance(response_format, dict):
            raise ConstraintError("response_format must be an object")
        kind = response_format.get("type")
        if kind == "text":
            return None
        if kind == "json_object":
            if len(response_format) != 1:
                raise ConstraintError("json_object accepts no extra fields")
            return JsonObjectConstraint.state()
        raise UnsupportedConstraintError(
            f"response_format type={kind!r} is not implemented by the serial JSON runtime"
        )

    def advance(self, state: ConstraintState, token_id: int) -> ConstraintState:
        token_id = int(token_id)
        texts = self.token_texts
        if token_id < 0 or token_id >= len(texts):
            raise ConstraintError(f"token ID {token_id} is outside the tokenizer vocabulary")
        if token_id in self.eos_token_ids:
            if state.is_complete():
                return state
            raise ConstraintError("EOS was selected before JSON was complete")
        return state.advance(texts[token_id])

    def allowed_token_ids(self, state: ConstraintState) -> frozenset[int]:
        if state.is_complete():
            return self.eos_token_ids
        cached = self._allow_cache.get(state.text)
        if cached is None:
            cached = frozenset(
                token_id
                for token_id in state.allowed_token_ids(enumerate(self.token_texts))
                if token_id not in self.eos_token_ids and self.token_texts[token_id]
            )
            self._allow_cache[state.text] = cached
        if not cached:
            raise ConstraintError("JSON constraint has no valid next token")
        return cached
