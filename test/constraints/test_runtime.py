from dataclasses import dataclass

import pytest

from infinilm.constraints import (
    ConstraintError,
    JsonConstraintRuntime,
    UnsupportedConstraintError,
)


@dataclass
class FakeTokenizer:
    pieces: tuple[str, ...]

    @property
    def vocab_size(self):
        return len(self.pieces)

    def decode(self, token_ids, **_kwargs):
        return self.pieces[token_ids[0]]


def test_runtime_creates_and_advances_cache_independent_state():
    runtime = JsonConstraintRuntime(FakeTokenizer(("{", "}", '"a"', ":", "1", "x")), eos_token_ids=[5])
    state = runtime.create({"type": "json_object"})

    assert runtime.allowed_token_ids(state) == frozenset({0})
    state = runtime.advance(state, 0)
    assert 2 in runtime.allowed_token_ids(state)
    state = runtime.advance(state, 2)
    state = runtime.advance(state, 3)
    state = runtime.advance(state, 4)
    state = runtime.advance(state, 1)
    assert state.is_complete()
    assert runtime.allowed_token_ids(state) == frozenset({5})
    assert runtime.advance(state, 5) is state


def test_runtime_rejects_unsupported_format_and_early_eos():
    runtime = JsonConstraintRuntime(FakeTokenizer(("{", "}")), eos_token_ids=[1])
    with pytest.raises(UnsupportedConstraintError):
        runtime.create({"type": "json_schema", "json_schema": {}})
    state = runtime.create({"type": "json_object"})
    with pytest.raises(ConstraintError):
        runtime.advance(state, 1)
