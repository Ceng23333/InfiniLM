import pytest

from infinilm.constraints import ConstraintError, ConstraintState, mask_logits


def test_constraint_state_is_immutable_and_cache_independent():
    state = ConstraintState.empty(lambda text: text in {"", "a", "ab"}, lambda text: text == "ab")
    advanced = state.advance("a")

    assert state.text == ""
    assert advanced.text == "a"
    assert advanced.clone() is advanced
    assert advanced.is_complete() is False
    assert advanced.allowed_token_ids([(3, "b"), (4, "x")]) == frozenset({3})


def test_constraint_state_rejects_invalid_token_without_mutating_parent():
    state = ConstraintState.empty(lambda text: text in {"", "a"}, lambda text: text == "a")

    try:
        state.advance("x")
    except ConstraintError:
        pass
    else:
        raise AssertionError("invalid token was accepted")

    assert state.text == ""
