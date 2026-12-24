import pytest

from infinilm.constraints.json_prefix import (
    JsonObjectConstraint,
    is_complete_json_object,
    is_json_object_prefix,
)


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "{",
        '{"a"',
        '{"a":',
        '{"a": [1,',
        '{"a": "unterminated',
        '{"a": 1.',
        '{"a": 1e-',
        '{"a": "escaped \\\" text"',
    ],
)
def test_valid_prefixes_remain_completable(text):
    assert is_json_object_prefix(text)


@pytest.mark.parametrize(
    "text",
    ["]", "[]", "{]", '{"a" 1}', '{"a": truX', '{"a": [1,}', '{"a": 01'],
)
def test_invalid_prefixes_are_rejected(text):
    assert not is_json_object_prefix(text)


@pytest.mark.parametrize("text", ['{}', '{"a": 1}', '{"a": [true, null]}'])
def test_complete_objects_are_recognized(text):
    assert is_complete_json_object(text)


def test_constraint_factory_is_cache_independent():
    state = JsonObjectConstraint.state().advance("{").advance('"a"').advance(":").advance("1")
    assert state.is_complete() is False
    assert state.advance("}").is_complete() is True
