"""Pure-Python JSON prefix validation for the serial decoding milestone.

The validator is deliberately independent of cache, scheduler and device code.
It answers whether a UTF-8 text prefix can still become one strict JSON value.
The root value is required to be an object for ``json_object`` mode.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .protocol import ConstraintError, ConstraintState


class JsonPrefixError(ConstraintError):
    """The supplied text cannot be completed into the requested JSON value."""


_NUMBER_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_NUMBER_PREFIX_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?")
_LITERALS = ("true", "false", "null")


class _NeedMore(Exception):
    pass


class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.length = len(text)
        self.index = 0

    def whitespace(self) -> None:
        while self.index < self.length and self.text[self.index] in " \t\r\n":
            self.index += 1

    def string(self) -> str:
        if self.index >= self.length or self.text[self.index] != '"':
            raise JsonPrefixError("JSON string expected")
        start = self.index
        self.index += 1
        while self.index < self.length:
            char = self.text[self.index]
            if char == '"':
                self.index += 1
                return self.text[start:self.index]
            if ord(char) < 0x20:
                raise JsonPrefixError("control character in JSON string")
            if char == "\\":
                self.index += 1
                if self.index >= self.length:
                    raise _NeedMore
                escape = self.text[self.index]
                if escape not in '"\\/bfnrtu':
                    raise JsonPrefixError("invalid JSON escape")
                self.index += 1
                if escape == "u":
                    remaining = self.length - self.index
                    if remaining < 4:
                        if all(c in "0123456789abcdefABCDEF" for c in self.text[self.index:]):
                            raise _NeedMore
                        raise JsonPrefixError("invalid unicode escape")
                    digits = self.text[self.index : self.index + 4]
                    if not all(c in "0123456789abcdefABCDEF" for c in digits):
                        raise JsonPrefixError("invalid unicode escape")
                    self.index += 4
                continue
            self.index += 1
        raise _NeedMore

    def value(self, *, allow_empty: bool = False) -> None:
        self.whitespace()
        if self.index >= self.length:
            if allow_empty:
                raise _NeedMore
            raise JsonPrefixError("JSON value expected")
        char = self.text[self.index]
        if char == '"':
            self.string()
            return
        if char == "{":
            self.object()
            return
        if char == "[":
            self.array()
            return
        if char == "-" or char.isdigit():
            self.number()
            return
        for literal in _LITERALS:
            if self.text.startswith(literal, self.index):
                self.index += len(literal)
                return
            if literal.startswith(self.text[self.index:]):
                self.index = self.length
                raise _NeedMore
        raise JsonPrefixError("invalid JSON value")

    def number(self) -> None:
        start = self.index
        while self.index < self.length and self.text[self.index] not in " \t\r\n,]}:{[":
            self.index += 1
        token = self.text[start:self.index]
        if not token:
            raise JsonPrefixError("number expected")
        if not _NUMBER_RE.fullmatch(token):
            # A valid number may be incomplete at the end of a prefix.
            if self.index == self.length and _NUMBER_PREFIX_RE.fullmatch(token):
                raise _NeedMore
            raise JsonPrefixError("invalid JSON number")

    def object(self) -> None:
        self.index += 1
        self.whitespace()
        if self.index >= self.length:
            raise _NeedMore
        if self.text[self.index] == "}":
            self.index += 1
            return
        while True:
            self.whitespace()
            if self.index >= self.length:
                raise _NeedMore
            if self.text[self.index] != '"':
                raise JsonPrefixError("object key expected")
            self.string()
            self.whitespace()
            if self.index >= self.length:
                raise _NeedMore
            if self.text[self.index] != ":":
                raise JsonPrefixError("colon expected after object key")
            self.index += 1
            self.value(allow_empty=True)
            self.whitespace()
            if self.index >= self.length:
                raise _NeedMore
            char = self.text[self.index]
            if char == "}":
                self.index += 1
                return
            if char != ",":
                raise JsonPrefixError("comma or object end expected")
            self.index += 1

    def array(self) -> None:
        self.index += 1
        self.whitespace()
        if self.index >= self.length:
            raise _NeedMore
        if self.text[self.index] == "]":
            self.index += 1
            return
        while True:
            self.value(allow_empty=True)
            self.whitespace()
            if self.index >= self.length:
                raise _NeedMore
            char = self.text[self.index]
            if char == "]":
                self.index += 1
                return
            if char != ",":
                raise JsonPrefixError("comma or array end expected")
            self.index += 1


def is_json_object_prefix(text: str) -> bool:
    """Return whether ``text`` remains completable as one JSON object."""
    if not isinstance(text, str):
        return False
    parser = _Parser(text)
    try:
        parser.whitespace()
        if parser.index >= parser.length:
            return True
        if parser.text[parser.index] != "{":
            return False
        parser.object()
        parser.whitespace()
        return parser.index == parser.length
    except _NeedMore:
        return True
    except JsonPrefixError:
        return False


def is_complete_json_object(text: str) -> bool:
    if not is_json_object_prefix(text):
        return False
    try:
        value = json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    return isinstance(value, dict)


@dataclass(frozen=True)
class JsonObjectConstraint:
    """Factory for request-local object constraints."""

    @staticmethod
    def state() -> ConstraintState:
        return ConstraintState.empty(is_json_object_prefix, is_complete_json_object)
