"""Cache-independent decoding constraints.

The constraint layer owns request-local token-state transitions. Cache,
scheduler, graph and device code consume this interface without importing it.
Concrete JSON grammar compilation is added in a later M2 slice.
"""

from .json_prefix import JsonObjectConstraint, is_complete_json_object, is_json_object_prefix
from .protocol import (
    ConstraintError,
    ConstraintState,
    UnsupportedConstraintError,
    mask_logits,
)
from .runtime import JsonConstraintRuntime

__all__ = [
    "ConstraintError",
    "ConstraintState",
    "UnsupportedConstraintError",
    "JsonObjectConstraint",
    "is_complete_json_object",
    "is_json_object_prefix",
    "mask_logits",
    "JsonConstraintRuntime",
]
