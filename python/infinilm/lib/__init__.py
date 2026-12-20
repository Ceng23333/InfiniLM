# Compatibility facade for the one top-level private native module.
import sys

import _infinilm

# IrModel override: the C++ static-init registrar races with the stock family
# registrars across translation units (order unspecified), so a fresh build can
# end up with the stock family overwriting the override. Re-apply the override
# here — the earliest reliable python point, after ALL static initializers have
# run and before any model construction. Idempotent (std::once_flag in C++).
# Env-driven in C++: no-op unless INFINILM_IR_MODEL_OVERRIDE is set.
_register_override = getattr(_infinilm, "register_ir_model_override", None)
if _register_override is not None:
    _register_override()

sys.modules[__name__ + "._infinilm"] = _infinilm

__all__ = ["_infinilm"]
