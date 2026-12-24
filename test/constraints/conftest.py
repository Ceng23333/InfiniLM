"""Load the pure constraint package without requiring native InfiniCore libs."""

import sys
import types
from pathlib import Path


package_root = Path(__file__).resolve().parents[2] / "python" / "infinilm"
if "infinilm" not in sys.modules:
    package = types.ModuleType("infinilm")
    package.__path__ = [str(package_root)]
    sys.modules["infinilm"] = package
