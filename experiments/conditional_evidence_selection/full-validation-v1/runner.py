"""Phase 1B entry point, isolated from the v2 smoke output tree.

The exact selection implementation is reused from the immutable v2 diagnostic
module. This wrapper only changes the attempt identifier; all Phase 1B output
paths are supplied explicitly by the caller.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


def main() -> None:
    source = Path(__file__).resolve().parents[1] / "m4-m5-diagnostic-smoke-v2" / "diagnostic.py"
    spec = importlib.util.spec_from_file_location("m4_m5_v2_diagnostic", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load immutable v2 diagnostic module: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ATTEMPT_ID = "conditional-evidence-selection-full-validation-v1"
    module.main()


if __name__ == "__main__":
    main()
