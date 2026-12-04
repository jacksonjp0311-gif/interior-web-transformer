"""Versioned, local-only dependencies. No changes to earlier packages."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
V32 = RESEARCH / "influence-v3-2"
V31 = RESEARCH / "readout-v3-1"
V30 = RESEARCH / "qualification-v3-0"
V26 = RESEARCH / "mutable-v2-6"
V25 = RESEARCH / "ordered-v2-5"
V24 = RESEARCH / "alignment-v2-4"
V23 = RESEARCH / "reliable-v2-3"
V22 = RESEARCH / "expression-v2-2"
V21 = RESEARCH / "interference-v2-1"
V20 = RESEARCH / "associative-v2"
for path in (V32, V31, V30, V26, V25, V24, V23, V22, V21, V20):
    if str(path) not in sys.path:
        sys.path.append(str(path))
