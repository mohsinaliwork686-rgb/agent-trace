from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The measurement scripts in eval/ are plain scripts, not a package; their tests import them.
sys.path.insert(0, str(ROOT / "eval"))
