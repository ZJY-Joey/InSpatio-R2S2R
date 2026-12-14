"""Puts this folder on ``sys.path`` for its helpers (``fake_context``, ``dummy_experts``), and the
repository root for ``tools.collect``.

pytest runs in importlib mode and does not add test folders to ``sys.path``.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parents[2]):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
