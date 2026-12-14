"""The synthetic station of the world-assembly tests (``tests/unit/real2sim/conftest.py``), for
the tests of ``r2s2r world`` too."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[1] / "real2sim/conftest.py"
_spec = importlib.util.spec_from_file_location("world_assembly_fixtures", _SOURCE)
_fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixtures)

world_parts = _fixtures.world_parts
world_station = _fixtures.world_station
world_task = _fixtures.world_task
world_pair = _fixtures.world_pair
