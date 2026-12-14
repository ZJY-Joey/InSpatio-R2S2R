"""Station-side modules never load torch, policies or the policy server (AGENTS.md rule 7)."""

import subprocess
import sys

import pytest

PROBE_LINES = [
    "import sys",
    "import r2s2r.deploy.core, r2s2r.deploy.robots, r2s2r.deploy.runtime, r2s2r.deploy.ui",
    "import r2s2r.deploy.station.run, r2s2r.deploy.station.station_check, r2s2r.hardware.piper",
    "forbidden = ('torch', 'r2s2r.policies', 'r2s2r.train', 'r2s2r.serve', 'r2s2r.code_policy')",
    "print(','.join(name for name in forbidden if name in sys.modules))",
]


@pytest.mark.fast
def test_station_modules_stay_torch_free() -> None:
    result = subprocess.run(
        [sys.executable, "-c", "\n".join(PROBE_LINES)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    loaded = result.stdout.strip()
    assert loaded == "", f"station modules loaded: {loaded}"
