"""Every r2s2r module imports without heavy dependencies (AGENTS.md rule 8)."""

import subprocess
import sys
from pathlib import Path

import pytest

# Modules that run only in Isaac Sim's Python (AGENTS.md rule 8): Isaac Lab configs and MDP terms,
# the planners of the experts (pinocchio) and the simulation steps of the collection pipeline. They
# import Isaac Lab, torch, warp or pinocchio at the top. An entry also covers the modules below it.
# r2s2r.collect.acceptance is not listed: it imports Isaac Lab and the pipeline inside functions.
ISAAC_AT_IMPORT = (
    "r2s2r.collect.experts.planning.collision",
    "r2s2r.collect.experts.planning.kinematics",
    "r2s2r.collect.experts.planning.trajectory",
    "r2s2r.collect.experts.skills",
    "r2s2r.collect.pipeline.cameras",
    "r2s2r.collect.pipeline.physics",
    "r2s2r.collect.pipeline.render",
    "r2s2r.collect.pipeline.sim_context",
    "r2s2r.simulators.isaac.assets.mounting",
    "r2s2r.simulators.isaac.assets.robots.piper_dual.mdp",
    "r2s2r.simulators.isaac.assets.robots.piper_dual.robot_cfg",
    "r2s2r.simulators.isaac.assets.scenes.workcell_sh.mdp",
    "r2s2r.simulators.isaac.assets.scenes.workcell_sh.scene_cfg",
    "r2s2r.simulators.isaac.base_cfg",
    "r2s2r.simulators.isaac.common.mdp.events",
    "r2s2r.simulators.isaac.common.randomization_cfg",
    "r2s2r.tasks.pick_place_basket.expert",
    "r2s2r.tasks.pick_place_basket.mdp",
    "r2s2r.tasks.pick_place_basket.task_cfg",
)

PROBE_LINES = [
    "import importlib, pkgutil, sys",
    "import r2s2r",
    f"skip = {ISAAC_AT_IMPORT!r}",
    "names = [m.name for m in pkgutil.walk_packages(r2s2r.__path__, 'r2s2r.')]",
    "for name in names: name.startswith(skip) or importlib.import_module(name)",
    "heavy = ('torch', 'isaaclab', 'isaacsim', 'mujoco', 'starVLA', 'rlinf')",
    "print(','.join(sorted(name for name in heavy if name in sys.modules)))",
]


@pytest.mark.fast
def test_all_modules_import_without_heavy_dependencies() -> None:
    result = subprocess.run(
        [sys.executable, "-c", "\n".join(PROBE_LINES)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    loaded = result.stdout.strip()
    assert loaded == "", f"heavy dependencies loaded at import time: {loaded}"


@pytest.mark.fast
def test_offline_acceptance_probe_collects_independently():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/unit/collect/test_acceptance_probe.py",
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "::test_approach_path_without_pinocchio_or_assets" in result.stdout
