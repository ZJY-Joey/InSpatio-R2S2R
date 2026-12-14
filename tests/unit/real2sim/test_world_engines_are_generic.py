"""World assembly and replay QC name no robot's joints, links or cameras and no task's objects:
those come from the description, the simulation config and the task file."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
ENGINES = [
    *sorted((ROOT / "src/r2s2r/real2sim/assembly").glob("*.py")),
    *sorted((ROOT / "src/r2s2r/real2sim/importers").glob("*.py")),
    *sorted((ROOT / "src/r2s2r/real2sim/qc").glob("*.py")),
    ROOT / "src/r2s2r/cli/world.py",
]
# A vendor's joint, link and camera names, the reference datasets' camera keys, and the colour
# words a stacking task's objects go by.
SPECIFIC = re.compile(
    r"\b(joint[0-9]+|link[0-9]+|gripper_(joint|link|base)\w*|camera_link|"
    r"cam_(high|left|right)\w*|red|yellow|purple)\b"
)


@pytest.mark.fast
def test_no_engine_names_a_joint_a_link_a_camera_or_an_object():
    assert len(ENGINES) >= 14
    found = []
    for path in ENGINES:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for match in SPECIFIC.finditer(line):
                found.append(f"{path.relative_to(ROOT)}:{number}: {match.group(0)}")
    assert found == []
