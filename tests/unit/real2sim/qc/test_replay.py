"""What a replay is given: joint targets per arm from the recorded commands."""

from __future__ import annotations

import numpy as np
import pytest

from r2s2r.real2sim.qc import replay

pytestmark = pytest.mark.fast


def test_commands_become_joint_targets_with_the_fingers_at_their_factors(
    world_parts, world_station, world_pair, tmp_path
):
    log, _, _, _ = world_parts.transfer_episode(world_station, world_pair)
    path = replay.prepare(world_station, log, tmp_path / "run/commands.npz")
    data = np.load(path)
    assert float(data["t_start"]) == 0.0 and float(data["t_end"]) == pytest.approx(6.0)
    times, rows = log.command["right"]
    assert data["right.times"] == pytest.approx(times) and data["right.targets"].shape == (
        len(times),
        5,
    )
    assert data["right.targets"][:, :3] == pytest.approx(rows[:, :3])
    assert data["right.targets"][:, 3] == pytest.approx(rows[:, 3] / 2)  # one finger each way
    assert data["right.targets"][:, 4] == pytest.approx(-rows[:, 3] / 2)
    # Before the first command the arm holds its first measured row.
    assert data["left.initial"] == pytest.approx([0.0, 0.0, 0.0, 0.04, -0.04])
    assert data["right.initial"][:3] == pytest.approx(log.feedback["right"][1][0, :3])
