"""Policy command freshness in the station node: judged on the monotonic clock (V4)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from r2s2r.hardware.piper.ros2.client import RosLink
from r2s2r.hardware.piper.ros2.node import MONOTONIC_FRAME, command_origin_ns

pytestmark = pytest.mark.fast

MS = 1_000_000
MAX_AGE = 50 * MS
WALL = 1_800_000_000 * 1_000_000_000  # some wall-clock time
MONO = 5_000 * 1_000_000_000  # some monotonic time on the same host


def frame(sent_monotonic_ns: int) -> str:
    return f"{MONOTONIC_FRAME}{sent_monotonic_ns}"


def test_a_fresh_monotonic_command_keeps_its_send_time() -> None:
    sent = MONO - 10 * MS
    assert command_origin_ns(WALL - 10 * MS, frame(sent), WALL, MONO, MAX_AGE) == sent


def test_a_stale_monotonic_command_is_dropped() -> None:
    sent = MONO - 51 * MS
    assert command_origin_ns(WALL - 51 * MS, frame(sent), WALL, MONO, MAX_AGE) is None
    assert command_origin_ns(WALL, frame(MONO + MS), WALL, MONO, MAX_AGE) is None  # future


@pytest.mark.parametrize("step_ns", [-3_600 * 10**9, -40 * MS, 40 * MS, 3_600 * 10**9])
def test_wall_clock_steps_do_not_change_a_monotonic_verdict(step_ns: int) -> None:
    # Sent 2 s ago on the monotonic clock: stale whatever the wall clock did since.
    stale = MONO - 2_000 * MS
    assert command_origin_ns(WALL - 2_000 * MS, frame(stale), WALL + step_ns, MONO, MAX_AGE) is None
    # Sent 5 ms ago: fresh, even though the wall clock now disagrees about its age.
    fresh = MONO - 5 * MS
    assert command_origin_ns(WALL - 5 * MS, frame(fresh), WALL + step_ns, MONO, MAX_AGE) == fresh


def test_a_backward_wall_step_cannot_refresh_a_queued_monotonic_command() -> None:
    # Queued for 1 s while the wall clock was set back by 1 s: the wall stamp looks brand new.
    sent_wall, sent_mono = WALL, MONO - 1_000 * MS
    now_wall = WALL  # = sent_wall + 1 s real time - 1 s step
    assert command_origin_ns(sent_wall, frame(sent_mono), now_wall, MONO, MAX_AGE) is None


def test_a_malformed_monotonic_frame_is_dropped() -> None:
    assert command_origin_ns(WALL, f"{MONOTONIC_FRAME}abc", WALL, MONO, MAX_AGE) is None


def test_wall_stamped_commands_fall_back_within_bounds() -> None:
    assert command_origin_ns(WALL - 10 * MS, "", WALL, MONO, MAX_AGE) == MONO - 10 * MS
    assert command_origin_ns(WALL - 51 * MS, "", WALL, MONO, MAX_AGE) is None
    assert command_origin_ns(WALL + MS, "", WALL, MONO, MAX_AGE) is None  # from the future
    assert command_origin_ns(0, "", WALL, MONO, MAX_AGE) is None  # unstamped


class Message:
    def __init__(self):
        self.header = SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0), frame_id="")
        self.name: list[str] = []
        self.position: list[float] = []


class Publisher:
    def __init__(self):
        self.sent: list = []

    def publish(self, msg):
        self.sent.append(msg)


def test_the_client_stamps_its_monotonic_send_time() -> None:
    link = RosLink("/test/piper")
    link._msgs = {"JointState": Message}
    link._pubs = {"left": Publisher()}
    before = time.monotonic_ns()
    link._publish("left", [0.0] * 7, 1)
    after = time.monotonic_ns()
    (msg,) = link._pubs["left"].sent
    assert msg.header.frame_id.startswith(MONOTONIC_FRAME)
    sent = int(msg.header.frame_id[len(MONOTONIC_FRAME) :])
    assert before <= sent <= after
    stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
    origin = command_origin_ns(stamp, msg.header.frame_id, time.time_ns(), after, MAX_AGE)
    assert origin == sent
