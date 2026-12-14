"""Read-only station checks: CAN receivers and programs that hold the arms."""

from __future__ import annotations

import pytest

from r2s2r.real2sim.capture import preflight

pytestmark = pytest.mark.fast

RCVLIST = """
receive list 'rx_all':
  (vcan0: no entry)
  device   can_id   can_mask  function  userdata   matches  ident
   can3     000      00000000  000000004a2b3c4d  0000000000000000      12  raw
   can2     000      00000000  000000004a2b3c4e  0000000000000000       0  raw
receive list 'rx_fil':
  (any: no entry)
"""


def test_can_receivers_are_found_per_channel():
    assert preflight.can_receivers(["can3"], RCVLIST)[0].startswith("can3")
    assert len(preflight.can_receivers(["can2", "can3"], RCVLIST)) == 2
    assert preflight.can_receivers(["can0"], RCVLIST) == []


def test_programs_that_use_the_arms_are_reported():
    procs = [(10, "python3 piper_ros2_bridge.py --can can3"), (11, "python3 train.py")]
    found = preflight.blocking_programs(procs)
    assert found == ["10: python3 piper_ros2_bridge.py --can can3"]
    assert preflight.blocking_programs([(11, "python3 train.py")]) == []


def test_the_ros2_station_node_and_camera_publisher_block_direct_motion():
    procs = [
        (20, "python -m r2s2r.hardware.piper.ros2.node --backend socketcan"),
        (21, "python -m r2s2r.hardware.piper.ros2.cameras run/cameras"),
        (22, "python -m r2s2r.deploy.robots.piper.ros2.node --backend socketcan"),
        (23, "python -m r2s2r.deploy.station.station_check cfg.py"),
    ]
    assert [line.split(":")[0] for line in preflight.blocking_programs(procs)] == ["20", "21", "22"]


ISAAC = {"available": True, "utilization": [3], "apps": ["123, /envs/isaacsim6/bin/python, 628"]}


def test_simulator_jobs_refuse_motion_unless_light_ones_are_allowed():
    problems, warnings = preflight.simulator_load(ISAAC, 2.4, 12)
    assert problems == ["simulator jobs on the GPU: ['123, /envs/isaacsim6/bin/python, 628']"]
    assert warnings == []
    problems, warnings = preflight.simulator_load(ISAAC, 2.4, 12, allow_light=True)
    assert problems == [] and "allowed by the operator" in warnings[0]
    busy_gpu = {**ISAAC, "utilization": [preflight.HEAVY_GPU_UTILIZATION]}
    assert "busy host" in preflight.simulator_load(busy_gpu, 2.4, 12, allow_light=True)[0][0]
    assert "busy host" in preflight.simulator_load(ISAAC, 10.0, 12, allow_light=True)[0][0]
    other = {"available": True, "utilization": [0], "apps": ["9, python train.py, 900"]}
    assert preflight.simulator_load(other, 1.0, 12) == ([], [])
    assert preflight.simulator_load({"available": False}, 1.0, 12) == ([], [])


def test_the_preflight_records_whether_light_simulator_jobs_were_allowed(monkeypatch):
    monkeypatch.setattr(preflight, "blocking_programs", list)
    monkeypatch.setattr(preflight, "camera_users", list)
    monkeypatch.setattr(preflight, "can_receivers", lambda channels: [])
    monkeypatch.setattr(preflight, "tx_queue_len", lambda channel: 128)
    monkeypatch.setattr(preflight, "gpu_jobs", lambda: ISAAC)
    monkeypatch.setattr(preflight.os, "getloadavg", lambda: (2.4, 3.0, 2.9))
    monkeypatch.setattr(preflight.os, "cpu_count", lambda: 12)
    strict = preflight.preflight(["can2", "can3"])
    assert not strict["ok"] and not strict["allow_light_sim_jobs"]
    allowed = preflight.preflight(["can2", "can3"], allow_light_sim_jobs=True)
    assert allowed["ok"] and allowed["allow_light_sim_jobs"] and allowed["warnings"]


def sysfs(tmp_path, adapters: dict[str, str]):
    """A stand-in for /sys/class/net: CAN interfaces on USB adapters with these serials, and an
    Ethernet port."""
    net = tmp_path / "class" / "net"
    net.mkdir(parents=True)
    for k, (name, serial) in enumerate(adapters.items()):
        usb = tmp_path / "devices" / f"3-2.{k}"
        (usb / f"3-2.{k}:1.0").mkdir(parents=True)
        (usb / "serial").write_text(serial + "\n")
        (net / name).mkdir()
        (net / name / "type").write_text("280\n")
        (net / name / "device").symlink_to(usb / f"3-2.{k}:1.0")
    (net / "eno1").mkdir()
    (net / "eno1" / "type").write_text("1\n")
    return net


def test_an_arm_bound_by_its_adapter_serial_follows_it_when_the_interfaces_are_renamed(tmp_path):
    before = {"can2": "RIGHT", "can3": "LEFT", "can0": "LEADER-L", "can1": "LEADER-R"}
    net = sysfs(tmp_path / "a", before)
    assert preflight.can_adapters(net) == before  # the Ethernet port is not a CAN interface
    by_serial = {"left": {"usb_serial": "LEFT"}, "right": {"usb_serial": "RIGHT"}}
    found = preflight.resolve_channels(by_serial, preflight.can_adapters(net))
    assert found == {
        "left": {"channel": "can3", "usb_serial": "LEFT"},
        "right": {"channel": "can2", "usb_serial": "RIGHT"},
    }
    # After a restart the same adapters come up under other names.
    after = {"can1": "LEFT", "can0": "RIGHT", "can3": "LEADER-L", "can2": "LEADER-R"}
    renamed = preflight.can_adapters(sysfs(tmp_path / "b", after))
    found = preflight.resolve_channels(by_serial, renamed)
    assert {side: a["channel"] for side, a in found.items()} == {"left": "can1", "right": "can0"}
    # Bound by name alone, the arms would now be the leaders: the record shows whose adapter.
    by_name = {"left": {"channel": "can3"}, "right": {"interface": "can2"}}
    stale = preflight.resolve_channels(by_name, renamed)
    assert stale["left"] == {"channel": "can3", "usb_serial": "LEADER-L"}
    # Bound by both, a renamed interface is refused.
    both = {"left": {"channel": "can3", "usb_serial": "LEFT"}, "right": {"usb_serial": "RIGHT"}}
    assert preflight.resolve_channels(both, before)["left"]["channel"] == "can3"
    with pytest.raises(ValueError, match="left arm: its adapter is can1 now, not can3"):
        preflight.resolve_channels(both, renamed)


def test_bindings_that_do_not_single_out_an_adapter_are_refused():
    adapters = {"can0": "A", "can1": "B", "can2": "B"}
    with pytest.raises(ValueError, match="left arm: 0 CAN adapters"):
        preflight.resolve_channels({"left": {"usb_serial": "Z"}}, adapters)
    with pytest.raises(ValueError, match="left arm: 2 CAN adapters"):
        preflight.resolve_channels({"left": {"usb_serial": "B"}}, adapters)
    with pytest.raises(ValueError, match="need its usb_serial or its channel"):
        preflight.resolve_channels({"left": {}}, adapters)
    with pytest.raises(ValueError, match="Two arms on one CAN interface"):
        preflight.resolve_channels(
            {"left": {"usb_serial": "A"}, "right": {"channel": "can0"}}, adapters
        )
