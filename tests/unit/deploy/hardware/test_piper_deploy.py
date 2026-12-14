"""Policy deployment profile for the Piper ROS2 adapter; no ROS, server or hardware."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import r2s2r.deploy.robots.models  # noqa: F401 - register the robot models
from r2s2r.deploy.core import msgpack_numpy
from r2s2r.deploy.robots.registry import ROBOT_REGISTRY
from r2s2r.deploy.runtime.config import load_config
from r2s2r.deploy.runtime.policy_client.base import PolicyRequestError
from r2s2r.deploy.runtime.policy_client.starvla import StarVlaPolicyClient
from r2s2r.deploy.runtime.transport.device_contract import SETBOOL_SERVICES, STATUS_FIELDS

_CONFIG = (
    Path(__file__).resolve().parents[4]
    / "src/r2s2r/deploy/runtime/configs/piper/models/pi05_qpos.py"
)


class _Socket:
    def __init__(self):
        self.sent = []

    def send(self, data):
        self.sent.append(msgpack_numpy.unpackb(data))

    def recv(self):
        actions = np.zeros((1, 50, 14), np.float32)
        return msgpack_numpy.packb({"status": "ok", "data": {"actions": actions}})


def test_deploy_profile_sends_three_views_in_model_order_and_uses_policy_control():
    config = load_config(_CONFIG)
    robot = ROBOT_REGISTRY.build(config.robot.type)
    keys = config.policy.backend_options.camera_keys
    assert keys == [camera.observation_key for camera in robot.observation_schema.cameras]
    # One session: leader teaching and policy control are both offered.
    assert set(SETBOOL_SERVICES) <= set(config.transport.device_hardware_operations)
    assert config.transport.device_cycle
    assert not config.transport.get("real_commands_disabled_reason")
    assert next(iter(config.inference_strategies)) == "async"
    assert {"source", "command_clipped"} <= set(STATUS_FIELDS)
    assert config.inference_strategies["sync"]["args"]["execute_horizon"] == 20
    assert config.inference_strategies["sync"]["args"]["sync_wait_ignore_gripper"] is True

    socket = _Socket()
    client = StarVlaPolicyClient.__new__(StarVlaPolicyClient)
    client._camera_key, client._unnorm_key, client._camera_keys = None, None, list(keys)
    client._ws, client._packer = socket, msgpack_numpy.Packer()
    images = {key: np.full((480, 640, 3), i, np.uint8) for i, key in enumerate(reversed(keys))}
    state = np.arange(14, dtype=np.float32)
    result = client.infer({"images": images, "state": state, "prompt": "Stack the blocks"})
    assert result["actions"].shape == (50, 14)
    example = socket.sent[0]["payload"]["examples"][0]
    assert [int(view[0, 0, 0]) for view in example["image"]] == [2, 1, 0]
    assert example["lang"] == "Stack the blocks"
    np.testing.assert_array_equal(example["state"], state)

    del images[keys[1]]
    with pytest.raises(PolicyRequestError, match="lacks camera"):
        client.infer({"images": images, "state": state, "prompt": "x"})
