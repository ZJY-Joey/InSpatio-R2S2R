from __future__ import annotations

import dataclasses
import json
import struct
import threading
import types

import numpy as np
from tests.unit.deploy._piper_urdf import write_test_urdf

import r2s2r.deploy.robots.models  # noqa: F401
from r2s2r.deploy.robots.models.utils import RobotVisConfig, UrdfScene
from r2s2r.deploy.robots.models.zoo.agilex_piper import AgilexPiper
from r2s2r.deploy.robots.registry import ROBOT_REGISTRY
from r2s2r.deploy.ui.console.server import ConsoleRequestHandler


def _decode_blob(blob: bytes) -> tuple[list[str], np.ndarray]:
    assert blob[:8] == b"INSPXFM1"
    n_frames, n_geoms, hdr_len = struct.unpack("<III", blob[8:20])
    keys = json.loads(blob[20 : 20 + hdr_len].decode("utf-8"))
    floats = np.frombuffer(blob[20 + hdr_len :], dtype="<f4")
    assert floats.size == n_frames * n_geoms * 16
    return keys, floats.reshape(n_frames, n_geoms, 4, 4)


def test_all_transforms_blob_roundtrip_matches_transforms(monkeypatch, tmp_path):
    import trimesh

    urdf = write_test_urdf(tmp_path, visual=True)
    meshes = urdf.parent.parent / "meshes"
    meshes.mkdir()
    trimesh.creation.box(extents=(0.02, 0.02, 0.02)).export(meshes / "link1.STL")
    monkeypatch.setattr(AgilexPiper, "VISUAL_URDF", urdf)
    scene = UrdfScene(ROBOT_REGISTRY.build("agilex_piper"))
    seq = np.stack([np.full(14, 0.1 * f, dtype=np.float32) for f in range(4)])

    keys, mats = _decode_blob(scene.all_transforms_blob(seq))

    # Key order must come from transforms() itself so it matches the float layout.
    arms0 = scene.transforms(seq[0])
    expected_keys = [f"{part}/{geom}" for part in arms0 for geom in arms0[part]]
    assert len(expected_keys) == 2  # One box per arm, so the matrix checks exercise geometry.
    assert keys == expected_keys
    assert mats.shape[0] == seq.shape[0]
    assert mats.shape[1] == len(expected_keys)

    # Every frame's decoded matrices equal a fresh transforms() call.
    for f in range(seq.shape[0]):
        arms = scene.transforms(seq[f])
        for g, key in enumerate(keys):
            part, geom = key.split("/", 1)
            np.testing.assert_allclose(mats[f, g], np.asarray(arms[part][geom]), rtol=0, atol=1e-5)


def test_all_transforms_blob_holds_scene_lock_for_entire_batch():
    scene = object.__new__(UrdfScene)
    scene._lock = threading.RLock()
    lock_owned_before_each_frame: list[bool] = []

    def fake_transforms(self, _qpos):
        lock_owned_before_each_frame.append(self._lock._is_owned())
        with self._lock:
            return {"arm": {"geom": np.eye(4).tolist()}}

    scene.transforms = types.MethodType(fake_transforms, scene)

    scene.all_transforms_blob(np.zeros((3, 1), dtype=np.float32))

    assert lock_owned_before_each_frame == [True, True, True, True]


def test_console_serves_an_empty_3d_view_when_the_robot_meshes_are_missing(console, tmp_path):
    """The robot meshes are not in git. Without them the 3D view is empty; the console runs."""
    robot = console.runtime.robot
    urdf = write_test_urdf(tmp_path, visual=True)
    parts = tuple(dataclasses.replace(part, urdf_path=urdf) for part in robot.vis_config.parts)
    ConsoleRequestHandler.ctx.scene = UrdfScene(
        types.SimpleNamespace(name=robot.name, vis_config=RobotVisConfig(parts=parts))
    )

    meshes = console.get("/api/meshes")
    scene = console.get("/api/scene")
    mesh = console.get("/meshes/agilex_piper%2Flink1.STL?format=INSPMSH1")

    assert meshes.status == 200
    assert meshes.json == {"available": True, "meshes": [], "arms": ["left_arm", "right_arm"]}
    assert scene.status == 200
    assert scene.json == {"available": True, "arms": {"left_arm": {}, "right_arm": {}}}
    assert mesh.status == 404
    assert console.get("/api/status").status == 200
