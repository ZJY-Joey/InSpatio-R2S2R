"""Synthetic UR frame convention, telemetry and registration checks."""

import json

import numpy as np
import pytest

from r2s2r.real2sim.calibration.ur_snapshot import factory_fk, register
from r2s2r.real2sim.importers.station_rig import load_calibration

pytestmark = pytest.mark.fast


def test_raw_dh_uses_joint_offsets_and_cancelling_translations():
    dh = np.zeros((4, 6))
    dh[0, 0] = np.pi / 2
    dh[1, 0] = 0.25
    dh[2, :3] = [-120, 190, -69.5]
    dh[3, 2] = np.pi / 2
    actual = factory_fk(dh, np.zeros(6))
    expected = [[0, 0, 1, 0], [1, 0, 0, 0.25], [0, 1, 0, 0.5], [0, 0, 0, 1]]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    with pytest.raises(ValueError, match="six joint"):
        factory_fk(dh, np.zeros(5))


def snapshot(folder, offset=0):
    def write(name, value):
        path = folder / name
        path.write_text(json.dumps(value))
        return path

    urdf = folder / "model.urdf"
    parts = ['<robot name="synthetic"><link name="root"/>']

    def joint(parent, child, rpy, kind="fixed"):
        parts.append(
            f'<link name="{child}"/><joint name="to_{child}" type="{kind}">'
            f'<parent link="{parent}"/><child link="{child}"/>'
            f'<origin rpy="{rpy}"/><axis xyz="0 0 1"/></joint>'
        )

    joint("root", "base", f"0 0 {np.pi}")
    parent = "base"
    for index in range(6):
        child = f"axis_{index}"
        joint(parent, child, "0 0 0", "revolute")
        parent = child
    joint(parent, "flange", f"0 {-np.pi / 2} {-np.pi / 2}")
    joint("flange", "tool0", f"{np.pi / 2} 0 {np.pi / 2}")
    urdf.write_text("".join(parts) + "</robot>")
    tcp = np.eye(4)
    kin = {"DH": np.zeros((4, 6)).tolist(), "tcp_offset_m_rotvec_rad": [offset] * 6}
    write("geometry.json", {"table": {}})
    write("factory_kinematics.json", {"DH": kin["DH"], "samples": [{"tcp_offset": [0] * 6}]})
    intr = {
        "K": np.eye(3).tolist(),
        "intrinsics": {"width": 8, "height": 8, "distortion_coefficients": [0] * 5},
    }
    x = np.eye(4)
    x[:3, 3] = [0.01, -0.02, 0.03]
    hand = write("handeye.json", {"T_flange_wrist": x.tolist()})
    a = np.eye(4)
    a[:3, :3] = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
    frames = []
    for index in range(2):
        base = np.eye(4)
        base[:3, 3] = [0.2 + 0.001 * index, 0.4, 0]
        frames.append(
            {
                "source": f"sample{index}",
                "robot": {
                    "actual_q_rad": [0] * 6,
                    "actual_TCP_pose_m_rotvec_rad": [0] * 6,
                    "T_base_tcp": tcp.tolist(),
                    "frame_pair": index,
                },
                "estimates_for_this_pose": {
                    "T_table_wrist": (base @ a @ x).tolist(),
                    "T_table_opst": np.eye(4).tolist(),
                },
            }
        )
    write(
        "parameters.json",
        {
            "robot_kinematics": kin,
            "geometry": {"table": {}},
            "observations": frames,
            "camera_profiles": {"opst_cam": intr, "wrist_cam": intr},
        },
    )
    return folder, urdf, hand, folder / "provisional"


def test_flange_inverse_root_convention_and_frozen_anchor(tmp_path):
    args = snapshot(tmp_path)
    report = register(*args)
    assert report["status"] == "provisional"
    first, second = report["frames"]
    assert first["base_tilt_deg"] == pytest.approx(0)
    assert first["without_tool_flange_tilt_deg"] == pytest.approx(90)
    assert second["T_table_base"][0][3] == pytest.approx(0.201)
    rig = load_calibration(args[-1] / "calibration.json", {"arm": args[1]})
    np.testing.assert_allclose(rig.bases["arm"][:3, 3], [0.2, 0.4, 0], atol=1e-12)
    np.testing.assert_allclose(rig.bases["arm"][:3, :3], np.diag([-1, -1, 1]), atol=1e-12)
    assert rig.cameras["arm"].link == "axis_5"
    np.testing.assert_allclose(rig.cameras["arm"].pose[:3, 3], [-0.02, 0.03, 0.01], atol=1e-12)


def test_nonzero_tcp_and_mismatched_feedback_rejected(tmp_path):
    with pytest.raises(ValueError, match="active TCP"):
        register(*snapshot(tmp_path, 0.001))
    args = snapshot(tmp_path)
    path = tmp_path / "parameters.json"
    data = json.loads(path.read_text())
    data["observations"][0]["robot"]["actual_TCP_pose_m_rotvec_rad"][0] = 0.1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="telemetry"):
        register(*args)
