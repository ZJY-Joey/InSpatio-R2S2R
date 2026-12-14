#!/usr/bin/env python3
"""Procedurally generate 100% open-source watertight STL meshes and dual-arm MuJoCo scene XML."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np


def _box_triangles(
    size_xyz: tuple[float, float, float], center_xyz: tuple[float, float, float]
) -> np.ndarray:
    """Return `(12, 3, 3)` outward-wound triangles for an axis-aligned box."""
    hx, hy, hz = size_xyz[0] * 0.5, size_xyz[1] * 0.5, size_xyz[2] * 0.5
    cx, cy, cz = center_xyz
    v = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # -Z bottom
            [4, 5, 6],
            [4, 6, 7],  # +Z top
            [0, 1, 5],
            [0, 5, 4],  # -Y front
            [2, 3, 7],
            [2, 7, 6],  # +Y back
            [0, 4, 7],
            [0, 7, 3],  # -X left
            [1, 2, 6],
            [1, 6, 5],  # +X right
        ],
        dtype=np.int32,
    )
    return v[faces]


def _cylinder_triangles(radius: float, height: float, n_seg: int = 24) -> np.ndarray:
    """Return outward-wound triangles for a cylinder resting on z=0..height."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    tris: list[list[list[float]]] = []
    bot_c = [0.0, 0.0, 0.0]
    top_c = [0.0, 0.0, height]
    for i in range(n_seg):
        a0, a1 = float(angles[i]), float(angles[(i + 1) % n_seg])
        b0 = [radius * math.cos(a0), radius * math.sin(a0), 0.0]
        b1 = [radius * math.cos(a1), radius * math.sin(a1), 0.0]
        t0 = [radius * math.cos(a0), radius * math.sin(a0), height]
        t1 = [radius * math.cos(a1), radius * math.sin(a1), height]
        # Bottom (-Z outward)
        tris.append([bot_c, b1, b0])
        # Top (+Z outward)
        tris.append([top_c, t0, t1])
        # Side wall
        tris.append([b0, b1, t1])
        tris.append([b0, t1, t0])
    return np.asarray(tris, dtype=np.float64)


def _write_binary_stl(path: Path, tris: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = b"R2S2R procedural watertight STL".ljust(80, b" ")
    n = int(tris.shape[0])
    chunks = [header, struct.pack("<I", n)]
    for tri in tris:
        nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        norm_len = float(np.linalg.norm(nrm))
        if norm_len > 1e-12:
            nrm = nrm / norm_len
        chunks.append(
            struct.pack(
                "<12fH",
                float(nrm[0]),
                float(nrm[1]),
                float(nrm[2]),
                float(tri[0, 0]),
                float(tri[0, 1]),
                float(tri[0, 2]),
                float(tri[1, 0]),
                float(tri[1, 1]),
                float(tri[1, 2]),
                float(tri[2, 0]),
                float(tri[2, 1]),
                float(tri[2, 2]),
                0,
            )
        )
    path.write_bytes(b"".join(chunks))


def generate_demo_assets(demo_dir: Path) -> None:
    mesh_dir = demo_dir / "assets" / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hollow shallow bin (0.26 x 0.18 x 0.085 m, wall=0.008 m, floor=0.006 m)
    len_x, len_y, len_z, t, fl = 0.26, 0.18, 0.085, 0.008, 0.006
    bin_tris = np.concatenate(
        [
            _box_triangles((len_x, len_y, fl), (0.0, 0.0, fl * 0.5)),
            _box_triangles(
                (len_x, t, len_z - fl), (0.0, +(len_y - t) * 0.5, fl + (len_z - fl) * 0.5)
            ),
            _box_triangles(
                (len_x, t, len_z - fl), (0.0, -(len_y - t) * 0.5, fl + (len_z - fl) * 0.5)
            ),
            _box_triangles(
                (t, len_y - 2 * t, len_z - fl), (+(len_x - t) * 0.5, 0.0, fl + (len_z - fl) * 0.5)
            ),
            _box_triangles(
                (t, len_y - 2 * t, len_z - fl), (-(len_x - t) * 0.5, 0.0, fl + (len_z - fl) * 0.5)
            ),
        ],
        axis=0,
    )
    _write_binary_stl(mesh_dir / "bin_shallow_vis.stl", bin_tris)

    # 2. Procedural solid items (all outward-wound, bottom-center origin z=0)
    _write_binary_stl(mesh_dir / "can_tall_vis.stl", _cylinder_triangles(0.028, 0.095))
    _write_binary_stl(
        mesh_dir / "box_carton_vis.stl", _box_triangles((0.064, 0.044, 0.080), (0.0, 0.0, 0.040))
    )
    _write_binary_stl(
        mesh_dir / "bar_flat_vis.stl", _box_triangles((0.110, 0.036, 0.020), (0.0, 0.0, 0.010))
    )
    _write_binary_stl(
        mesh_dir / "box_long_vis.stl", _box_triangles((0.120, 0.042, 0.038), (0.0, 0.0, 0.019))
    )

    # 3. Dual-arm 6-DOF (X, Y, Z, Rx, Ry, Rz) + Parallel Jaw MuJoCo MJCF scene
    mjcf = """<mujoco model="inspatio_dual_arm_pickbin_demo">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.004" integrator="implicitfast" cone="elliptic" impratio="6" gravity="0 0 -9.81">
    <flag multiccd="enable"/>
  </option>

  <visual>
    <global offwidth="320" offheight="240"/>
  </visual>

  <default>
    <geom condim="4" friction="1.1 0.01 0.002" solref="0.008 1" solimp="0.95 0.99 0.001"/>
    <position kp="600" kv="60" forcerange="-80 80"/>
  </default>

  <asset>
    <texture name="wood_tex" type="2d" builtin="flat" rgb1="0.80 0.72 0.60" width="64" height="64"/>
    <material name="table_mat" texture="wood_tex" roughness="0.7" reflectance="0.05"/>
    <material name="bin_mat" rgba="0.18 0.42 0.72 1.0" roughness="0.5"/>
    <material name="arm_left_mat" rgba="0.22 0.25 0.30 1.0"/>
    <material name="arm_right_mat" rgba="0.28 0.32 0.38 1.0"/>
    <material name="pad_mat" rgba="0.12 0.12 0.12 1.0"/>
    <mesh name="bin_mesh" file="meshes/bin_shallow_vis.stl"/>
    <mesh name="can_mesh" file="meshes/can_tall_vis.stl"/>
    <mesh name="carton_mesh" file="meshes/box_carton_vis.stl"/>
    <mesh name="flat_mesh" file="meshes/bar_flat_vis.stl"/>
    <mesh name="long_mesh" file="meshes/box_long_vis.stl"/>
  </asset>

  <worldbody>
    <light pos="0 -0.2 1.5" dir="0 0.1 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="0.4 0.4 1.2" dir="-0.3 -0.3 -1" diffuse="0.4 0.4 0.4"/>

    <!-- Overhead angled front RGB-D camera covering full tabletop -->
    <camera name="front" pos="0.0 -0.52 0.76" xyaxes="1 0 0 0 0.78 0.625" fovy="58"/>

    <!-- Tabletop surface at z = 0 -->
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.65 0.50 0.025" material="table_mat"/>

    <!-- LEFT 6-DOF Manipulator + Parallel Jaw (parked outside tabletop ROI at x=-0.42, y=-0.32, z=0.24) -->
    <body name="left_base" pos="0 0 0" gravcomp="1">
      <joint name="left_x" type="slide" axis="1 0 0" range="-0.55 0.18" damping="6"/>
      <joint name="left_y" type="slide" axis="0 1 0" range="-0.42 0.35" damping="6"/>
      <joint name="left_z" type="slide" axis="0 0 1" range="0.004 0.42" damping="6"/>
      <joint name="left_rx" type="hinge" axis="1 0 0" range="-0.9 0.9" damping="3"/>
      <joint name="left_ry" type="hinge" axis="0 1 0" range="-0.9 0.9" damping="3"/>
      <joint name="left_rz" type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="3"/>
      <inertial pos="0 0 0.12" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="left_wrist" type="cylinder" pos="0 0 0.10" size="0.024 0.03" material="arm_left_mat" contype="0" conaffinity="0"/>
      <geom name="left_palm" type="box" pos="0 0 0.068" size="0.048 0.015 0.008" material="arm_left_mat" contype="0" conaffinity="0"/>
      <site name="left_tip" pos="0 0 0.0" size="0.006" rgba="0.2 0.9 0.3 0.6"/>
      <camera name="left_wrist_cam" pos="0 -0.035 0.11" xyaxes="1 0 0 0 1 0" fovy="62"/>

      <body name="left_finger_l" pos="0 0 0.032" gravcomp="1">
        <joint name="left_grip_l" type="slide" axis="1 0 0" range="0.006 0.052" damping="6"/>
        <inertial pos="0 0 0" mass="0.08" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="left_pad_l" type="box" pos="0.005 0 0" size="0.005 0.014 0.032" material="pad_mat" friction="2.0 0.02 0.005"/>
      </body>
      <body name="left_finger_r" pos="0 0 0.032" gravcomp="1">
        <joint name="left_grip_r" type="slide" axis="-1 0 0" range="0.006 0.052" damping="6"/>
        <inertial pos="0 0 0" mass="0.08" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="left_pad_r" type="box" pos="-0.005 0 0" size="0.005 0.014 0.032" material="pad_mat" friction="2.0 0.02 0.005"/>
      </body>
    </body>

    <!-- RIGHT 6-DOF Manipulator + Parallel Jaw (parked outside tabletop ROI at x=+0.42, y=-0.32, z=0.24) -->
    <body name="right_base" pos="0 0 0" gravcomp="1">
      <joint name="right_x" type="slide" axis="1 0 0" range="-0.18 0.55" damping="6"/>
      <joint name="right_y" type="slide" axis="0 1 0" range="-0.42 0.35" damping="6"/>
      <joint name="right_z" type="slide" axis="0 0 1" range="0.004 0.42" damping="6"/>
      <joint name="right_rx" type="hinge" axis="1 0 0" range="-0.9 0.9" damping="3"/>
      <joint name="right_ry" type="hinge" axis="0 1 0" range="-0.9 0.9" damping="3"/>
      <joint name="right_rz" type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="3"/>
      <inertial pos="0 0 0.12" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="right_wrist" type="cylinder" pos="0 0 0.10" size="0.024 0.03" material="arm_right_mat" contype="0" conaffinity="0"/>
      <geom name="right_palm" type="box" pos="0 0 0.068" size="0.048 0.015 0.008" material="arm_right_mat" contype="0" conaffinity="0"/>
      <site name="right_tip" pos="0 0 0.0" size="0.006" rgba="0.2 0.6 0.9 0.6"/>
      <camera name="right_wrist_cam" pos="0 -0.035 0.11" xyaxes="1 0 0 0 1 0" fovy="62"/>

      <body name="right_finger_l" pos="0 0 0.032" gravcomp="1">
        <joint name="right_grip_l" type="slide" axis="1 0 0" range="0.006 0.052" damping="6"/>
        <inertial pos="0 0 0" mass="0.08" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="right_pad_l" type="box" pos="0.005 0 0" size="0.005 0.014 0.032" material="pad_mat" friction="2.0 0.02 0.005"/>
      </body>
      <body name="right_finger_r" pos="0 0 0.032" gravcomp="1">
        <joint name="right_grip_r" type="slide" axis="-1 0 0" range="0.006 0.052" damping="6"/>
        <inertial pos="0 0 0" mass="0.08" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="right_pad_r" type="box" pos="-0.005 0 0" size="0.005 0.014 0.032" material="pad_mat" friction="2.0 0.02 0.005"/>
      </body>
    </body>

    <!-- Hollow 5-slab container (mass 0.45 kg so realistic impacts test stability) -->
    <body name="bin_shallow" pos="0.0 0.10 0.0">
      <freejoint name="bin_free"/>
      <inertial pos="0 0 0.025" mass="0.45" diaginertia="0.0025 0.0035 0.0050"/>
      <geom name="bin_vis" type="mesh" mesh="bin_mesh" material="bin_mat" contype="0" conaffinity="0"/>
      <geom name="bin_floor" type="box" pos="0 0 0.003" size="0.130 0.090 0.003" rgba="0 0 0 0"/>
      <geom name="bin_wall_py" type="box" pos="0 0.086 0.0455" size="0.130 0.004 0.0395" rgba="0 0 0 0"/>
      <geom name="bin_wall_ny" type="box" pos="0 -0.086 0.0455" size="0.130 0.004 0.0395" rgba="0 0 0 0"/>
      <geom name="bin_wall_px" type="box" pos="0.126 0 0.0455" size="0.004 0.082 0.0395" rgba="0 0 0 0"/>
      <geom name="bin_wall_nx" type="box" pos="-0.126 0 0.0455" size="0.004 0.082 0.0395" rgba="0 0 0 0"/>
    </body>

    <!-- Four diverse manipulable objects (placed on table or parked off-table per regime) -->
    <body name="item_can" pos="-0.22 -0.04 0.0">
      <freejoint name="item_can_free"/>
      <inertial pos="0 0 0.0475" mass="0.12" diaginertia="0.00012 0.00012 0.00005"/>
      <geom name="item_can_vis" type="mesh" mesh="can_mesh" rgba="0.86 0.16 0.16 1.0" contype="0" conaffinity="0"/>
      <geom name="item_can_col" type="cylinder" pos="0 0 0.0475" size="0.028 0.0475" rgba="0 0 0 0" friction="1.4 0.01 0.002"/>
    </body>

    <body name="item_carton" pos="0.22 -0.04 0.0">
      <freejoint name="item_carton_free"/>
      <inertial pos="0 0 0.040" mass="0.14" diaginertia="0.00014 0.00012 0.00009"/>
      <geom name="item_carton_vis" type="mesh" mesh="carton_mesh" rgba="0.16 0.68 0.34 1.0" contype="0" conaffinity="0"/>
      <geom name="item_carton_col" type="box" pos="0 0 0.040" size="0.032 0.022 0.040" rgba="0 0 0 0" friction="1.4 0.01 0.002"/>
    </body>

    <body name="item_flat_bar" pos="-0.20 -0.14 0.0">
      <freejoint name="item_flat_free"/>
      <inertial pos="0 0 0.010" mass="0.06" diaginertia="0.00002 0.00007 0.00008"/>
      <geom name="item_flat_vis" type="mesh" mesh="flat_mesh" rgba="0.52 0.24 0.08 1.0" contype="0" conaffinity="0"/>
      <geom name="item_flat_col" type="box" pos="0 0 0.010" size="0.055 0.018 0.010" rgba="0 0 0 0" friction="1.4 0.01 0.002"/>
    </body>

    <body name="item_long_box" pos="0.20 -0.14 0.0">
      <freejoint name="item_long_free"/>
      <inertial pos="0 0 0.019" mass="0.11" diaginertia="0.00004 0.00015 0.00016"/>
      <geom name="item_long_vis" type="mesh" mesh="long_mesh" rgba="0.12 0.26 0.78 1.0" contype="0" conaffinity="0"/>
      <geom name="item_long_col" type="box" pos="0 0 0.019" size="0.060 0.021 0.019" rgba="0 0 0 0" friction="1.4 0.01 0.002"/>
    </body>
  </worldbody>

  <actuator>
    <position name="act_left_x" joint="left_x" kp="3000" kv="90" forcerange="-200 200"/>
    <position name="act_left_y" joint="left_y" kp="3000" kv="90" forcerange="-200 200"/>
    <position name="act_left_z" joint="left_z" kp="3000" kv="90" forcerange="-200 200"/>
    <position name="act_left_rx" joint="left_rx" kp="600" kv="30" forcerange="-80 80"/>
    <position name="act_left_ry" joint="left_ry" kp="600" kv="30" forcerange="-80 80"/>
    <position name="act_left_rz" joint="left_rz" kp="600" kv="30" forcerange="-80 80"/>
    <position name="act_left_gl" joint="left_grip_l" kp="450" kv="25" forcerange="-60 60"/>
    <position name="act_left_gr" joint="left_grip_r" kp="450" kv="25" forcerange="-60 60"/>

    <position name="act_right_x" joint="right_x" kp="3000" kv="90" forcerange="-200 200"/>
    <position name="act_right_y" joint="right_y" kp="3000" kv="90" forcerange="-200 200"/>
    <position name="act_right_z" joint="right_z" kp="3000" kv="90" forcerange="-200 200"/>
    <position name="act_right_rx" joint="right_rx" kp="600" kv="30" forcerange="-80 80"/>
    <position name="act_right_ry" joint="right_ry" kp="600" kv="30" forcerange="-80 80"/>
    <position name="act_right_rz" joint="right_rz" kp="600" kv="30" forcerange="-80 80"/>
    <position name="act_right_gl" joint="right_grip_l" kp="450" kv="25" forcerange="-60 60"/>
    <position name="act_right_gr" joint="right_grip_r" kp="450" kv="25" forcerange="-60 60"/>
  </actuator>
</mujoco>
"""
    (demo_dir / "assets" / "dual_arm_scene.xml").write_text(mjcf, encoding="utf-8")


if __name__ == "__main__":
    generate_demo_assets(Path(__file__).resolve().parent)
    print("Generated procedural STL meshes and dual_arm_scene.xml successfully.")
