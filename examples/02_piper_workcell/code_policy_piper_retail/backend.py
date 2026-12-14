"""PiPER dual-arm retail pick-bin backend (sim_only) for InSpatio-sim2real-policy-station.

Phase 1.5 backend assembled from the read-only task assets:

* assets/workcell.xml      dual PiPER arms, table, three calibrated cameras, identified joint servos
* assets/bin_shallow.xml   shallow bin (attached as a dynamic free body)
* assets/items/*.mjcf      21 RI products, loaded from assets.source_archive in memory
* assets/legacy/*.stl      legacy ham-sausage visual/collision pair (built from the catalog entry)
* assets/cases_220_dev.json  development placement manifest
* assets/camera_calibration.json  authoritative camera intrinsics/extrinsics
* assets/actuator_response.json   identified closed-loop joint servo response (already in workcell.xml)

Scene assembly applies the contract physics (20 N gripper force ceiling, 0.70/0.55 pad friction,
dynamic bin) without mutating any read-only asset.  All grading thresholds live in
JUDGE_THRESHOLDS so the judge table shown to the operator and the executed judge cannot drift.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import zipfile
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

if (
    "MUJOCO_GL" not in os.environ
    and sys.platform.startswith("linux")
    and not os.environ.get("DISPLAY")
):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco

from r2s2r.code_policy.sim_helpers import (
    ActuatorFidelitySimulator,
    HardwareFidelityConfig,
    check_container_safety,
    check_end_of_episode_park,
    is_cleanly_inside_container,
    scale_effective_friction,
)
from r2s2r.policies.code_policy.interfaces import (
    Action,
    CameraFrame,
    EpisodeResult,
    LazyCameraMap,
    Observation,
    TaskBackend,
)

# --------------------------------------------------------------------------------------
# Judge thresholds (single source of truth; mirrored verbatim in the judge table)
# --------------------------------------------------------------------------------------
JUDGE_THRESHOLDS: dict[str, float] = {
    # primary success predicate: safe clean placement inside the container (in_bin and safety_passed);
    # the stable-lift thresholds below still gate the lift subgoal and the subgoal rate
    "lift_min_delta_z_m": 0.080,
    "lift_min_hold_s": 0.50,
    "lift_pad_contact_min_n": 0.05,
    "touch_contact_min_n": 0.02,
    # safety violations
    "self_collision_force_n": 0.5,
    "inter_arm_collision_force_n": 0.5,
    "robot_table_force_n": 12.0,
    "robot_bin_force_n": 12.0,
    "bin_tilt_deg": 15.0,
    "bin_shift_m": 0.040,
    "bin_lift_m": 0.003,
    "item_off_table_margin_m": 0.020,
    "item_below_table_m": 0.025,
    "overspeed_tolerance": 1.05,
    # timeouts / settling
    "post_settle_s": 1.0,
    # actuator fidelity (uncalibrated in actuator_response.json -> documented assumption)
    "grip_speed_m_s": 0.045,
    # pad friction stick-slip model (contract pad_static_friction / pad_kinetic_friction)
    "pad_friction_static": 0.70,
    "pad_friction_kinetic": 0.55,
    "pad_slip_to_kinetic_m_s": 0.015,
    "pad_slip_to_static_m_s": 0.005,
    # sensor model (RealSense D435 class depth)
    "depth_sigma_base_m": 0.0012,
    "depth_sigma_per_m": 0.0015,
    "depth_valid_min_m": 0.05,
    "depth_valid_max_m": 2.0,
    "depth_dropout": 0.003,
    "depth_quantization_m": 0.001,
}

_MODEL_CACHE_SIZE = 2


def _quat_from_yaw(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)


def _rot_from_quat(q: np.ndarray) -> np.ndarray:
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, np.asarray(q, dtype=np.float64))
    return mat.reshape(3, 3)


class _SceneBundle:
    """Compiled model + data + renderer + cached indices for one product."""

    def __init__(self, model: mujoco.MjModel, product_id: str):
        self.model = model
        self.product_id = product_id
        self.data = mujoco.MjData(model)
        self.renderer: mujoco.Renderer | None = None
        self.scene_option = mujoco.MjvOption()
        # Render only visual geometry (workcell/bin group 2, product group 1); collision hulls stay hidden.
        self.scene_option.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        self.scene_option.sitegroup[:] = [0, 0, 0, 0, 0, 0]

        def name2id(obj: Any, n: str) -> int:
            return int(mujoco.mj_name2id(model, obj, n))

        self.item_bid = name2id(mujoco.mjtObj.mjOBJ_BODY, "item_Product")
        self.bin_bid = name2id(mujoco.mjtObj.mjOBJ_BODY, "bin_bin_shallow")
        self.item_jid = name2id(mujoco.mjtObj.mjOBJ_JOINT, "item_free")
        self.bin_jid = name2id(mujoco.mjtObj.mjOBJ_JOINT, "bin_free")
        self.item_qadr = int(model.jnt_qposadr[self.item_jid])
        self.bin_qadr = int(model.jnt_qposadr[self.bin_jid])

        self.sides = ("left", "right")
        self.arm_qadr = {
            s: [
                int(model.jnt_qposadr[name2id(mujoco.mjtObj.mjOBJ_JOINT, f"{s}_joint{i}")])
                for i in range(1, 7)
            ]
            for s in self.sides
        }
        self.arm_vadr = {
            s: [
                int(model.jnt_dofadr[name2id(mujoco.mjtObj.mjOBJ_JOINT, f"{s}_joint{i}")])
                for i in range(1, 7)
            ]
            for s in self.sides
        }
        self.arm_aid = {
            s: [name2id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{s}_joint{i}") for i in range(1, 7)]
            for s in self.sides
        }
        self.grip_aid = {
            s: name2id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{s}_gripper_joint1") for s in self.sides
        }
        self.grip_jid = {
            s: [name2id(mujoco.mjtObj.mjOBJ_JOINT, f"{s}_gripper_joint{i}") for i in (1, 2)]
            for s in self.sides
        }
        self.grip_qadr = {
            s: [int(model.jnt_qposadr[j]) for j in self.grip_jid[s]] for s in self.sides
        }
        self.pad_gids = {
            s: [
                name2id(mujoco.mjtObj.mjOBJ_GEOM, f"{s}_gripper_link{i}_collision_0")
                for i in (1, 2)
            ]
            for s in self.sides
        }
        self.cam_ids = {
            role: name2id(mujoco.mjtObj.mjOBJ_CAMERA, role)
            for role in ("front", "left_wrist", "right_wrist")
        }

        # geom categories: 0 other, 1 robot, 2 pad, 3 table, 4 bin, 5 item
        cat = np.zeros(model.ngeom, dtype=np.int32)
        arm_of = np.full(model.ngeom, -1, dtype=np.int32)
        for g in range(model.ngeom):
            bname = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
            )
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if bname.startswith("left_") or bname.startswith("right_"):
                cat[g] = 1
                arm_of[g] = 0 if bname.startswith("left_") else 1
            if (
                gname.startswith("left_gripper_link") or gname.startswith("right_gripper_link")
            ) and gname.endswith("_collision_0"):
                cat[g] = 2
            if gname == "table_collision":
                cat[g] = 3
            if bname == "bin_bin_shallow":
                cat[g] = 4
            if bname == "item_Product":
                cat[g] = 5
        self.geom_cat = cat
        self.geom_arm = arm_of
        self.item_gids = np.where(cat == 5)[0]
        self.bin_gids = np.where(cat == 4)[0]
        self.table_gid = int(np.where(cat == 3)[0][0])

        # item collision vertex cloud in the item body frame (exact world AABB per step)
        self.item_local_verts = self._body_local_verts(self.item_bid)
        lo = self.item_local_verts.min(axis=0)
        hi = self.item_local_verts.max(axis=0)
        self.item_local_lo = lo
        self.item_local_hi = hi
        self.item_local_center = 0.5 * (lo + hi)

        # bin physical cavity measured from the collision boxes (not from the visual mesh)
        self.bin_inner_hx, self.bin_inner_hy, self.bin_floor_z, self.bin_rim_z, self.bin_wall_t = (
            self._measure_bin()
        )
        self.table_gid_pos = model.geom_pos[self.table_gid].copy()
        self.table_gid_quat = model.geom_quat[self.table_gid].copy()
        self.table_half = model.geom_size[self.table_gid].copy()

        # baselines for per-episode perturbation
        self.base_item_friction = model.geom_friction.copy()
        self.base_item_mass = float(model.body_mass[self.item_bid])
        self.base_item_inertia = model.body_inertia[self.item_bid].copy()

    # -- geometry helpers ---------------------------------------------------------------
    def _body_local_verts(self, bid: int) -> np.ndarray:
        model = self.model
        chunks: list[np.ndarray] = []
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) != bid:
                continue
            if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
                continue
            gtype = model.geom_type[g]
            if gtype == mujoco.mjtGeom.mjGEOM_MESH:
                mid = int(model.geom_dataid[g])
                a = int(model.mesh_vertadr[mid])
                n = int(model.mesh_vertnum[mid])
                verts = np.asarray(model.mesh_vert[a : a + n], dtype=np.float64)
            elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
                s = np.asarray(model.geom_size[g], dtype=np.float64)
                verts = np.array(
                    [
                        [sx, sy, sz]
                        for sx in (-s[0], s[0])
                        for sy in (-s[1], s[1])
                        for sz in (-s[2], s[2])
                    ],
                    dtype=np.float64,
                )
            else:
                raise ValueError(f"unsupported collision geom type {gtype} on body {bid}")
            rot = _rot_from_quat(np.asarray(model.geom_quat[g], dtype=np.float64))
            chunks.append(verts @ rot.T + np.asarray(model.geom_pos[g], dtype=np.float64))
        if not chunks:
            raise ValueError(f"body {bid} has no collision geometry")
        return np.vstack(chunks)

    def _measure_bin(self) -> tuple[float, float, float, float, float]:
        model = self.model
        inner_hx = inner_hy = floor_z = rim_z = wall_t = None
        for g in self.bin_gids:
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or ""
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                continue
            size = np.asarray(model.geom_size[g], dtype=np.float64)
            pos = np.asarray(model.geom_pos[g], dtype=np.float64)
            if "Floor" in gname:
                floor_z = float(pos[2] + size[2])
            elif "WallX" in gname:
                inner_hx = float(abs(pos[0]) - size[0])
                wall_t = float(2.0 * size[0])
                rim_z = float(pos[2] + size[2])
            elif "WallY" in gname:
                inner_hy = float(abs(pos[1]) - size[1])
                rim_z = float(pos[2] + size[2])
        if None in (inner_hx, inner_hy, floor_z, rim_z, wall_t):
            raise ValueError("bin_shallow collision boxes not found")
        return inner_hx, inner_hy, floor_z, rim_z, wall_t

    def item_world_verts(self) -> np.ndarray:
        rot = self.data.xmat[self.item_bid].reshape(3, 3)
        return self.item_local_verts @ rot.T + self.data.xpos[self.item_bid]

    def item_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        w = self.item_world_verts()
        return w.min(axis=0), w.max(axis=0)


class PiperRetailPickBinBackend(TaskBackend):
    """MuJoCo backend + hidden post-settle judge for the PiPER retail pick-bin task."""

    def __init__(self, task_dir: Path, contract: dict[str, Any]):
        self.task_dir = Path(task_dir).resolve()
        self.contract = contract
        self._sides = [str(s) for s in contract["robot"]["sides"]]
        self._dof = int(contract["robot"]["dof_per_arm"])
        self._dt = 1.0 / float(contract["policy_io"]["control_hz"])
        self._max_vel = float(contract["robot"]["max_joint_vel_rad_s"])
        self._startup_q = np.radians(
            np.asarray(contract["robot"]["startup_q_deg"], dtype=np.float64)
        )
        self._park_q = np.radians(
            np.asarray(contract["robot"]["park_rest_q_deg"], dtype=np.float64)
        )
        grip = contract["robot"]["gripper"]
        self._grip_max = float(grip["max_opening_m"])
        self._grip_encoder_max = float(grip.get("encoder_max_opening_m", self._grip_max))
        self._grip_startup = float(grip.get("sim_startup_opening_m", self._grip_max))
        self._grip_force = float(grip.get("actuator_max_force_n", 20.0))
        self._pad_static = float(
            grip.get("pad_static_friction", JUDGE_THRESHOLDS["pad_friction_static"])
        )
        self._pad_kinetic = float(
            grip.get("pad_kinetic_friction", JUDGE_THRESHOLDS["pad_friction_kinetic"])
        )
        self._max_steps = int(contract["evaluation"]["max_episode_steps"])
        self._roi = contract["task"]["workspace_roi"]
        self._table_z = float(self._roi["table_nominal_z_m"])

        assets = contract["assets"]
        self._workcell_xml = (self.task_dir / contract["robot"]["model_path"]).resolve()
        self._bin_xml = (self.task_dir / "assets" / "bin_shallow.xml").resolve()
        self._cases = self._read_case_manifest("dev")
        self._sealed_case_by_seed: dict[int, dict[str, Any]] | None = None
        self._catalog = json.loads(
            (self.task_dir / assets["items_catalog"]).read_text(encoding="utf-8")
        )
        self._calib = json.loads(
            (self.task_dir / contract["sensors"]["calibration_file"]).read_text(encoding="utf-8")
        )
        self._archive_path = self.task_dir / assets["source_archive"]
        self._zip = zipfile.ZipFile(self._archive_path) if self._archive_path.is_file() else None

        self._catalog_by_id = {str(it["id"]): it for it in self._catalog["items"]}
        self._dev_case_by_seed = {int(c["seed"]): c for c in self._cases["cases"]}
        self._bin_xy = np.asarray(self._cases["bin_xy_m"], dtype=np.float64)
        self._bin_yaw = math.radians(float(self._cases["bin_yaw_deg"]))
        self._base_spec = mujoco.MjSpec.from_file(str(self._workcell_xml))
        self._cache: OrderedDict[str, _SceneBundle] = OrderedDict()

        # episode state
        self._bundle: _SceneBundle | None = None
        self._rng = np.random.default_rng(0)
        self._regime = ""
        self._split = "dev"
        self._seed = 0
        self._step_idx = 0
        self._case: dict[str, Any] = {}
        self._cmd_q: dict[str, np.ndarray] = {}
        self._fidelity = ActuatorFidelitySimulator(self._sides)
        self._pad_kinetic_active = dict.fromkeys(self._sides, False)
        self._ext_t = np.zeros(3, dtype=np.float64)
        self._ext_r = np.zeros(3, dtype=np.float64)
        self._depth_noise_scale = 1.0
        self._depth_dropout = JUDGE_THRESHOLDS["depth_dropout"]
        self._bin_expected = np.zeros(3, dtype=np.float64)
        self._bin_z0 = 0.0
        self._item_z0 = 0.0
        self._reset_trackers()

    # -- station protocol ---------------------------------------------------------------
    def task_info(self) -> dict[str, Any]:
        robot_info = dict(self.contract["robot"])
        for key in ("kinematics_model_path", "constraints_file", "tool_frames_file"):
            if robot_info.get(key):
                robot_info[f"{key}_abspath"] = str((self.task_dir / robot_info[key]).resolve())
        # The policy and deployment worker use this name regardless of the launch directory.
        if "kinematics_model_path_abspath" in robot_info:
            robot_info["kinematics_model_abspath"] = robot_info["kinematics_model_path_abspath"]
        assets = dict(self.contract["assets"])
        assets["items_catalog_abspath"] = str((self.task_dir / assets["items_catalog"]).resolve())
        sensors = dict(self.contract["sensors"])
        sensors["calibration_file_abspath"] = str(
            (self.task_dir / sensors["calibration_file"]).resolve()
        )
        return {
            "project_name": self.contract["project"]["name"],
            "robot": robot_info,
            "sensors": sensors,
            "policy_io": self.contract["policy_io"],
            "task": self.contract["task"],
            "assets": assets,
        }

    def list_regimes(self, split: str) -> dict[str, list[int]]:
        key = "dev_regimes" if split == "dev" else "sealed_regimes"
        self._split = "dev" if split == "dev" else "sealed"
        return {k: [int(s) for s in v] for k, v in self.contract["evaluation"][key].items()}

    # -- scene assembly -----------------------------------------------------------------
    def _item_spec(self, product_id: str) -> mujoco.MjSpec:
        entry = self._catalog_by_id[product_id]
        if entry.get("asset_type") == "mjcf_archive":
            if self._zip is None:
                raise FileNotFoundError(f"item archive not available: {self._archive_path}")
            xml = self._zip.read(entry["mjcf_in_archive"]).decode("utf-8")
            assets: dict[str, bytes] = {}
            prefix = entry["mjcf_in_archive"].rsplit("/", 1)[0] + "/"
            for name in self._zip.namelist():
                if name.startswith(prefix) and not name.endswith("model.xml"):
                    assets[name[len(prefix) :]] = self._zip.read(name)
        elif entry.get("asset_type") == "stl_pair":
            spec = mujoco.MjSpec()
            spec.modelname = "Ham_Sausage"
            vis_name = entry["visual_stl"].split("/")[-1]
            col_name = entry["collision_stl"].split("/")[-1]
            spec.assets[vis_name] = (self.task_dir / entry["visual_stl"]).read_bytes()
            spec.assets[col_name] = (self.task_dir / entry["collision_stl"]).read_bytes()
            shell = int(mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            spec.add_mesh(name="ham_sausage_visual", file=vis_name, inertia=shell)
            spec.add_mesh(
                name="ham_sausage_collision", file=col_name, inertia=shell, maxhullvert=64
            )
            body = spec.worldbody.add_body(name="Product")
            body.pos = [0.0, 0.0, 0.0]
            body.add_freejoint()
            body.mass = float(entry["mass_kg"])
            body.ipos = [float(v) for v in entry["com_m"]]
            body.inertia = [float(v) for v in entry["diaginertia"]]
            body.iquat = [1.0, 0.0, 0.0, 0.0]
            rgba = [float(v) for v in entry.get("rgba", [0.8, 0.3, 0.2, 1.0])]
            body.add_geom(
                name="ham_sausage_visual_geom",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="ham_sausage_visual",
                contype=0,
                conaffinity=0,
                group=1,
                rgba=rgba,
                mass=0.0,
            )
            fr = entry.get("friction", 0.4)
            body.add_geom(
                name="ham_sausage_collision_geom",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="ham_sausage_collision",
                group=3,
                rgba=[0.0, 0.0, 0.0, 0.0],
                priority=1,
                friction=[float(fr), 0.0001, 0.0003],
                solref=[0.0045, 1.0],
                condim=6,
                margin=0.0003,
                mass=0.0,
            )
            return spec
        else:
            raise ValueError(f"unsupported asset_type for {product_id}: {entry.get('asset_type')}")

        # strip the product's own table plane / light / option so only the free product body attaches
        xml = re.sub(r"<light[^>]*/>", "", xml)
        xml = re.sub(r'<geom name="table"[^>]*/>', "", xml)
        xml = re.sub(r"<option[^>]*/>", "", xml)
        return mujoco.MjSpec.from_string(xml, assets=assets)

    def _bin_spec(self) -> mujoco.MjSpec:
        xml = self._bin_xml.read_text(encoding="utf-8")
        xml = re.sub(r"<option[^>]*/>", "", xml)
        mesh_name = re.search(r'<mesh[^>]*file="([^"]+)"', xml)
        if mesh_name is None:
            raise ValueError("bin_shallow.xml mesh asset not found")
        fname = mesh_name.group(1)
        assets = {fname: (self._bin_xml.parent / "meshes" / fname).read_bytes()}
        return mujoco.MjSpec.from_string(xml, assets=assets)

    def _get_bundle(self, product_id: str) -> _SceneBundle:
        if product_id in self._cache:
            self._cache.move_to_end(product_id)
            return self._cache[product_id]
        spec = self._base_spec.copy()
        item_spec = self._item_spec(product_id)
        item_frame = spec.worldbody.add_frame()
        item_frame.name = "item_frame"
        spec.attach(item_spec, prefix="item_", frame=item_frame)
        bin_frame = spec.worldbody.add_frame()
        bin_frame.name = "bin_frame"
        spec.attach(self._bin_spec(), prefix="bin_", frame=bin_frame)
        bin_body = spec.body("bin_bin_shallow")
        bin_body.add_freejoint().name = "bin_free"
        item_body = spec.body("item_Product")
        if item_body.joints:
            item_body.joints[0].name = "item_free"
        model = spec.compile()
        bundle = _SceneBundle(model, product_id)
        # contract physics: gripper force ceiling and pad friction take effect over the product's priority=1 hulls
        for side in self._sides:
            aid = bundle.grip_aid[side]
            model.actuator_forcerange[aid] = [-self._grip_force, self._grip_force]
            for gid in bundle.pad_gids[side]:
                model.geom_friction[gid, 0] = self._pad_static
                model.geom_priority[gid] = 2
        while len(self._cache) >= _MODEL_CACHE_SIZE:
            _, old = self._cache.popitem(last=False)
            if old.renderer is not None:
                old.renderer.close()
        self._cache[product_id] = bundle
        return bundle

    # -- case resolution ----------------------------------------------------------------
    def _read_case_manifest(self, split: str) -> dict[str, Any]:
        evaluation = self.contract["evaluation"]
        path = self.task_dir / evaluation[f"{split}_case_manifest"]
        content = path.read_bytes()
        if sha256(content).hexdigest() != evaluation[f"{split}_case_sha256"]:
            raise ValueError(f"{split} case manifest does not match the task contract")
        manifest = json.loads(content)
        cases = manifest["cases"]
        pairs = {(case["regime"], int(case["seed"])) for case in cases}
        expected_pairs = {
            (regime, int(seed))
            for regime, seeds in evaluation[f"{split}_regimes"].items()
            for seed in seeds
        }
        if pairs != expected_pairs or len({seed for _, seed in pairs}) != len(cases):
            raise ValueError(
                f"{split} case manifest must match the contract regimes and unique seeds"
            )
        return manifest

    def _resolve_case(self, regime: str, seed: int) -> dict[str, Any]:
        evaluation = self.contract["evaluation"]
        if seed in evaluation["dev_regimes"].get(regime, ()):
            return {**self._dev_case_by_seed[seed], "split": "dev"}
        if seed in evaluation["sealed_regimes"].get(regime, ()):
            if self._sealed_case_by_seed is None:
                manifest = self._read_case_manifest("sealed")
                self._sealed_case_by_seed = {int(case["seed"]): case for case in manifest["cases"]}
            return {**self._sealed_case_by_seed[seed], "split": "sealed"}
        raise ValueError(f"no case for regime={regime!r} seed={seed}")

    # -- reset --------------------------------------------------------------------------
    def reset(self, regime: str, seed: int) -> Observation:
        self._regime = str(regime)
        self._seed = int(seed)
        self._step_idx = 0
        self._case = self._resolve_case(self._regime, self._seed)
        self._split = self._case["split"]
        self._rng = np.random.default_rng(self._seed)
        bundle = self._get_bundle(str(self._case["product"]))
        self._bundle = bundle
        model, data = bundle.model, bundle.data
        mujoco.mj_resetData(model, data)

        # startup pose parity: simulation starts at robot.startup_q_deg with sim_startup_opening_m
        for side in self._sides:
            for k, adr in enumerate(bundle.arm_qadr[side]):
                data.qpos[adr] = float(self._startup_q[k])
            for k, aid in enumerate(bundle.arm_aid[side]):
                data.ctrl[aid] = float(self._startup_q[k])
            half = 0.5 * self._grip_startup
            data.qpos[bundle.grip_qadr[side][0]] = half
            data.qpos[bundle.grip_qadr[side][1]] = -half
            data.ctrl[bundle.grip_aid[side]] = half

        # bin
        bin_yaw = math.radians(float(self._case.get("bin_yaw_deg", math.degrees(self._bin_yaw))))
        bin_xy = np.asarray(self._case.get("bin_xy_m", self._bin_xy), dtype=np.float64)
        data.qpos[bundle.bin_qadr : bundle.bin_qadr + 3] = [
            bin_xy[0],
            bin_xy[1],
            self._table_z + 0.0005,
        ]
        data.qpos[bundle.bin_qadr + 3 : bundle.bin_qadr + 7] = _quat_from_yaw(bin_yaw)

        # item: footprint centre on the manifest point, bottom resting on the table
        item_yaw = math.radians(float(self._case.get("item_yaw_deg", 0.0)))
        item_xy = np.asarray(self._case["item_xy_m"], dtype=np.float64)
        rot = _rot_from_quat(_quat_from_yaw(item_yaw))
        c = bundle.item_local_center
        xy = np.asarray(item_xy, dtype=np.float64) - rot[:2, :2] @ c[:2]
        z = self._table_z + 0.0005 - float(bundle.item_local_lo[2])
        data.qpos[bundle.item_qadr : bundle.item_qadr + 3] = [xy[0], xy[1], z]
        data.qpos[bundle.item_qadr + 3 : bundle.item_qadr + 7] = _quat_from_yaw(item_yaw)

        # Per-episode physical perturbations declared by the case manifest.
        pert = self._case.get("perturbation") or {}
        scale_effective_friction(
            model,
            bundle.item_gids,
            float(pert.get("friction_scale", 1.0)),
            baseline_geom_friction=bundle.base_item_friction,
        )
        ms = float(pert.get("mass_scale", 1.0))
        model.body_mass[bundle.item_bid] = bundle.base_item_mass * ms
        model.body_inertia[bundle.item_bid] = bundle.base_item_inertia * ms
        for side in self._sides:
            for gid in bundle.pad_gids[side]:
                model.geom_friction[gid, 0] = self._pad_static
            self._pad_kinetic_active[side] = False

        self._depth_noise_scale = float(pert.get("depth_noise_scale", 1.0))
        self._depth_dropout = float(pert.get("depth_dropout", JUDGE_THRESHOLDS["depth_dropout"]))
        self._ext_t = np.asarray(pert.get("extrinsic_t_m", [0.0, 0.0, 0.0]), dtype=np.float64)
        self._ext_r = np.radians(
            np.asarray(pert.get("extrinsic_r_deg", [0.0, 0.0, 0.0]), dtype=np.float64)
        )

        self._fidelity = ActuatorFidelitySimulator(
            self._sides,
            HardwareFidelityConfig(
                grip_speed_m_s=JUDGE_THRESHOLDS["grip_speed_m_s"],
                physical_max_opening_m=self._grip_max,
            ),
        )
        self._fidelity.reset(dict.fromkeys(self._sides, self._grip_startup))
        self._cmd_q = {s: self._startup_q.copy() for s in self._sides}

        mujoco.mj_forward(model, data)
        for _ in range(round(0.5 / float(model.opt.timestep))):
            mujoco.mj_step(model, data)
        self._reset_trackers()
        lo, _ = bundle.item_aabb()
        self._item_z0 = float(lo[2])
        self._bin_expected = data.xpos[bundle.bin_bid].copy()
        self._bin_z0 = float(data.xpos[bundle.bin_bid][2])
        return self._make_obs()

    def _reset_trackers(self) -> None:
        self._lift_run = 0
        self._lift_best = 0
        self._lift_best_start = -1
        self._lift_run_start = -1
        self._lift_ok = False
        self._max_lift = 0.0
        self._violations: list[str] = []
        self._violation_steps: dict[str, int] = {}
        self._max_robot_table = 0.0
        self._max_robot_bin = 0.0
        self._max_self = 0.0
        self._max_inter = 0.0
        self._bin_shift_max = 0.0
        self._bin_tilt_max = 0.0
        self._bin_lift_max = 0.0
        self._item_off_flag = False
        self._invalid_actions = 0
        self._overspeed_commands = 0
        self._done_flag = False
        self._budget_exhausted = False

    # -- observation --------------------------------------------------------------------
    def _measured_q(self, side: str) -> np.ndarray:
        b = self._bundle
        assert b is not None
        return np.array([b.data.qpos[a] for a in b.arm_qadr[side]], dtype=np.float64)

    def _measured_grip(self, side: str) -> float:
        b = self._bundle
        assert b is not None
        q1 = float(b.data.qpos[b.grip_qadr[side][0]])
        q2 = float(b.data.qpos[b.grip_qadr[side][1]])
        return float(np.clip(q1 - q2, 0.0, self._grip_encoder_max))

    def _camera_pose(self, role: str) -> np.ndarray:
        b = self._bundle
        assert b is not None
        cid = b.cam_ids[role]
        rot_gl = b.data.cam_xmat[cid].reshape(3, 3)
        rot_cv = rot_gl @ np.diag([1.0, -1.0, -1.0])
        if np.any(self._ext_r):
            # calibration drift: the reported extrinsics are offset from the true render pose
            ang = float(np.linalg.norm(self._ext_r))
            axis = self._ext_r / ang
            k = np.array(
                [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
                dtype=np.float64,
            )
            rot_cv = (np.eye(3) + math.sin(ang) * k + (1.0 - math.cos(ang)) * (k @ k)) @ rot_cv
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rot_cv
        pose[:3, 3] = b.data.cam_xpos[cid] + self._ext_t
        return pose

    def _render(self, role: str) -> CameraFrame:
        b = self._bundle
        assert b is not None
        if b.renderer is None:
            b.renderer = mujoco.Renderer(b.model, height=480, width=640)
        ren = b.renderer
        ren.disable_depth_rendering()
        ren.update_scene(b.data, camera=role, scene_option=b.scene_option)
        rgb = ren.render().copy()
        ren.enable_depth_rendering()
        ren.update_scene(b.data, camera=role, scene_option=b.scene_option)
        depth = ren.render().astype(np.float32).copy()
        ren.disable_depth_rendering()
        depth = self._corrupt_depth(depth, role)
        intrinsics = np.asarray(self._calib["cameras"][role]["K"], dtype=np.float64)
        return CameraFrame(
            name=role,
            rgb=rgb,
            depth_m=depth,
            K=intrinsics.copy(),
            T_world_optical=self._camera_pose(role),
        )

    def _corrupt_depth(self, depth: np.ndarray, role: str) -> np.ndarray:
        b = self._bundle
        assert b is not None
        th = JUDGE_THRESHOLDS
        z = depth.astype(np.float32)
        valid = np.isfinite(z) & (z > th["depth_valid_min_m"]) & (z < th["depth_valid_max_m"])
        rng = np.random.default_rng([self._seed, int(b.cam_ids[role]), self._step_idx])
        sigma = (th["depth_sigma_base_m"] + th["depth_sigma_per_m"] * z) * self._depth_noise_scale
        z = np.where(valid, z + rng.normal(0.0, 1.0, size=z.shape).astype(np.float32) * sigma, z)
        drop = rng.random(z.shape) < self._depth_dropout
        z = np.where(valid & ~drop, z, 0.0)
        q = th["depth_quantization_m"]
        z = np.round(z / q) * q
        z[~valid] = 0.0
        return z.astype(np.float32)

    def _make_obs(self) -> Observation:
        b = self._bundle
        assert b is not None
        return Observation(
            step=self._step_idx,
            sim_time_s=self._step_idx * self._dt,
            q_pos={s: self._measured_q(s) for s in self._sides},
            q_vel={
                s: np.array([b.data.qvel[a] for a in b.arm_vadr[s]], dtype=np.float64)
                for s in self._sides
            },
            gripper_pos={s: self._measured_grip(s) for s in self._sides},
            cameras=LazyCameraMap({role: (lambda r=role: self._render(r)) for role in b.cam_ids}),
        )

    # -- stepping -----------------------------------------------------------------------
    def _flag(self, tag: str) -> None:
        if tag not in self._violation_steps:
            self._violation_steps[tag] = self._step_idx
        if tag not in self._violations:
            self._violations.append(tag)

    def _validate_action(self, action: Action) -> None:
        b = self._bundle
        assert b is not None
        for side in self._sides:
            tgt = action.joint_targets.get(side) if not action.hold else None
            if tgt is None:
                continue
            arr = np.asarray(tgt, dtype=np.float64).reshape(-1)
            if arr.size != self._dof or not np.all(np.isfinite(arr)):
                self._invalid_actions += 1
                self._flag(f"invalid_action:{side}")
                continue
            jids = [int(b.model.jnt_qposadr[a]) for a in b.arm_qadr[side]]
            lo = b.model.jnt_range[jids, 0]
            hi = b.model.jnt_range[jids, 1]
            if np.any(arr < lo - 1e-3) or np.any(arr > hi + 1e-3):
                self._invalid_actions += 1
                self._flag(f"invalid_action:{side}")
            delta = np.abs(arr - self._cmd_q[side])
            if np.any(delta > self._max_vel * self._dt * JUDGE_THRESHOLDS["overspeed_tolerance"]):
                self._overspeed_commands += 1
                self._flag(f"overspeed_command:{side}")
        for side, g in (action.gripper_targets or {}).items():
            if side in self._sides and not np.isfinite(float(g)):
                self._invalid_actions += 1
                self._flag(f"invalid_action:{side}")

    def step(self, action: Action) -> tuple[Observation, bool]:
        b = self._bundle
        assert b is not None
        self._step_idx += 1
        self._validate_action(action)
        max_step = self._max_vel * self._dt
        for side in self._sides:
            if action.hold:
                q_req = self._measured_q(side)
            else:
                tgt = action.joint_targets.get(side)
                q_req = (
                    self._cmd_q[side]
                    if tgt is None
                    else np.asarray(tgt, dtype=np.float64).reshape(-1)
                )
            if q_req.size == self._dof and np.all(np.isfinite(q_req)):
                self._cmd_q[side] = self._cmd_q[side] + np.clip(
                    q_req - self._cmd_q[side], -max_step, max_step
                )
            for k, aid in enumerate(b.arm_aid[side]):
                b.data.ctrl[aid] = float(self._cmd_q[side][k])
            g_cmd = float(
                (action.gripper_targets or {}).get(side, self._fidelity._grip_state.get(side, 0.0))
            )
            if not np.isfinite(g_cmd):
                g_cmd = 0.0
            g_phys = self._fidelity.step_gripper(side, g_cmd, self._dt, max_cmd_m=self._grip_max)
            b.data.ctrl[b.grip_aid[side]] = 0.5 * g_phys
        for _ in range(self._substeps()):
            mujoco.mj_step(b.model, b.data)
        self._monitor()
        if self._step_idx >= self._max_steps:
            self._budget_exhausted = True
        if action.done:
            self._done_flag = True
        return self._make_obs(), bool(action.done)

    def _substeps(self) -> int:
        b = self._bundle
        assert b is not None
        return max(1, round(self._dt / float(b.model.opt.timestep)))

    # -- monitoring / judge primitives --------------------------------------------------
    def _monitor(self) -> None:
        b = self._bundle
        assert b is not None
        th = JUDGE_THRESHOLDS
        model, data = b.model, b.data
        cat, arm = b.geom_cat, b.geom_arm
        item_touch_env = False
        pad_contact = dict.fromkeys(self._sides, False)
        force = np.zeros(6, dtype=np.float64)
        for i in range(int(data.ncon)):
            con = data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 < 0 or g2 < 0:
                continue
            c1, c2 = int(cat[g1]), int(cat[g2])
            if c1 == 0 or c2 == 0:
                continue
            mujoco.mj_contactForce(model, data, i, force)
            fn = abs(float(force[0]))
            pair = {c1, c2}
            # finger pads (cat 2) are robot geometry for every collision check; only the pad-item
            # contact is tracked separately below so the lift judge can attribute the carrying arm
            r1, r2 = c1 in (1, 2), c2 in (1, 2)
            if r1 and r2:
                if arm[g1] == arm[g2]:
                    if c1 == 2 and c2 == 2:
                        continue  # an arm's own two jaws closing on each other is not a collision
                    self._max_self = max(self._max_self, fn)
                    if fn > th["self_collision_force_n"]:
                        self._flag("self_collision")
                else:
                    self._max_inter = max(self._max_inter, fn)
                    if fn > th["inter_arm_collision_force_n"]:
                        self._flag("inter_arm_collision")
            elif (r1 and c2 == 3) or (r2 and c1 == 3):
                self._max_robot_table = max(self._max_robot_table, fn)
                if fn > th["robot_table_force_n"]:
                    self._flag("robot_table_impact")
            elif (r1 and c2 == 4) or (r2 and c1 == 4):
                self._max_robot_bin = max(self._max_robot_bin, fn)
                if fn > th["robot_bin_force_n"]:
                    self._flag("robot_bin_impact")
            elif pair == {2, 5} and fn > th["lift_pad_contact_min_n"]:
                pad_contact["left" if arm[g1 if c1 == 2 else g2] == 0 else "right"] = True
            elif (pair == {3, 5} or pair == {4, 5}) and fn > th["touch_contact_min_n"]:
                item_touch_env = True

        # bin pose / safety
        bin_pos = data.xpos[b.bin_bid].copy()
        bin_rot = data.xmat[b.bin_bid].reshape(3, 3)
        for v in check_container_safety(
            current_pos_xyz=bin_pos,
            expected_pos_xyz=self._bin_expected,
            up_vector_world=bin_rot[:, 2],
            max_tilt_deg=th["bin_tilt_deg"],
            max_shift_m=th["bin_shift_m"],
        ):
            self._flag(v.split("(")[0])
        tilt = math.degrees(math.acos(float(np.clip(bin_rot[2, 2], -1.0, 1.0))))
        shift = float(np.linalg.norm(bin_pos[:2] - self._bin_expected[:2]))
        lift = float(bin_pos[2] - self._bin_z0)
        self._bin_tilt_max = max(self._bin_tilt_max, tilt)
        self._bin_shift_max = max(self._bin_shift_max, shift)
        self._bin_lift_max = max(self._bin_lift_max, lift)
        if lift > th["bin_lift_m"]:
            self._flag("bin_lifted")

        # item geometry
        lo, hi = b.item_aabb()
        delta_z = float(lo[2]) - self._item_z0
        self._max_lift = max(self._max_lift, delta_z)
        if self._item_off_table(lo, hi):
            self._item_off_flag = True
            self._flag("item_off_table")

        # stable lift window: >= 80 mm above the initial resting bottom, carried by the matching arm,
        # not touching table or bin
        side = str(self._case.get("side", "left"))
        if (
            delta_z >= th["lift_min_delta_z_m"]
            and pad_contact.get(side, False)
            and not item_touch_env
        ):
            if self._lift_run == 0:
                self._lift_run_start = self._step_idx
            self._lift_run += 1
            if self._lift_run > self._lift_best:
                self._lift_best = self._lift_run
                self._lift_best_start = self._lift_run_start
        else:
            self._lift_run = 0
        need = round(th["lift_min_hold_s"] / self._dt)
        if self._lift_best >= need:
            self._lift_ok = True

        # pad stick-slip friction model
        for s in self._sides:
            sliding = False
            for i in range(int(data.ncon)):
                con = data.contact[i]
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 < 0 or g2 < 0:
                    continue
                c1, c2 = int(cat[g1]), int(cat[g2])
                if {c1, c2} != {2, 5}:
                    continue
                if arm[g1 if c1 == 2 else g2] != (0 if s == "left" else 1):
                    continue
                b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
                v1 = data.cvel[b1][3:6] + np.cross(data.cvel[b1][0:3], con.pos - data.xpos[b1])
                v2 = data.cvel[b2][3:6] + np.cross(data.cvel[b2][0:3], con.pos - data.xpos[b2])
                rel = v1 - v2
                n = con.frame[0:3]
                tang = rel - float(np.dot(rel, n)) * n
                limit = (
                    th["pad_slip_to_static_m_s"]
                    if self._pad_kinetic_active[s]
                    else th["pad_slip_to_kinetic_m_s"]
                )
                if float(np.linalg.norm(tang)) > limit:
                    sliding = True
                    break
            if sliding != self._pad_kinetic_active[s]:
                self._pad_kinetic_active[s] = sliding
                for gid in b.pad_gids[s]:
                    model.geom_friction[gid, 0] = self._pad_kinetic if sliding else self._pad_static

    def _item_off_table(self, lo: np.ndarray, hi: np.ndarray) -> bool:
        b = self._bundle
        assert b is not None
        th = JUDGE_THRESHOLDS
        if float(lo[2]) < self._table_z - th["item_below_table_m"]:
            return True
        centre = 0.5 * (lo + hi)
        rot = _rot_from_quat(b.table_gid_quat)
        local = rot.T @ (centre - b.table_gid_pos)
        return bool(
            abs(float(local[0])) > b.table_half[0] + th["item_off_table_margin_m"]
            or abs(float(local[1])) > b.table_half[1] + th["item_off_table_margin_m"]
        )

    # -- grading ------------------------------------------------------------------------
    def grade(self) -> EpisodeResult:
        b = self._bundle
        assert b is not None
        th = JUDGE_THRESHOLDS
        # post-settle window with the last command held
        n_settle = round(th["post_settle_s"] / float(b.model.opt.timestep))
        for k in range(n_settle):
            mujoco.mj_step(b.model, b.data)
            if (k + 1) % self._substeps() == 0:
                self._monitor()

        data = b.data
        lo, hi = b.item_aabb()
        bin_pos = data.xpos[b.bin_bid].copy()
        bin_rot = data.xmat[b.bin_bid].reshape(3, 3)
        bin_yaw = math.atan2(bin_rot[1, 0], bin_rot[0, 0])
        centre = 0.5 * (lo + hi)
        in_bin, in_bin_reason = is_cleanly_inside_container(
            item_pos_xyz=centre,
            item_bottom_z_m=float(lo[2]),
            container_center_xyz=bin_pos,
            container_yaw_rad=bin_yaw,
            container_length_m=2.0 * (b.bin_inner_hx + b.bin_wall_t),
            container_width_m=2.0 * (b.bin_inner_hy + b.bin_wall_t),
            container_height_m=b.bin_rim_z,
            wall_thickness_m=b.bin_wall_t,
            floor_thickness_m=b.bin_floor_z,
        )
        obs_end = self._make_obs()
        park_ok, park_issues = check_end_of_episode_park(
            q_pos=obs_end.q_pos,
            gripper_pos=obs_end.gripper_pos,
            contract=self.contract,
        )

        violations = list(self._violations)
        safety_passed = len(violations) == 0
        reasons: list[str] = []
        if not self._lift_ok:
            reasons.append("no_stable_lift")
            if self._budget_exhausted and not self._done_flag:
                reasons.append("timeout_step_budget")
            elif self._done_flag:
                reasons.append("done_before_lift")
        if not in_bin:
            reasons.append(f"not_in_bin:{in_bin_reason}")
        if not park_ok:
            reasons.extend(park_issues)

        subgoals = int(self._lift_ok) + int(in_bin) + int(park_ok)
        park_err = {}
        for side in self._sides:
            q = np.degrees(obs_end.q_pos[side])
            park_err[side] = float(
                min(
                    np.max(np.abs(q - np.degrees(self._park_q))),
                    np.max(np.abs(q - np.degrees(self._startup_q))),
                )
            )
        metrics = {
            "lift_ok": float(self._lift_ok),
            "max_lift_mm": round(1000.0 * self._max_lift, 2),
            "lift_hold_s": round(self._lift_best * self._dt, 3),
            "placed_in_bin": float(in_bin),
            "park_ok": float(park_ok),
            "park_err_deg_left": round(park_err.get("left", 0.0), 3),
            "park_err_deg_right": round(park_err.get("right", 0.0), 3),
            "final_grip_mm_left": round(1000.0 * obs_end.gripper_pos.get("left", 0.0), 2),
            "final_grip_mm_right": round(1000.0 * obs_end.gripper_pos.get("right", 0.0), 2),
            "bin_shift_mm_max": round(1000.0 * self._bin_shift_max, 2),
            "bin_tilt_deg_max": round(self._bin_tilt_max, 3),
            "bin_lift_mm_max": round(1000.0 * self._bin_lift_max, 3),
            "max_robot_table_n": round(self._max_robot_table, 3),
            "max_robot_bin_n": round(self._max_robot_bin, 3),
            "max_self_collision_n": round(self._max_self, 3),
            "max_inter_arm_n": round(self._max_inter, 3),
            "item_final_bottom_z_mm": round(1000.0 * float(lo[2]), 2),
            "item_off_table": float(self._item_off_flag),
            "invalid_actions": float(self._invalid_actions),
            "overspeed_commands": float(self._overspeed_commands),
            "timeout_step_budget": float(self._budget_exhausted and not self._done_flag),
        }
        logs = [
            f"case={self._case.get('case_id')} product={self._case.get('product')} side={self._case.get('side')} "
            f"split={self._split} regime={self._regime}",
            f"item_xy={np.round(np.asarray(self._case['item_xy_m'], dtype=float), 4).tolist()} "
            f"item_yaw_deg={float(self._case.get('item_yaw_deg', 0.0)):.2f}",
            f"perturbation={json.dumps(self._case.get('perturbation') or {}, sort_keys=True)}",
            f"in_bin_reason={in_bin_reason} lift_best_steps={self._lift_best} "
            f"violation_steps={json.dumps(self._violation_steps, sort_keys=True)}",
        ]
        return EpisodeResult(
            regime=self._regime,
            split=self._split,
            seed=self._seed,
            success=bool(in_bin and safety_passed),
            subgoals_completed=subgoals,
            subgoals_total=3,
            safety_passed=safety_passed,
            safety_violations=violations,
            metrics=metrics,
            failure_reason=", ".join(reasons),
            logs=logs,
        )

    def close(self) -> None:
        for bundle in self._cache.values():
            if bundle.renderer is not None:
                bundle.renderer.close()
                bundle.renderer = None
        self._cache.clear()
        if self._zip is not None:
            self._zip.close()
            self._zip = None
