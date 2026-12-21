"""External station inputs and the frozen insertion criterion. No physical robot I/O."""

from pathlib import Path

import numpy as np

from r2s2r.tasks.ur10e_insertion.io_utils import digest, load


def transform(x, y, z, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]])


class Station:
    """Read one workspace. Configuration is never shared across collection runs."""

    def __init__(self, workspace: Path):
        self.root = Path(workspace).resolve()
        self.assets = self.root / "assets"
        self.manifests = self.root / "manifests"
        self._config = {}

    def readconfig(self, name: str) -> dict:
        if name not in self._config:
            self._config[name] = load(self.assets / "config" / f"{name}.json")
        return self._config[name]

    def check(self) -> None:
        """Reject input variants for which this expert and its cross-checks are undefined."""
        if self.readconfig("task")["physics_hz"] != 240:
            raise ValueError("The insertion profile requires 240 Hz physics")
        if self.readconfig("dynamics")["default_variant"] != "29.7mm":
            raise ValueError("The station must use the 29.7mm block")
        np.testing.assert_allclose(self.block_spec()["mass_kg"], 0.0176)
        np.testing.assert_allclose(self.block_spec()["size_m"], [0.0297, 0.0243, 0.064])
        np.testing.assert_allclose(self.readconfig("dynamics")["slot_m"][:2], [0.0395, 0.032])
        case = self.readconfig("case")
        if case["changed_attrs"] or case["effective_open_mm"] != 82.5:
            raise ValueError("Expected the frozen 82.5 mm working opening")
        np.testing.assert_allclose(
            self.readconfig("drives")["gripper_endpoints"]["open_gap_m"], 0.0835
        )

    def fingerprints(self):
        """Pin the task implementation, inputs and scene layers across stage processes."""
        files = [
            *(self.assets / "config").glob("*.json"),
            *(self.assets / "profiles").glob("*.json"),
            self.assets / "scene/driven.usdc",
            self.assets / "scene/split.usda",
            self.assets / "scene/render.usda",
            self.assets / "urdf/robotiq_2f_85_macro.urdf.xacro",
        ]
        return {
            "source_sha256": {
                f.name: digest(f) for f in sorted(Path(__file__).parent.glob("*.py"))
            },
            "manifest_sha256": {f.name: digest(f) for f in sorted(self.manifests.glob("*.json"))},
            "asset_sha256": {str(f.relative_to(self.assets)): digest(f) for f in sorted(files)},
        }

    def verify_plan(self, run_dir):
        plan = load(run_dir / "plan.json")
        for group, expected in self.fingerprints().items():
            if plan.get(group) != expected:
                raise ValueError(f"Inputs changed since planning ({group}). Plan a new run.")
        for episode in plan["episodes"]:
            folder = run_dir / episode["id"]
            if digest(folder / "scene.json") != episode["scene_sha256"]:
                raise ValueError(f"Scene changed in {folder.name}")
            if digest(folder / "targets.npz") != load(folder / "scene.json")["targets_sha256"]:
                raise ValueError(f"Actions changed in {folder.name}")

    def block_spec(self, variant=None):
        catalog = self.readconfig("dynamics")
        name = catalog["default_variant"] if variant is None else variant
        if not isinstance(name, str) or name not in catalog["variants"]:
            raise ValueError(f"Unknown yellow block variant {name!r}")
        return catalog["variants"][name]

    def block_offset(self, variant=None):
        x, y, _ = self.block_spec(variant)["size_m"]
        return transform(-x / 2, -y / 2, 0, 0)

    @staticmethod
    def cell(row: int, column: int):
        """Rows increase in tray local -Y (world +X), columns in tray +X (world +Y)."""
        if not (0 <= row < 4 and 0 <= column < 4):
            raise ValueError("Invalid slot")
        return np.array([0.02475 + 0.0435 * column, 0.129 - 0.036 * row, 0.003])

    def seated(
        self,
        block,
        tray,
        row,
        column,
        *,
        variant=None,
        released,
        linear_speed,
        angular_speed,
        settled_steps,
    ):
        """Conservative OBB containment and release check. Thresholds await measured clearances."""
        params = self.readconfig("task")["terminal_draft"]
        rel = np.linalg.inv(tray) @ block
        dx, dy, dz = self.block_spec(variant)["size_m"]
        half_slot = np.asarray(self.readconfig("dynamics")["slot_m"][:2]) / 2
        corners = np.array([[x, y, z, 1.0] for x in [0, dx] for y in [0, dy] for z in [0, dz]])
        local = (corners @ rel.T)[:, :3] - self.cell(row, column)
        return bool(
            released
            and settled_steps >= params["steps"]
            and 0 <= linear_speed < params["speed"]
            and 0 <= angular_speed < params["angular_speed"]
            and rel[2, 2] > np.cos(np.deg2rad(params["tilt_deg"]))
            and abs(local[:, 2].min()) < params["floor_tolerance_m"]
            and (np.abs(local[:, :2]).max(0) < half_slot).all()
        )

    def drive_targets(self, q, closure):
        """Six arm angles and a binary command. 0 opens, 1 closes. No force channel."""
        if not (
            isinstance(closure, (int, float, np.integer, np.floating, np.bool_))
            and closure in (0, 1)
            and np.shape(q) == (6,)
            and np.isfinite(q).all()
        ):
            raise ValueError(
                "Expected six finite joint angles and binary closure (0=open, 1=close)"
            )
        # Normalize only after binary validation to avoid float32 limit overshoot.
        closure = int(closure)
        result = {}
        settings = self.readconfig("task")
        targets = dict(zip(settings["action_joint_order"], q, strict=True))
        for info in self.readconfig("drives")["bodies"].values():
            if "joint" not in info:
                continue
            r = info["gripper_ratio"]
            v = float(
                targets[info["joint"]]
                if r is None
                else (
                    self.readconfig("case")["closed_angle_rad"]
                    if closure
                    else self.readconfig("case")["open_offset_rad"]
                )
                * r
            )
            if not info["limits"][0] <= v <= info["limits"][1]:
                raise ValueError("Outside simulation joint limits")
            result[info["joint"]] = v
        return result

    def apply_action(self, articulation, q, closure):
        targets = self.drive_targets(q, closure)
        from isaacsim.core.utils.types import ArticulationAction

        articulation.apply_action(
            ArticulationAction(
                joint_positions=np.array([targets[j] for j in articulation.dof_names])
            )
        )

    def apply_reset(self, stage, sample):
        """Set spawned geometry before starting the physics timeline."""
        from pxr import Gf, UsdGeom

        spec = self.block_spec(sample["variant"])
        choices = stage.GetPrimAtPath("/World/block").GetVariantSet(
            self.readconfig("dynamics")["usd_variant_set"]
        )
        variant_key = spec["usd_variant"]
        if variant_key not in choices.GetVariantNames() or not choices.SetVariantSelection(
            variant_key
        ):
            raise ValueError("Stage missing expected blockSize variant")
        for part in ["block", "tray"]:
            xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/" + part))
            xf.GetOrderedXformOps()[0].Set(Gf.Matrix4d(*sample[part].T.ravel()))
