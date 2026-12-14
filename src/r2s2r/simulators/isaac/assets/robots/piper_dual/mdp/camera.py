"""Camera intrinsic/extrinsic perturbation: small translation, rotation, focal-length, and
principal-point offsets around the calibrated values.

Intrinsic perturbation is currently not applied (see "On intrinsics" below). Extrinsic perturbation
is off by default (camera_components defaults to empty). When enabled, it moves each camera
together with its own housing model as one rigid body (which prims move together is defined in
robot_cfg.CAMERA_RIGS).
The three cameras are sampled independently, once per reset, and stay fixed for the whole episode:
the head camera offset is fixed in world coordinates, while the wrist camera offsets move with the
arm, modeling hand-eye calibration error.

Why the housing moves too: the lens sits inside the housing model, with opaque front glass about
5 mm ahead, and only sees out because the near clip plane cuts the housing away. If only the camera
moved, backing off 5 mm would put the front glass past the clip plane and the image would go black.

Each reset first restores the calibrated values, then resamples. The parameters actually applied
are recorded in env.dr_report["camera"] and saved with the data: per camera, the intrinsics
intrinsics_px, the extrinsic offsets, and the camera world pose at reset, world_transform_readback
(USD camera frame: x right, y up, looking along -z). The head camera keeps this pose for the whole
episode; wrist cameras move with the arm, and their per-frame poses are not recorded; compute them
when needed from joint angles and the kinematic model plus the offsets recorded here.
On intrinsics: under Isaac Sim 6.2 / Isaac Lab 3.0, changing focal length or aperture offsets after
the camera is created does not change the image. Writing USD directly, writing Fabric directly, and
calling the camera sensor's set_intrinsic_matrices were all tested (2026-11-30, checked against the
projected positions of known objects). So camera_components excludes intrinsics by default; if
someone adds intrinsics explicitly, this module prints a warning and does not apply it, recording
focal_scale=1, principal_point_delta_px=[0,0], intrinsics_applied=False so the record matches the
image. intrinsics_px is always the calibrated intrinsics. Intrinsic perturbation would require an
affine warp of the rendered image, or platform support.

On physics: the head housing GlobalD435 has a kinematic rigid body and colliders; only its USD
transform is changed here. Camera randomization is enabled only in the render phase, which is a
kinematic replay without physics, so whether colliders follow does not affect results. The physics
phase only restores calibrated values, and writes nothing when the values are unchanged.
"""

import numpy as np

from r2s2r.simulators.isaac.assets.registry import ROBOT_PRIM
from r2s2r.simulators.isaac.assets.robots.piper_dual.robot_cfg import (
    CAMERA_NEAR_CLIP_M,
    CAMERA_RIGS,
    ROBOT,
)
from r2s2r.simulators.isaac.common.mdp.events.base import (
    local_pose,
    prim_pose,
    report,
    rng_for,
    set_prim_pose,
    workcell_roots,
)

LENS_ATTRIBUTES = (
    "focalLength",
    "horizontalAperture",
    "verticalAperture",
    "horizontalApertureOffset",
    "verticalApertureOffset",
)
OCCLUSION_CHECK_DEPTH_M = 0.03  # occlusion check looks this far in front of the lens


def rigid_group_poses(camera_in_parent, delta, node_poses) -> list:
    """Local poses of each prim after moving the whole group rigidly.

    camera_in_parent: baseline camera pose C in the frame of the group's common parent prim;
    delta: perturbation Δ defined in the camera's local frame;
    node_poses: baseline local poses L of the prims in the group.
    Returns G·L with G = C·Δ·C⁻¹, so the final camera pose is C·Δ and the relative poses between
    prims in the group are unchanged.
    """
    camera = np.asarray(camera_in_parent, float)
    motion = camera @ np.asarray(delta, float) @ np.linalg.inv(camera)
    return [motion @ np.asarray(pose, float) for pose in node_poses]


def intrinsic_matrix(prim, width: int = 640, height: int = 480) -> np.ndarray:
    """Pixel intrinsics K (3x3) computed from the camera prim's current lens attributes. At the
    calibrated values it equals K in camera_rig.json."""
    get = lambda name: float(prim.GetAttribute(name).Get())  # noqa: E731
    focal, aperture_h, aperture_v = (
        get("focalLength"),
        get("horizontalAperture"),
        get("verticalAperture"),
    )
    return np.array(
        [
            [
                focal * width / aperture_h,
                0.0,
                width / 2 - get("horizontalApertureOffset") * width / aperture_h,
            ],
            [
                0.0,
                focal * height / aperture_v,
                height / 2 + get("verticalApertureOffset") * height / aperture_v,
            ],
            [0.0, 0.0, 1.0],
        ]
    )


def robot_root(workcell_root: str) -> str:
    """Path of the robot root prim. Prim paths in the camera table are relative to it."""
    return f"{workcell_root}/{ROBOT_PRIM}"


def translation_bound(dr, name: str) -> float:
    """Extrinsic translation range for this camera: one for head cameras, one for wrist cameras."""
    return dr.head_translation_m if CAMERA_RIGS[name]["role"] == "head" else dr.wrist_translation_m


def _rig_prims(stage, root, name):
    """For one camera: (VGA camera prim, list of prims moved together, all camera prims under the
    same optical mount). root is the robot root prim."""
    from pxr import UsdGeom

    rig = CAMERA_RIGS[name]
    frame = stage.GetPrimAtPath(f"{root}/{rig['frame']}")
    nodes = [stage.GetPrimAtPath(f"{root}/{path}") for path in rig["move"]]
    missing = [
        path
        for path, prim in zip((rig["frame"], *rig["move"]), (frame, *nodes), strict=False)
        if not prim.IsValid()
    ]
    if missing:
        raise ValueError(f"camera {name} rig lists prims missing from the scene: {missing}")
    parents = {str(node.GetParent().GetPath()) for node in nodes}
    if len(parents) != 1:
        raise ValueError(
            f"prims moved together for camera {name} must share one parent, got {sorted(parents)}"
        )
    if not any(str(frame.GetPath()).startswith(str(node.GetPath()) + "/") for node in nodes):
        raise ValueError(f"camera {name} frame is not under the moved prims {list(rig['move'])}")
    lenses = [prim for prim in frame.GetParent().GetChildren() if prim.IsA(UsdGeom.Camera)]
    return frame, nodes, lenses


def find_occluders(
    stage, root, name, near_m, depth_m=OCCLUSION_CHECK_DEPTH_M, margin_m=0.0
) -> list:
    """Visible meshes in front of the lens, between the near clip plane and depth_m, inside the
    view. Returns [(mesh path, nearest depth), ...].

    root is the workcell root prim: meshes of both the robot and the scene are checked.

    Meshes moving with the camera use near_m; meshes that do not move with it may come up to
    margin_m closer after perturbation, so they use near_m - margin_m.
    Only mesh vertices are checked, so a large plane facing the lens with all vertices outside the
    view is missed; this is enough to catch errors such as "housing not registered".
    """
    from pxr import Usd, UsdGeom

    frame, nodes, _ = _rig_prims(stage, robot_root(root), name)
    moved = tuple(str(node.GetPath()) + "/" for node in nodes)
    to_camera = np.linalg.inv(prim_pose(frame))
    half_w = frame.GetAttribute("horizontalAperture").Get() / (
        2 * frame.GetAttribute("focalLength").Get()
    )
    half_h = frame.GetAttribute("verticalAperture").Get() / (
        2 * frame.GetAttribute("focalLength").Get()
    )
    found = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        imageable = UsdGeom.Imageable(prim)
        if (
            imageable.ComputeVisibility() == UsdGeom.Tokens.invisible
            or imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)
        ):
            continue
        points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if not points:
            continue
        world = prim_pose(prim)
        local = (np.asarray(points, float) @ world[:3, :3].T + world[:3, 3]) @ to_camera[
            :3, :3
        ].T + to_camera[:3, 3]
        depth = -local[:, 2]  # USD cameras look along -z
        nearest = near_m if str(prim.GetPath()).startswith(moved) else near_m - margin_m
        in_view = (
            (depth > nearest)
            & (depth < depth_m)
            & (np.abs(local[:, 0]) <= depth * half_w * 1.05)
            & (np.abs(local[:, 1]) <= depth * half_h * 1.05)
        )
        if in_view.any():
            found.append((str(prim.GetPath()), float(depth[in_view].min())))
    return found


def randomize_camera(env, env_ids, near_clip_m: float = CAMERA_NEAR_CLIP_M):
    """near_clip_m: near-clip lower bound for all three cameras; see the notes on
    robot_cfg.CAMERA_RIGS. Ranges come from env.cfg.dr (robot_cfg.CameraRandomizationCfg)."""
    from pxr import Gf
    from scipy.spatial.transform import Rotation

    dr, stage, rows = env.cfg.dr, env.sim.stage, []
    near_floor = float(near_clip_m)
    names = list(ROBOT.camera_rig()["cameras"])  # calibration-file order; record rows stay stable
    if set(names) != set(CAMERA_RIGS):
        raise ValueError(
            f"camera rigs {sorted(CAMERA_RIGS)} do not match calibration cameras {sorted(names)}"
        )
    if not hasattr(env, "_camera_baseline"):
        env._camera_baseline = {}
    for i, root in workcell_roots(env, env_ids):
        for name in names:
            frame, nodes, lenses = _rig_prims(stage, robot_root(root), name)
            key = (i, name)
            if key not in env._camera_baseline:
                env._camera_baseline[key] = {
                    "nodes": [local_pose(node) for node in nodes],
                    "camera_in_parent": np.linalg.inv(prim_pose(nodes[0].GetParent()))
                    @ prim_pose(frame),
                    "lens": {a: frame.GetAttribute(a).Get() for a in LENS_ATTRIBUTES},
                    "clip": {
                        str(lens.GetPath()): tuple(lens.GetAttribute("clippingRange").Get())
                        for lens in lenses
                    },
                }
                clips = [
                    max(near, near_floor) for near, _ in env._camera_baseline[key]["clip"].values()
                ]
                blockers = find_occluders(
                    stage, root, name, max(clips), margin_m=translation_bound(dr, name)
                )
                if blockers:
                    listing = "; ".join(
                        f"{path} ({depth * 1000:.1f} mm ahead)" for path, depth in blockers[:5]
                    )
                    raise RuntimeError(
                        f"camera {name}: visible meshes within "
                        f"{OCCLUSION_CHECK_DEPTH_M * 1000:.0f} mm in front of the lens would block "
                        f"the view: {listing}. If it is this camera's housing, register it in "
                        "`move` of robot_cfg.CAMERA_RIGS and make sure the near clip plane cuts it "
                        "away"
                    )
            baseline = env._camera_baseline[key]
            clip_ranges = {}
            for lens in lenses:
                near, far = baseline["clip"][str(lens.GetPath())]
                clip_ranges[lens.GetName()] = [max(near, near_floor), far]
                lens.GetAttribute("clippingRange").Set(Gf.Vec2f(*clip_ranges[lens.GetName()]))
            optics = usd_geom_camera(frame)
            delta, shift, scale, intrinsics_applied = np.eye(4), [0.0, 0.0], 1.0, None
            if "camera" in dr.active_terms:
                rng = rng_for(env, "camera:" + name, i)
                if "extrinsics" in dr.camera_components:
                    bound = translation_bound(dr, name)
                    delta[:3, 3] = [rng.uniform(-bound, bound) for _ in range(3)]
                    angles = [rng.uniform(-dr.rotation_deg, dr.rotation_deg) for _ in range(3)]
                    delta[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
                if "intrinsics" in dr.camera_components:
                    intrinsics_applied = False
                    if not getattr(env, "_camera_intrinsics_warned", False):
                        env._camera_intrinsics_warned = True
                        print(
                            "[camera] WARNING: camera_components requests intrinsic perturbation, "
                            "but camera intrinsics cannot be changed at runtime in the current "
                            "Isaac version, so the image would not change. Not applied this time; "
                            "recorded as intrinsics_applied=False.",
                            flush=True,
                        )
            # Extrinsics: move the group rigidly. An identity delta restores the calibrated values.
            for node, pose in zip(
                nodes,
                rigid_group_poses(baseline["camera_in_parent"], delta, baseline["nodes"]),
                strict=False,
            ):
                set_prim_pose(node, pose)
            rows.append(
                {
                    "env": i,
                    "camera": name,
                    "translation_local_m": delta[:3, 3].tolist(),
                    "focal_scale": scale,
                    "principal_point_delta_px": shift,
                    "actual_focal_mm": optics.GetFocalLengthAttr().Get(),
                    "rotation_local_deg": Rotation.from_matrix(delta[:3, :3])
                    .as_euler("xyz", degrees=True)
                    .tolist(),
                    "actual_aperture_offsets": [
                        optics.GetHorizontalApertureOffsetAttr().Get(),
                        optics.GetVerticalApertureOffsetAttr().Get(),
                    ],
                    "local_transform_readback": local_pose(frame).tolist(),
                    "moved_prims": [
                        str(node.GetPath())[len(robot_root(root)) + 1 :] for node in nodes
                    ],
                    "moved_local_transform_readback": [local_pose(node).tolist() for node in nodes],
                    "world_transform_readback": prim_pose(frame).tolist(),
                    "intrinsics_px": intrinsic_matrix(frame).tolist(),
                    "intrinsics_applied": intrinsics_applied,
                    "clipping_range_m": clip_ranges,
                }
            )
    report(env, "camera", rows)


def usd_geom_camera(prim):
    from pxr import UsdGeom

    return UsdGeom.Camera(prim)
