"""Zero-token classical RGB-D perception, collision-free planning, 2D slot placement, and smooth streaming."""

from r2s2r.policies.code_policy.classical.execution import (
    ArrivalConfig,
    BinWaitTracker,
    EmptyTableGuard,
    GripperGateConfig,
    JointArrivalMonitor,
    PhysicalGripperGate,
    payload_carry_speed,
)
from r2s2r.policies.code_policy.classical.kinematics import (
    IKResult,
    MuJoCoArmKinematics,
    build_topdown_grasp_rotation,
    make_radial_grasp_rotation,
)
from r2s2r.policies.code_policy.classical.perception import (
    ContainerDetection,
    ItemDetection,
    TablePlane,
    bin_rim_present_at_pose,
    detect_hollow_container,
    detect_tabletop_items,
    fit_obb_2d,
    fit_tilted_table_plane,
    mask_robot_points,
    rgb_to_lab,
    unproject_rgbd_to_world,
)
from r2s2r.policies.code_policy.classical.placement import (
    SlotPlan,
    find_emptiest_bin_slot_xy,
    sample_diverse_bin_slots,
    verify_release_clears_container,
)
from r2s2r.policies.code_policy.classical.planning import (
    ApproachPlan,
    Obb2D,
    compute_behind_bin_approach,
    select_collision_free_grasp_yaw,
)
from r2s2r.policies.code_policy.classical.trajectory import (
    DualArmOverlapScheduler,
    resample_from_measured,
    smooth_resample_trajectory,
)

__all__ = [
    "ApproachPlan",
    "ArrivalConfig",
    "BinWaitTracker",
    "ContainerDetection",
    "DualArmOverlapScheduler",
    "EmptyTableGuard",
    "GripperGateConfig",
    "IKResult",
    "ItemDetection",
    "JointArrivalMonitor",
    "MuJoCoArmKinematics",
    "Obb2D",
    "PhysicalGripperGate",
    "SlotPlan",
    "TablePlane",
    "bin_rim_present_at_pose",
    "build_topdown_grasp_rotation",
    "compute_behind_bin_approach",
    "detect_hollow_container",
    "detect_tabletop_items",
    "find_emptiest_bin_slot_xy",
    "fit_obb_2d",
    "fit_tilted_table_plane",
    "make_radial_grasp_rotation",
    "mask_robot_points",
    "payload_carry_speed",
    "resample_from_measured",
    "rgb_to_lab",
    "sample_diverse_bin_slots",
    "select_collision_free_grasp_yaw",
    "smooth_resample_trajectory",
    "unproject_rgbd_to_world",
    "verify_release_clears_container",
]
