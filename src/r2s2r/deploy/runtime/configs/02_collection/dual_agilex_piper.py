# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Dual Piper: teleop data collection (schema + collection topics)."""

_base_ = ["../01_deploy/dual_agilex_piper/_base.py"]

console = dict(initial_tab="collect")

collection = dict(
    storage=dict(
        log_dir="work_dirs/collection/dual_agilex_piper",
        fps=30,
        save_queue_max=15,
    ),
    schema=dict(
        robot_type="agilex_piper",
        min_episode_frames=10,
        arms=dict(
            left_arm="left",
            right_arm="right",
        ),
        cameras=dict(
            cam_high="observation.images.cam_high",
            cam_left_wrist="observation.images.cam_left_wrist",
            cam_right_wrist="observation.images.cam_right_wrist",
        ),
        columns=dict(
            qpos="observations.state.qpos",
            eef="observations.state.eef",
            action_qpos="action.qpos",
            action_eef="action.eef",
        ),
    ),
    tasks=dict(pick_up_the_apple=[("pick up the apple", -1)]),
)
