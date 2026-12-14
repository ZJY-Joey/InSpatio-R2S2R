# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Replay a dual PiPER dataset from the directory set by R2S2R_REPLAY_DATASET."""

import os

_base_ = ["../00_base/defaults.py"]

robot = dict(
    gripper_threshold=None,
    gripper_open=0.1,
)

transport = dict(
    type="dataset",
    dataset_dir=os.environ.get("R2S2R_REPLAY_DATASET", ""),
    dataset_keys=dict(
        state_key="observation.qpos",
        video_keys=dict(
            cam_high="observation.images.cam_high",
            cam_left_wrist="observation.images.cam_left_wrist",
            cam_right_wrist="observation.images.cam_right_wrist",
        ),
    ),
)

policy = dict(
    port=8006,
)

inference_cfg = dict(
    setup_warmup_chunks=0,
    debug_tasks=["pick up the orange block and place it on the green plate"],
)
