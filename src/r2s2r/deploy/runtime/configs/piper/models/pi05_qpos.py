# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""PI05 joint-space policy (starVLA server), checkpoint Embodied-pi05-piper-qpos-h50.

A model file says only how to reach its inference server and what it needs.
Start it with:
    bash stations/piper_dual/start_station_ros2.sh --model=pi05_qpos
See stations/piper_dual/usage.md, section 4.1 (connecting a new model).
"""

_base_ = ["../station.py"]

policy = dict(
    type="starvla",  # wire protocol: openpi | openpi_rtc | starvla
    host="127.0.0.1",
    port=10093,
    # Views in the order the model was trained on: head, left wrist, right wrist.
    backend_options=dict(camera_keys=["cam_high", "cam_left_wrist", "cam_right_wrist"]),
)

inference_cfg = dict(
    debug_tasks=[
        "Stack the blocks",
        "Pick up pens with left arm, handover, and put into the plate with right arm",
    ],
)

# "async" (recommended): background inference, each new 50-step chunk blended into
# the one being played. "sync" plays execute_horizon steps and re-plans from the
# measured pose; the arm bobbed at those seams while carrying a block.
# The first entry is what the DEBUG page selects by default.
inference_strategies = {
    "_delete_": True,
    "async": dict(type="AsyncLinearOverlapInferStrategy", args={}),
    "sync": dict(
        type="BaseInferStrategy", args=dict(execute_horizon=20, sync_wait_ignore_gripper=True)
    ),
}
