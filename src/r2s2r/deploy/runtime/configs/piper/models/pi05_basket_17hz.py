# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""PI05 joint-space policy (starVLA server), basket pick-and-place: 17 Hz steps, 30-step chunks.

Historical configuration for checkpoints trained at 17 Hz; kept so that their verified
server, weights and station parameters keep working. Packages of the standard recipe
(``piper_dual_qpos_20hz_h30``: 20 Hz, 30-step chunks) use ``pi05_basket_20hz.py``.

Connect to the service for the checkpoint trained at this rate and chunk length
(stations/piper_dual/usage.md, section 4).
Start the station with:
    bash stations/piper_dual/start_station_ros2.sh --model=pi05_basket_17hz
"""

_base_ = ["../station.py"]

# One model step: the training data's 17 Hz. The main loop and saved rollouts use it.
_STEP_HZ = 17

policy = dict(
    type="starvla",
    host="127.0.0.1",
    port=10093,
    # Views in the order the model was trained on: head, left wrist, right wrist.
    backend_options=dict(camera_keys=["cam_high", "cam_left_wrist", "cam_right_wrist"]),
)

inference_cfg = dict(
    publish_rate=_STEP_HZ,
    # Task indices 0-11 of the training set, word for word: left arm, then right arm.
    debug_tasks=[
        "Pick up the Safeguard soap box with the left arm and place it in the basket.",
        "Pick up the Oreo box with the left arm and place it in the basket.",
        "Pick up the Jindian milk carton with the left arm and place it in the basket.",
        "Pick up the Yili milk carton with the left arm and place it in the basket.",
        "Pick up the Snickers bar with the left arm and place it in the basket.",
        "Pick up the wrapped sausage with the left arm and place it in the basket.",
        "Pick up the Safeguard soap box with the right arm and place it in the basket.",
        "Pick up the Oreo box with the right arm and place it in the basket.",
        "Pick up the Jindian milk carton with the right arm and place it in the basket.",
        "Pick up the Yili milk carton with the right arm and place it in the basket.",
        "Pick up the Snickers bar with the right arm and place it in the basket.",
        "Pick up the wrapped sausage with the right arm and place it in the basket.",
    ],
)

# Saved rollouts keep the model's step, in their own dataset (one dataset, one rate).
rollout = dict(storage=dict(log_dir="work_dirs/rollout/piper_pi05_basket_17hz", fps=_STEP_HZ))

# "async": background inference at 3 Hz, the whole 30-step chunk, each new chunk
# blended into the one being played. With about 0.36 s per inference the overlap is
# 30 - (1/3 + 0.36) * 17 = about 18 steps (8 or more is enough).
# "sync" plays execute_horizon steps (half a chunk) and re-plans; for comparison only.
# The first entry is what the DEBUG page selects by default.
inference_strategies = {
    "_delete_": True,
    "async": dict(type="AsyncLinearOverlapInferStrategy", args={}),
    "sync": dict(
        type="BaseInferStrategy", args=dict(execute_horizon=15, sync_wait_ignore_gripper=True)
    ),
}
