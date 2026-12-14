"""PI05 joint-space policy (starVLA server), basket pick-and-place: 20 Hz steps, 30-step chunks.

The standard recipe: packages trained and exported with the StarVLA data config
``piper_dual_qpos_20hz_h30`` (20 Hz, 30 actions per chunk) and served by
``r2s2r serve starvla PACKAGE_DIR``. That server reports the package's rate as
``control_hz`` in its handshake; the client refuses a server whose rate differs from
``expected_control_hz`` below. Checkpoints trained at 17 Hz use ``pi05_basket_17hz.py``.
Start the station with:
    bash stations/piper_dual/start_station_ros2.sh --model=pi05_basket_20hz
"""

_base_ = ["../station.py"]

# One model step: the training data's 20 Hz. The main loop and saved rollouts use it.
_STEP_HZ = 20

policy = dict(
    type="starvla",
    host="127.0.0.1",
    port=10093,
    backend_options=dict(
        # Views in the order the model was trained on: head, left wrist, right wrist.
        camera_keys=["cam_high", "cam_left_wrist", "cam_right_wrist"],
        # Refuse a server whose handshake reports another training rate.
        expected_control_hz=float(_STEP_HZ),
    ),
)

inference_cfg = dict(
    publish_rate=_STEP_HZ,
    debug_tasks=["Pick up the object and place it in the basket."],
)

# Saved rollouts keep the model's step, in their own dataset (one dataset, one rate).
rollout = dict(storage=dict(log_dir="work_dirs/rollout/piper_pi05_basket_20hz", fps=_STEP_HZ))

# "async": background inference, the whole 30-step chunk, each new chunk blended into the one
# being played. "sync" plays execute_horizon steps (half a chunk) and re-plans; the closed-loop
# simulation evaluation (r2s2r eval) runs this one. The first entry is what the DEBUG page
# selects by default.
inference_strategies = {
    "_delete_": True,
    "async": dict(type="AsyncLinearOverlapInferStrategy", args={}),
    "sync": dict(
        type="BaseInferStrategy", args=dict(execute_horizon=15, sync_wait_ignore_gripper=True)
    ),
}
