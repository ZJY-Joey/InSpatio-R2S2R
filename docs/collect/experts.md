# Expert policies

An expert decides how to complete a task. This guide describes the interface between the expert and the simulator, the motion primitives available to the expert, and how to write and debug a policy.

## Interface

An expert is a function with this signature.

```python
def run(ctx: ExpertContext) -> None: ...
```

The expert runs the control loop. It reads the state, decides what to do, calls `ctx.step` to advance the simulation and returns when it has finished. See [src/r2s2r/collect/experts/context.py](../../src/r2s2r/collect/experts/context.py) for the interface.

| Member of `ctx` | Description |
|---|---|
| `ctx.spec` | Episode specification with the task name, seed and variant (for example, `ctx.spec.variant["sku"]`) |
| `ctx.instruction` | English instruction |
| `ctx.control_dt` | Duration of one step, 0.05 seconds by default |
| `ctx.robot` | Kinematic model, base pose, joint limits, maximum gripper opening and initial pose for each arm |
| `ctx.obs()` | Observations also available on the real robot, including joint positions `qpos` (14 dimensions), joint velocities `qvel`, step count and elapsed time |
| `ctx.state()` | Simulation ground truth, including the poses and shapes of all objects and containers, table height, both gripper poses and contact forces on all four fingers |
| `ctx.images()` | RGB and depth from all three cameras at the current state, without advancing the simulation. The expert must declare `needs_cameras` first. See [Camera images](#camera-images). |
| `ctx.step(action14, phase)` | Records the current observation and action, advances the simulation one control period and returns the next observation |
| `ctx.success()` | Queries the task's success check |

Follow these conventions.

- **Actions are 14-dimensional absolute joint targets** ordered as `[6 left-arm joints, left gripper opening, 6 right-arm joints, right gripper opening]`. Joint angles are in radians. Each gripper opening is the total distance between the fingers in meters, from 0 to 0.1.
- **Only `ctx.step` advances simulation time.** The time the expert spends computing between calls to `step` has no effect on the data.
- **`phase` names the current stage of the motion**, for example `approach` or `lift`. The dataset includes the label and records the first and last frames of each phase in its metadata.
- **Poses are 4×4 matrices** in the world frame, with translations in meters.
- **Raise `ExpertFailure("reason")` if the expert cannot continue.** The collector records the reason and retries with another layout.
- **The task determines success.** After the expert returns, the collector lets the scene settle briefly and runs the task's success check. The expert can call `ctx.success()` to preview the result, but it cannot declare success itself.
- **Interact with the simulator through the context.** Do not import `isaaclab` or `pxr` in the expert. If `ctx.state()` lacks information you need, add a field to `WorldState`.
- **Avoid private code and machine-specific absolute paths.** All dependencies must be installable with pip. List them in your expert's `requirements.txt`.

## Motion primitives

The `Skills` class in [src/r2s2r/collect/experts/skills.py](../../src/r2s2r/collect/experts/skills.py) wraps common motions. It tracks the current 14-dimensional target. Each primitive changes only the components it controls, so the other arm holds its position.

```python
skills = Skills(ctx)
```

| Primitive | Behavior |
|---|---|
| `move_joints(side, q6, phase)` | Move smoothly to the specified joint angles in joint space. |
| `move_tcp(side, pose, phase)` | Solve inverse kinematics (IK) for the gripper pose, then move in joint space. The gripper path can curve. |
| `move_line(side, pose, phase, speed=…)` | Move the gripper in a straight line to the target pose. Use this for motions close to the object, such as approaching, lifting and lowering. |
| `plan_line(side, pose)` and `follow(side, path, phase)` | Plan and execute the preceding motion separately so you can try an alternative if planning fails. |
| `follow_phases(side, path, phases, …)` | Follow a time-parameterized joint path. Each row can have its own phase label, change the gripper opening and invoke a safety callback, for example to abort if the basket moves. The `pick_place_basket` expert uses this primitive with paths from `experts/planning/trajectory.py`. |
| `line_segment(side, start_q, pose, name)`, `joint_segment(start_q, goal_q, name)` | Plan a straight-line or joint-space segment without executing it. |
| `run_motion(side, segments, checks=…)` | Join and execute several segments as one continuous motion. The arm stops only at the start and end. Straight segments stay straight outside the blending windows. Use `checks` at segment boundaries, for example to verify that the object rose with the gripper. |
| `settle(side, phase)` | Wait for the measured joint angles to reach the targets. This takes zero rows if the joints are already in position. Call it before closing or releasing because the shoulder can lag on a long reach. |
| `grip(side, phase)` | Immediately command an opening of 0. Return `True` 0.1 seconds after both fingers feel force. Return `False` if the gripper closes fully or fails to make contact with both fingers within 1 second. |
| `open_gripper(side, phase)` | Immediately command the maximum opening (0.1 m). Wait until both fingers are free of contact force or the timeout expires, then hold for 0.1 seconds before returning. |
| `set_gripper(side, opening_m, phase)`, `close_until_contact(side, phase)` | Legacy primitives that change the opening at a constant speed or close at a constant speed until contact. |
| `hold(seconds, phase)` | Hold the current position for the specified duration. |
| `solve(side, pose)` | Solve IK without moving. Return joint angles or raise `ExpertFailure` if there is no solution. |
| `commanded_tcp(side)`, `opening(side)` | Return the gripper pose for the current target and the measured gripper opening, respectively. |

Set `side` to `"left"` or `"right"`. The gripper frame is centered midway between the fingertips. Its z-axis points in the approach direction and its y-axis in the closing direction. Construct poses with `grasp_frame(approach, closing)` and `make_pose(position, rotation)` from `r2s2r.collect.experts.planning.kinematics`.

**The primitives do not check for collisions.** The expert must select safe waypoints. The baseline expert from 2026-12-03 used `GripperGeometry.collision` in `experts/planning/gripper.py` to check the open gripper along a sequence of poses against the table, the object and any additional box-shaped obstacles, such as the basket's outer frame. The gripper geometry in `ctx.robot.gripper` comes from the robot USD via `tools/collect/export_gripper_collision.py`.

The current `pick_place_basket` expert uses `WorkcellCollisionChecker` in `experts/planning/collision.py`. It checks the entire arm, gripper, palm, wrist camera and held object against the table, left panel, black backdrop, basket and other arm. It distinguishes the basket cavity from the walls.

## A minimal expert

```python
from r2s2r.collect.experts.context import ExpertContext, ExpertFailure
from r2s2r.collect.experts.planning.kinematics import grasp_frame, make_pose
from r2s2r.collect.experts.skills import Skills


def run(ctx: ExpertContext) -> None:
    side = "left"
    skills = Skills(ctx)
    item = ctx.state().objects["target"]

    # Approach from above and close along the object's y-axis.
    down = grasp_frame(approach=[0, 0, -1], closing=item.pose[:3, 1])
    centre = item.hull_world().mean(axis=0)
    grasp = make_pose(centre, down)
    above = make_pose(centre + [0, 0, 0.08], down)

    skills.move_tcp(side, above, "pregrasp")
    skills.move_line(side, grasp, "approach", speed=0.06)
    if not skills.close_until_contact(side, "close"):
        raise ExpertFailure("Gripper closed fully without grasping the object")
    skills.move_line(side, above, "lift")
```

This example illustrates the interface. It assumes that the object's y-axis is horizontal and that the gripper can reach it from directly above. It stops after lifting the object.

For a complete example, see [src/r2s2r/tasks/pick_place_basket/expert.py](../../src/r2s2r/tasks/pick_place_basket/expert.py). Its planner, `plan_pick_place`, is a pure function that enumerates grasps and looks for a collision-free plan with IK solutions throughout the motion. The execution step then calls the primitives to follow the plan.

## Run an expert

```bash
# Use the task's default expert
tools/collect/isaac.sh -m r2s2r.cli.collect physics --run runs/demo

# Switch experts without changing the task
tools/collect/isaac.sh -m r2s2r.cli.collect physics --run runs/demo --expert my_pkg.my_expert:run
```

The module in `module:function` must be importable from the repository or Python's search path. To make an expert the default, set the `expert` field in the task configuration.

## Camera images

By default, experts use only the ground truth in `ctx.state()`. Cameras and rendering are off during physics. If your expert needs images, declare that on the function.

```python
def run(ctx: ExpertContext) -> None:
    images = ctx.images()  # {"top": …, "left_wrist": …, "right_wrist": …}
    top = images["top"]
    top.rgb  # (480, 640, 3) uint8
    top.depth_m  # (480, 640) float32, meters
    ...


run.needs_cameras = True  # Enable cameras during physics
```

Use the same collection command. The collector loads the expert and reads this flag before starting the simulator, including when you override the default with `--expert`.

Each camera returns a `CameraImage` defined in [src/r2s2r/collect/experts/context.py](../../src/r2s2r/collect/experts/context.py).

| Field | Contents |
|---|---|
| `rgb` | (480, 640, 3) uint8 |
| `depth_m` | (480, 640) float32. Depth is the distance to the camera along the optical axis in meters. Off-axis pixels have a longer viewing-ray distance. Pixels with no hit have depth `inf`. The near clipping plane excludes anything closer than 2 cm to the lens. |

The interface omits camera intrinsics and poses. To reconstruct 3D points from depth, read the robot calibration file `assets/robots/piper_dual/calibration/camera_rig.json`. It provides each camera's `profiles.vga.K` and the head camera's `T_world_optical` in the robot assembly frame. The mounting transform is the identity in the current scene, so this pose also applies in the scene frame. Cameras use their calibrated mounts during physics. The center of the pixel at row v and column u is (u + 0.5, v + 0.5).

For the moving wrist cameras, compute the poses from the joint angles and the kinematic model. The poses reported by the Isaac Lab camera sensors stop updating once the arm moves.

- **Each call renders one frame from every camera.** No call means no rendering. For images at every step, call once per step. Each call returns RGB and depth from all three cameras together.
- **Images capture the state at the time of the call.** Reading images neither advances simulation time nor changes the physics trajectory. The same specification produces bitwise identical saved trajectories with and without image reads.
- **Images use the calibrated appearance and noise-free ground-truth depth.** Appearance, camera and imaging randomization apply only at render time. Depth does not simulate real sensor noise or missing pixels.
- **These images stay out of the dataset.** The render stage still generates RGB-only videos. For each attempt, `image_steps` in `physics.json` records the rows before which the expert requested images.
- **Calling without declaring camera use** raises `CamerasUnavailable`, stops the run and prompts you to add the declaration.
- **For reset/act policies**, set `needs_cameras = True` as a class attribute. The `reactive` adapter forwards it.
- **Keep simulator imports out of the expert module.** The collector loads it before starting the simulator. The offline test `test_expert_entry_loads_without_simulator` checks this requirement for the default expert.
- **Cost.** Enabling cameras increases RAM and GPU memory use. Measured RAM usage was about 7 GB with cameras and 2.4 GB without. Even without image requests, physics took about 1.8 times as long with cameras enabled. The baseline expert slowed from 113 to 64 rows per second. Each request for all three RGB and depth views added about 35 ms. Declare camera use only if the expert needs images.
- **Manual override.** Use `r2s2r.cli.collect physics --cameras` for debugging to enable cameras regardless of the expert's declaration.

## Adapt a policy that acts once per step

A trained policy typically takes an observation and returns an action at each step. Implement two methods and wrap the policy with the adapter.

```python
from r2s2r.collect.experts.adapters import reactive


class MyPolicy:
    phase = ""  # Optional current phase name

    def reset(self, ctx):  # Called once at the start of each episode
        ...

    def act(self, obs, state):  # Return a 14-D action or None when done
        ...


run = reactive(MyPolicy())
```

A policy that uses only observations available on real hardware can ignore `state`. Currently, `obs.images` is always empty. For images, store `ctx` in `reset(ctx)` and call `ctx.images()` in `act`.

## Debug without starting the simulator

`tests/unit/collect/fake_context.py` provides a stand-in for `ctx`. Joint targets take effect immediately. A grasp succeeds when the opening reaches the object's width, and the object falls straight down on release. This lets you run the entire expert in seconds and catch control-flow and interface errors. Success in this mock environment does not establish physical feasibility.

```python
from tests.unit.collect.test_offline import _fake_context

# The seed determines the layout. Use _run_like_collector(seed) to skip unreachable layouts.
ctx = _fake_context(seed=7)
run(ctx)
print(ctx.success(), ctx.phases[-1], len(ctx.actions))
```

The offline test `test_pick_place_expert_on_fake_context` uses this approach to exercise the baseline expert. The test helpers still require the Isaac Lab environment, Pinocchio and the task assets.

To count layouts for which the planner finds a solution, call the planning function in a loop without running the simulator. This is what `tools/collect/isaac.sh -m tools.collect.expert_eval.run_eval offline` does. Use its `physics` subcommand for evaluation in simulation. See the [task guide](pick_place_basket.md) for results.

## Failures and timeouts

| Condition | Outcome |
|---|---|
| `LayoutInfeasible` before the expert executes any rows | Record `layout_infeasible` and try another layout, up to `--max-layout-rejections`. These rejections do not count as execution failures. |
| `ExpertFailure` | Record the failure and its reason, then retry with another layout. |
| Simulated time exceeds the task limit `max_episode_s` (60 seconds by default) | `ctx.step` raises `EpisodeTimeout`. Record a timeout and retry with another layout. |
| Any other exception | Treat it as an expert code error. Print the traceback and continue to the next episode without retrying. |
| An action has the wrong dimension (expected 14) or contains NaN | `ctx.step` raises `ValueError`. |

## Current limitations

- **Images are available on demand only.** There is no automatic per-row capture, `obs.images` is always empty, and images requested by the expert cannot serve directly as dataset videos.
- **The primitives offer neither collision checks nor general-purpose path planning.** The `pick_place_basket` expert checks waypoints and transitions itself during planning, as described above. It rejects the layout if it finds no collision-free plan.
- **Each primitive controls one arm.** Moving both arms at once requires a new primitive.
- **Each expert drives one environment.**

## Baseline expert performance

See the [task guide](pick_place_basket.md) for results from the reference scripted `pick_place_basket` expert. To integrate a stronger expert, you only need to change `src/r2s2r/collect/experts/` and `src/r2s2r/tasks/<task>/expert.py`.
