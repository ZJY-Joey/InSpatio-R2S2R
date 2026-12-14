# Collection architecture and workflow

This guide explains how collection works. To run a first collection, see [Getting started](getting_started.md).

## Layers

```text
r2s2r.simulators.isaac.{common,assets,base_cfg} ← r2s2r.tasks.<task> ← r2s2r.cli.collect
r2s2r.collect.{experts,pipeline,acceptance} ───────┘                      │
                      └──────────────────► r2s2r.datasets ◄───────────────┘
```

Arrows point from a consumer to a dependency. Lower layers have no knowledge of higher layers. The Import Linter rules in `pyproject.toml` enforce this boundary.

| Module | Responsibilities | Constraints |
|---|---|---|
| `src/r2s2r/simulators/isaac/assets/` | Register scenes, robots, objects and textures and store their parameters | No knowledge of tasks |
| `src/r2s2r/simulators/isaac/{common,base_cfg.py}` | Provide the base task configuration, shared randomization events and state readers | No references to specific tasks, entity names or variant keys |
| `src/r2s2r/tasks/<task>/` | Define scene assembly, actions, observations, events, randomization ranges, placement rules, instructions, variants, success criteria and the expert for one task | No dependencies between tasks |
| `src/r2s2r/collect/experts/` | Provide the expert interface, motion primitives and kinematics | No references to specific tasks |
| `src/r2s2r/collect/{pipeline,acceptance}/` | Plan, execute, render, validate and finalize episodes, and run world acceptance probes | No task-specific logic |
| `src/r2s2r/datasets/` | Define, read and write the LeRobot v2.1 format and its sidecar | No simulator or torch dependencies |

`src/r2s2r/tasks/<task>/expert.py` is the only place where a task connects to the expert building blocks. `r2s2r.collect` takes the task and expert entry points as inputs. You can add a task or replace an expert without changing the collector.

The repository uses Isaac Lab's `ManagerBasedRLEnv` directly. Scenes, actions, observations and randomization events all use its standard configuration fields.

## Life cycle of an episode

```text
plan        Select a variant combination and assign a seed ──► EpisodeSpec
                                                                 │
physics     Set up the scene from the spec (layout and physics).   ▼
            Let the objects settle for 0.5 s.
            Call run(ctx). Each ctx.step advances time by 1/20 s and records one row.
            Wait another 0.5 s after the expert finishes, then check success.
              Success → Save states, actions, phase names and full replay state.
              Failure → Retry with a new layout. The default limit is 3 execution failures.
              Infeasible layouts have a separate limit of 20 rejections.
                                                                 │
render      Rebuild the scene from the same spec.                  ▼
            For visual_mode = random, apply the configured appearance, camera
            and sensor randomization.
            Replay joint positions and object poses frame by frame without physics.
            Render all three camera streams and write the videos.
            Check row counts, timestamps, video frame counts and nonblank images.
                                                                 │
finalize    Sort accepted episodes by ID ────────────────────────► LeRobot dataset
```

## Two-stage collection

Physics and rendering run in separate processes.

- **Physics runs without rendering by default.** Each episode takes about 6 seconds. Failed attempts incur no video rendering cost.
- **Rendering replays the recorded trajectory.** At each frame the renderer sets the recorded joint positions and object poses directly, without stepping physics. The rendered state matches the physics state frame by frame, with zero readback error.
- **Appearance, camera and sensor randomization apply only during rendering.** A different appearance seed can produce a new set of images for the same physical trajectory.

By default the expert sees only ground-truth scene state, such as object poses. An expert that needs images declares `needs_cameras` on its function and calls `ctx.images()` to request RGB and depth with the calibrated appearance. See [Camera images](experts.md#camera-images). These images stay out of the dataset. The collector does not record dataset videos during physics.

## Timing

`BaseTaskCfg` defines three rates.

| Setting | Default (Hz) | Meaning |
|---|---|---|
| `control_hz` | 20 | Expert commands per second, also the dataset frame rate |
| `physics_hz` | 200 | Physics steps per second |
| `interp_hz` | 100 | Rate at which the driver receives interpolated joint targets within each control period |

At the default rates each dataset row spans 10 physics steps. Over those steps the controller interpolates linearly from the previous target to the current target in 5 increments, matching the stream of commands on the real robot. The rate ratios must be integers or environment creation fails.

For an unstable grasp, try setting `physics_hz` to 400.

## Reproducibility

- **Each spec defines one episode.** Placement, appearance and camera offsets use independent random number streams derived from the seed in the spec. Retrying a layout leaves appearance unchanged, and changing appearance leaves placement unchanged.
- **Both stages set up the scene independently.** They use the same seed. Rendering checks the layout against the physics record and raises an error on a mismatch.
- **The same seed reproduces sampled parameters.** Physics trajectories can vary slightly across processes, and rendering the same trajectory again may produce different pixels. Compare sampled parameters first, then measure trajectory errors and image differences separately.
- **Each run stores a configuration fingerprint.** It covers the full task configuration and the asset manifest, including each asset file's hash. Both `physics` and `render` refuse to proceed if the fingerprint differs.
- **Every episode records its provenance.** This includes the seed, variant, sampled randomization values, expert entry point, code commit and whether the working tree had uncommitted changes.

## Failure handling

| Event | Response |
|---|---|
| The expert raises `ExpertFailure`, for example when inverse kinematics has no solution or the grasp misses | Record the reason and retry with a new layout |
| The episode exceeds `max_episode_s` | Record a timeout and retry with a new layout |
| The expert finishes but the episode fails the success criteria | Record the failed checks and retry with a new layout |
| The expert raises another exception | Print the traceback, record `expert_error` and move to the next episode without retrying |
| The rendered episode fails acceptance | Exclude it from the dataset. Use `render --retry-failed` to try again |

## Scene

The scene and robot are separate assets. `assets/scenes/workcell_sh/scene.usdc` contains the table, left partition, black backdrop, lights and observer camera. `assets/robots/piper_dual/robot.usdc` contains the two PiPER arms, wrist cameras, head camera and support pole. The scene's `mounts.json` specifies the robot mounting pose. The simulator loads the assembly file `mount_piper_dual.usda` generated from those settings. A task calls `scene_with_robot("workcell_sh", "piper_dual")` to get the assembled scene configuration.

The robot defines actions, observations, camera rigs and camera and sensor randomization. The scene defines appearance randomization. See the section on scenes and robots in [Tasks and assets](tasks_and_assets.md).

The assembled workcell uses the reference model's arms, camera intrinsics and extrinsics, and mounting poses. Task-specific changes cover gripper contact parameters, colliders and the lab appearance. Use `tools/collect/compare_scene_with_upstream.py` to check the differences.

The task configuration places the object and basket in the scene from separate USD files.

## Current limitations

- Each process supports one environment. Use `--shard` to split work across processes.
- Experts must declare `needs_cameras` and request images explicitly. The collector does not supply an image automatically with every row.
- The available motion primitives move one arm at a time while the other holds its position.
- The collection CLI has no evaluation or reinforcement learning training entry points. For policy evaluation, use the separate [evaluation workflow](../../src/r2s2r/eval/README.md). The standard Isaac Lab environment can support future reinforcement learning extensions.
