# Collecting data

Run these commands from the repository root in the Isaac Lab environment. The entry point is `python -m r2s2r.cli.collect`, invoked through `tools/collect/isaac.sh`. All six subcommands take `--run` to identify the run directory.

## Plan the collection with `plan`

```bash
tools/collect/isaac.sh -m r2s2r.cli.collect plan --run runs/demo --task pick_place_basket_train --count 100 --seed 0
```

| Option | Meaning |
|---|---|
| `--task` | Task name registered with `@register_task`. See the [single-object basket tasks](pick_place_basket.md) |
| `--count` | Number of episode specs to plan. The final dataset may have fewer episodes if some fail |
| `--seed` | Seed for the run, default 0. Change it to sample different layouts and appearances |
| `--only` | Restrict one or more variant keys to specific values, for example `--only sku=Capture_RI_023,Capture_RI_027 visual_mode=clean` |

The planner shuffles the full grid of variant combinations and cycles through it until it has `count` specs. Each grid entry appears at most one more time than any other. With two visual modes per product, the small and standard training tasks have 12 and 44 combinations respectively. Object OOD evaluation has 10 held-out products and 20 combinations. The seed determines placement within a broad area, independently of the discrete variants.

`plan` runs without starting the simulator. It refuses to overwrite an existing plan. Use a new run directory to change the plan.

## Run the expert with `physics`

```bash
tools/collect/isaac.sh -m r2s2r.cli.collect physics --run runs/demo --max-attempts 3 --max-layout-rejections 20
```

| Option | Meaning |
|---|---|
| `--shard i/n` | Process shard i of n, starting at i = 0 |
| `--expert` | Override the task's default expert with `module:function` |
| `--cameras` | Force all three cameras on. The collector enables them automatically when the expert declares `needs_cameras`, so the expert can request RGB and depth via `ctx.images()`. Enabling cameras increases host and GPU memory use and makes physics take about 1.8 times as long. See [Camera images](experts.md#camera-images) |
| `--max-attempts` | Maximum execution failures per spec, default 3. Each retry uses a new layout |
| `--max-layout-rejections` | Limit on layouts the expert can reject before moving, default 20. The expert raises `LayoutInfeasible` when neither arm has a feasible plan. These rejections do not count as execution failures |
| `--limit` | Maximum number of episodes to process |
| `--retry-failed` | Retry previously failed episodes |
| `--kit-root` | Directory for this process's Kit caches, configuration and logs. By default all processes share these files in the Isaac Sim installation. Give each process a separate directory as described in [Parallel collection](#parallel-collection) |

Changing the object requires rebuilding the environment. The collector groups episodes by object so each group can reuse one environment.

## Render videos with `render`

```bash
tools/collect/isaac.sh -m r2s2r.cli.collect render --run runs/demo
```

By default, `render` processes only episodes that passed physics and have no acceptance receipt. It checks each episode immediately after rendering. The `--shard i/n`, `--limit N`, `--retry-failed` and `--kit-root DIR` options work as in the physics stage.

## Export the dataset with `finalize`

```bash
tools/collect/isaac.sh -m r2s2r.cli.collect finalize --run runs/demo
```

`finalize` sorts accepted episodes by ID, assigns consecutive indices and writes a LeRobot dataset without starting the simulator.

The default output is `output/<run-name>`, or `output/demo` in this example. Use `--dataset <path>` to change the destination, for example `--dataset output/demo_v2`. The command fails if the destination already exists.

**Videos use hard links by default.** Each video in the dataset and its counterpart under `runs/demo/episodes/*/videos/` share the same data on disk.

- Removing either link leaves the other usable. For example, `rm -rf runs/demo` removes the run and its intermediate data but leaves the exported dataset intact.
- Rendering again with `render --retry-failed`, or running `render` after `clean`, creates new files and preserves the videos in existing datasets.
- Hard links require both directories to be on the same file system. If `--dataset` points to another file system, `finalize` copies the videos and reports the number of copies on completion.

The Parquet and metadata files take little space. The exporter builds them from `physics.npz` and the JSON records.

## Clean up the run directory with `clean`

```bash
tools/collect/isaac.sh -m r2s2r.cli.collect clean --run runs/demo --dataset output/demo --dry-run
```

The example previews the cleanup. After checking the dataset and the proposed removals, omit `--dry-run` to perform the cleanup. The command looks up the exported episodes in the dataset, by default `output/<run-name>`, and removes their `videos/`, `render.json` and `receipt.json` from the run.

- **Trajectories stay available.** The command keeps `physics.npz` and `physics.json` so you can run `render` again or re-export the dataset.
- **Episodes outside the dataset remain available for debugging.** These include physics failures and episodes that failed acceptance.
- **The dataset must contain all the expected videos.** If any are missing, the command reports an error before deleting anything.
- **Use `--dry-run` to preview** the files to remove and the space you would reclaim.

After cleanup, `status` reports `physics succeeded, render pending` for these episodes because their render outputs are gone. Run `render` to recreate the videos.

**With hard links, `clean` frees no video space.** The dataset still uses the same video data. The command reports reclaimed and shared space separately. When `finalize` had to copy the videos, cleanup frees the space used by the run's copies.

### Managing disk space

| Goal | What to do |
|---|---|
| Keep only the dataset | Remove `runs/demo` after verifying the export. The dataset is self-contained |
| Render or export again later | Keep the run as is if the videos share storage, or use `clean` to remove the run's videos and keep the trajectories |
| Move the dataset to another machine | Copy `output/demo`. The copies are regular files with the same contents |

Deleting the run directory discards diagnostics that the dataset omits, including joint velocities (`qvel`), fingertip contact forces, per-frame object and basket poses, and failure reasons. You also lose the ability to resume the run or render it again.

## Check progress with `status`

```bash
tools/collect/isaac.sh -m r2s2r.cli.collect status --run runs/demo
```

This prints counts by stage, physics success rates by object and the distribution of failure reasons. It works while collection is in progress and runs without starting the simulator.

## Parallel collection

Both physics and rendering support multiple processes. Assign one shard to each process.

```bash
for i in 0 1 2 3; do
  tools/collect/isaac.sh -m r2s2r.cli.collect physics --run runs/demo --shard $i/4 --kit-root runs/kit/$i > runs/demo/physics_$i.log 2>&1 &
done
wait
```

- Shards never overlap. A per-episode file lock also prevents two processes from working on the same episode at once.
- Choose the number of physics processes based on the available CPU cores. For rendering, measure throughput and GPU memory use with one process before trying two. Renderers share the GPU and CPU, so extra processes may not improve throughput.
- Run `finalize` just once. It assigns indices centrally, so parallel processes never compete for episode numbers.
- **Give each process its own `--kit-root`.** Kit normally stores its collider and shader caches, configuration and logs in the Isaac Sim installation, where processes from all users share them. Under load, a renderer may fail to read a shared cache and exit while building the environment for the next object. Kit creates the directory if needed. Reuse the same directory for each process across runs. Rebuilding caches in an empty directory can add several minutes to the first render. Use paths without spaces. The option works the same way for `physics` and `render`.

## Resuming and retrying

- **After an interruption**, rerun the same command. The collector skips episodes that already have result files.
- **If a renderer crashes** and the log says `A crash has occurred`, check CPU load. If other jobs are saturating the CPU, reduce concurrency before resuming with the same command.
- **If a renderer exits during environment creation** after logging several `Unable to create convex mesh` messages followed by `Failed to get rigid body material properties from backend`, rerun the same command. This pattern indicates a shared Kit cache read failure. Use a separate `--kit-root` for each process as described in [Parallel collection](#parallel-collection).
- **To retry failed episodes**, add `--retry-failed`.
- **To collect with a different expert**, create a new run directory.
- **To change rendering settings**, start a new run because the settings affect the configuration. There is currently no command to apply a new appearance configuration to a saved physics trajectory.

## Configuration fingerprint

`plan` computes a fingerprint from the task configuration and asset manifest and writes it to `plan.json` and every episode spec. Both `physics` and `render` recompute it before starting. A mismatch produces the following error.

```text
the task config changed after planning (planned with …, now …). Plan again in a new run folder for the new config
```

Changes to any task setting, including frequencies, randomization ranges and success thresholds, affect the fingerprint. So do changes to the manifest, including updated hashes for asset files. Editing only the expert code leaves the fingerprint unchanged.

## Run directory contents

```text
runs/demo/
├── plan.json             Task, count, seed, configuration snapshot and fingerprint, code commit
├── episodes.jsonl        One spec per line
└── episodes/ep_000000/
    ├── physics.json      Outcome, attempts, sampled randomization values and instructions
    ├── physics.npz       Trajectory for a successful episode only
    ├── videos/           cam_high.mp4, cam_left_wrist.mp4 and cam_right_wrist.mp4
    ├── render.json       Frame count, sampled appearance and camera parameters, image statistics
    └── receipt.json      Acceptance decision and individual check results
```

`finalize` links the videos into the dataset. `clean` removes the links in the run directory.

The arrays in `physics.npz` use N for the number of rows.

| Name | Shape | Contents |
|---|---|---|
| `time_s` | (N,) | Time at the start of each row |
| `qpos`, `qvel` | (N, 14) | Measured joint positions and velocities at the start of each row |
| `action` | (N, 14) | Targets issued for the row |
| `phase` | (N,) | Expert phase name, such as `approach` or `lift` |
| `finger_contact_n` | (N, 4) | Contact forces on all four fingers |
| `replay_joint_pos` | (N+1, 16) | All joint positions for both arms, used during replay |
| `replay_object_pose` | (N+1, number of rigid bodies, 7) | Object and container poses for replay. Objects come first, then containers. The `replay_entities` field in `physics.json` lists their names in order |

The run directory keeps each episode's intermediate files. To filter or split a dataset or change its format, export it again from the run.

## Acceptance checks

[`collect/pipeline/validate.py`](../../src/r2s2r/collect/pipeline/validate.py) checks each episode without starting the simulator.

- Physics succeeded, the row count is positive, the arrays have the expected shapes, and states and actions contain only finite values.
- Each timestamp equals the row index divided by the frame rate.
- Gripper commands are between 0 and 0.1 m.
- The number of rendered frames matches the row count and the replay readback error is below 1e-4.
- All three videos exist, each has one frame per row, and the middle frame of each video is nonblank.

## Performance reference

With one process on a single RTX 4090, physics took about 6 seconds per episode and rendering took about 20 seconds per episode for both clean and randomized appearances. Each episode contained 500 to 640 frames, or 25 to 32 seconds of data.
