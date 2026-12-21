<h1 align="center">InSpatio-R2S2R</h1>

<p align="center"><b>An open-source real-to-sim-to-real system for robot manipulation</b></p>

<p align="center">
  <a href="https://r2s2r.inspatio.com"><img src="https://img.shields.io/badge/Project%20Page-146C94" alt="Project page"></a>
  <a href="https://github.com/inspatio/InSpatio-R2S2R"><img src="https://img.shields.io/badge/GitHub-24292F?logo=github&amp;logoColor=white" alt="GitHub"></a>
  <a href="https://arxiv.org/abs/2612.21930"><img src="https://img.shields.io/badge/arXiv-2612.21930-B31B1B?labelColor=24292f" alt="arXiv:2612.21930"></a>
  <a href="docs/InSpatio-R2S2R.pdf"><img src="https://img.shields.io/badge/Technical%20Report-PDF-B31B1B?labelColor=24292f" alt="Technical report (PDF)"></a>
  <a href="https://huggingface.co/datasets/inspatio/R2S2R"><img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&amp;logoColor=222222" alt="Hugging Face"></a>
  <a href="https://www.modelscope.cn/datasets/InSpatio/R2S2R"><img src="https://img.shields.io/badge/ModelScope-4363D8" alt="ModelScope"></a>
</p>

<p align="center">
  <img src="docs/assets/teaser.webp" alt="InSpatio-R2S2R: a real workcell, simulated expert rollouts and a policy running on the physical robot" width="100%">
</p>

<p align="center">
  We reconstructed a real workcell in simulation and tested three pick-and-place policies on a dual-arm PiPER. None used real-robot demonstrations of the target task.
</p>

<p align="center">
  <a href="#real-robot-demos">Demos</a> ·
  <a href="#key-results">Results</a> ·
  <a href="#desktop-quickstart">Quickstart</a> ·
  <a href="#assets-and-datasets">Assets &amp; datasets</a> ·
  <a href="#training-and-evaluation">Training &amp; evaluation</a> ·
  <a href="#citation">Citation</a>
</p>

## Real-robot demos

All three policies picked products and placed them in a basket at the same workcell under operator supervision.

<p align="center">
  <img src="docs/assets/policy_pi05.webp" alt="π0.5 on the real station, seen from above: one arm places a red bottle in the basket, then the other arm a green bottle, played at 3×" width="33.33%"
  ><img src="docs/assets/policy_intact.webp" alt="INTACT on the real station, seen from above: one arm places a red bottle in the basket, then the other arm a green bottle, played at 3×" width="33.33%"
  ><img src="docs/assets/policy_code.webp" alt="A code policy on the real station, seen from above: the arm places a green bottle in the basket, played at 3×" width="33.33%">
  <br><sub><b>Left to right</b> · π0.5 (vision-language-action model) · INTACT (world action model) · Code-as-Policy (Python controller)</sub>
</p>

[More real-robot demos →](docs/demos.md#real-robot-demos)

## Key results

A trial succeeds if the target product ends up in the basket. Rates come from Table 3 of the [technical report](docs/InSpatio-R2S2R.pdf). Success counts are derived from those rates and the trial totals in Appendix D.

| Policy | In-distribution (ID) | Environment OOD | Object OOD |
|---|---:|---:|---:|
| π0.5 | 92.0% (81/88) | 88.6% (39/44) | 80.0% (32/40) |
| INTACT | 80.7% (71/88) | 43.2% (19/44) | 50.0% (20/40) |
| Code-as-Policy (CaP) | 81.8% (72/88) | 59.1% (26/44) | 52.5% (21/40) |

- **CaP** · A coding agent based on Qwen4-Max developed the training-free controller in MuJoCo. Using the same workflow, coding agents based on more capable models could produce controllers with higher real-world success rates.

<details>
<summary>Test conditions · placements, moving lights and unseen objects</summary>

- **ID** covers the 22 training products, each in one normal and one hard placement per side.
- **Environment OOD** tests the same products under moving lights, with room lights on for half the trials.
- **Object OOD** tests 20 held-out physical objects once per side. The simulation benchmark uses a separate set of 10 held-out objects.

</details>

## How it works

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="Five stages from a real workcell to the real robot: Real2Sim produces a world package, Collect a LeRobot v2.1 dataset, Train a policy package, Serve a policy endpoint, and Deploy runs the policy on the station. Code-as-Policy and evaluation in simulation are optional paths." width="100%">
</p>

Reconstruct the workcell from calibration data or [phone photos](skills/r2s2r-world-building/SKILL.md#phone-only-workcell-and-consumer-acceptance). Check collisions and stability before collecting trajectories. Re-render each trajectory with different materials and lighting while keeping its actions and labels fixed.

The main training set contains **4,400 simulated demonstrations** across 22 products, 200 per product. With [Rich DR](src/r2s2r/tasks/pick_place_basket/README.md#task-configs), 30% of trajectories retain the calibrated appearance and 70% use randomized materials and lighting. The [LeRobot v2.1 dataset](docs/collect/dataset.md) records three camera views, a 14-dimensional joint and gripper position vector, and target actions at 20 Hz.

<p align="center">
  <img src="docs/assets/sim_views.webp" alt="One simulated episode from the head, left wrist and right wrist cameras" width="100%">
  <br><sub><b>One episode as the dataset stores it</b><br>Head, left wrist and right wrist cameras · 2×</sub>
</p>

[Compare calibrated and randomized renders →](docs/demos.md#simulation)

## Getting started

### Desktop quickstart

Run this MuJoCo example from the repository root with [uv](https://docs.astral.sh/uv/getting-started/installation/) in a POSIX shell. On headless Linux, first choose a [renderer](examples/01_desktop_quickstart/code_policy_6dof/README.md).

```sh
uv venv --python 3.12 && . .venv/bin/activate
uv pip install -e ".[mujoco]" -c requirements/desktop.txt
task_dir="$(mktemp -d)" && cp -R examples/01_desktop_quickstart/code_policy_6dof/. "$task_dir/" \
  && r2s2r code-policy validate "$task_dir" \
  && r2s2r code-policy eval "$task_dir" \
    --policy policies/articulated_classical.py --split dev --stage stage1
```

### Choose your machine role

<details>
<summary>Environments and installation commands</summary>

See the [runtime overview](docs/architecture.md#runtime-workflow) and the [setup guide](skills/r2s2r-setup-and-deploy/SKILL.md).

- **World building** (Python 3.12) — Run `uv pip install -e ".[real2sim,mujoco]" -c requirements/real2sim.txt`.
- **Collection** (Python 3.12) — Set up Isaac Sim 6.2 and Isaac Lab 3.0 with the [collection guide](docs/collect/README.md#first-collection-run).
- **UR10e insertion** (standalone Isaac Sim 5.1) — Use the [simulation pilot workflow](src/r2s2r/tasks/ur10e_insertion/README.md#run-a-pilot) with a prepared external station.
- **Training and serving** (Python 3.10) — Use the [StarVLA environment](src/r2s2r/train/starvla/README.md).
- **Robot deployment** (Python 3.12) — Follow the [PiPER station setup](stations/piper_dual/setup.md) and [safety requirements](.github/SECURITY.md#safety-boundaries-for-real-robots) for supervised deployment with ROS 2 Jazzy.

</details>

### Assets and datasets

Choose from **1,218 simulation-ready objects** on [Hugging Face](https://huggingface.co/datasets/inspatio/R2S2R) or [ModelScope](https://www.modelscope.cn/datasets/InSpatio/R2S2R). [Install the dependencies](manifests/README.md#download-and-verify), then run **one** of the following examples.

**Hugging Face** (default)

```sh
r2s2r assets fetch
r2s2r assets verify
```

**ModelScope** (no SDK required)

```sh
r2s2r assets fetch --source ms
r2s2r assets verify
```

Both examples download the **32 paper objects** by default. To change the selection, add the same option to `fetch` and `verify`.

| Selection | Option |
|---|---|
| Individual objects | `--ids obj_000767 obj_000578` |
| Full catalog (1,218 objects, 7.2 GB installed) | `--subset all` |
| Training (22) or simulation OOD (10) | `--subset train` or `--subset ood` |

[Find IDs and choose a download directory](manifests/README.md#individual-objects) · [Run the PiPER expert in Isaac Sim](manifests/README.md#run-the-basket-expert-in-isaac-sim)

### Training and evaluation

- **π0.5** · Train, export and serve with [StarVLA](src/r2s2r/train/starvla/README.md), then evaluate in closed loop in [Isaac Sim](src/r2s2r/eval/README.md).
- **CaP** · [Run the PiPER controller in MuJoCo](examples/02_piper_workcell/code_policy_piper_retail/README.md#public-mujoco-example) with public objects, or [write your own controller](docs/code_policy/README.md).

The [bundled workcell](stations/piper_dual/README.md#simulation-workcell) models the two PiPER arms we used in our experiments. Geometry can vary slightly across PiPER models. Before deploying on hardware, [calibrate your station](skills/r2s2r-station-calibration/SKILL.md#workflow) using the URDF that matches your arms.

## Roadmap

### TODO

- [ ] Release the **INTACT** integration code.
- [ ] Add **Isaac Sim** support for **Code-as-Policy (CaP)**.
- [ ] Improve **rendering throughput in Isaac Sim** for all three cameras, especially when re-rendering saved trajectories under different lighting and materials.

### Research directions

These directions build on [Section 5.2 of the technical report](docs/InSpatio-R2S2R.pdf#page=14).

- [ ] **Learn from real-world failures.** Replay failed trials in the digital twin to identify modeling errors. For states missing from the training data, generate expert recovery trajectories in simulation. Test whether a **DAgger**-style loop improves recovery by retraining on these corrections.
- [ ] **Evaluate InSpatio-World as a generative renderer.** Test whether it can bring simulated camera images closer to real observations while keeping simulator states, actions and task labels fixed.
- [ ] **Explore more complex manipulation tasks.** Study cluttered scenes, coordinated two-arm manipulation and contact-rich tasks, and validate the approach on other robots.

## Citation

If you use InSpatio-R2S2R in your research, please cite the [technical report (PDF)](docs/InSpatio-R2S2R.pdf). See [`CITATION.cff`](CITATION.cff) for citation metadata.

> InSpatio Team. *InSpatio-R2S2R: An Open-Source Real-to-Sim-to-Real System for Learning Robot Manipulation from Simulation.* [arXiv:2612.21930](https://arxiv.org/abs/2612.21930), 2026.

## Contributors

<p>
  <a href="https://github.com/120L022218" title="@120L022218"><img src="https://avatars.githubusercontent.com/u/99888403?v=4&amp;s=128" width="64" height="64" alt="@120L022218"></a>
  <a href="https://github.com/Adamscc" title="@Adamscc"><img src="https://avatars.githubusercontent.com/u/141722080?v=4&amp;s=128" width="64" height="64" alt="@Adamscc"></a>
  <a href="https://github.com/AustinLCP" title="@AustinLCP"><img src="https://avatars.githubusercontent.com/u/129926979?v=4&amp;s=128" width="64" height="64" alt="@AustinLCP"></a>
  <a href="https://github.com/codenie" title="@codenie"><img src="https://avatars.githubusercontent.com/u/31645754?v=4&amp;s=128" width="64" height="64" alt="@codenie"></a>
  <a href="https://github.com/HelloAlgorithmBob" title="@HelloAlgorithmBob"><img src="https://avatars.githubusercontent.com/u/86902316?v=4&amp;s=128" width="64" height="64" alt="@HelloAlgorithmBob"></a>
  <a href="https://github.com/Lhy6900" title="@Lhy6900"><img src="https://avatars.githubusercontent.com/u/129961186?v=4&amp;s=128" width="64" height="64" alt="@Lhy6900"></a>
  <a href="https://github.com/liang-jinli" title="@liang-jinli"><img src="https://avatars.githubusercontent.com/u/59856043?v=4&amp;s=128" width="64" height="64" alt="@liang-jinli"></a>
  <a href="https://github.com/TianYinchen56" title="@TianYinchen56"><img src="https://avatars.githubusercontent.com/u/36985433?v=4&amp;s=128" width="64" height="64" alt="@TianYinchen56"></a>
  <a href="https://github.com/YFJack" title="@YFJack"><img src="https://avatars.githubusercontent.com/u/54875093?v=4&amp;s=128" width="64" height="64" alt="@YFJack"></a>
  <a href="https://github.com/YichengZ" title="@YichengZ"><img src="https://avatars.githubusercontent.com/u/113066612?v=4&amp;s=128" width="64" height="64" alt="@YichengZ"></a>
</p>

## Acknowledgments and license

This project uses [Isaac Sim / Isaac Lab](https://github.com/isaac-sim/IsaacLab), [MuJoCo](https://github.com/google-deepmind/mujoco), [LeRobot](https://github.com/huggingface/lerobot) and [StarVLA](https://github.com/starVLA/starVLA).

We thank Google DeepMind for its Robotics plugin and [MuJoCo skills](https://github.com/google-deepmind/mujoco/tree/bed4a44c3502bbe85d32f828c877d45714368d1a/doc/skills).

We also thank the EVA-Client and MMEngine teams for the station runtime and configuration foundations, ROS 2 for communication, Pinocchio and PyRoki for their kinematics tools, and AgileX for the PiPER platform. See the [third-party registry](THIRD_PARTY.md) and [attribution notices](NOTICE).

Our code is available under [Apache-2.0](LICENSE). For the [Blender inspection script](src/r2s2r/real2sim/assembly/reconstruction_studio.py), you may also choose [GPL-3.0-or-later](src/r2s2r/real2sim/assembly/LICENSE-GPL-3.0). The [1,218 public object packages](manifests/README.md#object-packages) are licensed under [CC BY 4.0](https://huggingface.co/datasets/inspatio/R2S2R/blob/main/objects/LICENSE).

[Release notes](CHANGELOG.md) · [Contributing](.github/CONTRIBUTING.md) · [Repository layout](skills/r2s2r-directory-conventions/SKILL.md#3-canonical-layout) · [Workflow guides](skills/README.md) · [Security](.github/SECURITY.md)
