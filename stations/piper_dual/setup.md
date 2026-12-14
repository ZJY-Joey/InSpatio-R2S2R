# PiPER station: software setup

How to install the station software on the station PC. Operating the station is described in [`usage.md`](usage.md).

Before connecting hardware, read the [robot safety requirements](../../.github/SECURITY.md#safety-boundaries-for-real-robots). Each station needs its own device bindings, calibration and supervised acceptance.

Requirements: Ubuntu 24.04, ROS 2 Jazzy, the system Python 3.12 and [uv](https://github.com/astral-sh/uv). Run every command from the repository root.

## 1. Create the environment

```sh
bash stations/piper_dual/setup_ros2_env.sh --with-cameras
```

The script creates `stations/piper_dual/.venv-ros2` with access to the system ROS packages, installs this repository with the `runtime` and `piper` extras at the versions in [`requirements/station.txt`](../../requirements/station.txt), and checks that ROS, the arm SDK and the camera package import. It opens no device and starts nothing. It can be run again at any time.

It also checks that no compiled module the station loads is built against numpy 1.x (the same check `start_station_ros2.sh` runs before every start): ROS 2 Jazzy's binary packages are built with Ubuntu 24.04's numpy 1.26, but the parts the station uses (rclpy and the message packages) do not call numpy's C API and also run with numpy 2. `cv_bridge` does call it and is not used: images are decoded with numpy (`r2s2r.deploy.runtime.transport.ros2`). Under numpy 2 such a module stops the script; under numpy 1.x it is a warning.

The environment takes about 1.3 GB. To keep it on another disk, create it there and link it:

```sh
PIPER_ROS2_VENV=/data/<dir>/venv-ros2 bash stations/piper_dual/setup_ros2_env.sh --with-cameras
ln -s /data/<dir>/venv-ros2 stations/piper_dual/.venv-ros2
```

Set `UV_CACHE_DIR` to a directory on the same disk if the home disk is short of space.

### When the station cannot reach GitHub

Two dependencies, `jaxls` and `pyroki`, have no PyPI release and are installed from GitHub at the commits pinned in `pyproject.toml`. If the station has no stable connection to GitHub, fetch those commits on a machine that has one and copy them over:

```sh
# On a machine with access to GitHub; <commit> is the hash pinned in pyproject.toml
for dep in brentyi/jaxls chungmin99/pyroki; do
  name=${dep#*/}
  git init --bare "$name.git"
  git --git-dir="$name.git" fetch "https://github.com/$dep.git" <commit>
  git --git-dir="$name.git" update-ref refs/heads/pinned <commit>
done
rsync -a jaxls.git pyroki.git <station>:/data/<dir>/gitdeps/
```

Then, on the station, tell git to use the copies for this one command:

```sh
export GIT_CONFIG_COUNT=2
export GIT_CONFIG_KEY_0=url./data/<dir>/gitdeps/jaxls.git.insteadOf
export GIT_CONFIG_VALUE_0=https://github.com/brentyi/jaxls.git
export GIT_CONFIG_KEY_1=url./data/<dir>/gitdeps/pyroki.git.insteadOf
export GIT_CONFIG_VALUE_1=https://github.com/chungmin99/pyroki.git
bash stations/piper_dual/setup_ros2_env.sh --with-cameras
```

The installed commits are the pinned ones either way; only where they are fetched from changes.

## 2. Install the robot descriptions and optional meshes

Our model describes the PiPER arms on our experimental station. For your own hardware,
check the link frames and gripper mount against your model’s URDF before you
[calibrate the station](../../skills/r2s2r-station-calibration/SKILL.md#workflow).
Keep the vendor URDF unchanged and record any station-specific adjustments in a separate file.

The installer below checks the exact reference files. Its source directory
must contain the three `.urdf` entries in [the reference manifest](../../manifests/reference_assets.sha256)
at their repository-relative paths, including the leading `src/`. The `robots` group includes
both PiPER descriptions and the UR5e description. From the checkout root, run

```sh
python tools/reference_assets.py install --source /path/to/reference-root --group robots
python tools/reference_assets.py check --group robots
```

The installer checks SHA-256 before copying missing files and refuses to overwrite a different
version. Verify the checkout that the station actually imports. Keep these files local.
PiPER forward and inverse kinematics need `piper_description.urdf`. The console uses
`piper_visual.urdf` only for the 3D preview. The gripper frames differ by 4.5 mm.

To enable the 3D view, put the ten `.STL` files named by `piper_visual.urdf` in

```text
src/r2s2r/deploy/robots/models/zoo/agilex_piper/assets/piper_description/meshes/
```

The installer handles URDFs only. Obtain the meshes separately from the `meshes/` folder
of AgileX's `piper_description` package at the `piper_ros` revision in the
[model README](../../src/r2s2r/deploy/robots/models/zoo/agilex_piper/README.md).
Git ignores the mesh directory. Without those meshes the preview stays empty.

## 3. Write the station files

These files hold what differs from one station to the next. Git ignores them.

| File | Holds |
|---|---|
| `src/r2s2r/hardware/piper/ros2/four_arm.local.yaml` | Required on a real station: CAN adapter serials (`adapters`), hardware write switches, follow and policy speed limits, gripper opening. First line: `extends: four_arm.yaml` |
| `src/r2s2r/deploy/runtime/configs/piper/station.local.py` | Data directory, saved rate, collection tasks |
| `src/r2s2r/hardware/piper/ros2/camera_bindings.local.yaml` | Required on a real station: copy `camera_bindings.yaml` and replace the placeholder RealSense serial numbers with your station's cameras (the publisher rejects placeholders); also sets camera rate and exposure |
| `src/r2s2r/deploy/runtime/configs/piper/models/<name>.local.py` | Optional: model files that should not be committed |

The start script refuses to start without `four_arm.local.yaml`. Hardware writes are off until that file switches them on.

## 4. Check before the first start

```sh
bash stations/piper_dual/start_station_ros2.sh --check
bash stations/piper_dual/start_station_ros2.sh --check --model=<name>   # also asks the policy server once
```

`--check` runs every start-up check and exits: nothing is started, nothing connects to the arms. It ends with `checks passed; nothing was started`, or with one line that says what is wrong.

## Notes

- Only one control stack may own the arms and the cameras. The start script refuses to start while another driver or camera publisher is running.
- The console is served on port 8090 (`INSPATIO_WEB_PORT`). Set `PIPER_RUN_ROOT` to choose where to store logs. The launcher prints the timestamped directory for each session as `run dir`.
- The versions in `requirements/station.txt` are the ones verified on the reference station. Change them only together with a new verification on the robot.
