# ROS 2 Jazzy station image

## Purpose

The optional `station` image runs the PiPER station on ROS 2 Jazzy, Ubuntu 24.04 and Python
3.12. It can supply Jazzy on a Linux host such as an Ubuntu 22.04 control PC. The image installs
the `runtime` and `piper` extras, and its build checks for the absence of torch.
For native uv installation and the machine roles, see the [project README](../../README.md).

### Image contents

The station image installs `python-can` and `imageio-ffmpeg`. The latter's platform wheels
can include an FFmpeg executable with a different license from the Python wrapper. Before
redistributing an image, check its installed versions and binaries against the
[component list](../../THIRD_PARTY.md) and [FFmpeg licensing notes](https://ffmpeg.org/legal.html).
Selecting a different executable with `IMAGEIO_FFMPEG_EXE` leaves the wheel's files in the image.

### Build and check the station

Export a build context from a clean checkout. The export copies the working-tree contents of
tracked files, including local edits, and refuses unresolved Git LFS pointers. It omits untracked
files, so add new source files to Git before exporting. Keep recorded episodes outside the
checkout and mount the dataset at runtime for [offline replay](../../docs/deploy/README.md#offline-replay).
The build helper passes
`--target station` and appends `-dirty` to the revision tag for changes to tracked files.

```sh
context=$(mktemp -d)/station
tools/image/build.sh export "$context"
tools/image/build.sh build "$context" station
tag="r2s2r:station-$(git rev-parse --short=7 HEAD)"
docker run --rm --network none --shm-size 1g "$tag" r2s2r-selftest
```

The self-test uses the simulated PiPER backend and checks the ROS message ABI on NumPy 2.
For hardware setup, follow the [station guide](../../stations/piper_dual/setup.md).
Install the station’s local configuration and bind the required CAN interfaces, cameras
and data volumes when running on the control PC.

### Native Isaac Sim host

Install Isaac Lab and Isaac Sim following the [NVIDIA installation guide](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html).
The collection reference uses Isaac Sim 6.2 and Isaac Lab 3.0 on Python 3.12. Activate that
environment, install the collection dependencies and attach this checkout with
`uv pip install --no-deps -e .`. See the [collection guide](../../docs/collect/getting_started.md).

For a workstation using the reference versions on Ubuntu 24.04, the native role recipe is
available below. Review the [NVIDIA Omniverse license](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/NVIDIA_Omniverse_License_Agreement.html)
first. Only if you accept it, set these variables in the calling shell.

- `export ACCEPT_NVIDIA_OMNIVERSE_EULA=yes` confirms the native role installation.
- `export OMNI_KIT_ACCEPT_EULA=YES` confirms use of the [Isaac Sim Python runtime](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html)
  for `tools/collect/isaac.sh` and for `finish`, `probe` and `selftest` when they include the
  `isaacsim` role. These commands run without an
  interactive license prompt. The NVIDIA container's `ACCEPT_EULA` is a separate setting.

```sh
export R2S2R_IMAGE_DIR="$PWD/.cache/isaacsim-host"
export R2S2R_VENVS="$R2S2R_IMAGE_DIR/venvs"
python3 tools/image/roles.py install isaacsim
python3 tools/image/roles.py finish
"$R2S2R_IMAGE_DIR/bin/r2s2r-selftest" --strict --out "$R2S2R_IMAGE_DIR/check"
```

The host recipe writes an `isaaclab.sh` launcher and sets `ISAACLAB_SH` when selecting the
`isaacsim` environment with `r2s2r-env`. Newly generated activation scripts do not store
license acceptance. If you reuse an older environment, check its `r2s2r-role.sh` for saved
acceptance flags before use. The separate native `real2sim` role provides world
assembly and calibration. StarVLA uses its [upstream environment](https://github.com/starVLA/starVLA)
and the [project’s training integration](../../src/r2s2r/train/starvla/README.md).

## Put here

- `Dockerfile`, `build.sh` and `entrypoint.sh` build and activate the station image.
- `roles.toml` specifies the station and native reference roles. `roles.py` installs them,
  writes editable entry points and probes the resulting environments.
- `isaacsim-overrides.txt` pins dependency overrides for the native simulation host.

## Do not put here

Keep station-local configuration, weights and collected data on the host. Record shared
dependency choices in [pyproject.toml](../../pyproject.toml) and [requirements](../../requirements/README.md).

## Rules

- Keep the ROS and uv base images pinned by digest. Verify digest changes with a station self-test.
- Build the image from the exported context. Supply package-index and proxy settings at build time.
- The station role uses ROS 2 and runs without torch. Isaac Sim is installed on its licensed host.
- Generate role locks only from a verified environment.

## Imports

`roles.py` uses the standard library, with tomli on Python 3.10.

## Status

The station image is an optional packaging path. Native station, StarVLA and simulation
verification are independent of an image build.
