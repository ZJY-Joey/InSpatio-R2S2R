#!/usr/bin/env bash
# Isolated Jazzy Python 3.12 environment. Installs software only; opens no devices.
#
#   bash stations/piper_dual/setup_ros2_env.sh [--with-cameras]
#
# Installs this repository with the station extras at the versions verified on the reference
# station (requirements/station.txt). PIPER_ROS2_VENV chooses where the environment goes
# (default: .venv-ros2 next to this script, which may be a symlink to another disk).
set -euo pipefail
PIPER_ADAPTER_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
PIPER_REPO_DIR="$(cd -- "$PIPER_ADAPTER_DIR/../.." && pwd)"
PIPER_ROS2_VENV="${PIPER_ROS2_VENV:-$PIPER_ADAPTER_DIR/.venv-ros2}"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --with-cameras ) ]]; then
  echo 'Usage: setup_ros2_env.sh [--with-cameras]' >&2; exit 2
fi
[[ -f /opt/ros/jazzy/setup.bash ]] || { echo 'ROS2 Jazzy is required' >&2; exit 1; }
command -v uv >/dev/null || { echo 'uv is required on PATH' >&2; exit 1; }
[[ -x /usr/bin/python3 ]] || exit 1
/usr/bin/python3 -c 'import sys; assert sys.version_info[:2] == (3, 12)'
if [[ ! -x "$PIPER_ROS2_VENV/bin/python" ]]; then
  uv venv --python /usr/bin/python3 --system-site-packages "$PIPER_ROS2_VENV"
fi
"$PIPER_ROS2_VENV/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12)'
# The piper extra holds the arm SDK, python-can and the RealSense package; the cameras' package
# is installed only with --with-cameras.
mapfile -t PIPER_ROS2_REQUIREMENTS < <(/usr/bin/python3 - "$PIPER_REPO_DIR/pyproject.toml" "${1:-}" <<'PY'
import sys, tomllib
with open(sys.argv[1], 'rb') as stream:
    piper = tomllib.load(stream)['project']['optional-dependencies']['piper']
cameras = sys.argv[2] == '--with-cameras'
print('\n'.join(spec for spec in piper if cameras or not spec.startswith('pyrealsense2')))
PY
)
uv pip install --python "$PIPER_ROS2_VENV/bin/python" -c "$PIPER_REPO_DIR/requirements/station.txt" \
  -e "$PIPER_REPO_DIR[runtime]" "${PIPER_ROS2_REQUIREMENTS[@]}"
# ROS setup scripts may inspect unset shell variables.
set +u
source /opt/ros/jazzy/setup.bash
set -u
"$PIPER_ROS2_VENV/bin/python" -c 'import rclpy, piper_sdk; print("Jazzy/Python3.12/SDK imports OK")'
# Nothing the station loads may be built against numpy 1.x (stations/piper_dual/setup.md).
"$PIPER_ROS2_VENV/bin/python" -c 'from r2s2r.deploy.station.station_check import check_numpy_abi; print(check_numpy_abi())'
if [[ ${1:-} == --with-cameras ]]; then
  "$PIPER_ROS2_VENV/bin/python" -c 'import pyrealsense2; print("RealSense import OK")'
fi
echo "Ready: $PIPER_ROS2_VENV (no hardware nodes started)"
