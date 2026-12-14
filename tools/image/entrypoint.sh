#!/usr/bin/env bash
# Activate the ROS 2 Jazzy station environment for both commands and interactive shells.
set -e
# shellcheck source=/dev/null
source /opt/venvs/station/r2s2r-role.sh
exec "$@"
