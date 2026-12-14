#!/usr/bin/env bash
# Run a script or module of this repository with Isaac Lab's Python. Run it where Isaac Lab is
# installed (for example the isaac-lab container), from anywhere:
#   tools/collect/isaac.sh tools/collect/export_kinematics.py
#   tools/collect/isaac.sh -m r2s2r.cli.collect physics --run runs/demo
# ISAACLAB_SH may point to another isaaclab.sh; the default is its place in NVIDIA's image.
# Set OMNI_KIT_ACCEPT_EULA in the calling shell only after reviewing and accepting NVIDIA's terms.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)  # the repository root
LAB=${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}
if [[ ! -x $LAB ]]; then
    echo "Isaac Lab launcher not found: $LAB. Run this inside Isaac Lab, or set ISAACLAB_SH." >&2
    exit 1
fi
# The Python runtime and the container entrypoint have separate license settings.
case ${OMNI_KIT_ACCEPT_EULA:-} in
    [Yy][Ee][Ss]|[Yy]|1) ;;
    *)
        echo "Review the NVIDIA Omniverse license before launching Isaac Sim." >&2
        echo "Set OMNI_KIT_ACCEPT_EULA=YES only if you accept it. See docs/collect/getting_started.md." >&2
        exit 2
        ;;
esac
# src/ holds the r2s2r package; the root makes tools.collect importable; .local-deps/ holds packages
# installed next to Isaac Lab's own.
REPO_PYTHONPATH="$ROOT/src:$ROOT:$ROOT/.local-deps"
# The asset root (it holds assets/asset_manifest.json), where tools/collect/fetch_assets.py puts
# the asset data. Unset, r2s2r.simulators.isaac.assets.registry uses ~/.cache/r2s2r/collect2-assets.
export R2S2R_ASSET_ROOT="${R2S2R_ASSET_ROOT:-$HOME/.cache/r2s2r/collect2-assets}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# Kit forks for its telemetry process; keep OpenBLAS from reaping worker threads in atfork.
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
cd "$ROOT"
# Some native launchers clear PYTHONPATH to isolate their role. Reapply the checkout path after
# entering that role, then run the requested arguments with the same (possibly venv) interpreter.
exec "$LAB" -p -c '
import os, sys

paths = (sys.argv[1], os.environ.get("PYTHONPATH"))
os.environ["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
os.execv(sys.executable, [sys.executable, *sys.argv[2:]])
' "$REPO_PYTHONPATH" "$@"
