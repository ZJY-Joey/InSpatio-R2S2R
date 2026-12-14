#!/usr/bin/env bash
# One entry for a Piper ROS2 station session: teaching collection and policy runs.
#
#   bash stations/piper_dual/start_station_ros2.sh [--model=NAME] [--fps=N] [--check]
#
# --model=NAME  load src/r2s2r/deploy/runtime/configs/piper/models/NAME.py and self-check its inference server.
#               Without it, collection works and DEBUG has no policy.
# --fps=N       saved grid for this session instead of collection.storage.fps.
# --check       run every check and exit; nothing is started.
#
# Starts the CAN adapter, the camera publisher, a joint-trace recorder and the InSpatio
# console, each logging to <run dir>/<name>.log. Key lines from all of them
# ([DEVICE], [POLICY], faults, errors) are printed here and kept in station.log.
# Ctrl+C stops everything; the motors stay enabled. Nothing connects or moves
# until Device -> CONNECT.
#
# Station files (not in git):
# (the first and the last sit in src/r2s2r/hardware/piper/ros2/)
#   four_arm.local.yaml             write switches and tuning (extends four_arm.yaml)
#   src/r2s2r/deploy/runtime/configs/piper/station.local.py  data directory, tasks, saved rate
#   camera_bindings.local.yaml      station camera serials and rate/exposure (required on real hardware; template placeholders are rejected)
# Environment: PIPER_ROS2_VENV, INSPATIO_WEB_PORT (8090), PIPER_RUN_ROOT (/data/inspatio_ros2_runs),
#              ROS_DOMAIN_ID (169), INSPATIO_WEB_HOST (0.0.0.0; 127.0.0.1 for this machine only).
set -euo pipefail
ADAPTER_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
REPO_DIR="$(cd -- "$ADAPTER_DIR/../.." && pwd)"
PYTHON="${PIPER_ROS2_VENV:-$ADAPTER_DIR/.venv-ros2}/bin/python"
DRIVER_DIR="$REPO_DIR/src/r2s2r/hardware/piper/ros2"
SETTINGS="$DRIVER_DIR/four_arm.local.yaml"
BINDINGS="$DRIVER_DIR/camera_bindings.local.yaml"
[[ -f "$BINDINGS" ]] || BINDINGS="$DRIVER_DIR/camera_bindings.yaml"
PORT="${INSPATIO_WEB_PORT:-8090}"
RUN_DIR="${PIPER_RUN_ROOT:-/data/inspatio_ros2_runs}/$(date +%Y%m%d_%H%M%S)"

CHECK_ONLY=0 CHECK_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_ONLY=1 ;;
    --model=*) CHECK_ARGS+=(--model "${arg#--model=}") ;;
    --fps=*) CHECK_ARGS+=(--fps "${arg#--fps=}") ;;
    *) echo "usage: start_station_ros2.sh [--model=NAME] [--fps=N] [--check]" >&2; exit 2 ;;
  esac
done

fail() { echo "start_station_ros2: $*" >&2; exit 1; }

[[ -x "$PYTHON" ]] || fail "no Python at $PYTHON; run setup_ros2_env.sh --with-cameras"
[[ -f "$SETTINGS" ]] || fail "missing $SETTINGS (see stations/piper_dual/usage.md)"
# Two control stacks must never share the arms or the cameras.
if pgrep -af '(agilex_piper|robots\.piper|hardware\.piper)\.ros2\.(node|cameras)' >/dev/null; then
  pgrep -af '(agilex_piper|robots\.piper|hardware\.piper)\.ros2\.(node|cameras)' | cut -c1-160 >&2
  fail "a Piper ROS2 adapter or camera publisher is already running (listed above)"
fi
# An InSpatio console left over from an interrupted stop holds the port. The adapter is
# not running (checked above), so that console cannot move anything: clear it. The console is
# the module started below; its earlier module path covers one left by an older checkout.
# "|| true": no listener means grep finds nothing, which must not end the script.
HOLDER="$(ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2 || true)"
if [[ -n "$HOLDER" ]] && ps -o args= -p "$HOLDER" 2>/dev/null | grep -Eq 'r2s2r\.deploy\.(station\.run|runtime\.main)'; then
  echo "stopping a leftover InSpatio console (pid $HOLDER) that still holds port $PORT"
  kill -TERM "$HOLDER" 2>/dev/null; sleep 3; kill -KILL "$HOLDER" 2>/dev/null || true; sleep 1
fi
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then fail "port $PORT is in use; set INSPATIO_WEB_PORT"; fi

set +u
source /opt/ros/jazzy/setup.bash
set -u
cd "$REPO_DIR"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-169}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR:${PYTHONPATH:-}"

if ((CHECK_ONLY)); then
  CONFIG="$(mktemp --suffix=.py)"; trap 'rm -f "$CONFIG"' EXIT
else
  mkdir -p "$RUN_DIR"; CONFIG="$RUN_DIR/session_config.py"; CHECK_ARGS+=(--create-dirs)
fi
"$PYTHON" -m r2s2r.deploy.station.station_check "$CONFIG" \
  --settings "$SETTINGS" --bindings "$BINDINGS" "${CHECK_ARGS[@]}" \
  || fail "checks failed (reason above)"
if ((CHECK_ONLY)); then echo "checks passed; nothing was started"; exit 0; fi

NAMES=() PIDS=()
start() {  # name, command...
  local name="$1"; shift
  "$@" > "$RUN_DIR/$name.log" 2>&1 &
  NAMES+=("$name"); PIDS+=("$!")
}
key_lines() {  # Lines worth reading from every process, prefixed with its name.
  # A plain read loop: mawk (Ubuntu's awk) buffers piped input and would print nothing.
  local name="" line
  local keep='\[DEVICE\]|\[POLICY\]|\[CMD\]|ERROR|Error|WARN|Traceback|fault|COLOR|READY|exited'
  tail -n +1 -F "$RUN_DIR/adapter.log" "$RUN_DIR/cameras.log" "$RUN_DIR/inspatio.log" 2>/dev/null |
    while IFS= read -r line; do
      if [[ "$line" == "==> "*" <==" ]]; then  # tail names the file that follows
        name="${line##*/}"; name="${name%.log <==}"
      elif [[ "$line" =~ $keep ]]; then
        printf '[%s] %s\n' "$name" "$line"
      fi
    done
}
TAIL_PID=
stop_all() {
  # Ignore further Ctrl+C: an interrupted cleanup used to leave InSpatio holding the port.
  trap - EXIT; trap '' INT TERM
  # "|| true": a tail that is already gone must not end the clean-up before the adapter stops.
  [[ -n "$TAIL_PID" ]] && kill "$TAIL_PID" 2>/dev/null || true
  echo "stopping: ${NAMES[*]} (up to 10 s each; no need to press Ctrl+C again)"
  # Newest first: InSpatio stops asking the adapter before the adapter stops. SIGTERM
  # makes the adapter stop following and hold; it never disables the motors.
  local i waited
  for ((i=${#PIDS[@]}-1; i>=0; i--)); do
    pkill -TERM -P "${PIDS[i]}" 2>/dev/null || true  # pipeline children of key_lines
    kill -TERM "${PIDS[i]}" 2>/dev/null || true
    for ((waited=0; waited<40; waited++)); do
      kill -0 "${PIDS[i]}" 2>/dev/null || break
      sleep 0.25
    done
    if kill -0 "${PIDS[i]}" 2>/dev/null; then
      echo "${NAMES[i]} did not stop within 10 s; killing it" >&2
      kill -KILL "${PIDS[i]}" 2>/dev/null || true
    fi
    wait "${PIDS[i]}" 2>/dev/null || true
  done
  echo "logs: $RUN_DIR"
}
trap stop_all EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start adapter "$PYTHON" -m r2s2r.hardware.piper.ros2.node \
  --backend socketcan --allow-hardware-connection --settings "$SETTINGS"
start cameras "$PYTHON" -m r2s2r.hardware.piper.ros2.cameras "$RUN_DIR/cameras" \
  --bindings "$BINDINGS"
start station key_lines
echo "waiting for the cameras (up to 60 s) ..."
for ((attempt=0; attempt<240; attempt++)); do
  grep -qx 'READY ALL' "$RUN_DIR/cameras.log" && break
  kill -0 "${PIDS[1]}" 2>/dev/null || break
  sleep 0.25
done
grep -qx 'READY ALL' "$RUN_DIR/cameras.log" || { tail -15 "$RUN_DIR/cameras.log" >&2; fail "cameras did not become ready"; }
# Joint trace: what InSpatio commanded, what the adapter accepted and what the arms measured.
start joints ros2 bag record --output "$RUN_DIR/joints" --topics /inspatio/piper/status \
  /inspatio/piper/left_follower/state /inspatio/piper/right_follower/state \
  /inspatio/piper/left_follower/collection_target /inspatio/piper/right_follower/collection_target \
  /inspatio/piper/left_follower/command /inspatio/piper/right_follower/command \
  /inspatio/piper/left_follower/forwarded_target /inspatio/piper/right_follower/forwarded_target
start inspatio "$PYTHON" -m r2s2r.deploy.station.run --config "$CONFIG" --web-port "$PORT" \
  --web-host "${INSPATIO_WEB_HOST:-0.0.0.0}"

echo "console: http://127.0.0.1:$PORT/   run dir: $RUN_DIR"
echo "full logs: {adapter,cameras,inspatio}.log   key lines: station.log   Ctrl+C stops everything"
tail -n +1 -F "$RUN_DIR/station.log" &
TAIL_PID=$!
while true; do
  for i in "${!PIDS[@]}"; do
    if ! kill -0 "${PIDS[i]}" 2>/dev/null; then
      echo "--- ${NAMES[i]} exited; last lines of ${NAMES[i]}.log" >&2
      tail -20 "$RUN_DIR/${NAMES[i]}.log" >&2
      exit 1
    fi
  done
  sleep 1
done
