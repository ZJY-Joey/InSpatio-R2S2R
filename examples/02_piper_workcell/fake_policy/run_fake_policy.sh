#!/usr/bin/env bash
# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
set -euo pipefail

cd "$(dirname "$0")/../../.."
if [[ -z ${VIRTUAL_ENV:-} && -f .venv/bin/activate ]]; then
  source .venv/bin/activate
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

python examples/02_piper_workcell/fake_policy/fake_policy_server.py \
  --host "${POLICY_HOST:-127.0.0.1}" \
  --port "${POLICY_PORT:-9000}" \
  --chunk-size "${CHUNK_SIZE:-50}" \
  "$@"
