#!/usr/bin/env bash
# The manager exports all runtime settings and keeps the same PID across exec.
set -eo pipefail
cd "$(dirname "$0")/.."
source devices.sh
python opt/prepare_weights.py
python opt/preflight.py --complete
# A long download or conversion can outlive another user's scheduling window.
if [[ -z "${MAGI2_LOCK_DIR:-}" ]]; then check_devices; fi
exec python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
    --module inference.server.api_server --host "$MAGI2_API_HOST" --port "$MAGI2_API_PORT" \
    --output-dir "$MAGI2_API_OUT"
