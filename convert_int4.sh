#!/usr/bin/env bash
# Optional CPU conversion from full BF16 weights, with resumable shard writes.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
source env.sh
export MAGI2_QUANT=int4
source opt/int4_env.sh
export MAGI2_RR_DIR="$(realpath -m "$MAGI2_RR_DIR")"
if [[ -e "$MAGI2_RR_DIR/magi2_int4.json" ]]; then
    echo "Existing INT4 weights at $MAGI2_RR_DIR. Checking without conversion."
    exec python -m ascend_rr.check
fi
exec bash tools/redroman/convert.sh
