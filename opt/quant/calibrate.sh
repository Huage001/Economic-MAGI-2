#!/usr/bin/env bash
# Example: MAGI2_DEVICES=0,1,2,3 bash opt/quant/calibrate.sh --steps 0,5,10,15
set -eo pipefail
umask 077
cd "$(dirname "$0")/../.."
source env.sh
export MAGI2_QUANT=w8a8 MAGI2_W8A8=1 MAGI2_PREFETCH=1 MAGI2_W8A8_NZ=0
export MAGI2_W8A8_CACHE="${MAGI2_W8A8_CACHE:-}"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    exec python -m quant.collect_calib_amax --help
fi
source devices.sh
exec python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
    --module quant.collect_calib_amax "$@"
