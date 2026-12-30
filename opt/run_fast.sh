#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
source env.sh
# Resolve the checkpoint before selecting its engine.
if [[ "${MAGI2_QUANT:-}" == int8 ]]; then export MAGI2_QUANT=w8a8; fi
case "${1:-}" in
    --plan|--check|--preflight|--help|-h) ;;
    *) python prepare_quant.py --quant "${MAGI2_QUANT:-mxfp4}" ;;
esac
export MAGI2_RESIDENT_SR=0
source opt/a5_env.sh
case "${1:-}" in
    --check|--preflight) exec python opt/preflight.py --complete ;;
    --plan) shift; exec python opt/preflight.py --plan "$@" ;;
    -h|--help) exec python -m inference.pipeline.entry --help ;;
esac
if (( $# == 0 )); then
    set -- --prompt 'A red fox walks through fresh snow among pine trees.' --resolution 540p --fps 12.5 --seconds 2 --seed 42
fi
check_devices
python opt/prepare_weights.py
python opt/preflight.py --complete
exec python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
    --module inference.pipeline.entry --no-enhance --output "${MAGI2_SAMPLE_DIR:-$MAGI2_HOME/output}" "$@"
