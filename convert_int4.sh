#!/usr/bin/env bash
# Prepare RedRoman G64 weights independently of the inference service.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
source env.sh
export MAGI2_QUANT=int4
usage() {
    echo 'Usage: bash convert_int4.sh [--download | --calibrated]'
    echo '  --download     Fetch INT4-G64 into MAGI2_RR_DIR (override via MAGI2_INT4_URL)'
    echo '  --calibrated   Convert MAGI2_BF16_DIR using RR_CALIBRATION per-expert maxima'
    echo '  no arguments   Legacy direct conversion into ckpt/int4 or MAGI2_RR_DIR'
}
if (( $# > 1 )); then usage >&2; exit 64; fi
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --download)
        export MAGI2_DOWNLOAD_WORKERS="${MAGI2_DOWNLOAD_WORKERS:-${RR_DOWNLOAD_WORKERS:-16}}"
        exec python -B -u prepare_quant.py --quant int4 --source download
        ;;
    --calibrated)
        export MAGI2_RR_DIR="${MAGI2_RR_DIR:-$MAGI2_CKPT_ROOT/int4-g64}"
        export RR_CALIBRATION="${RR_CALIBRATION:-$MAGI2_HOME/output/magi2_redroman_calib_amax.safetensors}"
        ;;
    "") export MAGI2_RR_DIR="${MAGI2_RR_DIR:-$MAGI2_CKPT_ROOT/int4}" ;;
    *) usage >&2; exit 64 ;;
esac
export MAGI2_RR_DIR="$(realpath -m "$MAGI2_RR_DIR")"
export MAGI2_BF16_DIR="$(realpath -m "${MAGI2_BF16_DIR:-$MAGI2_CKPT_ROOT/base}")"
if [[ -n "${RR_CALIBRATION:-}" ]]; then
    if [[ ! -f "$RR_CALIBRATION" ]]; then
        echo "Missing RR_CALIBRATION=$RR_CALIBRATION. First run bash opt/quant/calibrate.sh." >&2
        exit 66
    fi
    export RR_CALIBRATION="$(realpath "$RR_CALIBRATION")"
elif [[ -e "$MAGI2_RR_DIR/magi2_int4.json" ]]; then
    echo "Existing INT4 weights at $MAGI2_RR_DIR. Checking without conversion."
    source opt/int4_env.sh
    exec python -m ascend_rr.check
fi
exec bash tools/redroman/convert.sh
