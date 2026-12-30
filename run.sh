#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
if (( $# == 0 )); then exec bash example.sh; fi
if [[ "${1:-}" == --quant ]]; then
    [[ -n "${2:-}" ]] || { echo 'Expected --quant mxfp4|int8|w8a8|bf16.' >&2; exit 64; }
    export MAGI2_QUANT="$2"
    shift 2
fi
exec bash opt/run_fast.sh "$@"
