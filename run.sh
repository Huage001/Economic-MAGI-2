#!/usr/bin/env bash
# Single-process-group generation. Choose the model before allocating GPUs.
set -eo pipefail
cd "$(dirname "$0")"
if (( $# == 0 )); then exec bash example.sh; fi
if [[ "${1:-}" == --quant ]]; then
    case "${2:-}" in
        bf16|int4|nvfp4|int8|w8a8) export MAGI2_QUANT="$2"; shift 2 ;;
        *) echo "Usage: bash run.sh --quant {bf16|int4|nvfp4|int8|w8a8} [--prepare|--check|--plan|--prompt ...]" >&2; exit 64 ;;
    esac
fi
exec bash opt/run_fast.sh "$@"
