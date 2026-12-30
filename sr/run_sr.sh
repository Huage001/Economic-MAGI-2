#!/usr/bin/env bash
# Run the two models in separate processes. No Hugging Face credentials needed at inference.
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
source env.sh
export LTX_BLOCK_SPARSE_A5="${LTX_BLOCK_SPARSE_A5:-1}"
export PYTHONPATH="$MAGI2_HOME/opt:$PYTHONPATH"
case "${1:-plan}" in
    post|map)
        # Keep MAGI's pinned diffusers/transformers first. Cold postprocessing
        # may obtain imageio-ffmpeg and other optional packages from sr/deps.
        site_dir=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
        export PYTHONPATH="$site_dir:$MAGI2_SR_DEPS:$PYTHONPATH"
        export FLASHVSR_ATTN="${FLASHVSR_ATTN:-bsa}"
        ;;
    resident-start|resident-status|resident-stop)
        source sr/ltx_env.sh
        export LTX_TEMPORAL_X2=1 LTX_BLOCK_SPARSE=1 LTX_BLOCK_KEEP=0.20
        export LTX_PARALLEL="${LTX_PARALLEL:-tp}"
        exec python sr/resident.py "$@"
        ;;
    prepare-fixed)
        shift
        source sr/ltx_env.sh
        exec python sr/fixed_sr.py "$@"
        ;;
    post-idle)
        shift
        exec python sr/post_idle.py "$@"
        ;;
    status)
        exec bash opt/serve_magi2.sh status
        ;;
    refine)
        source sr/ltx_env.sh
        # Keep the single-worker INT8 layout aligned with the 950 resident service.
        export LTX_INT8_NZ="${LTX_INT8_NZ:-0}"
        export LTX_TEMPORAL_X2="${LTX_TEMPORAL_X2:-1}"
        export LTX_BLOCK_SPARSE="${LTX_BLOCK_SPARSE:-1}"
        export LTX_BLOCK_KEEP="${LTX_BLOCK_KEEP:-0.20}"
        export LTX_CONTEXT_CACHE_DIR="${LTX_CONTEXT_CACHE_DIR:-$MAGI2_HOME/sr/context_cache}"
        ;;
esac
exec python sr/run_sr.py "$@"
