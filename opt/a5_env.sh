# Common defaults for the one-shot CLI and persistent Ascend 950 service.
source devices.sh
export MAGI2_QUANT="${MAGI2_QUANT:-mxfp4}"
case "$MAGI2_QUANT" in
    mxfp4) export MAGI2_RUST_MXFP4="${MAGI2_RUST_MXFP4:-1}" ;;
    w8a8|int8) export MAGI2_QUANT=w8a8 MAGI2_RUST_MXFP4=0 ;;
    bf16) export MAGI2_RUST_MXFP4=0 MAGI2_FAST_ROUTE=0 ;;
    *) echo "Choose MAGI2_QUANT=bf16, mxfp4 or int8 (w8a8)." >&2; return 64 ;;
esac
export MAGI2_PARTIAL_LAYERS=off
export MAGI2_EXPERT_RESIDENT_LAYOUT="${MAGI2_EXPERT_RESIDENT_LAYOUT:-interleave}"
export MAGI2_EXPERT_RESIDENT_GIB="${MAGI2_EXPERT_RESIDENT_GIB:-auto}"
export MAGI2_PIN_EXPERTS="${MAGI2_PIN_EXPERTS:-auto}"
export MAGI2_PREFETCH_SLOTS="${MAGI2_PREFETCH_SLOTS:-3}"
export MAGI2_PREFETCH="${MAGI2_PREFETCH:-1}"
export MAGI2_MOE_FUSED_QUANT="${MAGI2_MOE_FUSED_QUANT:-1}"
export MAGI2_GMM_MAX_GROUPS="${MAGI2_GMM_MAX_GROUPS:-256}"
export MAGI2_MOE_ROUTE="${MAGI2_MOE_ROUTE:-auto}"
export MAGI2_MOE_RESIDENT_NZ="${MAGI2_MOE_RESIDENT_NZ:-0}"
export MAGI2_HBM_RESERVE_GIB="${MAGI2_HBM_RESERVE_GIB:-15.5}"
export MAGI2_EAGER_EXPERT_POOL="${MAGI2_EAGER_EXPERT_POOL:-1}"
export MAGI2_W8A8=1
export MAGI2_ATTN="${MAGI2_ATTN:-auto}"
export MAGI2_ATTN_SP="${MAGI2_ATTN_SP:-kv}"
export MAGI2_SPARSE_ASCENDC="${MAGI2_SPARSE_ASCENDC:-1}"
export MAGI2_SPARK_FANOUT="${MAGI2_SPARK_FANOUT:-4}"
export MAGI2_SPARK_NPU_SQRT="${MAGI2_SPARK_NPU_SQRT:-1}"
export MAGI2_SPARK_TREE_GRAPH="${MAGI2_SPARK_TREE_GRAPH:-0}"
export MAGI2_SPARK_GQA_SHARED_KV="${MAGI2_SPARK_GQA_SHARED_KV:-1}"
export MAGI2_SPARK_KEEP="${MAGI2_SPARK_KEEP:-0.10}"
export MAGI2_BLOCK_KEEP="${MAGI2_BLOCK_KEEP:-0.10}"
export MAGI2_NATIVE_SINK="${MAGI2_NATIVE_SINK:-1}"
export MAGI2_TEACACHE_THRESHOLD="${MAGI2_TEACACHE_THRESHOLD:-0.25}"
export MAGI2_TEACACHE_MAX_SKIP="${MAGI2_TEACACHE_MAX_SKIP:-1}"
export MAGI2_W8A8_DENSE="${MAGI2_W8A8_DENSE:-1}"
export MAGI2_W8A8_NZ="${MAGI2_W8A8_NZ:-0}"
export MAGI2_MXFP4_DUAL_STREAM="${MAGI2_MXFP4_DUAL_STREAM:-1}"
export MAGI2_SPARSE_950_16BIT="${MAGI2_SPARSE_950_16BIT:-1}"
export MAGI2_FAST_ROUTE="${MAGI2_FAST_ROUTE:-1}"
export MAGI2_FAST_ATTN_GATE="${MAGI2_FAST_ATTN_GATE:-1}"
export MAGI2_SPARK_CAP_MIB="${MAGI2_SPARK_CAP_MIB:-512}"
export MAGI2_BF16_RMSNORM="${MAGI2_BF16_RMSNORM:-1}"
export MAGI2_MHC_PROJ_BF16="${MAGI2_MHC_PROJ_BF16:-1}"
export MAGI2_MHC_MIX_ASCENDC="${MAGI2_MHC_MIX_ASCENDC:-1}"
export MAGI2_ROPE="${MAGI2_ROPE:-native}"
export MAGI2_PARALLEL="${MAGI2_PARALLEL:-overlap}"
export MAGI2_MOE_CHUNK="${MAGI2_MOE_CHUNK:-auto}"
export MAGI2_ASCEND_FUSIONS="${MAGI2_ASCEND_FUSIONS:-1}"
export MAGI2_MHC="${MAGI2_MHC:-auto}"
export MAGI2_OFFLOAD_NON_DIT="${MAGI2_OFFLOAD_NON_DIT:-1}"
export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-pp_w8a8}"
export MAGI2_TEXT_CACHE_SIZE="${MAGI2_TEXT_CACHE_SIZE:-64}"
export MAGI2_AUDIO_DEVICE="${MAGI2_AUDIO_DEVICE:-npu}"
export MAGI2_PARALLEL_VAE="${MAGI2_PARALLEL_VAE:-1}"
export MAGI2_VAE_720P_STEP="${MAGI2_VAE_720P_STEP:-2}"
export MAGI2_FFMPEG_PRESET="${MAGI2_FFMPEG_PRESET:-fast}"
export MAGI2_WARMUP="${MAGI2_WARMUP:-0}"
if [[ "$MAGI2_QUANT" == bf16 ]]; then source opt/bf16_env.sh; fi
if [[ "$MAGI2_RUST_MXFP4" == 1 ]]; then
    # Rust issues ACL work directly on torch's stream.
    export TASK_QUEUE_ENABLE=0
fi
export LTX_TRANSFORMER="${LTX_TRANSFORMER:-$LTX_ROOT/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors}"
if [[ -z "${MAGI2_RESIDENT_SR:-}" ]]; then
    if [[ -f "$LTX_TRANSFORMER" ]]; then MAGI2_RESIDENT_SR=1; else MAGI2_RESIDENT_SR=0; fi
fi
export MAGI2_RESIDENT_SR
case "$NPROC" in
    # chunk size, restore floor, load reserve with/without resident LTX (GiB)
    8) chunk=39000; floor=15.5; reserve=12; solo=12 ;;
    4) chunk=24576; floor=12.5; reserve=12; solo=18 ;;
    2) chunk=24576; floor=14; reserve=16; solo=24 ;;
    1) chunk=20480; floor=15; reserve=16; solo=32 ;;
esac
export MAGI2_RUST_MXFP4_CHUNK="${MAGI2_RUST_MXFP4_CHUNK:-$chunk}"
export MAGI2_RESTORE_FLOOR_GIB="${MAGI2_RESTORE_FLOOR_GIB:-$floor}"
if [[ "$MAGI2_RESIDENT_SR" == 1 ]]; then
    if [[ "$MAGI2_PIN_EXPERTS" == auto ]]; then export MAGI2_PIN_EXPERTS=all; fi
    source sr/ltx_env.sh
    # Keep the base interpreter's Transformers ahead of optional SR packages.
    PY_SITE="$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
    export PYTHONPATH="$PY_SITE:$PYTHONPATH"
    export LTX_PARALLEL=tp LTX_TEMPORAL_X2=1 LTX_BLOCK_SPARSE=1 LTX_BLOCK_KEEP=0.20
    export LTX_BLOCK_SPARSE_A5="${LTX_BLOCK_SPARSE_A5:-1}"
    export LTX_CONTEXT_CACHE_DIR="${LTX_CONTEXT_CACHE_DIR:-$MAGI2_HOME/sr/context_cache}"
    export LTX_INT8_NZ="${LTX_INT8_NZ:-0}" LTX_TP_PREFETCH="${LTX_TP_PREFETCH:-0}"
    export LTX_TP_ROW="${LTX_TP_ROW:-reduce}" LTX_TP_NORM="${LTX_TP_NORM:-reduce}"
    export MAGI2_SR_OVERLAP="${MAGI2_SR_OVERLAP:-1}"
elif [[ "$MAGI2_RESIDENT_SR" == 0 ]]; then
    reserve=$solo
else
    echo 'MAGI2_RESIDENT_SR must be 0 or 1' >&2
    return 64
fi
export MAGI2_RUST_LOAD_RESERVE_GIB="${MAGI2_RUST_LOAD_RESERVE_GIB:-$reserve}"
unset chunk floor reserve solo
