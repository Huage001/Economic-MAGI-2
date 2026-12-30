# Sourced by both entry points, before the W8A8-specific defaults.
case "${MAGI2_QUANT:-}" in
    ""|bf16) return 0 ;;
    w8a8) export MAGI2_W8A8=1; return 0 ;;
    int4|nvfp4) ;;
    *) echo 'MAGI2_QUANT must be bf16, w8a8, int4 or nvfp4' >&2; return 64 ;;
esac
export MAGI2_QUANT
if [[ "$MAGI2_QUANT" == nvfp4 ]]; then
    export MAGI2_BF16_DIR="${MAGI2_BF16_DIR:-$MAGI2_CKPT_ROOT/base}"
    export MAGI2_NVFP4_DIR="${MAGI2_NVFP4_DIR:-$MAGI2_CKPT_ROOT/nvfp4}"
    export MAGI2_NVFP4_SOURCE="${MAGI2_NVFP4_SOURCE:-auto}"
    export MAGI2_NVFP4_CALIB="${MAGI2_NVFP4_CALIB:-$MAGI2_CKPT_ROOT/magi2_redroman_calib_amax.safetensors}"
    export MAGI2_NVFP4_URL="${MAGI2_NVFP4_URL:-hf://Huage001/Economic-MAGI-2/NVFP4}"
    export MAGI2_RR_DIR="$MAGI2_NVFP4_DIR"
    export MAGI2_RR_CHUNK_MAX="${MAGI2_RR_CHUNK_MAX:-4096}"
    export MAGI2_RR_CHUNK_MAX_720P="${MAGI2_RR_CHUNK_MAX_720P:-4096}"
fi
if [[ -z "${MAGI2_RR_DIR:-}" ]]; then
    MAGI2_RR_DIR="$MAGI2_CKPT_ROOT/int4-g64"
    _rr_parent="$(dirname "$MAGI2_ASSETS")"
    for _rr_candidate in "$MAGI2_RR_DIR" \
            "$_rr_parent/MAGI-2-INT4-G64-calibrated-20261230/base" \
            "$_rr_parent/MAGI-2-INT4-G64/base" \
            "$MAGI2_CKPT_ROOT/int4" "$_rr_parent/MAGI-2-INT4-RedRoman/base"; do
        if [[ -f "$_rr_candidate/magi2_int4.json" ]]; then
            MAGI2_RR_DIR="$_rr_candidate"
            break
        fi
    done
    unset _rr_candidate _rr_parent
fi
export MAGI2_RR_DIR
export MAGI2_RR_ENGINE="${MAGI2_RR_ENGINE:-cuda_stream}"
# Keep Qwen on the host and stream its linear projections on small device sets.
# Preserve the scheduler's ordinals or UUIDs, even when the list is non-contiguous.
_rr_visible="${MAGI2_DEVICES:-${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}}"
IFS=, read -r -a _rr_devs <<< "$_rr_visible"
case "${#_rr_devs[@]}" in
    1) _rr_text=stream; _rr_reserve=20 ;;
    2) _rr_text=stream; _rr_reserve=16 ;;
    4) _rr_text=pp_w8a8; _rr_reserve=14 ;;
    *) _rr_text=pp_w8a8; _rr_reserve=10.5 ;;
esac
export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-$_rr_text}"
export MAGI2_RR_RESERVE_GIB="${MAGI2_RR_RESERVE_GIB:-$_rr_reserve}"
unset _rr_visible _rr_devs _rr_text _rr_reserve
export MAGI2_W8A8=0 MAGI2_PREFETCH=0 MAGI2_EXPERT_RESIDENT_GIB=0
export MAGI2_W8A8_DENSE="${MAGI2_W8A8_DENSE:-1}"
export MAGI2_RR_ACT_BITS="${MAGI2_RR_ACT_BITS:-16}"
export MAGI2_RR_DTYPE="${MAGI2_RR_DTYPE:-fp16}"
export MAGI2_RR_CHUNK_MAX="${MAGI2_RR_CHUNK_MAX:-32768}"
export MAGI2_RR_CHUNK_MAX_720P="${MAGI2_RR_CHUNK_MAX_720P:-20480}"
export MAGI2_TEACACHE_THRESHOLD="${MAGI2_TEACACHE_THRESHOLD:-0.25}"
export MAGI2_SPARK_GQA_SHARED_KV="${MAGI2_SPARK_GQA_SHARED_KV:-0}"
export MAGI2_SPARSE_MIN_TOKENS="${MAGI2_SPARSE_MIN_TOKENS:-14337}"
export MAGI2_WARMUP="${MAGI2_WARMUP:-0}"
export MAGI2_MHC_PROJ_BF16="${MAGI2_MHC_PROJ_BF16:-0}"
export MAGI2_PARTIAL_LAYERS=off
prepare_int4() {
    if [[ "$MAGI2_QUANT" == nvfp4 ]]; then
        python -m quant.prepare --for-inference
    else
        python -m cuda_rr.check
    fi
}
