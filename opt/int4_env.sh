# Sourced by both entry points, before the W8A8-specific defaults.
case "${MAGI2_QUANT:-}" in
    "") return 0 ;;
    w8a8) export MAGI2_W8A8=1; return 0 ;;
    int4) ;;
    *) echo 'MAGI2_QUANT must be w8a8 or int4' >&2; return 64 ;;
esac
export MAGI2_QUANT=int4
if [[ -z "${MAGI2_RR_DIR:-}" ]]; then
    MAGI2_RR_DIR="$MAGI2_CKPT_ROOT/int4"
    sibling="$(dirname "$MAGI2_ASSETS")/MAGI-2-INT4-RedRoman/base"
    if [[ ! -d "$MAGI2_RR_DIR" && -f "$sibling/magi2_int4.json" ]]; then MAGI2_RR_DIR="$sibling"; fi
fi
export MAGI2_RR_DIR
export MAGI2_W8A8=0 MAGI2_PREFETCH=0 MAGI2_EXPERT_RESIDENT_GIB=0
export MAGI2_W8A8_DENSE="${MAGI2_W8A8_DENSE:-1}"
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
    python -m cuda_rr.check
}
