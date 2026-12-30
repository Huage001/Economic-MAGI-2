# Sourced after counting ranks. An explicit BF16 request overrides stale quantization settings.
export MAGI2_W8A8=0 MAGI2_W8A8_DENSE=0 MAGI2_MOE_FUSED_QUANT=0 MAGI2_KV_COMM_INT8=0
export MAGI2_PREFETCH=0 MAGI2_EXPERT_RESIDENT_GIB=0 MAGI2_PIN_EXPERTS=0
export MAGI2_PARTIAL_LAYERS=off MAGI2_DUMMY_WEIGHTS=0
unset MAGI2_W8A8_CACHE
case "${MAGI2_TEXT_MODE:-}" in
    cpu|stream|pp_bf16) ;;
    *) if (( NPROC < 4 )); then
           export MAGI2_TEXT_MODE=stream
       else
           export MAGI2_TEXT_MODE=pp_bf16
       fi ;;
esac
