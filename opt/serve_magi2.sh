#!/usr/bin/env bash
# BF16, W8A8, RedRoman INT4, NVFP4 and optional resident SR use 1/2/4/8 GPUs.
# Usage:
#   MAGI2_QUANT=int4 MAGI2_DEVICES=0,1,2,3,4,5,6,7 bash opt/serve_magi2.sh start
#   MAGI2_DEVICES=3,4,5,6 bash opt/serve_magi2.sh start           # 4 cards (leaves GPUs 0,1,2,7 free e.g. for LTX-2.5 SR)
#   bash opt/serve_magi2.sh status | logs | stop | restart
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
source env.sh
# Resolve the checkpoint before selecting its engine.
if [[ "${MAGI2_QUANT:-}" == int8 ]]; then export MAGI2_QUANT=w8a8; fi
if [[ "${1:-}" == start ]]; then
    python prepare_quant.py --quant "${MAGI2_QUANT:-w8a8}"
fi
source opt/int4_env.sh

export PYTHONPATH="$MAGI2_HOME/opt:$PYTHONPATH"
export MAGI2_DEVICES="${MAGI2_DEVICES:-${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}}"
export CUDA_VISIBLE_DEVICES="$MAGI2_DEVICES"
IFS="," read -r -a dev_ids <<< "$MAGI2_DEVICES"
NPROC="${#dev_ids[@]}"
if [[ "${MAGI2_QUANT:-}" == bf16 ]]; then source opt/bf16_env.sh; fi
export MAGI2_API_HOST="${MAGI2_API_HOST:-127.0.0.1}"
export MAGI2_API_PORT="${MAGI2_API_PORT:-8088}"
export MAGI2_API_OUT="${MAGI2_API_OUT:-$MAGI2_HOME/output/api_videos}"

export MAGI2_ATTN="${MAGI2_ATTN:-auto}"
# Wan SR only. Use the native kernel unless the operator explicitly opts out.
export FLASHVSR_ATTN="${FLASHVSR_ATTN:-bsa}"
export MAGI2_ATTN_SP="${MAGI2_ATTN_SP:-kv}"
export MAGI2_SPARK_FANOUT="${MAGI2_SPARK_FANOUT:-4}"
export MAGI2_SPARK_GQA_SHARED_KV="${MAGI2_SPARK_GQA_SHARED_KV:-1}"
export MAGI2_SPARK_KEEP="${MAGI2_SPARK_KEEP:-0.10}"
export MAGI2_BLOCK_KEEP="${MAGI2_BLOCK_KEEP:-0.10}"
export MAGI2_NATIVE_SINK="${MAGI2_NATIVE_SINK:-1}"
export MAGI2_TEACACHE_THRESHOLD="${MAGI2_TEACACHE_THRESHOLD:-0.25}"
export MAGI2_TEACACHE_MAX_SKIP="${MAGI2_TEACACHE_MAX_SKIP:-1}"
export MAGI2_W8A8="${MAGI2_W8A8:-1}"
export MAGI2_W8A8_DENSE="${MAGI2_W8A8_DENSE:-1}"
export MAGI2_W8A8_CACHE="${MAGI2_W8A8_CACHE:-}"
export MAGI2_BF16_RMSNORM="${MAGI2_BF16_RMSNORM:-1}"
export MAGI2_MHC_PROJ_BF16="${MAGI2_MHC_PROJ_BF16:-1}"
export MAGI2_MHC_MIX_CUDA="${MAGI2_MHC_MIX_CUDA:-1}"
export MAGI2_ROPE="${MAGI2_ROPE:-native}"
export MAGI2_PARALLEL="${MAGI2_PARALLEL:-overlap}"
export MAGI2_MOE_ROUTE="${MAGI2_MOE_ROUTE:-auto}"
export MAGI2_MOE_CHUNK="${MAGI2_MOE_CHUNK:-auto}"
export MAGI2_GMM_MAX_GROUPS="${MAGI2_GMM_MAX_GROUPS:-256}"
export MAGI2_MOE_FUSED_QUANT="${MAGI2_MOE_FUSED_QUANT:-1}"
export MAGI2_CUDA_FUSIONS="${MAGI2_CUDA_FUSIONS:-1}"
export MAGI2_MHC="${MAGI2_MHC:-eager}"
export MAGI2_PREFETCH="${MAGI2_PREFETCH:-1}"
export MAGI2_PREFETCH_SLOTS="${MAGI2_PREFETCH_SLOTS:-2}"
export MAGI2_PIN_EXPERTS="${MAGI2_PIN_EXPERTS:-auto}"
export MAGI2_EXPERT_RESIDENT_GIB="${MAGI2_EXPERT_RESIDENT_GIB:-auto}"
export MAGI2_EXPERT_RESIDENT_LAYOUT="${MAGI2_EXPERT_RESIDENT_LAYOUT:-interleave}"
export MAGI2_HBM_RESERVE_GIB="${MAGI2_HBM_RESERVE_GIB:-auto}"
export MAGI2_OFFLOAD_NON_DIT="${MAGI2_OFFLOAD_NON_DIT:-1}"
if (( NPROC < 4 )); then
    export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-stream}"
else
    export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-pp_w8a8}"
fi
export MAGI2_TEXT_CACHE_SIZE="${MAGI2_TEXT_CACHE_SIZE:-64}"
export MAGI2_AUDIO_DEVICE="${MAGI2_AUDIO_DEVICE:-cuda}"
export MAGI2_PARALLEL_VAE="${MAGI2_PARALLEL_VAE:-1}"
export MAGI2_VAE_720P_STEP="${MAGI2_VAE_720P_STEP:-2}"
export MAGI2_FFMPEG_PRESET="${MAGI2_FFMPEG_PRESET:-fast}"
export MAGI2_WARMUP="${MAGI2_WARMUP:-0}"
export MAGI2_PARTIAL_LAYERS="${MAGI2_PARTIAL_LAYERS:-off}"

PID_FILE="$MAGI2_HOME/logs/magi2_api.pid"
LOG_FILE="$MAGI2_HOME/logs/magi2_api.log"
mkdir -p "$MAGI2_HOME/logs" "$MAGI2_API_OUT"

# One distributed process group, shared by MAGI and the resident LTX pool.
if (( NPROC == 8 )); then
    export MAGI2_RESIDENT_SR="${MAGI2_RESIDENT_SR:-1}"
else
    export MAGI2_RESIDENT_SR="${MAGI2_RESIDENT_SR:-0}"
fi
if [[ "$MAGI2_RESIDENT_SR" == 1 ]]; then
    source sr/ltx_env.sh
    export LTX_PARALLEL=tp LTX_TEMPORAL_X2=1 LTX_BLOCK_SPARSE="${LTX_BLOCK_SPARSE:-1}" LTX_BLOCK_KEEP="${LTX_BLOCK_KEEP:-0.20}"
    export LTX_TP_PREFETCH="${LTX_TP_PREFETCH:-1}" MAGI2_SR_OVERLAP="${MAGI2_SR_OVERLAP:-1}"
    export MAGI2_PROFILE_MOE_WAIT="${MAGI2_PROFILE_MOE_WAIT:-0}"
    export LTX_TP_ROW="${LTX_TP_ROW:-exchange}" LTX_TP_NORM="${LTX_TP_NORM:-exchange}"
    # Leave pinning policy to the CUDA expert pool and the local memory budget.
fi

check_devices() {
    source "$MAGI2_HOME/devices.sh"
}

cmd="${1:-status}"
case "$cmd" in
    start)
        if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
            echo "MAGI-2 API already running (PID $(cat "$PID_FILE")). Use restart or stop."
            exit 0
        fi
        if [[ "${MAGI2_QUANT:-}" == bf16 ]]; then python fetch.py --check; fi
        check_devices
        if [[ "${MAGI2_QUANT:-}" == int4 || "${MAGI2_QUANT:-}" == nvfp4 ]]; then
            prepare_int4
        fi
        echo "Starting MAGI-2 API on ${NPROC} GPUs ($MAGI2_DEVICES) -> http://${MAGI2_API_HOST}:${MAGI2_API_PORT}"
        nohup python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
            --module inference.server.api_server \
            --host "$MAGI2_API_HOST" --port "$MAGI2_API_PORT" --output-dir "$MAGI2_API_OUT" \
            >"$LOG_FILE" 2>&1 < /dev/null &
        echo $! > "$PID_FILE"
        echo "Launched PID $(cat "$PID_FILE"). Log: $LOG_FILE"
        ;;
    stop)
        if [[ -f "$PID_FILE" ]]; then
            pid="$(cat "$PID_FILE")"
            if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
                [[ "$(readlink -f "/proc/$pid/cwd")" == "$MAGI2_HOME" ]] && grep -aqF 'inference.server.api_server' "/proc/$pid/cmdline" || {
                    echo "PID does not belong to this service" >&2; exit 75;
                }
                exec 8>"$MAGI2_API_OUT/.sr_handoff.lock"
                flock -n 8 || exit 75
                curl --max-time 5 -fsS "http://127.0.0.1:${MAGI2_API_PORT}/health" | python -c 'import json, sys; h=json.load(sys.stdin); sys.exit(75 if h["running_jobs"] or h["queued_jobs"] else 0)'
                kill -TERM "$pid"
                for i in {1..90}; do
                    kill -0 "$pid" 2>/dev/null || break
                    sleep 1
                done
                if kill -0 "$pid" 2>/dev/null; then echo "Shutdown still pending" >&2; exit 75; fi
            fi
        fi
        echo "Stopped."
        ;;
    restart)
        bash opt/serve_magi2.sh stop
        sleep 2
        bash opt/serve_magi2.sh start
        ;;
    status)
        if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
            echo "RUNNING (PID $(cat "$PID_FILE"))"
            curl -sf "http://127.0.0.1:${MAGI2_API_PORT}/health" | python -m json.tool 2>/dev/null || echo "(starting up / loading weights...)"
        else
            echo "STOPPED"
            exit 1
        fi
        ;;
    logs)
        tail -n 60 "$LOG_FILE"
        ;;
    *)
        echo "Usage: $0 {start|stop|restart|status|logs}" >&2
        exit 64
        ;;
esac
