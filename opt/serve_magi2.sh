#!/usr/bin/env bash
# Persistent MAGI-2 service.
#   - W8A8: 4 or 8 devices
#   - RedRoman INT4: 1, 2, 4, or 8 devices (8c uses w4a16_nz including Resident SR; 1/2/4c uses rust_w4a16_nz)
# Usage:
#   MAGI2_QUANT=int4 MAGI2_DEVICES=0,1,2,3,4,5,6,7 bash opt/serve_magi2.sh start
#   MAGI2_QUANT=int4 MAGI2_DEVICES=0,1,4,5 MAGI2_RESIDENT_SR=0 bash opt/serve_magi2.sh start
#   MAGI2_DEVICES=3,4,5,6 bash opt/serve_magi2.sh start           # 4 cards (leaves NPUs 0,1,2,7 free e.g. for LTX-2.5 SR)
#   bash opt/serve_magi2.sh status | logs | stop | restart
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
source env.sh
source opt/int4_env.sh

export PYTHONPATH="$MAGI2_HOME/opt:$PYTHONPATH"
export MAGI2_DEVICES="${MAGI2_DEVICES:-0,1,2,3,4,5,6,7}"
export ASCEND_RT_VISIBLE_DEVICES="$MAGI2_DEVICES"
export MAGI2_API_HOST="${MAGI2_API_HOST:-127.0.0.1}"
export MAGI2_API_PORT="${MAGI2_API_PORT:-8088}"
export MAGI2_API_OUT="${MAGI2_API_OUT:-$MAGI2_HOME/output/api_videos}"

# Extreme-optimized W8A8 + AscendC + MindIE-SD + SGLang defaults (100% real 40/40 layers)
export MAGI2_ATTN="${MAGI2_ATTN:-auto}"
# Wan SR only. Use the native kernel unless the operator explicitly opts out.
export FLASHVSR_ATTN="${FLASHVSR_ATTN:-bsa}"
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
export MAGI2_W8A8="${MAGI2_W8A8:-1}"
export MAGI2_W8A8_DENSE="${MAGI2_W8A8_DENSE:-1}"
export MAGI2_W8A8_NZ="${MAGI2_W8A8_NZ:-0}"
export MAGI2_MOE_RESIDENT_NZ="${MAGI2_MOE_RESIDENT_NZ:-1}"
export MAGI2_W8A8_CACHE="${MAGI2_W8A8_CACHE:-$MAGI2_CKPT_ROOT/w8a8_cache}"
export MAGI2_BF16_RMSNORM="${MAGI2_BF16_RMSNORM:-1}"
export MAGI2_MHC_PROJ_BF16="${MAGI2_MHC_PROJ_BF16:-1}"
export MAGI2_MHC_MIX_ASCENDC="${MAGI2_MHC_MIX_ASCENDC:-1}"
export MAGI2_ROPE="${MAGI2_ROPE:-native}"
export MAGI2_PARALLEL="${MAGI2_PARALLEL:-overlap}"
export MAGI2_MOE_ROUTE="${MAGI2_MOE_ROUTE:-auto}"
export MAGI2_MOE_CHUNK="${MAGI2_MOE_CHUNK:-auto}"
export MAGI2_GMM_MAX_GROUPS="${MAGI2_GMM_MAX_GROUPS:-256}"
export MAGI2_MOE_FUSED_QUANT="${MAGI2_MOE_FUSED_QUANT:-1}"
export MAGI2_ASCEND_FUSIONS="${MAGI2_ASCEND_FUSIONS:-1}"
export MAGI2_MHC="${MAGI2_MHC:-auto}"
export MAGI2_PREFETCH="${MAGI2_PREFETCH:-1}"
export MAGI2_PREFETCH_SLOTS="${MAGI2_PREFETCH_SLOTS:-2}"
export MAGI2_PIN_EXPERTS="${MAGI2_PIN_EXPERTS:-auto}"
export MAGI2_EXPERT_RESIDENT_GIB="${MAGI2_EXPERT_RESIDENT_GIB:-auto}"
export MAGI2_EXPERT_RESIDENT_LAYOUT="${MAGI2_EXPERT_RESIDENT_LAYOUT:-interleave}"
if [[ -z "${MAGI2_HBM_RESERVE_GIB:-}" ]]; then
    if [[ "$(tr -cd "," <<<"$MAGI2_DEVICES" | wc -c)" -ge 7 ]]; then export MAGI2_HBM_RESERVE_GIB=15.5; else export MAGI2_HBM_RESERVE_GIB=18; fi
fi
export MAGI2_OFFLOAD_NON_DIT="${MAGI2_OFFLOAD_NON_DIT:-1}"
export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-pp_w8a8}"
export MAGI2_TEXT_CACHE_SIZE="${MAGI2_TEXT_CACHE_SIZE:-64}"
export MAGI2_AUDIO_DEVICE="${MAGI2_AUDIO_DEVICE:-npu}"
export MAGI2_PARALLEL_VAE="${MAGI2_PARALLEL_VAE:-1}"
export MAGI2_VAE_720P_STEP="${MAGI2_VAE_720P_STEP:-2}"
export MAGI2_FFMPEG_PRESET="${MAGI2_FFMPEG_PRESET:-fast}"
export MAGI2_WARMUP="${MAGI2_WARMUP:-0}"
export MAGI2_PARTIAL_LAYERS="${MAGI2_PARTIAL_LAYERS:-off}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"

PID_FILE="$MAGI2_HOME/logs/magi2_api.pid"
LOG_FILE="$MAGI2_HOME/logs/magi2_api.log"
mkdir -p "$MAGI2_HOME/logs" "$MAGI2_API_OUT"

IFS="," read -r -a dev_ids <<< "$MAGI2_DEVICES"
NPROC="${#dev_ids[@]}"

# One distributed process group, shared by MAGI and the resident LTX pool.
if (( NPROC == 8 )); then
    export MAGI2_RESIDENT_SR="${MAGI2_RESIDENT_SR:-1}"
else
    export MAGI2_RESIDENT_SR="${MAGI2_RESIDENT_SR:-0}"
fi
# 8-card Resident SR supports both w4a16_nz (default, Int4Residency + transient NZ slots) and legacy w4a16;
# rust_w4a16_nz uses a static HBM Arena and therefore falls back to w4a16_nz when Resident SR is active.
if [[ "${MAGI2_QUANT:-}" == int4 && "$MAGI2_RESIDENT_SR" == 1 && "${MAGI2_RR_ENGINE:-}" == rust_w4a16_nz ]]; then
    export MAGI2_RR_ENGINE=w4a16_nz
fi
if [[ "$MAGI2_RESIDENT_SR" == 1 ]]; then
    source sr/ltx_env.sh
    # MAGI requires its pinned Transformers version. LTX uses projected contexts.
    export PYTHONPATH="${MAGI2_VENV:-$MAGI2_HOME/.venv}/lib/python3.12/site-packages:$PYTHONPATH"
    export LTX_PARALLEL=tp LTX_TEMPORAL_X2=1 LTX_BLOCK_SPARSE=1 LTX_BLOCK_KEEP=0.20
    export LTX_TP_PREFETCH="${LTX_TP_PREFETCH:-1}" MAGI2_SR_OVERLAP="${MAGI2_SR_OVERLAP:-1}"
    export MAGI2_PROFILE_MOE_WAIT="${MAGI2_PROFILE_MOE_WAIT:-0}"
    export LTX_TP_ROW="${LTX_TP_ROW:-exchange}" LTX_TP_NORM="${LTX_TP_NORM:-exchange}"
    if [[ "$MAGI2_PIN_EXPERTS" == auto ]]; then export MAGI2_PIN_EXPERTS=all; fi
fi

check_devices() {
    if [[ "${MAGI2_QUANT:-}" == int4 && ( "${MAGI2_RR_ENGINE:-}" == rust_w4a16_nz || "${MAGI2_RR_ENGINE:-}" == w4a16_nz ) ]]; then
        if (( NPROC != 1 && NPROC != 2 && NPROC != 4 && NPROC != 8 )); then
            echo "RedRoman INT4 ($MAGI2_RR_ENGINE) MAGI2_DEVICES must specify 1, 2, 4, or 8 NPU IDs, got $NPROC ($MAGI2_DEVICES)" >&2
            exit 64
        fi
    elif (( NPROC != 4 && NPROC != 8 )); then
        echo "MAGI2_DEVICES must specify 4 or 8 NPU IDs, got $NPROC ($MAGI2_DEVICES)" >&2
        exit 64
    fi
    for root in /cache/songhua/device_locks /cache/lr_sr_device_leases_30207 /cache/lr_sr_device_leases_30533; do
        [[ -d "$root" ]] || continue
        for i in "${dev_ids[@]}"; do
            [[ -f "$root/npu$i.lock" ]] || continue
            exec {fd}<"$root/npu$i.lock"
            flock -n "$fd" || { echo "NPU $i is locked ($root/npu$i.lock). Aborting." >&2; exit 75; }
        done
    done
    local snap
    snap="$(LC_ALL=C npu-smi info)"
    for i in "${dev_ids[@]}"; do
        if ! awk -v id="$i" '
            /No running processes found in NPU/ { next }
            $2 == id && $1 == "|" && NF >= 6 && $4 ~ /^[0-9]+$/ { busy = 1 }
            END { exit busy ? 1 : 0 }
        ' <<<"$snap"; then
            echo "NPU $i is currently busy. Aborting to protect active jobs." >&2
            exit 75
        fi
    done
}

cmd="${1:-status}"
case "$cmd" in
    start)
        if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
            echo "MAGI-2 API already running (PID $(cat "$PID_FILE")). Use restart or stop."
            exit 0
        fi
        if [[ "${MAGI2_QUANT:-}" == int4 ]]; then
            if [[ "${MAGI2_RR_ENGINE:-w4a16}" != rust_w4a16_nz && "${MAGI2_RR_ENGINE:-w4a16}" != w4a16_nz ]]; then
                (( NPROC == 8 )) || { echo 'RedRoman INT4 legacy resident backend requires eight devices' >&2; exit 64; }
            fi
            prepare_int4
        fi
        check_devices
        echo "Starting MAGI-2 API on ${NPROC} NPUs ($MAGI2_DEVICES) -> http://${MAGI2_API_HOST}:${MAGI2_API_PORT}"
        if (( NPROC == 1 )); then
            nohup python -m inference.server.api_server \
                --host "$MAGI2_API_HOST" --port "$MAGI2_API_PORT" --output-dir "$MAGI2_API_OUT" \
                >"$LOG_FILE" 2>&1 < /dev/null &
        else
            nohup python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
                --module inference.server.api_server \
                --host "$MAGI2_API_HOST" --port "$MAGI2_API_PORT" --output-dir "$MAGI2_API_OUT" \
                >"$LOG_FILE" 2>&1 < /dev/null &
        fi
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
