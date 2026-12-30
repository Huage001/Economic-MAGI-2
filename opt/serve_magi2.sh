#!/usr/bin/env bash
# Manage one local MAGI + optional LTX worker group per checkout.
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
source env.sh
# Resolve the checkpoint before selecting its engine.
if [[ "${MAGI2_QUANT:-}" == int8 ]]; then export MAGI2_QUANT=w8a8; fi
if [[ "${1:-}" == start ]]; then
    python prepare_quant.py --quant "${MAGI2_QUANT:-mxfp4}"
fi
export MAGI2_API_HOST="${MAGI2_API_HOST:-127.0.0.1}"
export MAGI2_API_PORT="${MAGI2_API_PORT:-8088}"
export MAGI2_API_OUT="${MAGI2_API_OUT:-$MAGI2_HOME/output/api_videos}"
running() {
    [[ "$1" =~ ^[1-9][0-9]*$ && -r "/proc/$1/cmdline" ]] &&
        [[ "$(readlink -f "/proc/$1/cwd")" == "$MAGI2_HOME" ]] &&
        grep -aqE 'inference[.]server[.]api_server|opt/start_api[.]sh' "/proc/$1/cmdline"
}
PID_FILE="$MAGI2_HOME/logs/magi2_api.pid"
LOG_FILE="$MAGI2_HOME/logs/magi2_api.log"
mkdir -p "$MAGI2_HOME/logs" "$MAGI2_API_OUT"

cmd="${1:-status}"
case "$cmd" in
    start)
        if [[ -f "$PID_FILE" ]] && running "$(cat "$PID_FILE")"; then
            echo "MAGI-2 API already running (PID $(cat "$PID_FILE")). Use restart or stop."
            exit 0
        fi
        command -v setsid >/dev/null || { echo 'Missing setsid (util-linux)' >&2; exit 69; }
        source opt/a5_env.sh
        check_devices
        echo "Starting MAGI-2 API (950DT quant=$MAGI2_QUANT rust=${MAGI2_RUST_MXFP4:-0} sparse950=${MAGI2_SPARSE_950_16BIT:-0} sr=${MAGI2_RESIDENT_SR:-0}) on ${NPROC} NPUs ($MAGI2_DEVICES) -> http://${MAGI2_API_HOST}:${MAGI2_API_PORT}"
        nohup setsid bash opt/start_api.sh >"$LOG_FILE" 2>&1 < /dev/null &
        echo $! > "$PID_FILE"
        echo "Launched PID $(cat "$PID_FILE"). Log: $LOG_FILE"
        ;;
    stop)
        if [[ -f "$PID_FILE" ]]; then
            pid="$(cat "$PID_FILE")"
            if running "$pid"; then
                exec 8>"$MAGI2_API_OUT/.sr_handoff.lock"
                flock -n 8 || exit 75
                if health=$(curl --max-time 5 -fsS "http://127.0.0.1:${MAGI2_API_PORT}/health" 2>/dev/null); then
                    python -c 'import json,sys; h=json.load(sys.stdin); sys.exit(75 if h["running_jobs"] or h["queued_jobs"] else 0)' <<<"$health"
                    kill -TERM "$pid"
                elif [[ "$(ps -o sid= -p "$pid" | tr -d ' ')" == "$pid" ]] && running "$pid"; then
                    # Before HTTP binds, the preparation launcher can own a separate torchrun.
                    kill -TERM -- "-$pid"
                else
                    echo 'Unable to confirm the status of this service.' >&2
                    exit 75
                fi
                for i in {1..90}; do
                    running "$pid" || break
                    sleep 1
                done
                if running "$pid"; then echo "Shutdown still pending" >&2; exit 75; fi
            fi
        fi
        rm -f -- "$PID_FILE"
        echo "Stopped."
        ;;
    restart)
        bash opt/serve_magi2.sh stop
        sleep 2
        bash opt/serve_magi2.sh start
        ;;
    status)
        if [[ -f "$PID_FILE" ]] && running "$(cat "$PID_FILE")"; then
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
