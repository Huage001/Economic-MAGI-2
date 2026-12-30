# Sourced by opt/run_fast.sh and opt/serve_magi2.sh, before the W8A8-specific defaults.
case "${MAGI2_QUANT:-}" in
    ""|bf16) return 0 ;;
    w8a8) export MAGI2_W8A8=1; return 0 ;;
    int4) ;;
    *) echo 'MAGI2_QUANT must be bf16, w8a8 or int4' >&2; return 64 ;;
esac
export MAGI2_QUANT=int4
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

_rr_visible="${MAGI2_DEVICES:-${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
IFS="," read -r -a _rr_devs <<< "$_rr_visible"
_rr_nproc="${#_rr_devs[@]}"
export MAGI2_RR_NPROC="$_rr_nproc"

if [[ -f "$MAGI2_RR_DIR/magi2_int4.json" ]] &&
   python -c 'import sys,json;sys.exit(0 if json.load(open(sys.argv[1])).get("smooth") is True else 1)' "$MAGI2_RR_DIR/magi2_int4.json"; then
    export MAGI2_RR_INV="${MAGI2_RR_INV:-ascendc}"
    export MAGI2_WARMUP="${MAGI2_WARMUP:-0}"
    # The Rust host path has no inverse scaling. Keep the calibrated
    # weights on the packed eight-rank engine or the streamed FP16-NZ pool.
    case "$_rr_nproc" in
        8) export MAGI2_RR_ENGINE="${MAGI2_RR_ENGINE:-w4a16}" ;;
        4) export MAGI2_RR_RESERVE_GIB="${MAGI2_RR_RESERVE_GIB:-20}" ;;
        2) export MAGI2_RR_RESERVE_GIB="${MAGI2_RR_RESERVE_GIB:-30}" ;;
        1) export MAGI2_RR_RESERVE_GIB="${MAGI2_RR_RESERVE_GIB:-40}" ;;
    esac
    export MAGI2_RR_ENGINE="${MAGI2_RR_ENGINE:-w4a16_nz}"
    export MAGI2_RR_CHUNK_MAX_720P="${MAGI2_RR_CHUNK_MAX_720P:-12288}"
    if (( _rr_nproc <= 2 )); then
        export MAGI2_RR_CHUNK_MAX="${MAGI2_RR_CHUNK_MAX:-16384}"
        export MAGI2_SPARK_GQA_SHARED_KV="${MAGI2_SPARK_GQA_SHARED_KV:-1}"
    fi
    if [[ "$MAGI2_RR_ENGINE" == rust_w4a16_nz ]]; then
        echo 'Calibrated G64 needs w4a16_nz or 8-card w4a16 for input scaling.' >&2
        return 64
    fi
fi
# Legacy checkpoints without input scaling:
#   - 8 cards (including Resident SR) : w4a16_nz (72/72 HBM + Ascend C FP16-NZ + transient 3 GiB NZ slots + Int4Residency!)
#   - 1 / 2 / 4 cards                 : rust_w4a16_nz (Pure-Rust NUMA 3-stream + Ascend C FP16-NZ)
if [[ -z "${MAGI2_RR_ENGINE:-}" ]]; then
    if (( _rr_nproc == 8 )) && [[ -f "$MAGI2_HOME/libexec/librr_w4a16_unpack_910b3.so" ]]; then
        export MAGI2_RR_ENGINE=w4a16_nz
    elif [[ -f "$MAGI2_HOME/libexec/libmagi2_rust_engine.so" && -f "$MAGI2_HOME/libexec/libmagi2_ascendc_c.so" ]]; then
        export MAGI2_RR_ENGINE=rust_w4a16_nz
    else
        export MAGI2_RR_ENGINE=w4a16
    fi
fi

if [[ "$MAGI2_RR_ENGINE" == rust_w4a16_nz ]]; then
    # CRITICAL: disable torch_npu async CPU TaskQueue whenever Rust issues raw aclrtStream calls.
    export TASK_QUEUE_ENABLE=0
    case "$_rr_nproc" in
        1)
            export MAGI2_RR_RESERVE_GIB="${MAGI2_RR_RESERVE_GIB:-20.0}"
            export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-stream}"
            ;;
        2)
            export MAGI2_RR_RESERVE_GIB="${MAGI2_RR_RESERVE_GIB:-16.0}"
            export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-stream}"
            ;;
        4)
            export MAGI2_RR_RESERVE_GIB="${MAGI2_RR_RESERVE_GIB:-18.0}"
            export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-pp_w8a8}"
            ;;
        8)
            export MAGI2_RR_RESERVE_GIB="${MAGI2_RR_RESERVE_GIB:-8.5}"
            export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-stream}"
            ;;
        *)
            echo "RedRoman INT4 (rust_w4a16_nz) requires 1, 2, 4, or 8 distinct NPUs; got $_rr_nproc ($_rr_visible)." >&2
            unset _rr_visible _rr_devs _rr_nproc
            return 64
            ;;
    esac
    export MAGI2_WARMUP="${MAGI2_WARMUP:-0}"
elif [[ "$MAGI2_RR_ENGINE" == w4a16_nz ]]; then
    export MAGI2_RR_RESERVE_GIB="${MAGI2_RR_RESERVE_GIB:-8.5}"
    if (( _rr_nproc >= 4 )); then
        export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-pp_w8a8}"
    else
        export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-stream}"
    fi
    export MAGI2_WARMUP="${MAGI2_WARMUP:-0}"
else
    export MAGI2_WARMUP="${MAGI2_WARMUP:-1}"
fi
unset _rr_visible _rr_devs _rr_nproc

export MAGI2_W8A8=0 MAGI2_PREFETCH=0 MAGI2_EXPERT_RESIDENT_GIB=0
export MAGI2_W8A8_DENSE="${MAGI2_W8A8_DENSE:-1}" MAGI2_W8A8_NZ=1
export MAGI2_RR_DTYPE="${MAGI2_RR_DTYPE:-fp16}"
export MAGI2_RR_REPACK_THREADS="${MAGI2_RR_REPACK_THREADS:-16}"
export MAGI2_RR_CHUNK_MAX="${MAGI2_RR_CHUNK_MAX:-32768}"
export MAGI2_RR_CHUNK_MAX_720P="${MAGI2_RR_CHUNK_MAX_720P:-20480}"
export MAGI2_TEACACHE_THRESHOLD="${MAGI2_TEACACHE_THRESHOLD:-0.25}"
export MAGI2_SPARK_GQA_SHARED_KV="${MAGI2_SPARK_GQA_SHARED_KV:-0}"
export MAGI2_SPARSE_MIN_TOKENS="${MAGI2_SPARSE_MIN_TOKENS:-14337}"
export MAGI2_MHC_PROJ_BF16="${MAGI2_MHC_PROJ_BF16:-0}"
export MAGI2_PARTIAL_LAYERS=off

int4_validate_devices() {
    local visible="${MAGI2_DEVICES:-${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
    local -a devs
    IFS="," read -r -a devs <<< "$visible"
    local n="${#devs[@]}"
    local uniq
    uniq=$(tr ',' '\n' <<<"$visible" | LC_ALL=C sort -u | wc -l)
    if (( uniq != n )); then
        echo "Duplicate NPU IDs in MAGI2_DEVICES ($visible)." >&2
        return 64
    fi
    for id in "${devs[@]}"; do
        if [[ ! "$id" =~ ^[0-7]$ ]]; then
            echo "Invalid NPU ID '$id' in MAGI2_DEVICES ($visible)." >&2
            return 64
        fi
    done
    if [[ "$MAGI2_RR_ENGINE" == rust_w4a16_nz || "$MAGI2_RR_ENGINE" == w4a16_nz ]]; then
        if (( n != 1 && n != 2 && n != 4 && n != 8 )); then
            echo "RedRoman INT4 ($MAGI2_RR_ENGINE) requires 1, 2, 4, or 8 NPU IDs, got $n ($visible)." >&2
            return 64
        fi
    else
        local sorted
        sorted=$(tr ',' '\n' <<<"$visible" | LC_ALL=C sort | paste -sd, -)
        if [[ "$sorted" != 0,1,2,3,4,5,6,7 ]]; then
            echo "RedRoman INT4 legacy resident backend requires all eight local NPUs (0-7)." >&2
            return 64
        fi
    fi
    export MAGI2_DEVICES="$visible"
    export ASCEND_RT_VISIBLE_DEVICES="$visible"
    export MAGI2_RR_NPROC="$n"
}

check_int4_devices() {
    int4_validate_devices
    local -a devs
    IFS="," read -r -a devs <<< "$MAGI2_DEVICES"
    for root in /cache/songhua/device_locks /cache/lr_sr_device_leases_30207 /cache/lr_sr_device_leases_30533; do
        [[ -d "$root" ]] || continue
        for i in "${devs[@]}"; do
            [[ -f "$root/npu$i.lock" ]] || continue
            exec {fd}<"$root/npu$i.lock"
            flock -n "$fd" || { echo "NPU $i is reserved by another task ($root/npu$i.lock)." >&2; exit 75; }
        done
    done
    local snap
    snap="$(LC_ALL=C npu-smi info)"
    for i in "${devs[@]}"; do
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

prepare_int4() {
    int4_validate_devices
    if [[ "${MAGI2_RR_INV:-}" == ascendc && ! -s "${MAGI2_G64_SO:-$MAGI2_HOME/opt/g64_invop/libmagi2_g64_inv.so}" ]]; then
        if [[ -n "${MAGI2_G64_SO:-}" ]]; then echo "Missing $MAGI2_G64_SO" >&2; return 74; fi
        (flock -x 9; test -s opt/g64_invop/libmagi2_g64_inv.so || bash opt/g64_invop/build.sh) 9>"$MAGI2_HOME/tmp/g64-build.lock"
    fi
    python -m ascend_rr.check
    if [[ "$MAGI2_RR_ENGINE" == w4a16 && ! -f opt/ascend_rr/librepack_int4.so ]] && command -v "${CXX:-g++}" >/dev/null; then
        bash opt/ascend_rr/build.sh || echo 'Using the PyTorch CPU repacker.' >&2
    fi
}
