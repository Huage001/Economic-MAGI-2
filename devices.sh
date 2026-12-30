# Validate the list before touching hardware. Run check_devices only for an actual launch.
export MAGI2_DEVICES="${MAGI2_DEVICES:-${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}}"
if [[ ! "$MAGI2_DEVICES" =~ ^[0-7](,[0-7])*$ ]]; then
    echo 'MAGI2_DEVICES must be comma-separated physical NPU IDs (0 to 7)' >&2
    return 64
fi
IFS=, read -r -a dev_ids <<<"$MAGI2_DEVICES"
NPROC="${#dev_ids[@]}"
case "$NPROC" in
    1|2|4|8) ;;
    *) echo 'Select 1, 2, 4 or 8 NPUs.' >&2; return 64 ;;
esac
if (( $(printf '%s\n' "${dev_ids[@]}" | sort -u | wc -l) != NPROC )); then
    echo 'Duplicate IDs in MAGI2_DEVICES.' >&2
    return 64
fi
export ASCEND_RT_VISIBLE_DEVICES="$MAGI2_DEVICES"
check_devices() {
    local id snap fd
    for id in "${dev_ids[@]}"; do
        if [[ -n "${MAGI2_LOCK_DIR:-}" && -f "$MAGI2_LOCK_DIR/npu$id.lock" ]]; then
            exec {fd}<"$MAGI2_LOCK_DIR/npu$id.lock"
            flock -n "$fd" || { echo "NPU $id is reserved." >&2; return 75; }
        fi
    done
    snap="$(LC_ALL=C npu-smi info)" || return 75
    for id in "${dev_ids[@]}"; do
        if ! grep -Eq "No running processes found in NPU $id([[:space:]]|$)" <<<"$snap"; then
            echo "Cannot verify NPU $id is idle. Check npu-smi info." >&2
            return 75
        fi
    done
}
