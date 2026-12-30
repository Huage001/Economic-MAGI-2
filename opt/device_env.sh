# Shared visibility for CLI and API. Validate IDs before touching device locks.
export MAGI2_DEVICES="${MAGI2_DEVICES:-${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
if [[ ! "$MAGI2_DEVICES" =~ ^[0-7](,[0-7])*$ ]]; then
    echo 'MAGI2_DEVICES requires comma-separated NPU IDs in 0..7' >&2
    return 64
fi
IFS=, read -ra dev_ids <<<"$MAGI2_DEVICES"
export NPROC=${#dev_ids[@]}
case "$NPROC" in
    1|2) export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-stream}" ;;
    4|8) export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-pp_w8a8}" ;;
    *) echo 'Expected 1, 2, 4 or 8 NPUs' >&2; return 64 ;;
esac
if (( $(printf '%s\n' "${dev_ids[@]}" | sort -u | wc -l) != NPROC )); then
    echo 'MAGI2_DEVICES contains duplicate NPU IDs' >&2
    return 64
fi
export ASCEND_RT_VISIBLE_DEVICES="$MAGI2_DEVICES"
export MAGI2_HBM_RESERVE_GIB="${MAGI2_HBM_RESERVE_GIB:-auto}"
export MAGI2_W8A8_CACHE="${MAGI2_W8A8_CACHE-}"
