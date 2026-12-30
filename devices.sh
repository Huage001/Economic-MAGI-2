source "$(dirname "${BASH_SOURCE[0]}")/opt/device_env.sh"
# Acquire the node's existing advisory locks without modifying their contents.
for root in /cache/songhua/device_locks /cache/lr_sr_device_leases_30207 /cache/lr_sr_device_leases_30533; do
    [[ -d "$root" ]] || continue
    for i in "${dev_ids[@]}"; do
        [[ -f "$root/npu$i.lock" ]] || continue
        exec {fd}<"$root/npu$i.lock"
        flock -n "$fd" || { echo "NPU $i is reserved by another task."; exit 75; }
    done
done
for i in "${dev_ids[@]}"; do
    state=$(LC_ALL=C npu-smi info -t proc-mem -i "$i")
    if [[ "$state" != *'No process in device.'* || "$state" == *'Process id:'* ]]; then
        echo "NPU $i is busy or unavailable" >&2
        exit 75
    fi
done
