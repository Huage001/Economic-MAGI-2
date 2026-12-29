# Acquire the node's existing advisory locks without modifying their contents.
for root in /cache/songhua/device_locks /cache/lr_sr_device_leases_30207 /cache/lr_sr_device_leases_30533; do
    [[ -d "$root" ]] || continue
    for ((i=0;i<8;i++)); do
        [[ -f "$root/npu$i.lock" ]] || continue
        exec {fd}<"$root/npu$i.lock"
        flock -n "$fd" || { echo "NPU $i is reserved by another task."; exit 75; }
    done
done
snapshot="$(LC_ALL=C npu-smi info)"
if [[ "$(grep -c 'No running processes found in NPU' <<<"$snapshot")" != 8 ]]; then
    echo 'NPUs are busy or npu-smi could not verify that all eight are free.'
    exit 75
fi
