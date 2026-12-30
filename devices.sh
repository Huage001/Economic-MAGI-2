# Run before torchrun. Do not rewrite scheduler-provided GPU UUIDs or ordinals.
export MAGI2_DEVICES="${MAGI2_DEVICES:-${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}}"
export CUDA_VISIBLE_DEVICES="$MAGI2_DEVICES"
IFS=, read -r -a dev_ids <<< "$MAGI2_DEVICES"
NPROC="${#dev_ids[@]}"
python - "$NPROC" <<'PY'
import os, sys
import torch
ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
n = int(sys.argv[1])
allowed = (1, 2, 4, 8) if os.environ.get("MAGI2_QUANT") in ("int4", "nvfp4") else (4, 8)
if n not in allowed or len(set(ids)) != n or len(ids) != n or not all(ids):
    raise SystemExit(f"Set MAGI2_DEVICES to distinct physical IDs or GPU UUIDs, supported counts {allowed}")
if not torch.cuda.is_available() or torch.cuda.device_count() != n or not torch.distributed.is_nccl_available():
    raise SystemExit(f"Expected {n} CUDA devices and NCCL, found {torch.cuda.device_count()} GPUs")
for i in range(n):
    prop = torch.cuda.get_device_properties(i)
    if prop.major < 8:
        raise SystemExit(f"{prop.name} lacks the requested native BF16 path")
    print(f"cuda:{i}  {prop.name}  sm_{prop.major}{prop.minor}  {prop.total_memory / 2**30:.1f} GiB")
PY
