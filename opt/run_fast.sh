#!/usr/bin/env bash
# Hybrid 16-step profile.
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
source env.sh
source opt/int4_env.sh
source opt/w4a8_env.sh
export PYTHONPATH="$MAGI2_HOME/opt:$PYTHONPATH"
export MAGI2_ROPE="${MAGI2_ROPE:-native}"
export MAGI2_ATTN="${MAGI2_ATTN:-auto}"
export MAGI2_SPARK_KEEP="${MAGI2_SPARK_KEEP:-0.10}"
export MAGI2_BLOCK_KEEP="${MAGI2_BLOCK_KEEP:-0.10}"
export MAGI2_TEACACHE_THRESHOLD="${MAGI2_TEACACHE_THRESHOLD:-0.20}"
export MAGI2_TEACACHE_MAX_SKIP="${MAGI2_TEACACHE_MAX_SKIP:-1}"
export MAGI2_W8A8="${MAGI2_W8A8:-1}"
export MAGI2_W8A8_DENSE="${MAGI2_W8A8_DENSE:-$MAGI2_W8A8}"
export MAGI2_W8A8_NZ="${MAGI2_W8A8_NZ:-0}"
export MAGI2_MOE_RESIDENT_NZ="${MAGI2_MOE_RESIDENT_NZ:-1}"
export MAGI2_W8A8_CACHE="${MAGI2_W8A8_CACHE:-$MAGI2_CKPT_ROOT/w8a8_cache}"
export MAGI2_ATTN_SP="${MAGI2_ATTN_SP:-kv}"
export MAGI2_SPARSE_ASCENDC="${MAGI2_SPARSE_ASCENDC:-1}"
export MAGI2_SPARK_FANOUT="${MAGI2_SPARK_FANOUT:-4}"
export MAGI2_SPARK_NPU_SQRT="${MAGI2_SPARK_NPU_SQRT:-1}"
export MAGI2_SPARK_TREE_GRAPH="${MAGI2_SPARK_TREE_GRAPH:-0}"
export MAGI2_SPARK_GQA_SHARED_KV="${MAGI2_SPARK_GQA_SHARED_KV:-1}"
export MAGI2_NATIVE_SINK="${MAGI2_NATIVE_SINK:-1}"
export MAGI2_BF16_RMSNORM="${MAGI2_BF16_RMSNORM:-1}"
export MAGI2_MHC_PROJ_BF16="${MAGI2_MHC_PROJ_BF16:-1}"
export MAGI2_MHC_MIX_ASCENDC="${MAGI2_MHC_MIX_ASCENDC:-1}"
export MAGI2_MOE_CHUNK="${MAGI2_MOE_CHUNK:-auto}"
export MAGI2_GMM_MAX_GROUPS="${MAGI2_GMM_MAX_GROUPS:-256}"
export MAGI2_MOE_FUSED_QUANT="${MAGI2_MOE_FUSED_QUANT:-1}"
export MAGI2_OFFLOAD_NON_DIT="${MAGI2_OFFLOAD_NON_DIT:-1}"
export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-pp_w8a8}"
export MAGI2_AUDIO_DEVICE="${MAGI2_AUDIO_DEVICE:-npu}"
export MAGI2_VAE_720P_STEP="${MAGI2_VAE_720P_STEP:-2}"
export MAGI2_FFMPEG_PRESET="${MAGI2_FFMPEG_PRESET:-fast}"
export MAGI2_SAMPLE_DIR="${MAGI2_SAMPLE_DIR:-output/hybrid}"
export MAGI2_PARALLEL="${MAGI2_PARALLEL:-overlap}"
case "$MAGI2_PARALLEL" in
    overlap)
        export MAGI2_MOE_ROUTE="${MAGI2_MOE_ROUTE:-auto}"
        export MAGI2_ASCEND_FUSIONS="${MAGI2_ASCEND_FUSIONS:-1}"
        export MAGI2_MHC="${MAGI2_MHC:-auto}"
        export MAGI2_PREFETCH="${MAGI2_PREFETCH:-1}"
        export MAGI2_PREFETCH_SLOTS="${MAGI2_PREFETCH_SLOTS:-2}"
        export MAGI2_PIN_EXPERTS="${MAGI2_PIN_EXPERTS:-auto}"
        export MAGI2_EXPERT_RESIDENT_GIB="${MAGI2_EXPERT_RESIDENT_GIB:-auto}"
        export MAGI2_EXPERT_RESIDENT_LAYOUT="${MAGI2_EXPERT_RESIDENT_LAYOUT:-interleave}"
        export MAGI2_PARALLEL_VAE="${MAGI2_PARALLEL_VAE:-1}"
        export MAGI2_WARMUP="${MAGI2_WARMUP:-0}"
        export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
        export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"
        ;;
    classic)
        export MAGI2_MOE_ROUTE="${MAGI2_MOE_ROUTE:-cpu}"
        export MAGI2_ASCEND_FUSIONS="${MAGI2_ASCEND_FUSIONS:-0}"
        export MAGI2_MHC="${MAGI2_MHC:-eager}"
        export MAGI2_PREFETCH="${MAGI2_PREFETCH:-0}"
        export MAGI2_EXPERT_RESIDENT_GIB="${MAGI2_EXPERT_RESIDENT_GIB:-0}"
        export MAGI2_PARALLEL_VAE="${MAGI2_PARALLEL_VAE:-0}"
        export MAGI2_WARMUP="${MAGI2_WARMUP:-0}"
        ;;
    *) echo 'MAGI2_PARALLEL must be classic or overlap' >&2; exit 64 ;;
esac
export MAGI2_HBM_RESERVE_GIB="${MAGI2_HBM_RESERVE_GIB:-15.5}"
if [[ "${MAGI2_QUANT:-}" == int4 ]]; then
    case "${1:-}" in
        --check|--preflight) exec python -m ascend_rr.check ;;
        --plan) exec python -m ascend_rr.check --plan ;;
        -h|--help) exec python -m inference.pipeline.entry --help ;;
    esac
    if [[ $# == 0 ]]; then echo 'Supply --prompt, --prompt-file or --samples' >&2; exit 64; fi
    prepare_int4
    source devices.sh
    exec python -m torch.distributed.run --standalone --nproc_per_node=8 --module inference.pipeline.entry \
        --no-enhance --output "$MAGI2_SAMPLE_DIR" "$@"
fi
if [[ "${MAGI2_QUANT:-}" == w4a8 ]]; then
    case "${1:-}" in
        --check|--preflight) prepare_w4a8 check; exit 0 ;;
        --plan) prepare_w4a8 plan; exit 0 ;;
        -h|--help) exec python -m inference.pipeline.entry --help ;;
    esac
    if [[ $# == 0 ]]; then echo 'Supply --prompt, --prompt-file or --samples' >&2; exit 64; fi
    prepare_w4a8 check
    check_w4a8_devices
    if (( MAGI2_W4A8_NPROC == 1 )); then
        exec python -m inference.pipeline.entry --no-enhance --output "$MAGI2_SAMPLE_DIR" "$@"
    fi
    exec python -m torch.distributed.run --standalone --nproc_per_node="$MAGI2_W4A8_NPROC" --module inference.pipeline.entry \
        --no-enhance --output "$MAGI2_SAMPLE_DIR" "$@"
fi
case "${1:-}" in
    -h|--help) exec python -m inference.pipeline.entry --help ;;
    --preflight) exec python opt/preflight.py ;;
esac
plan_only=0
check_only=0
if [[ "${1:-}" == "--plan" ]]; then plan_only=1; shift; fi
if [[ "${1:-}" == "--check" ]]; then check_only=1; shift; fi
if [[ $# == 0 ]]; then
    set -- --prompt 'A red fox walks through fresh snow among pine trees. Only soft footsteps and wind, no music.' \
           --resolution 540p --fps 12.5 --seconds 2 --seed 42
fi
args=(--no-enhance --output "$MAGI2_SAMPLE_DIR" "$@")
if (( ! plan_only )); then
    python fetch.py --check || { echo 'Weights pending. Check MAGI2_CKPT_ROOT'; exit 74; }
    if (( ! check_only )); then
        source devices.sh
        available=$(awk '$1=="MemAvailable:" {printf "%.0f", $2*1024}' /proc/meminfo)
        if [[ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]]; then
            limit=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)
            used=$(awk '$1=="total_rss"{print $2}' /sys/fs/cgroup/memory/memory.stat)
            if (( limit - used < available )); then available=$((limit-used)); fi
        fi
        required=250000000000
        if [[ "$MAGI2_W8A8" == 1 && -z "${MAGI2_W8A8_CACHE:-}" ]]; then required=620000000000; fi
        if (( available < required )); then echo "Waiting for host RAM. Available $available, required $required bytes"; exit 75; fi
    fi
fi
python - "${args[@]}" <<'PY'
import os, pathlib
from inference.model.hybrid_attention import AttentionPlan
from inference.model.teacache import TeaCache
from inference.model.expert_pool import limits
from inference.pipeline import entry
from inference.common.magi2_config import load_config
assert pathlib.Path(entry.__file__).resolve().parents[2] == pathlib.Path("opt").resolve()
args=entry.parse_args()
cfg=load_config(args.config)
steps=cfg.evaluation_config.num_inference_steps
for name in ("MAGI2_WARMUP","MAGI2_W8A8","MAGI2_W8A8_DENSE","MAGI2_ASCEND_GMM","MAGI2_PREFETCH","MAGI2_PARALLEL_VAE",
             "MAGI2_ASCEND_FUSIONS","MAGI2_PROTECT_FIRST_FRAME"):
    if os.getenv(name,"1") not in ("0","1"): raise SystemExit(f"{name} must be 0 or 1")
from inference.model.mhc_backend import library
if os.getenv("MAGI2_ROPE") not in ("native","lightx2v","complex64"): raise SystemExit("Invalid MAGI2_ROPE")
if os.getenv("MAGI2_MHC") not in ("auto","ascendc","official","graph","eager"): raise SystemExit("Invalid MAGI2_MHC")
if os.getenv("MAGI2_MHC")=="ascendc" and not library().is_file(): raise SystemExit("Build opt/native/mhc/build.sh first")
print(f"mHC local library present={library().is_file()} RoPE={os.getenv('MAGI2_ROPE')}")
plan=AttentionPlan.from_env()
from inference.infra.parallel import attention_sp
from inference.pipeline.pipeline import latent_lengths, resolve_size
width,height=resolve_size(args.resolution,args.aspect_ratio)
stride=cfg.evaluation_config.vae_stride
frames,_=latent_lengths(args.seconds,args.fps,stride[0])
video_tokens=frames*(width//stride[2])*(height//stride[1])
print(f"Attention SP={attention_sp(plan.stage(0, video_tokens))} video_tokens={video_tokens} mode={plan.mode} (KV applies only to full)")
tea=TeaCache.from_env(steps=steps,video_rows=1,audio_rows=1)
if os.getenv("MAGI2_MOE_ROUTE") not in ("auto","init","permute","cpu"): raise SystemExit("Invalid MAGI2_MOE_ROUTE")
res_val = os.getenv('MAGI2_EXPERT_RESIDENT_GIB', 'auto'); limits(1,1,0, 16.0 if res_val=='auto' else float(res_val), float(os.getenv('MAGI2_HBM_RESERVE_GIB')), False)
print(f"SP=8 EP=8 CFG=1 mode={os.getenv('MAGI2_PARALLEL')} route={os.getenv('MAGI2_MOE_ROUTE')} "
      f"GMM={os.getenv('MAGI2_ASCEND_GMM','1')} fusions={os.getenv('MAGI2_ASCEND_FUSIONS')} "
      f"mhc={os.getenv('MAGI2_MHC')} warmup={os.getenv('MAGI2_WARMUP')} parallel_vae={os.getenv('MAGI2_PARALLEL_VAE')} export={os.getenv('MAGI2_SR_EXPORT','0')}")
print(f"W8A8 expert resident cap={os.getenv('MAGI2_EXPERT_RESIDENT_GIB')} GiB reserve={os.getenv('MAGI2_HBM_RESERVE_GIB')} "
      f"GiB prefetch={os.getenv('MAGI2_PREFETCH')} protect_first_frame={plan.protect_first_frame} "
      f"TeaCache={tea.enabled}")
print(" | ".join(f"{i+1}={plan.stage(i, video_tokens)}" for i in range(steps)))
print(f"keep spark={plan.spark_keep} block={plan.block_keep} TeaCache={tea.threshold} max_skip={tea.max_skip}")
print(f"W8A8 routed={os.environ['MAGI2_W8A8']} dense={os.environ['MAGI2_W8A8_DENSE']}")
print(f"ranks=8 {args.resolution} {args.fps:g} fps {args.seconds:g}s seed={args.seed} output={args.output}")
PY
if (( plan_only )); then exit 0; fi
python opt/preflight.py --complete
if (( check_only )); then exit 0; fi
exec python -m torch.distributed.run --standalone --nproc_per_node=8 --module inference.pipeline.entry "${args[@]}"
