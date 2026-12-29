# Sourced by opt/run_fast.sh and opt/serve_magi2.sh for --quant w4a8 (W4A8-ConvRot + Ascend C + Rust 1/2/4/8-card engine).
case "${MAGI2_QUANT:-}" in
    w4a8) ;;
    *) return 0 ;;
esac

export MAGI2_QUANT=w4a8
if [[ -z "${MAGI2_W4A8_DIR:-}" ]]; then
    MAGI2_W4A8_DIR="$MAGI2_CKPT_ROOT/w4a8"
    _w4a8_sibling="$(dirname "$MAGI2_ASSETS")/MAGI-2-W4A8-ConvRot/base"
    if [[ ! -f "$MAGI2_W4A8_DIR/model.safetensors.index.json" && -f "$_w4a8_sibling/model.safetensors.index.json" ]]; then
        MAGI2_W4A8_DIR="$_w4a8_sibling"
    fi
    unset _w4a8_sibling
fi
export MAGI2_W4A8_DIR

_w4a8_visible="${MAGI2_DEVICES:-${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
IFS="," read -r -a _w4a8_devs <<< "$_w4a8_visible"
_w4a8_nproc="${#_w4a8_devs[@]}"

# Auto-select Rust 3-stream NUMA engine on 1/2/4 cards (streaming + HBM hybrid),
# and 100% HBM-resident Python+Ascend C W4A8MoEPool on 8 cards (overrideable via MAGI2_RUST_MOE).
case "$_w4a8_nproc" in
    1)
        export MAGI2_RUST_MOE="${MAGI2_RUST_MOE:-1}"
        export MAGI2_W4A8_RESERVE_GIB="${MAGI2_W4A8_RESERVE_GIB:-20.0}"
        export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-stream}"
        ;;
    2)
        export MAGI2_RUST_MOE="${MAGI2_RUST_MOE:-1}"
        export MAGI2_W4A8_RESERVE_GIB="${MAGI2_W4A8_RESERVE_GIB:-16.0}"
        export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-stream}"
        ;;
    4)
        export MAGI2_RUST_MOE="${MAGI2_RUST_MOE:-1}"
        export MAGI2_W4A8_RESERVE_GIB="${MAGI2_W4A8_RESERVE_GIB:-18.0}"
        export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-pp_w8a8}"
        ;;
    8)
        export MAGI2_RUST_MOE="${MAGI2_RUST_MOE:-0}"
        export MAGI2_W4A8_RESERVE_GIB="${MAGI2_W4A8_RESERVE_GIB:-10.5}"
        export MAGI2_TEXT_MODE="${MAGI2_TEXT_MODE:-stream}"
        ;;
    *)
        echo "W4A8-ConvRot requires 1, 2, 4, or 8 distinct local NPUs; got $_w4a8_nproc ($_w4a8_visible)." >&2
        unset _w4a8_visible _w4a8_devs _w4a8_nproc
        return 64
        ;;
esac
export MAGI2_W4A8_NPROC="$_w4a8_nproc"
unset _w4a8_visible _w4a8_devs _w4a8_nproc

# CRITICAL: disable torch_npu async CPU TaskQueue whenever raw aclrtStream is used by Rust!
if [[ "$MAGI2_RUST_MOE" == 1 ]]; then
    export TASK_QUEUE_ENABLE=0
fi

export MAGI2_W8A8=0 MAGI2_PREFETCH=0 MAGI2_EXPERT_RESIDENT_GIB=0
export MAGI2_W8A8_DENSE="${MAGI2_W8A8_DENSE:-1}"
export MAGI2_W8A8_NZ="${MAGI2_W8A8_NZ:-1}"
export MAGI2_W4A8_ASCENDC="${MAGI2_W4A8_ASCENDC:-1}"
export MAGI2_W4A8_NZ="${MAGI2_W4A8_NZ:-1}"
export MAGI2_W4A8_UNPACK_MODE="${MAGI2_W4A8_UNPACK_MODE:-f16}"
export MAGI2_W4A8_FUSED="${MAGI2_W4A8_FUSED:-1}"
export MAGI2_W4A8_DENSE_MODE="${MAGI2_W4A8_DENSE_MODE:-auto}"
export MAGI2_TEACACHE_THRESHOLD="${MAGI2_TEACACHE_THRESHOLD:-0.25}"
export MAGI2_MOE_CHUNK="${MAGI2_MOE_CHUNK:-32768}"
export MAGI2_OFFLOAD_NON_DIT="${MAGI2_OFFLOAD_NON_DIT:-1}"
export MAGI2_PARALLEL_VAE="${MAGI2_PARALLEL_VAE:-1}"
export MAGI2_PARTIAL_LAYERS=off
export MAGI2_RESIDENT_SR="${MAGI2_RESIDENT_SR:-0}"

w4a8_validate_devices() {
    local visible="${MAGI2_DEVICES:-${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
    local -a devs
    IFS="," read -r -a devs <<< "$visible"
    local n="${#devs[@]}"
    if (( n != 1 && n != 2 && n != 4 && n != 8 )); then
        echo "W4A8-ConvRot requires 1, 2, 4, or 8 NPU IDs, got $n ($visible)." >&2
        return 64
    fi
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
    export MAGI2_DEVICES="$visible"
    export ASCEND_RT_VISIBLE_DEVICES="$visible"
    export MAGI2_W4A8_NPROC="$n"
}

check_w4a8_devices() {
    w4a8_validate_devices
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

prepare_w4a8() {
    local mode="${1:-check}"
    w4a8_validate_devices
    python - "$mode" <<'PY'
import json, os, sys
from pathlib import Path

mode = sys.argv[1]
home = Path(os.environ["MAGI2_HOME"])
w4a8_dir = Path(os.environ["MAGI2_W4A8_DIR"])
ckpt_root = Path(os.environ["MAGI2_CKPT_ROOT"])
nproc = int(os.environ["MAGI2_W4A8_NPROC"])
rust_moe = os.environ.get("MAGI2_RUST_MOE", "0") == "1"
dense_mode = os.environ.get("MAGI2_W4A8_DENSE_MODE", "auto")
bf16_dir = Path(os.environ.get("MAGI2_W4A8_BF16_DIR") or (ckpt_root / "base"))
has_bf16 = (bf16_dir / "model.safetensors.index.json").is_file()
eff_dense = ("hybrid_attn_mlps" if has_bf16 else "w4a8") if dense_mode == "auto" else dense_mode

libs = {
    "unpack": home / "libexec/libw4a8_unpack_910b3.so",
    "fused": home / "libexec/libw4a8_fused_910b3.so",
    "c_api": home / "libexec/libmagi2_ascendc_c.so",
    "rust": home / "libexec/libmagi2_rust_engine.so",
}
print(
    f"[w4a8] devices={os.environ['MAGI2_DEVICES']} (NPROC={nproc}) "
    f"engine={'RustW4A8MoEPool' if rust_moe else 'W4A8MoEPool'} "
    f"dense={eff_dense} (req={dense_mode}) text={os.environ.get('MAGI2_TEXT_MODE')} "
    f"unpack={os.environ.get('MAGI2_W4A8_UNPACK_MODE')} nz={os.environ.get('MAGI2_W4A8_NZ')} "
    f"fused={os.environ.get('MAGI2_W4A8_FUSED')} reserve={os.environ.get('MAGI2_W4A8_RESERVE_GIB')} GiB "
    f"TASK_QUEUE_ENABLE={os.environ.get('TASK_QUEUE_ENABLE', 'default')}"
)
print(f"[w4a8] checkpoint={w4a8_dir}")
print("[w4a8] libs: " + " ".join(f"{k}={'OK' if p.is_file() else 'MISSING'}" for k, p in libs.items()))
if mode == "plan":
    sys.exit(0)

errors = []
idx_path = w4a8_dir / "model.safetensors.index.json"
if not idx_path.is_file():
    errors.append(f"Missing W4A8 index: {idx_path} (set MAGI2_W4A8_DIR)")
else:
    wmap = json.loads(idx_path.read_text()).get("weight_map", {})
    if not any(k.endswith(".comfy_quant") for k in wmap):
        errors.append(f"{idx_path} does not contain .comfy_quant keys (not a W4A8-ConvRot checkpoint)")
    missing_shards = sorted({s for s in wmap.values() if not (w4a8_dir / s).is_file()})
    if missing_shards:
        errors.append(f"Missing {len(missing_shards)} W4A8 shards in {w4a8_dir}, e.g. {missing_shards[:3]}")

stats_candidates = [w4a8_dir / "audio_latent_stats.safetensors", ckpt_root / "base/audio_latent_stats.safetensors"]
if not any(p.is_file() for p in stats_candidates):
    errors.append(f"Missing audio_latent_stats.safetensors (checked {[str(p) for p in stats_candidates]})")

if rust_moe and not (libs["rust"].is_file() and libs["c_api"].is_file()):
    errors.append("MAGI2_RUST_MOE=1 requires libexec/libmagi2_rust_engine.so and libexec/libmagi2_ascendc_c.so (run bash opt/native/build_w4a8_all.sh)")
if os.environ.get("MAGI2_W4A8_ASCENDC", "1") == "1" and not libs["unpack"].is_file():
    errors.append("Missing libexec/libw4a8_unpack_910b3.so (run bash opt/native/build_w4a8_all.sh)")
if dense_mode not in ("auto", "w4a8") and not has_bf16:
    errors.append(f"MAGI2_W4A8_DENSE_MODE={dense_mode} requires BF16 base at {bf16_dir}")

for label, p in (
    ("text_encoder", ckpt_root / "text_encoder/model.safetensors.index.json"),
    ("turbo_vae", ckpt_root / "turbo_vae/model.safetensors"),
    ("ear_vae", ckpt_root / "ear_vae/pretrained_weight/ear_vae_44k.pyt"),
):
    if not p.is_file():
        errors.append(f"Missing auxiliary asset ({label}): {p}")

if errors:
    for e in errors:
        print(f"[w4a8][ERROR] {e}", file=sys.stderr)
    sys.exit(74)
print("[w4a8] preflight check passed.")
PY
}
