"""Convert official MAGI-2 BF16 shards to self-contained Ascend 950 MXFP4-H32 weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import defaultdict
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file

from inference.infra.mxfp4_manifest import (
    AUDIO, BANK_SHAPES, EXPERTS_PER_HEAD, FORMAT, INDEX, MANIFEST, SMOOTH_GU, read_manifest,
)
from inference.model.mxfp4_moe import get_h32


def atomic_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def write_shard(path, tensors):
    tmp = path.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp))
    os.replace(tmp, path)


def validate_calibration(path):
    """Check gate/up statistics before spending time or disk space on conversion."""
    with safe_open(path, framework="pt", device="cpu") as src:
        for key, (experts, _, width) in BANK_SHAPES.items():
            if not key.endswith("W_gate_up"):
                continue
            t = src.get_tensor(key)
            if t.shape != (experts, width) or not t.is_floating_point():
                raise ValueError(f"Expected floating point [{experts}, {width}] activation peaks at {key}")
            lo, hi = torch.aminmax(t)
            if not torch.isfinite(lo) or not torch.isfinite(hi) or lo < 0:
                raise ValueError(f"Nonfinite or negative calibration values in {key}")
            if not t.reshape(experts // EXPERTS_PER_HEAD, -1).amax(dim=1).gt(0).all():
                raise ValueError(f"Missing calibration for at least one head in {key}")


def smooth_inverse(weight, amax, mode):
    """One [1,K] BF16 activation multiplier per head, shared by all 256 experts."""
    w_peak = weight.abs().amax(dim=(0, 1)).unsqueeze(0)
    a_peak = amax.to(weight.device, dtype=torch.float32).amax(dim=0, keepdim=True)
    ratio = (w_peak / a_peak.clamp_min(1e-12)).sqrt()
    if mode == "head025":
        ratio = ratio.sqrt()
    inv = torch.where((a_peak > 0) & (w_peak > 0), ratio.clamp(1 / 32, 32), 1.0)
    return inv.to(torch.bfloat16).contiguous()


@torch.no_grad()
def quantize_head(weight, amax, mode):
    import torch_npu

    experts, n, k = weight.shape
    out = {}
    if mode != "none":
        wf = weight.float()
        inv = smooth_inverse(wf, amax, mode)
        weight = (wf / inv.float()[:, None, :]).to(torch.bfloat16)
        out["inv"] = inv.cpu()
        del wf
    rotated = (weight.reshape(-1, 32) @ get_h32(weight.device)).reshape(experts, n, k)
    qw, sw = torch_npu.npu_dynamic_mx_quant(
        rotated.transpose(1, 2).contiguous(), axis=-2,
        dst_type=torch_npu.float4_e2m1fn_x2, block_size=32,
    )
    out["qw"] = qw.view(torch.uint8).cpu().contiguous()
    out["sw"] = sw.view(torch.uint8).cpu().contiguous()
    if out["qw"].shape != (experts, k, n // 2) or out["sw"].shape != (experts, k // 64, n, 2):
        raise ValueError("Unexpected npu_dynamic_mx_quant packing for MXFP4-H32")
    return out


def plan(source, smooth_gu):
    by_file = defaultdict(list)
    weight_map = json.loads((source / INDEX).read_text())["weight_map"]
    for key, filename in weight_map.items():
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Invalid source shard name {filename}")
        by_file[source / filename].append(key)
    shards = sorted(by_file.items())
    dense, banks = {}, {}
    for i, (_, names) in enumerate(shards):
        for key in sorted(names):
            if not key.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down")):
                dense[key] = f"dense-{i:04d}.safetensors"
                continue
            shape = BANK_SHAPES[key]
            banks[key] = {
                "shape": shape,
                "smooth": smooth_gu if key.endswith("W_gate_up") else "none",
                "parts": [
                    [e, e + EXPERTS_PER_HEAD, f"experts-{len(banks):03d}-{e:06d}.safetensors"]
                    for e in range(0, shape[0], EXPERTS_PER_HEAD)
                ],
            }
    if not dense or banks.keys() != BANK_SHAPES.keys():
        raise ValueError("Expected dense weights and all 72 MAGI-2 MoE banks")
    manifest = dict(format=FORMAT, hadamard=32, block_size=32, smooth_gu=smooth_gu, smooth_dn="none", banks=banks)
    return shards, dense, manifest


def prepare_dest(source, dest, calib, shards, manifest):
    """Resume only the same input set and recipe. Never mix in unrelated weights."""
    dest.mkdir(parents=True, exist_ok=True)
    state = dest / ".mxfp4-conversion.json"
    signature = hashlib.sha256((source / INDEX).read_bytes())
    for path in [source / AUDIO, *(s[0] for s in shards)]:
        info = path.stat()
        signature.update(f"{path.name}|{info.st_size}|{info.st_mtime_ns}".encode())
    if calib is not None:
        validate_calibration(calib)
        with calib.open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                signature.update(block)
    settings = dict(source=signature.hexdigest(), format=FORMAT, smooth_gu=manifest["smooth_gu"])
    if state.is_file():
        if json.loads(state.read_text()) != settings:
            raise ValueError(f"Inputs or calibration changed. Choose an empty destination instead of {dest}")
    elif any(dest.iterdir()):
        raise ValueError(f"Use an empty output directory, or one created by this converter: {dest}")
    else:
        atomic_json(state, settings)


def convert_shard(path, names, dense, banks, dest, device, calib):
    with safe_open(path, framework="pt", device="cpu") as src:
        dense_names = [name for name in names if name in dense]
        if dense_names:
            target = dest / dense[dense_names[0]]
            if not target.is_file():
                write_shard(target, {k: src.get_tensor(k) for k in dense_names})
        for key in sorted(set(names) - set(dense_names)):
            bank = banks[key]
            w = src.get_slice(key)
            if w.get_shape() != bank["shape"] or w.get_dtype() != "BF16":
                raise ValueError(f"Expected BF16 {bank['shape']} for {key}")
            amax = None if bank["smooth"] == "none" else calib.get_slice(key)
            if amax is not None and amax.get_shape() != [bank["shape"][0], bank["shape"][2]]:
                raise ValueError(f"Invalid calibration geometry for {key}")
            for start, end, filename in bank["parts"]:
                if (dest / filename).is_file():
                    continue
                peak = amax[start:end] if amax is not None else None
                weight = w[start:end].to(device, non_blocking=True)
                write_shard(dest / filename, quantize_head(weight, peak, bank["smooth"]))


def main():
    ckpt = Path(os.getenv("MAGI2_CKPT_ROOT", "ckpt"))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path(os.getenv("MAGI2_BF16_DIR", ckpt / "base")))
    p.add_argument("--dest", type=Path, default=Path(os.getenv("MAGI2_MXFP4_DIR", ckpt / "mxfp4")))
    p.add_argument("--calib", type=Path, help="Safetensors of per-expert gate/up input activation maxima")
    p.add_argument("--smooth-gu", choices=SMOOTH_GU, default=os.getenv("MAGI2_MXFP4_SMOOTH", "head025"))
    args = p.parse_args()
    if args.smooth_gu not in SMOOTH_GU:
        p.error(f"Unsupported MAGI2_MXFP4_SMOOTH value {args.smooth_gu}")
    if args.smooth_gu != "none":
        args.calib = args.calib or Path(os.getenv("MAGI2_MXFP4_CALIB", ckpt / "calib_amax.safetensors"))
        if not args.calib.is_file():
            p.error(f"Missing {args.calib}. Run python -m quant.collect_calib_amax first, "
                    "or explicitly choose --smooth-gu none")
    if args.smooth_gu == "none" and args.calib is not None:
        p.error("Do not pass --calib with --smooth-gu none")
    if int(os.environ.get("WORLD_SIZE", "1")) not in (1, 2, 4, 8):
        p.error("Use 1, 2, 4 or 8 ranks")
    shards, dense, manifest = plan(args.source, args.smooth_gu)

    import torch_npu  # noqa: F401  Register NPU and HCCL.

    rank = int(os.getenv("RANK", "0"))
    ws = int(os.getenv("WORLD_SIZE", "1"))
    device = torch.device("npu", int(os.getenv("LOCAL_RANK", "0")))
    torch.npu.set_device(device)
    if ws > 1:
        dist.init_process_group("hccl", timeout=timedelta(hours=4))
    try:
        if rank == 0:
            prepare_dest(args.source, args.dest, args.calib, shards, manifest)
        if ws > 1:
            dist.barrier()
        with (safe_open(args.calib, framework="pt") if args.calib else nullcontext()) as calib:
            for i in range(rank, len(shards), ws):
                path, names = shards[i]
                convert_shard(path, names, dense, manifest["banks"], args.dest, device, calib)
                print(f"[rank {rank}] {path.name} ({i+1}/{len(shards)}) done", flush=True)
        if ws > 1:
            dist.barrier()
        if rank == 0:
            for name in (AUDIO, "LICENSE", "NOTICE"):
                if (args.source / name).is_file():
                    shutil.copyfile(args.source / name, args.dest / name)
            atomic_json(args.dest / INDEX, {"weight_map": dense})
            atomic_json(args.dest / MANIFEST, manifest)
            read_manifest(args.dest)
            print(f"MXFP4-H32 checkpoint ready at {args.dest}", flush=True)
    finally:
        if ws > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
