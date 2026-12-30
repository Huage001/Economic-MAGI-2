"""Convert MAGI-2 BF16 to NVFP4+H32, one complete 256-expert head per file.

Use python -m quant.quantize_magi2_4bit or torchrun --nproc-per-node=8
-m quant.quantize_magi2_4bit after sourcing env.sh. Rerun to resume.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from datetime import timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import torch
import torch.distributed as dist
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from quant import nvfp4 as fp
else:
    from . import nvfp4 as fp

INDEX = "model.safetensors.index.json"
AUDIO = "audio_latent_stats.safetensors"
SUFFIXES = (".moe_mlp.W_gate_up", ".moe_mlp.W_down")
MODES = ("none", "head025", "head050", "expert025", "expert050")
HEAD = fp.EXPERTS_PER_HEAD
PROGRESS = ".nvfp4-conversion.json"


def _write_json(path, doc):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, path)


def _file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _payload(tensors):
    digest = hashlib.sha256()
    for key, t in sorted(tensors.items()):
        digest.update(str((key, t.dtype, tuple(t.shape))).encode())
        digest.update(t.reshape(-1).view(torch.uint8).numpy().data)
    return digest.hexdigest()


def _save(path, tensors, fingerprint):
    tmp = path.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp), metadata={"conversion": fingerprint, "file": path.name,
                                           "sha256": _payload(tensors)})
    os.replace(tmp, path)


def _done(path, fingerprint):
    if not path.is_file():
        return False
    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("conversion") != fingerprint or meta.get("file") != path.name:
                return False
            return meta.get("sha256") == _payload({k: f.get_tensor(k) for k in f.keys()})
    except (SafetensorError, OSError, ValueError):
        return False


def _inv(weights, amax, mode, chunk):
    if mode == "none":
        return None
    if mode not in MODES or amax is None or amax.shape != (weights.size(0), weights.size(2)):
        raise ValueError("SmoothQuant expects activation amax [experts, input_channels]")
    a = amax.float()
    if not torch.isfinite(a).all() or (a < 0).any():
        raise ValueError("Calibration amax must be finite and nonnegative")
    # Reduce in chunks on the CPU mmap. A head-wide scale must not depend on
    # --chunk-experts, and the GPU should only receive each weight once.
    peak = torch.cat([part.abs().amax(1) for part in weights.split(chunk)]).float()
    if mode.startswith("head"):
        peak, a = peak.amax(0, keepdim=True), a.amax(0, keepdim=True)
    inv = (peak / a.clamp_min(1e-12)).sqrt()
    if mode.endswith("025"):
        inv.sqrt_()
    return torch.where((a > 0) & (peak > 0), inv.clamp_(1 / 32, 32), 1.0).bfloat16()


@torch.no_grad()
def quantize_head(weights, amax, mode, device, chunk):
    e, n, k = weights.shape
    if e != HEAD or not n or not k or k % fp.HADAMARD or chunk <= 0:
        raise ValueError("Expected one complete 256-expert head with H32-compatible channels")
    inv = _inv(weights, amax, mode, chunk)
    out = {
        "q": torch.empty((e, n, k // 2), dtype=torch.uint8),
        "scale": torch.empty((e, n, k // fp.BLOCK_SIZE), dtype=torch.uint8),
        "global_scale": torch.empty((e,), dtype=torch.float32),
    }
    if inv is not None:
        out["inv"] = inv
        inv = inv.to(device=device, dtype=torch.float32)
    for start in range(0, e, chunk):
        part = slice(start, start + chunk)
        w = weights[part].to(device)
        if inv is not None:
            s = inv if inv.size(0) == 1 else inv[part]
            w = w.float() / s[:, None, :]
        rotated = fp.rotate_h32(w.bfloat16())
        del w
        q, scale, global_scale = fp.quantize_fp4(rotated)
        out["q"][part].copy_(q)
        out["scale"][part].copy_(scale)
        out["global_scale"][part].copy_(global_scale)
        del q, scale, global_scale, rotated
    if not torch.isfinite(out["global_scale"]).all():
        raise ValueError("Non-finite weight or overflow after smoothing and H32 rotation")
    return out


def _plan(args, calib):
    src = args.source
    files = defaultdict(list)
    for key, name in json.loads((src / INDEX).read_text())["weight_map"].items():
        if not (src / name).resolve().is_relative_to(src):
            raise ValueError(f"Shard outside source directory: {name}")
        files[name].append(key)
    dense_map, banks, stamps = {}, {}, {}
    jobs = []
    for number, (name, keys) in enumerate(sorted(files.items())):
        shard = src / name
        st = shard.stat()
        stamps[name] = [st.st_size, st.st_mtime_ns]
        dense = sorted(key for key in keys if not key.endswith(SUFFIXES))
        target = f"dense-{number:04d}.safetensors"
        for key in dense:
            dense_map[key] = target
        experts = sorted(set(keys) - set(dense))
        jobs.append((name, target, dense, experts))
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            if set(keys) - set(f.keys()):
                raise ValueError(f"Source index refers to missing tensors in {name}")
            for key in experts:
                sl = f.get_slice(key)
                e, n, k = sl.get_shape()
                if (sl.get_dtype() not in ("BF16", "F16", "F32") or min(e, n, k) <= 0
                        or e % HEAD or k % fp.HADAMARD):
                    raise ValueError(f"Invalid expert layout for {key}")
                mode = args.smooth_dn if key.endswith("W_down") else args.smooth_gu
                if mode != "none":
                    if calib is None or key not in calib.keys():
                        raise ValueError(f"Missing calibration amax for {key}")
                    view = calib.get_slice(key)
                    if view.get_shape() != [e, k] or view.get_dtype() not in ("BF16", "F16", "F32"):
                        raise ValueError(f"Expected floating-point calibration [{e}, {k}] for {key}")
                parts = [[a, a + HEAD, f"experts-{len(banks):03d}-{a:06d}.safetensors"]
                         for a in range(0, e, HEAD)]
                banks[key] = dict(shape=[e, n, k], parts=parts, smooth=mode)
    if not banks:
        raise ValueError("Source contains no MAGI-2 MoE banks")
    manifest = dict(format=fp.FORMAT, hadamard=fp.HADAMARD, block_size=fp.BLOCK_SIZE,
                    smooth_gu=args.smooth_gu, smooth_dn=args.smooth_dn, banks=banks)
    # Bind every part to its source index, shard identity, calibration and recipe.
    # Neither world size nor chunk size changes the quantization algorithm.
    config = dict(manifest=manifest, source=str(src), shards=stamps, index=_file_digest(src / INDEX),
                  audio=_file_digest(src / AUDIO), calibration=_file_digest(args.calib) if calib else None)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    marker = args.dest / PROGRESS
    if marker.exists():
        if json.loads(marker.read_text()).get("fingerprint") != fingerprint:
            raise ValueError("NVFP4 source or conversion settings changed. Use a new destination")
    else:
        if any(p.name not in (".nvfp4.lock", PROGRESS + ".tmp") for p in args.dest.iterdir()):
            raise ValueError("Destination contains untracked files. Use a new, empty directory")
        _write_json(marker, dict(fingerprint=fingerprint, **config))
    # Only a completed run may advertise a loadable checkpoint.
    (args.dest / fp.MANIFEST).unlink(missing_ok=True)
    return manifest, dense_map, jobs, fingerprint


def _convert_shard(args, calib, device, manifest, job, fingerprint):
    name, target, dense, experts = job
    made = skipped = 0
    with safe_open(str(args.source / name), framework="pt", device="cpu") as f:
        if dense and not _done(args.dest / target, fingerprint):
            _save(args.dest / target, {k: f.get_tensor(k) for k in dense}, fingerprint)
        for key in experts:
            bank = manifest["banks"][key]
            sl = f.get_slice(key)
            for a, b, filename in bank["parts"]:
                path = args.dest / filename
                if _done(path, fingerprint):
                    skipped += 1
                    continue
                amax = calib.get_slice(key)[a:b] if bank["smooth"] != "none" else None
                tensors = quantize_head(sl[a:b], amax, bank["smooth"], device, args.chunk_experts)
                _save(path, tensors, fingerprint)
                del tensors
                made += 1
    return made, skipped


def convert(args):
    args.source, args.dest = args.source.resolve(), args.dest.resolve()
    if args.source == args.dest or args.chunk_experts < 1:
        raise ValueError("Use a distinct destination and positive --chunk-experts")
    if args.calib is None and (args.smooth_gu, args.smooth_dn) != ("none", "none"):
        raise ValueError("Smoothing requires --calib. To omit calibration use --smooth-gu none --smooth-dn none")
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    kind = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(kind, local_rank) if kind == "cuda" else torch.device("cpu")
    if kind == "cuda":
        torch.cuda.set_device(device)
    with ExitStack() as stack:
        if world > 1:
            # Only metadata and completion signals cross ranks, never weight tensors.
            dist.init_process_group("gloo", timeout=timedelta(hours=24))
            stack.callback(dist.destroy_process_group)
        calib = (stack.enter_context(safe_open(str(args.calib), framework="pt", device="cpu"))
                 if args.calib is not None else None)
        plan = [None]
        if rank == 0:
            args.dest.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context((args.dest / ".nvfp4.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan[0] = _plan(args, calib)
        if world > 1:
            dist.broadcast_object_list(plan, src=0)
        manifest, dense_map, jobs, fingerprint = plan[0]
        for index in range(rank, len(jobs), world):
            made, skipped = _convert_shard(args, calib, device, manifest, jobs[index], fingerprint)
            print(f"[NVFP4 rank {rank}] {index+1}/{len(jobs)} {jobs[index][0]} "
                  f"heads={made} reused={skipped}", flush=True)
        if world > 1:
            dist.barrier()
        if rank == 0:
            for name in (AUDIO, "LICENSE", "NOTICE"):
                if name != AUDIO and not (args.source / name).is_file():
                    continue
                tmp = args.dest / (name + ".tmp")
                shutil.copyfile(args.source / name, tmp)
                os.replace(tmp, args.dest / name)
            _write_json(args.dest / INDEX, {"weight_map": dense_map})
            _write_json(args.dest / fp.MANIFEST, manifest)
            print(f"[NVFP4] Committed {len(manifest['banks'])} banks to {args.dest}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original BF16 base directory")
    parser.add_argument("--dest", type=Path, required=True, help="Separate NVFP4 checkpoint directory")
    parser.add_argument("--calib", type=Path, help="Activation amax safetensors keyed by original MoE bank name")
    parser.add_argument("--smooth-gu", choices=MODES, default="head025")
    parser.add_argument("--smooth-dn", choices=MODES, default="none")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--chunk-experts", type=int, default=8, help="Expert batch per device, separate from head size")
    return parser.parse_args(argv)


if __name__ == "__main__":
    convert(parse_args())
