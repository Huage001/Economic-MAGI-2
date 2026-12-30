"""Shard-bounded, resumable post-training conversion. Never modifies the source."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .quant import BF, FORMAT, quantize_bank

INDEX = "model.safetensors.index.json"
MANIFEST = "magi2_int4.json"
AUDIO = "audio_latent_stats.safetensors"
SUFFIXES = (".moe_mlp.W_gate_up", ".moe_mlp.W_down")


def atomic_json(path, doc):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def write_shard(path, tensors):
    temp = path.with_suffix(".safetensors.tmp")
    save_file(tensors, str(temp))
    os.replace(temp, path)


def confined(root, rel):
    p = (Path(root) / rel).resolve()
    if not p.is_relative_to(Path(root).resolve()):
        raise ValueError(f"path outside checkpoint: {rel}")
    return p


def source_files(source):
    by_file = defaultdict(list)
    mapping = json.loads((source / INDEX).read_text())["weight_map"]
    for name, file in mapping.items():
        by_file[confined(source, file)].append(name)
    if not any(name.endswith(SUFFIXES) for name in mapping):
        raise ValueError("no MAGI-2 routed expert weights in index")
    for name in mapping:
        if name.endswith(SUFFIXES):
            prefix = name.rsplit(".", 1)[0]
            if any(f"{prefix}.{leaf}" not in mapping for leaf in ("W_gate_up", "W_down")):
                raise ValueError(f"incomplete expert pair {prefix}")
    return sorted(by_file.items())


def calibrated_bank(weights, peaks, device):
    # File layout is independent of the accelerator memory budget.
    size = int(os.getenv("RR_SUB_BATCH", "16"))
    if size < 1:
        raise ValueError("RR_SUB_BATCH must be positive")
    outputs = defaultdict(list)
    for lo in range(0, len(weights), size):
        sl = slice(lo, lo + size)
        parts = quantize_bank(weights[sl].to(device), amax=peaks[sl], mse_fit=True)
        for name, value in parts.items():
            outputs[name].append(value.cpu())
    return {name: torch.cat(values, 0) for name, values in outputs.items()}


def validate_calibration(path, paths):
    with safe_open(str(path), framework="pt") as stats:
        expected = {key for _, names in paths for key in names if key.endswith(SUFFIXES)}
        if set(stats.keys()) != expected:
            raise ValueError("Expected exactly one activation tensor per expert projection")
        for filename, names in paths:
            with safe_open(str(filename), framework="pt") as weights:
                for key in expected.intersection(names):
                    e, _, k = weights.get_slice(key).get_shape()
                    value = stats.get_tensor(key)
                    if (value.shape != (e, k) or not value.is_floating_point()
                            or not value.isfinite().all() or value.min() < 0 or value.max() == 0):
                        raise ValueError(f"Expected finite non-negative [{e}, {k}] calibration with observed rows for {key}")


def convert(source, dest, *, device="cpu", rank=0, batch=64, calibration=None, resume=False, mse_fit=False):
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if source == dest or source.is_relative_to(dest) or dest.is_relative_to(source):
        raise ValueError("use separate, non-nested source and destination directories")
    if batch < 1 or not 0 <= rank <= 32:
        raise ValueError("batch must be positive, rank in [0,32]")
    paths = source_files(source)
    if not (source / AUDIO).is_file():
        raise FileNotFoundError(source / AUDIO)
    spec = {"format": FORMAT, "source": str(source), "rank": rank, "batch": batch,
            "index_sha256": hashlib.sha256((source/INDEX).read_bytes()).hexdigest(),
            "files": {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p, _ in paths}}
    recipe = {}
    if mse_fit:
        if rank or not calibration:
            raise ValueError("G64 MSE fitting requires rank 0 and per-expert calibration")
        validate_calibration(calibration, paths)
        recipe = {"mse_fit": True, "smooth_alpha": 0.5}
        spec.update(recipe, device=device)
    if calibration:
        cal = Path(calibration).resolve()
        stat = cal.stat()
        spec["calibration"] = [str(cal), stat.st_size, stat.st_mtime_ns]
    dest.mkdir(parents=True, exist_ok=True)
    progress = dest / "conversion.json"
    if (dest / MANIFEST).exists():
        raise FileExistsError(f"completed output already exists at {dest}")
    if any(dest.iterdir()):
        if not resume or not progress.is_file() or json.loads(progress.read_text()) != spec:
            raise FileExistsError("use an empty destination or --resume with identical inputs")
    else:
        atomic_json(progress, spec)
    # Shards have distinct output names. Process independent source files in parallel.
    # The original sequential pass then writes dense files and commits the manifest.
    if not calibration and rank == 0 and os.getenv("RR_PARALLEL"):
        from concurrent.futures import ThreadPoolExecutor
        work = []
        idx = 0
        for path, names in paths:
            keys = sorted(k for k in names if k.endswith(SUFFIXES))
            if keys:
                work.append((path, keys, idx))
                idx += len(keys)
        def fill(item):
            path, keys, base = item
            with safe_open(str(path), framework="pt", device="cpu") as f:
                for index, key in enumerate(keys, base):
                    data = f.get_slice(key)
                    assert data.get_dtype() == "BF16"
                    e = data.get_shape()[0]
                    for start in range(0,e,batch):
                        name = dest / f"experts-{index:03d}-{start:06d}.safetensors"
                        if not name.exists():
                            parts = quantize_bank(data[start:min(e,start+batch)],rank=0)
                            write_shard(name,{k:v.cpu().contiguous() for k,v in parts.items()})
            print("finished experts",path.name,flush=True)
        with ThreadPoolExecutor(max_workers=int(os.environ["RR_PARALLEL"])) as pool:
            list(pool.map(fill, work))
    dense_map, banks = {}, {}
    for number, (path, names) in enumerate(paths):
        print(f"[{number + 1}/{len(paths)}] {path.name}", flush=True)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            dense = [key for key in names if not key.endswith(SUFFIXES)]
            if dense:
                file = f"dense-{number:04d}.safetensors"
                if not (dest / file).exists():
                    write_shard(dest / file, {key: f.get_tensor(key) for key in dense})
                dense_map.update({key: file for key in dense})
            for key in sorted(set(names) - set(dense)):
                source_slice = f.get_slice(key)
                e, n, k = source_slice.get_shape()
                if source_slice.get_dtype() != "BF16":
                    raise ValueError(f"expected BF16 weights: {key}")
                bank = {"shape": [e, n, k], "parts": []}
                for start in range(0, e, batch):
                    stop = min(start + batch, e)
                    filename = f"experts-{len(banks):03d}-{start:06d}.safetensors"
                    target = dest / filename
                    if not target.exists():
                        peak = None
                        if calibration:
                            with safe_open(str(calibration), framework="pt") as c:
                                stats = c.get_slice(key)
                                if list(stats.get_shape()) != [e, k]:
                                    raise ValueError(f"bad calibration shape for {key}")
                                peak = stats[start:stop]
                        w = source_slice[start:stop]
                        if w.dtype != BF:
                            raise ValueError(f"expected BF16 weights: {key}")
                        if mse_fit:
                            parts = calibrated_bank(w, peak, device)
                        else:
                            parts = quantize_bank(w.to(device=device), rank=rank, amax=peak)
                        write_shard(target, {field: t.cpu().contiguous() for field, t in parts.items()})
                        del parts, w
                    bank["parts"].append([start, stop, filename])
                banks[key] = bank
    shutil.copyfile(source / AUDIO, dest / AUDIO)
    for filename in ("LICENSE", "NOTICE"):
        if (source / filename).is_file():
            shutil.copyfile(source / filename, dest / filename)
    atomic_json(dest / INDEX, {"weight_map": dense_map})
    # Commit marker is always last. The adapter never loads a partial conversion.
    atomic_json(dest / MANIFEST, {"format": FORMAT, "rank": rank,
                                  "smooth": bool(calibration), "banks": banks, **recipe})
    return len(banks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path, help="Original MAGI-2 base/ directory")
    p.add_argument("--dest", required=True, type=Path)
    p.add_argument("--device", default="cpu", help="cpu or cuda:0")
    p.add_argument("--batch", type=int, default=64, help="Experts per conversion chunk")
    p.add_argument("--rank", type=int, default=0, help="BF16 correction rank (0 to 32)")
    p.add_argument("--calibration", type=Path, help="Optional per-expert input amax safetensors")
    p.add_argument("--resume", action="store_true")
    count = convert(**vars(p.parse_args()))
    print(f"Finished {count} banks")


if __name__ == "__main__":
    main()
