"""Build the optional, rank-independent MAGI-2 W8A8 expert cache.

Ordinary inference can do this quantization as weights load. This utility
prepares one mmap-able file per bank when switching between EP sizes.
It uses the same quantizer and file keys as the runtime (docs/QUANT_RECIPES.md).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch
from safetensors import safe_open

OPT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(OPT))

from inference.model.w8a8_moe import _cache_key, _read_cache, pack_experts
from inference.model.w8a8_recipe import CACHE_VERSION


def bank_shapes(moe: dict) -> dict[str, tuple[int, int, int]]:
    """On-disk BF16 shapes, before the runtime's [E,K,N] transposition."""
    heads = moe["num_heads"]
    groups = heads * moe["num_experts"]
    width = moe["split_merge_intermediate_size"] // heads
    hidden = moe["expert_intermediate_size"]
    shapes = {}
    for layer in moe["moe_layers"]:
        prefix = f"block.layers.{layer}.mlp.moe_mlp."
        shapes[prefix + "W_gate_up"] = (groups, 2 * hidden, width)
        shapes[prefix + "W_down"] = (groups, width, hidden)
    return shapes


def prepare(base: Path, cache: Path, shapes: dict, *, device="cpu", check=False) -> None:
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    # Validate all source headers before consuming disk space.
    sources = []
    for name, shape in shapes.items():
        shard = index.get(name, "")
        if not shard.endswith(".safetensors") or Path(shard).name != shard:
            raise ValueError(f"Missing or invalid BF16 shard for {name}")
        path = base / shard
        with safe_open(str(path), framework="pt", device="cpu") as f:
            view = f.get_slice(name)
            if view.get_dtype() != "BF16" or tuple(view.get_shape()) != shape:
                raise ValueError(f"{name} must be BF16 {shape} in {path}")
            del view
        sources.append((path, name, shape))
    for i, (path, name, shape) in enumerate(sources, 1):
        key = _cache_key(path, name, 0, shape, torch.bfloat16)
        target = cache / f"{key}.safetensors"
        action = "check" if check else ("reuse" if target.exists() else "pack")
        print(f"[{i}/{len(sources)}] {action} {name}", flush=True)
        if check or target.exists():
            _read_cache(target, key, shape)
        else:
            with safe_open(str(path), framework="pt", device="cpu") as f:
                pack_experts(f.get_tensor(name), device, source=(path, name, 0), cache_dir=cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = os.getenv("MAGI2_CKPT_ROOT")
    parser.add_argument("--base", type=Path, default=Path(root) / "base" if root else None,
                        help="BF16 checkpoint directory (default $MAGI2_CKPT_ROOT/base)")
    parser.add_argument("--cache", type=Path, default=os.getenv("MAGI2_W8A8_CACHE") or None,
                        help="output directory (default $MAGI2_W8A8_CACHE)")
    parser.add_argument("--device", default="cpu", help="packing device, e.g. cpu or npu:0")
    parser.add_argument("--cpu-threads", type=int, default=min(24, os.cpu_count() or 1),
                        help="CPU quantizer threads, independent of inference OMP/MKL defaults (up to 24 by default)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="estimate cache size without reading weights")
    mode.add_argument("--check", action="store_true", help="validate source and cache headers without writes")
    args = parser.parse_args()
    config = json.loads((OPT / "configs" / "magi2.json").read_text())
    shapes = bank_shapes(config["arch_config"]["moe_config"])
    nbytes = sum(e * n * (k + 4) for e, n, k in shapes.values())
    print(f"{CACHE_VERSION} | {len(shapes)} expert banks | {nbytes / 2**30:.2f} GiB")
    if args.plan:
        return
    if args.base is None or args.cache is None:
        parser.error("provide --base and --cache or set MAGI2_CKPT_ROOT and MAGI2_W8A8_CACHE")
    if not args.check and args.device.split(":")[0] == "npu":
        import torch_npu  # noqa: F401 (register torch.device('npu'))
        torch.npu.set_device(torch.device(args.device))
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if not args.check and torch.device(args.device).type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    prepare(args.base.expanduser(), args.cache.expanduser(), shapes, device=args.device, check=args.check)
    print(f"W8A8 expert cache ready at {args.cache}")


if __name__ == "__main__":
    main()
