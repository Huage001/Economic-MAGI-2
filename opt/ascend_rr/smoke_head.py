"""Check one real RedRoman W4A16 head against a CPU FP32 oracle on a single NPU.

From the project root after sourcing env.sh and opt/int4_env.sh with MAGI2_QUANT=int4:
    python -B -m ascend_rr.smoke_head --layer 2 --head 15 --device 0

Inputs and top-8 assignments are synthetic. The checkpoint supplies both full
expert banks for this head. Only one selected expert matrix at a time is decoded
on the CPU. No distributed initialization, model construction or output files.
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from magi2_int4.convert import confined
from .loader import bind_moe, manifest


# Local IDs straddle the 64-expert source shards and both halves of the 256-way GMM.
ACTIVE = (0, 1, 62, 63, 64, 65, 126, 127, 128, 129, 190, 191, 192, 193, 254, 255)


def _inputs(moe, seed, dtype):
    rng = torch.Generator().manual_seed(seed)
    n = 37  # 11 + 11 + 11 + 4, including a partial final chunk.
    x = torch.randn(n, 2, moe.d_head, generator=rng).bfloat16()
    # Expert 0 sees every row. Expert 255 sees just one. Randomize slot
    # order so an incorrect inverse permutation cannot cancel in the sum.
    ids = torch.tensor(ACTIVE[:8]).repeat(n, 1)
    ids[0, 1:] = torch.tensor(ACTIVE[8:15])
    ids[-1, -1] = 255
    ids = ids.gather(1, torch.rand(n, 8, generator=rng).argsort(1))
    p = F.normalize(torch.rand(n, 8, generator=rng), p=1, dim=1) * moe.route_scale
    # Independent GMM probes observe every selected expert before any
    # clipping or top-k reduction. Include empty and uneven groups.
    ordered = torch.tensor(sorted((*ACTIVE, 0, 0, 0, 64, 127, 128, 192)))
    counts = torch.bincount(ordered, minlength=moe.num_experts)
    probes = [torch.randn(len(ordered), d, generator=rng).to(dtype)
              for d in (moe.d_head, moe.d_expert)]
    return x, p, ids, counts, probes


def _decode(root, desc, key, expert, dtype):
    """Read one [N, K] matrix directly from the original s4-g64 shard."""
    parts = desc["banks"][key]["parts"]
    start, _, file = next(part for part in parts if part[0] <= expert < part[1])
    row = expert - start
    with safe_open(str(confined(root, file)), framework="pt", device="cpu") as f:
        def read(name):
            return f.get_slice(name)[row:row + 1][0]

        raw = read("q")
        scale = read("scale").float()
        inv = read("inv").float() if desc["smooth"] else None
        if not (torch.isfinite(scale) & (scale > 0)).all():
            raise ValueError(f"{key} expert {expert}: invalid source scale")
        if inv is not None and not (torch.isfinite(inv) & (inv > 0)).all():
            raise ValueError(f"{key} expert {expert}: invalid inverse scale")
        s16 = scale.to(dtype)
        if not torch.isfinite(s16).all() or ((s16 == 0) & raw.any(-1).bool()).any():
            raise ValueError(f"{key} expert {expert}: scale cannot be represented in {dtype}")
        # Arithmetic right shift sign-extends each nibble. Original layout:
        # [K/64, N, 32], even K in low nibble. Do not reuse the CANN packer.
        pairs = torch.stack(((raw << 4).to(torch.int8) >> 4, raw.to(torch.int8) >> 4), -1)
        weight = pairs.flatten(-2).float().mul_(scale.unsqueeze(-1))
        return weight.transpose(0, 1).reshape(scale.shape[1], -1), inv


def _reference(root, desc, name, moe, x, probs, ids, counts, probes, dtype):
    """FP32 matrix products, clipped SwiGLU and reduction in original token order."""
    gate_key, down_key = name + ".W_gate_up", name + ".W_down"
    x = x.float()
    transform = desc.get("input_matrices", {}).get(gate_key, {}).get(str(moe.head_start))
    if transform is not None:
        with safe_open(str(confined(root, transform)), framework="pt", device="cpu") as f:
            x = x @ f.get_tensor("transform").float()
    out = torch.zeros_like(x)
    checks = [[], []]
    offset = 0
    for local in ACTIVE:
        expert = moe.head_start * moe.num_experts + local
        tokens, slots = (ids == local).nonzero(as_tuple=True)
        rows = slice(offset, offset + int(counts[local]))
        offset = rows.stop
        weight, inv = _decode(root, desc, gate_key, expert, dtype)
        checks[0].append(F.linear(probes[0][rows].float(), weight))
        data = x[tokens] if inv is None else x[tokens] * inv
        gate, up = F.linear(data, weight).chunk(2, dim=-1)
        del weight
        gate = gate.clamp(max=7)
        hidden = gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7, 7) + 1)
        weight, inv = _decode(root, desc, down_key, expert, dtype)
        checks[1].append(F.linear(probes[1][rows].float(), weight))
        data = hidden if inv is None else hidden * inv
        out[tokens] += F.linear(data, weight) * probs[tokens, slots, None]
        del weight
    return out, [torch.cat(parts) for parts in checks]


def _compare(label, actual, expected, limit):
    y = actual.float().cpu()
    if y.shape != expected.shape or not torch.isfinite(y).all() or not torch.isfinite(expected).all():
        raise RuntimeError(f"{label}: unexpected shape or non-finite output")
    den = expected.norm(dim=1)
    if not (den > 0).all():
        raise RuntimeError(f"{label}: zero reference row makes relative error inconclusive")
    err = y - expected
    rel = (err.norm() / expected.norm()).item()
    worst, row = (err.norm(dim=1) / den).max(dim=0)
    cos = F.cosine_similarity(y.flatten(), expected.flatten(), dim=0).item()
    print(f"{label}: rel_l2={rel:.6g} worst_row_rel={worst.item():.6g} row={row.item()} "
          f"max_abs={err.abs().max().item():.6g} cosine={cos:.8f}", flush=True)
    return rel <= limit and worst.item() <= 3 * limit


@torch.no_grad()
def _run(args):
    import torch_npu

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    root = args.root.resolve(strict=True)
    desc = manifest(root)
    config = Path(__file__).resolve().parents[1] / "configs" / "magi2.json"
    cfg = json.loads(config.read_text())["arch_config"]["moe_config"]
    if (cfg["num_experts"], cfg["num_heads"], cfg["top_k"]) != (256, 16, 8):
        raise ValueError("Expected MAGI-2 with 16 heads and 256 experts per head, top-8")
    name = f"block.layers.{args.layer}.mlp.moe_mlp"
    moe = torch.nn.Module()
    moe.num_experts, moe.num_heads = cfg["num_experts"], cfg["num_heads"]
    moe.d_head = cfg["split_merge_intermediate_size"] // moe.num_heads
    moe.d_expert, moe.route_scale = cfg["expert_intermediate_size"], cfg["route_scale"]
    moe.head_start, moe.local_heads = args.head, 1
    bind_moe(moe, name, root, desc, device, compute_dtype=dtype)
    head = moe.rr_heads[0]
    x, p, ids, counts, probes = _inputs(moe, args.seed, dtype)
    print(f"W4A16 {args.dtype} layer={args.layer} head={args.head} device={device} "
          f"seed={args.seed} active={len(ACTIVE)} empty={int((counts == 0).sum())} "
          f"packed_MiB={sum(t.nbytes for t in head.buffers()) / 2**20:.2f}", flush=True)
    expected, references = _reference(root, desc, name, moe, x[:, 1], p, ids, counts, probes, dtype)
    ok = True
    for label, bank, probe, ref in zip(("gate_up", "down"), (head.gate, head.down), probes, references):
        actual = torch_npu.npu_grouped_matmul(
            [probe.to(device)], [bank.w], antiquant_scale=[bank.scale],
            group_list=counts.to(device), group_type=0, split_item=3, group_list_type=1,
        )[0]
        ok &= _compare(label, actual, ref, args.max_rel)

    # Keep the strided input of the production EP8 head slice. CPU routing
    # still executes the same two real CANN GMMs on the NPU.
    x, p, ids = x.to(device)[:, 1], p.to(device), ids.to(device)
    previous = os.environ.get("MAGI2_MOE_ROUTE")
    try:
        for route, chunk in (("auto", len(x)), ("auto", 11), ("cpu", 11)):
            os.environ["MAGI2_MOE_ROUTE"] = route
            moe.chunk = chunk
            actual = moe._run_head(x, p, ids, 0)
            ok &= _compare(f"head route={route} chunk={chunk}", actual, expected, args.max_rel)
    finally:
        if previous is None:
            os.environ.pop("MAGI2_MOE_ROUTE", None)
        else:
            os.environ["MAGI2_MOE_ROUTE"] = previous
    print(f"peak_allocated_MiB={torch.npu.max_memory_allocated(device) / 2**20:.2f}", flush=True)
    if not ok:
        raise SystemExit(f"FAIL: relative L2 > {args.max_rel:g} or worst row > {3 * args.max_rel:g}")
    print("PASS W4A16 single-head projections and routed output against FP32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("MAGI2_RR_DIR"))
    parser.add_argument("--device", type=int, default=0, help="Local NPU ordinal")
    parser.add_argument("--layer", type=int, default=2, choices=range(2, 38), metavar="2..37")
    parser.add_argument("--head", type=int, default=15, choices=range(16), metavar="0..15")
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default=os.getenv("MAGI2_RR_DTYPE", "fp16"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rel", type=float, default=0.03, help="Relative L2 limit, worst row limit is 3x")
    args = parser.parse_args()
    if args.root is None:
        parser.error("Set MAGI2_RR_DIR or supply --root")
    if args.device < 0 or not math.isfinite(args.max_rel) or args.max_rel <= 0:
        parser.error("Expected a nonnegative device and a finite positive error limit")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    _run(args)


if __name__ == "__main__":
    main()
