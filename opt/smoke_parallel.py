"""No weights required. Compare real All-Gather and Ulysses over NCCL or local CPU Gloo."""
from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist

from inference.cuda_attention import flash_attn_with_sink
from inference.infra import parallel
from inference.model.hybrid_attention import AttentionPlan, sparse_attention


@torch.no_grad()
def check(device, sparse):
    size, rank = parallel.world_size(), parallel.rank()
    if size not in (2, 4, 8):
        raise ValueError("Use torchrun --nproc_per_node=2, 4 or 8")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    grid = (8, 16, 16) if sparse else (3, 8, 8)
    # Include a multimodal suffix and padding. Each process constructs the same tiny reference.
    video = grid[0] * grid[1] * grid[2]
    n, valid = video + 16, video + 13
    start, end = parallel.row_range(n)
    rng = torch.Generator().manual_seed(3197)
    full = [torch.randn(n, h, 128, generator=rng).to(device, dtype) for h in (64, 8, 8)]
    sinks = torch.linspace(-1, 8, 64, device=device)
    q, k, v = [x[start:end].contiguous() for x in full]
    gather = parallel.gather_kv_async(k, v)
    kg, vg = gather()
    assert torch.equal(kg, full[1]) and torch.equal(vg, full[2])
    local = flash_attn_with_sink(q[None], kg[None, :valid], vg[None, :valid], sinks)[0]
    hq, hk, hv = parallel.qkv_to_head(q, k, v)
    for before, after in zip((q, k, v), (hq, hk, hv)):
        torch.testing.assert_close(parallel.seq_to_head(before), after, rtol=0, atol=0)
    hs = sinks.chunk(size)[rank]
    y = flash_attn_with_sink(hq[None], hk[None, :valid], hv[None, :valid], hs)[0]
    ulysses = parallel.head_to_seq(y)
    count = min(end, valid) - start
    tol = .012 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(ulysses[:count], local[:count], rtol=tol, atol=tol)
    if sparse:
        for stage in ("spark", "block"):
            for keep in (1., .10):
                plan = AttentionPlan(mode=stage, spark_keep=keep, block_keep=keep)
                out = sparse_attention(hq, hk, hv, hs, valid, grid, stage, plan)
                assert torch.isfinite(out).all() and not out[valid:].count_nonzero()
                y = parallel.head_to_seq(out)
                if keep == 1.0:
                    torch.testing.assert_close(y[:count], local[:count], rtol=.03, atol=.015)
    parallel.barrier()
    if rank == 0:
        print(f"PASS {dist.get_backend()} ranks={size} KV/Ulysses GQA + sink, official sparse={sparse}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--sparse", action="store_true")
    args = parser.parse_args()
    if args.sparse and args.cpu:
        parser.error("the official sparse kernels require CUDA")
    if os.getenv("MAGI2_KV_COMM_INT8", "0") != "0":
        parser.error("disable optional lossy KV transfer for the equality check")
    if args.cpu:
        dist.init_process_group("gloo")
        device = torch.device("cpu")
    else:
        device = parallel.init_distributed()
    try:
        check(device, args.sparse)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
