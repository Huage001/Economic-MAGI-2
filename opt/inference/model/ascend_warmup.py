"""Small deterministic kernel and collective warmup, before checkpoint I/O."""

import os

import torch
from inference.infra import parallel
from . import ascend_fusions as af
from .magi2 import attention_with_sinks, rms_norm


@torch.no_grad()
def warmup(device):
    """Every rank must participate. No random numbers or cache state from a request."""
    ws, rows, width = parallel.world_size(), 32, 128
    x = torch.ones((rows, ws, width), dtype=torch.bfloat16, device=device)
    norm = rms_norm(x, None, [rows], 1e-6, torch.bfloat16)
    # Fail early on a bad local operator build before reading any large shard.
    if os.getenv("MAGI2_MHC", "eager") in ("ascendc", "official", "auto"):
        res = af.sinkhorn(torch.zeros((rows, 4, 4), device=device), 20, 1e-12)
        if not (res - 0.25).abs().max().item() < 1e-6:
            raise RuntimeError("Incorrect mHC kernel output on a uniform input")
    if parallel.attention_sp(os.getenv("MAGI2_ATTN", "full")) == "kv":
        k, v = parallel.gather_kv(norm, x)
        sink = torch.zeros(2 * ws, device=device, dtype=torch.float32)
        y = attention_with_sinks(norm.repeat(1, 2, 1), k, v, sink, len(k), q_start=parallel.rank() * rows)
    else:
        q, k, v = parallel.qkv_to_head(norm.repeat(1, 2, 1), norm, x)
        sink = torch.zeros(2, device=device, dtype=torch.float32)
        y = parallel.head_to_seq(attention_with_sinks(q, k, v, sink, q.shape[0]))
    heads = parallel.seq_to_head_async(x)()
    back = parallel.head_to_seq_async(heads)()
    if not (torch.isfinite(back).all() & torch.isfinite(y).all()).item():
        raise RuntimeError("Nonfinite output during MAGI-2 kernel warmup")
    parallel.barrier()
