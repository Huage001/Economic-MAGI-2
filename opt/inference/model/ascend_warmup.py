"""Small deterministic kernel and collective warmup, before checkpoint I/O."""

import os

import torch
from inference.infra import parallel
from inference.infra.precision import int8_enabled
from . import ascend_fusions as af
from .magi2 import attention_with_sinks, rms_norm, swiglu7
from .moe_route import dispatch, combine
from .w8a8_moe import Weight, w8a8_ffn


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
    part = heads[:, 0].contiguous()
    if int8_enabled("MAGI2_W8A8"):
        # Two equally weighted experts per token. Exercise both dynamic
        # quantizations and the same post-routing kernel as a full head.
        ids = torch.arange(2, dtype=torch.int32, device=device).repeat(len(part), 1)
        sorted_rows, counts, inv = dispatch(part, ids, 2)
        probs = torch.full(ids.shape, 0.5, dtype=torch.float32, device=device)

        def pack(n):
            return Weight(
                torch.ones((2, width, n), dtype=torch.int8, device=device),
                torch.full((2, n), 1.0 / width, dtype=torch.bfloat16, device=device),
            )

        routed = w8a8_ffn(sorted_rows, counts, pack(width * 2), pack(width), swiglu7,
                          grouped=os.getenv("MAGI2_ASCEND_GMM", "1") == "1")
        heads = combine(routed, probs, inv).unsqueeze(1)
    back = parallel.head_to_seq_async(heads)()
    if not (torch.isfinite(back).all() & torch.isfinite(y).all()).item():
        raise RuntimeError("Nonfinite output during MAGI-2 kernel warmup")
    parallel.barrier()
