"""Per-head MAGI-2 expert dispatch and FP32 weighted reduction on CUDA."""

from __future__ import annotations

import os

import torch


def group_slices(counts: torch.Tensor, nrows: int, limit: int = 128):
    """Yield aligned expert and row slices for grouped matmul.

    The GMMs need concrete tensor shapes. For MAGI-2's 256 experts the only
    device value read by Python is the row boundary between the two groups.
    """
    experts = counts.numel()
    if experts <= limit:
        if nrows:
            yield slice(0, experts), slice(0, nrows)
        return
    if experts <= 2 * limit:
        boundaries = [int(counts[:limit].sum())]
    else:
        boundaries = counts.cumsum(0)[limit - 1:-1:limit].tolist()
    start = 0
    for first, end in zip(range(0, experts, limit), [*boundaries, nrows], strict=True):
        if end > start:
            yield slice(first, min(first + limit, experts)), slice(start, end)
        start = end


def _route(x, ids, num_experts):
    if x.ndim != 2 or ids.ndim != 2 or ids.shape[0] != x.shape[0] or not ids.shape[1]:
        raise ValueError("Expected x[tokens, width] and ids[tokens, top_k]")
    backend = os.getenv("MAGI2_MOE_ROUTE", "auto")
    if backend not in ("auto", "init", "permute", "cpu"):
        raise ValueError("MAGI2_MOE_ROUTE must be auto, init, permute or cpu")
    device = torch.device("cpu") if backend == "cpu" else x.device
    flat = ids.to(device=device, dtype=torch.long).flatten()
    # Fixed-size histogram and stable GPU sort, including zero-token experts.
    counts = flat.new_zeros(num_experts)
    counts.scatter_add_(0, flat, torch.ones_like(flat))
    order = torch.argsort(flat, stable=True)
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, torch.arange(order.numel(), device=device))
    tokens = (order // ids.shape[1]).to(x.device)
    return tokens, counts, inverse


def dispatch(x: torch.Tensor, ids: torch.Tensor, num_experts: int):
    """Return expert-major rows, INT64 counts and token/top-k slot -> row indices."""
    tokens, counts, inverse = _route(x, ids, num_experts)
    return x.index_select(0, tokens), counts, inverse


def dispatch_quant(x: torch.Tensor, ids: torch.Tensor, num_experts: int):
    """Quantize each token once before expanding its top-k copies."""
    from .w8a8_moe import quantize_rows

    tokens, counts, inverse = _route(x, ids, num_experts)
    q, scales = quantize_rows(x)
    return q.index_select(0, tokens), scales.index_select(0, tokens), counts, inverse


def combine(results: torch.Tensor, probs: torch.Tensor, route: torch.Tensor):
    """Restore token order and reduce top-k in FP32 without materializing the whole expansion."""
    if results.shape[0] != probs.numel() or route.numel() != probs.numel():
        raise ValueError("Routed rows, inverse indices and gate weights disagree")
    tokens, top_k = probs.shape
    width = results.shape[1]
    out = results.new_empty((tokens, width))
    inverse = route.to(results.device).view(tokens, top_k)
    batch = max(1, (8 << 20) // max(1, width * top_k))
    for first in range(0, tokens, batch):
        section = slice(first, first + batch)
        expanded = results.index_select(0, inverse[section].reshape(-1))
        rows = expanded.view(-1, top_k, width).float()
        out[section].copy_(rows.mul_(probs[section].float().unsqueeze(-1)).sum(1))
        del rows, expanded
    return out
