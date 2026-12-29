"""Per-head MAGI-2 expert dispatch and FP32 weighted reduction on Ascend."""

from __future__ import annotations

import os

import torch


def group_slices(counts: torch.Tensor, nrows: int, limit: int = 128):
    """Yield aligned expert and row slices for 910B grouped matmul.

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


def _cpu_dispatch(x, ids, num_experts):
    flat = ids.cpu().long().flatten()
    counts = torch.bincount(flat, minlength=num_experts)
    order = torch.argsort(flat, stable=True)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device="cpu")
    tokens = (order // ids.shape[1]).to(x.device)
    return x.index_select(0, tokens), counts, inverse


def dispatch(x: torch.Tensor, ids: torch.Tensor, num_experts: int):
    """Expand [tokens, width] by [tokens, top_k] IDs into expert-major rows.

    Return (rows, per-expert INT64 counts including empty experts, inverse).
    The inverse maps each flattened token/top-k slot to its expanded row.
    """
    if x.ndim != 2 or ids.ndim != 2 or ids.shape[0] != x.shape[0] or not ids.shape[1]:
        raise ValueError("Expected x[tokens, width] and ids[tokens, top_k]")
    backend = os.getenv("MAGI2_MOE_ROUTE", "auto")
    if x.device.type != "npu" or backend == "cpu":
        return _cpu_dispatch(x, ids, num_experts)
    import torch_npu

    if not ids.numel():
        return x, x.new_zeros((num_experts,), dtype=torch.int64), x.new_empty((0,), dtype=torch.int32)
    ids = ids.to(device=x.device, dtype=torch.int32).contiguous()
    if backend == "auto":
        backend = "init" if hasattr(torch_npu, "npu_moe_init_routing_v2") else "permute"
    if backend == "init":
        # Full expert range, dropless, no activation quantization here. Both
        # BF16 and W8A8 use the same route and apply their own projections.
        rows, inverse, counts, _ = torch_npu.npu_moe_init_routing_v2(
            x.contiguous(), ids, active_num=ids.numel(), expert_num=num_experts,
            expert_tokens_num_type=1, expert_tokens_num_flag=True, quant_mode=-1,
            active_expert_range=[0, num_experts], row_idx_type=0,
        )
    elif backend == "permute":
        rows, inverse = torch_npu.npu_moe_token_permute(x.contiguous(), ids)
        # Fixed-size histogram, avoiding dynamically sized bincount on NPU.
        counts = ids.new_zeros((num_experts,))
        counts.scatter_add_(0, ids.flatten().long(), torch.ones_like(ids).flatten())
    else:
        raise ValueError("MAGI2_MOE_ROUTE must be auto, init, permute or cpu")
    return rows, counts.reshape(num_experts).long(), inverse.flatten()


def dispatch_quant(x: torch.Tensor, ids: torch.Tensor, num_experts: int):
    """Fused expert routing + dynamic rowwise INT8 quantization via npu_moe_init_routing_v2.

    Returns (q_int8, sx_fp32, per-expert INT64 counts, inverse). Eliminates a separate
    npu_dynamic_quant pass on the expanded top-k rows (~1.2x MoE speedup).
    """
    if x.ndim != 2 or ids.ndim != 2 or ids.shape[0] != x.shape[0] or not ids.shape[1]:
        raise ValueError("Expected x[tokens, width] and ids[tokens, top_k]")
    import torch_npu

    if not ids.numel():
        return (
            x.new_empty((0, x.shape[1]), dtype=torch.int8),
            x.new_empty((0,), dtype=torch.float32),
            x.new_zeros((num_experts,), dtype=torch.int64),
            x.new_empty((0,), dtype=torch.int32),
        )
    ids_i32 = ids.to(device=x.device, dtype=torch.int32).contiguous()
    q_rows, inverse, counts, scales = torch_npu.npu_moe_init_routing_v2(
        x.contiguous(),
        ids_i32,
        active_num=ids_i32.numel(),
        expert_num=num_experts,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        quant_mode=1,
        active_expert_range=[0, num_experts],
        row_idx_type=0,
    )
    return q_rows, scales.float().view(-1), counts.reshape(num_experts).long(), inverse.flatten()


def combine(results: torch.Tensor, probs: torch.Tensor, route: torch.Tensor):
    """Undo the expert sort and reduce top-k with the original FP32 gate weights."""
    if results.shape[0] != probs.numel() or route.numel() != probs.numel():
        raise ValueError("Routed rows, inverse indices and gate weights disagree")
    if route.device.type == "npu" and route.numel():
        import torch_npu

        merged = torch_npu.npu_moe_token_unpermute(
            results.contiguous(), route, probs=probs.float().contiguous()
        )
        return merged.to(results.dtype)
    restored = results.index_select(0, route.to(results.device))
    restored = restored.reshape(probs.shape[0], probs.shape[1], results.shape[1])
    return (restored.float() * probs.float().unsqueeze(-1)).sum(1).to(results.dtype)
