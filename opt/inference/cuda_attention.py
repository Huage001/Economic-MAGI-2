"""MAGI attention on CUDA and CPU. The public interfaces use [batch, rows, heads, dim]."""

from __future__ import annotations

import os
import torch


def _tiled(q, k, v, scale, invalid, budget=2**22):
    """FP32 online softmax with bounded score storage and an optional [B,K] padding mask."""
    batch, groups, nq, dim = q.shape
    nk = k.size(2)
    out = torch.empty_like(q, dtype=torch.float32)
    lse = out.new_empty((batch, groups, nq))
    # Bound both axes. A long key sequence need never be cast to FP32 in full.
    limit = max(1, budget // (batch * groups))
    bk = min(nk, 8192, limit)
    bq = max(1, limit // bk)
    for i in range(0, nq, bq):
        rows = slice(i, i + bq)
        query = q[:, :, rows].float()
        peak = query.new_full(query.shape[:-1], -torch.inf)
        denominator = torch.zeros_like(peak)
        numerator = torch.zeros_like(query)
        for j in range(0, nk, bk):
            cols = slice(j, j + bk)
            scores = (query @ k[:, :, cols].float().transpose(-2, -1)).mul_(scale)
            if invalid is not None:
                scores.masked_fill_(invalid[:, None, None, cols], -torch.inf)
            new_peak = torch.maximum(peak, scores.amax(-1))
            # An entire key tile can be padding, even when later ones are valid.
            pivot = new_peak.masked_fill(new_peak == -torch.inf, 0)
            carry = (peak - pivot).exp()
            probs = scores.sub_(pivot.unsqueeze(-1)).exp_()
            numerator = numerator * carry.unsqueeze(-1) + probs @ v[:, :, cols].float()
            denominator = denominator * carry + probs.sum(-1)
            peak = new_peak
        out[:, :, rows] = numerator / denominator.clamp_min(1e-30).unsqueeze(-1)
        lse[:, :, rows] = peak + denominator.log()
    return out, lse


def _cuda_lse(q, k, v, scale, invalid):
    # Standard SDPA returns only the normalized vector. MAGI also needs the
    # natural-log normalizer for attention sinks and disjoint sparse key sets.
    if (q.device.type != "cuda" or q.dtype not in (torch.float16, torch.bfloat16)
            or q.size(-1) % 8 or q.size(-1) > 256 or torch.cuda.get_device_capability(q.device)[0] < 8
            or os.getenv("MAGI2_CUDA_SDPA", "1") == "0"):
        return None
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        q, k, v = (x.contiguous() for x in (q, k, v))
    try:
        if invalid is None:
            op = getattr(torch.ops.aten, "_scaled_dot_product_flash_attention", None)
            if op is None:
                return None
            y, lse, *_ = op(q, k, v, 0.0, False, False, scale=scale)
        else:
            # A single bias row per packed group is broadcast over queries.
            op = getattr(torch.ops.aten, "_scaled_dot_product_efficient_attention", None)
            if op is None or k.size(2) % 8:
                return None
            bias = q.new_zeros(invalid.shape).masked_fill_(invalid, -torch.inf)
            bias = bias[:, None, None, :].expand(*q.shape[:3], -1)
            y, lse, *_ = op(q, k, v, bias, True, 0.0, False, scale=scale)
        return y, lse[..., :q.size(2)].float()
    except (NotImplementedError, TypeError):
        return None
    except RuntimeError as exc:
        # Older PyTorch builds can expose the schema but omit the CUDA kernel.
        if not any(s in str(exc).lower() for s in (
            "not compiled", "not implemented", "no available kernel", "no kernel found",
            "no viable backend", "not supported", "unsupported", "no kernel supports",
        )):
            raise
        return None


def attention_lse(q, k, v, scale=None, invalid=None):
    """[B,Hq,Q,D] and [B,Hkv,K,D] -> output, FP32 log normalizers [B,Hq,Q]."""
    batch, heads, nq, dim = q.shape
    groups = k.size(1)
    if (not groups or not k.size(2) or heads % groups or k.shape != v.shape
            or k.size(0) != batch or k.size(-1) != dim):
        raise ValueError("Invalid grouped attention shape")
    scale = dim ** -0.5 if scale is None else scale
    # Fold consecutive Q heads into the query axis. No K/V replication, even
    # on SDPA versions without native GQA. There is no causal mask in MAGI.
    folded = q.reshape(batch, groups, (heads // groups) * nq, dim)
    pair = _cuda_lse(folded, k, v, scale, invalid) if nq else None
    if pair is None:
        pair = _tiled(folded, k, v, scale, invalid)
    y, lse = pair
    return y.reshape(q.shape), lse.reshape(batch, heads, nq)


def flash_attn_func(q, k, v, softmax_scale=None, return_attn_probs=False):
    out, lse = attention_lse(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), softmax_scale)
    out = out.transpose(1, 2).to(q.dtype)
    return (out, lse, None) if return_attn_probs else out


def flash_attn_with_sink(q, k, v, sinks, softmax_scale=None):
    """Each query head has one extra learned logit with zero value."""
    out, lse = attention_lse(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), softmax_scale)
    weight = torch.sigmoid(lse - sinks.float().view(1, -1, 1))
    batch, rows, heads, dim = q.shape
    chunk = max(1, (8 << 20) // (batch * heads * dim))
    result = torch.empty_like(q)
    for start in range(0, rows, chunk):
        part = slice(start, start + chunk)
        scaled = out[:, :, part].float() * weight[:, :, part, None]
        result[:, part].copy_(scaled.transpose(1, 2))
    return result


if __name__ == "__main__":
    # Standalone smoke check on the current device without loading any weights.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    q, k, v = (torch.randn(1, 253, h, 128, device=device, dtype=torch.bfloat16) for h in (8, 1, 1))
    sinks = torch.linspace(-4.0, 6.0, 8, device=device)
    logits = (q.float().transpose(1, 2) @ k.float().transpose(1, 2).mT) * (128**-0.5)
    ref = (logits.softmax(-1) @ v.float().transpose(1, 2)).transpose(1, 2)
    lse = logits.logsumexp(-1)
    y, actual_lse, _ = flash_attn_func(q, k, v, return_attn_probs=True)
    sink_y = flash_attn_with_sink(q, k, v, sinks)
    torch.testing.assert_close(actual_lse, lse, rtol=0, atol=0.01)
    torch.testing.assert_close(y.float(), ref, rtol=0, atol=0.01)
    torch.testing.assert_close(sink_y.float(), ref * (lse.transpose(1, 2) - sinks).sigmoid()[..., None],
                               rtol=0, atol=0.01)
    print(f"PASS full attention, GQA and sinks on {device}")
