"""FlashVSR v1.1 masks with native Ascend 910B3 BSA or the tiled reference."""
from collections import Counter
from functools import lru_cache
import math
import os
from pathlib import Path
import warnings

import torch
import torch.nn.functional as F


# Use the same shared object as MAGI and LTX in the resident worker.
_ROOT = Path(os.getenv("MAGI2_HOME") or Path(__file__).resolve().parents[4])
_LIB = _ROOT / "libexec" / "libveda_spark128.so"
_BLOCK = 128
_calls = Counter()


def attention_counts():
    """Forward calls per backend since process start, for deployment checks."""
    return dict(_calls)


@lru_cache(maxsize=1)
def _load_bsa(path):
    # A co-located MAGI process may have registered the same operator already.
    # Registering a second copy of the shared library can abort PyTorch.
    try:
        import torch_npu  # noqa: F401
        if not hasattr(torch.ops.veda_spark128_ext, "forward"):
            torch.ops.load_library(str(path))
        return torch.ops.veda_spark128_ext.forward, None
    except (OSError, ImportError, AttributeError, RuntimeError) as exc:
        return None, f"Cannot register Ascend BSA from {path}: {exc}"


@lru_cache(maxsize=16)
def _warn_once(reason):
    warnings.warn(f"{reason}. Using tiled attention instead.", RuntimeWarning, stacklevel=3)


def _backend(q, k):
    mode = os.getenv("FLASHVSR_ATTN", "auto").lower()
    if mode not in ("auto", "bsa", "dense"):
        raise ValueError("FLASHVSR_ATTN must be auto, bsa or dense")
    if mode == "dense" or (mode == "auto" and q.device.type != "npu"):
        return None
    if q.device.type != "npu" or q.dtype != torch.bfloat16 or q.size(-1) != 128:
        reason = "FlashVSR BSA requires NPU BF16 with head dimension 128"
    elif k.size(0) // _BLOCK > 4096:
        reason = "FlashVSR BSA supports at most 4096 KV blocks, use smaller spatial tiles"
    else:
        op, reason = _load_bsa(os.getenv("FLASHVSR_BSA_LIB") or _LIB)
        if op is not None:
            return op
    if mode == "bsa":
        raise RuntimeError(reason)
    _warn_once(reason)
    return None


def _native(op, q, k, v, allowed, scale):
    # FlashVSR already ordered each 2x8x8 window contiguously. Its cached KV
    # sequence can be longer than Q. All KV blocks include 128 valid tokens.
    sizes = torch.full((k.size(0) // _BLOCK,), _BLOCK, dtype=torch.int32, device=q.device)
    qb, kb, vb = (x.transpose(0, 1).unsqueeze(0).contiguous() for x in (q, k, v))
    out, _, _ = op(qb, kb, vb, allowed.to(torch.int8).contiguous(), sizes,
                   [_BLOCK, _BLOCK], None, None, "BNSD", k.size(1),
                   scale, 0, True, 128, 4)
    return out[0].transpose(0, 1).contiguous()


def masked_attention(q, k, v, cu_q, cu_k, head_types, streaming, mask,
                     q_len, k_len, p_dropout, *, deterministic=False,
                     softmax_scale=None, is_causal=False, exact_streaming=False,
                     return_attn_probs=False):
    if p_dropout or is_causal or exact_streaming or return_attn_probs:
        raise ValueError("Only the FlashVSR inference mask is supported")
    block = _BLOCK
    heads, dim = q.shape[-2:]
    if (min(q_len, k_len) <= 0 or q_len % block or k_len % block
            or mask.shape != (1, heads, q_len // block, k_len // block)
            or mask.dtype != torch.bool or mask.device != q.device):
        raise ValueError("Expected a boolean [1,H,Q/128,KV/128] FlashVSR mask and complete blocks")
    if (q.shape != (q_len, heads, dim) or k.shape != (k_len, heads, dim)
            or v.shape != k.shape or not q.device == k.device == v.device
            or not q.dtype == k.dtype == v.dtype):
        raise ValueError("Expected matching [tokens, heads, dim] Q/K/V on the same device")
    scale = softmax_scale if softmax_scale is not None else 1 / math.sqrt(dim)
    # Avoid all-masked softmax. The corresponding output rows are zeroed below.
    empty = ~mask.any(dim=-1, keepdim=True)
    allowed = mask | (empty & (torch.arange(k_len // block, device=q.device) == 0))
    op = _backend(q, k)
    if op is not None:
        # Never hide launch, OOM or numerical failures by retrying a different op.
        y = _native(op, q, k, v, allowed, scale)
        _calls["bsa"] += 1
    else:
        y = _tiled_attention(q, k, v, allowed, scale)
        _calls["dense"] += 1
    y = y.view(-1, block, heads, dim)
    return y.masked_fill(empty[0].transpose(0, 1).unsqueeze(1), 0).view_as(q)


def _tiled_attention(q, k, v, allowed, scale):
    block, k_len, heads = _BLOCK, k.size(0), q.size(1)
    width = int(os.getenv("MASK_Q_BLOCKS", "12"))
    if width < 1:
        raise ValueError("MASK_Q_BLOCKS must be positive")
    parts = []
    for i in range(0, q.size(0) // block, width):
        m = allowed[:, :, i:i+width]
        n = m.shape[2]
        keep = m[:, :, :, None, :, None].expand(-1, -1, -1, block, -1, block)
        keep = keep.reshape(1, heads, n * block, k_len)
        query = q[i*block:(i+n)*block].unsqueeze(0)
        if q.device.type == "npu":
            import torch_npu
            # Ascend and SDPA take opposite boolean mask conventions.
            a = torch_npu.npu_fusion_attention(
                query, k.unsqueeze(0), v.unsqueeze(0), heads, "BSND",
                atten_mask=~keep, scale=scale, keep_prob=1., sparse_mode=0)[0]
        else:
            a = F.scaled_dot_product_attention(
                query.transpose(1, 2), k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0), attn_mask=keep,
                dropout_p=0., scale=scale).transpose(1, 2)
        parts.append(a.squeeze(0))
    return torch.cat(parts, dim=0)


def real_rope(x, freqs, num_heads):
    b, t, c = x.shape
    a, bpart = x.float().view(b, t, num_heads, -1, 2).unbind(-1)
    cosine, sine = torch.view_as_real(freqs).float().unbind(-1)
    return torch.stack((a*cosine - bpart*sine, a*sine + bpart*cosine), -1).flatten(2).to(x.dtype)
