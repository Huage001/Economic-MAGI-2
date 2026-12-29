"""FlashVSR v1.1 masks with MIT Han Lab BSA or tiled masked SDPA."""
from collections import Counter
from functools import lru_cache
import os
import warnings

import torch
import torch.nn.functional as F


_BLOCK = 128
_calls = Counter()


def attention_counts():
    """Successful self-attention calls per backend in this worker."""
    return dict(_calls)


@lru_cache(maxsize=16)
def _warn_once(reason):
    warnings.warn(f"{reason}. Using tiled masked SDPA instead.", RuntimeWarning, stacklevel=3)


def _backend(q):
    mode = os.getenv("FLASHVSR_ATTN", "bsa" if q.is_cuda else "auto").lower()
    if mode not in ("auto", "bsa", "dense"):
        raise ValueError("FLASHVSR_ATTN must be auto, bsa or dense")
    if mode == "dense" or (mode == "auto" and not q.is_cuda):
        return None
    if not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16) or q.size(-1) not in (32, 64, 128):
        reason = "FlashVSR BSA requires CUDA FP16/BF16 with head dimension 32, 64 or 128"
    elif torch.cuda.get_device_capability(q.device)[0] < 8:
        reason = "FlashVSR BSA requires an Ampere GPU or newer"
    else:
        try:
            from block_sparse_attn import block_sparse_attn_func
        except (ImportError, OSError, RuntimeError) as exc:
            reason = f"Cannot load mit-han-lab/Block-Sparse-Attention for this CUDA/PyTorch build: {exc}"
        else:
            return block_sparse_attn_func
    if mode == "bsa":
        raise RuntimeError(reason)
    _warn_once(reason)
    return None


def _tiled_attention(q, k, v, allowed, scale):
    width = int(os.getenv("MASK_Q_BLOCKS", "12"))
    if width < 1:
        raise ValueError("MASK_Q_BLOCKS must be positive")
    parts = []
    for start in range(0, allowed.size(2), width):
        # Expand only the current query tile, keeping every cached KV block.
        keep = allowed[0, :, start:start + width]
        keep = keep.repeat_interleave(_BLOCK, 1).repeat_interleave(_BLOCK, 2)
        query = q[start * _BLOCK:(start + width) * _BLOCK]
        y = F.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0), attn_mask=keep.unsqueeze(0),
            dropout_p=0., scale=scale,
        )
        parts.append(y[0].transpose(0, 1))
    return torch.cat(parts, dim=0)


def masked_attention(q, k, v, cu_q, cu_k, head_types, streaming, mask,
                     q_len, k_len, p_dropout, *, deterministic=False,
                     softmax_scale=None, is_causal=False, exact_streaming=False,
                     return_attn_probs=False):
    if p_dropout or is_causal or exact_streaming or return_attn_probs:
        raise ValueError("Only the FlashVSR inference mask is supported")
    if q.ndim != 3:
        raise ValueError("Expected Q with shape [tokens, heads, dim]")
    block = _BLOCK
    heads, dim = q.shape[-2:]
    if (min(q_len, k_len, heads, dim) <= 0 or q_len % block or k_len % block
            or mask.shape != (1, heads, q_len // block, k_len // block)
            or mask.dtype != torch.bool or mask.device != q.device):
        raise ValueError("Expected a boolean [1,H,Q/128,KV/128] FlashVSR mask and complete blocks")
    if (q.size(0) != q_len or k.shape != (k_len, heads, dim) or v.shape != k.shape
            or not q.device == k.device == v.device or not q.dtype == k.dtype == v.dtype
            or not q.is_floating_point()):
        raise ValueError("Expected matching floating [tokens, heads, dim] Q/K/V on the same device")
    op = _backend(q)
    # Ties in the original top-k routing can leave a whole row empty. Supply
    # the kernel with a valid first key block and clear those rows afterwards.
    empty = ~mask.any(dim=-1, keepdim=True)
    allowed = mask | (empty & (torch.arange(k_len // block, device=q.device) == 0))
    if op is None:
        y = _tiled_attention(q, k, v, allowed, softmax_scale)
        _calls["dense"] += 1
    else:
        if streaming is None:
            streaming = torch.zeros(2 * heads, device=q.device, dtype=torch.int32)
        for arg, size in ((cu_q, 2), (cu_k, 2), (head_types, heads), (streaming, 2 * heads)):
            if (arg is None or arg.shape != (size,) or arg.dtype != torch.int32
                    or arg.device != q.device or not arg.is_contiguous()):
                raise ValueError("Expected contiguous int32 FlashVSR metadata on the Q device")
        # A failed launch must propagate, even in auto mode.
        y = op(
            q, k, v, cu_q, cu_k, head_types, streaming, allowed, q_len, k_len, 0.,
            deterministic=deterministic, softmax_scale=softmax_scale, is_causal=False,
        )
        _calls["bsa"] += 1
    y = y.view(-1, block, heads, dim)
    return y.masked_fill(empty[0].transpose(0, 1).unsqueeze(1), 0).view_as(q)


def real_rope(x, freqs, num_heads):
    b, t, c = x.shape
    a, bpart = x.float().view(b, t, num_heads, -1, 2).unbind(-1)
    cosine, sine = torch.view_as_real(freqs).float().unbind(-1)
    return torch.stack((a*cosine - bpart*sine, a*sine + bpart*cosine), -1).flatten(2).to(x.dtype)
