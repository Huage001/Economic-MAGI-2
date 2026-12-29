"""FlashVSR v1.1 per-head block mask, tiled in query blocks."""
import math
import os

import torch
import torch.nn.functional as F


def masked_attention(q, k, v, cu_q, cu_k, head_types, streaming, mask,
                     q_len, k_len, p_dropout, *, deterministic=False,
                     softmax_scale=None, is_causal=False, exact_streaming=False,
                     return_attn_probs=False):
    if p_dropout or is_causal or exact_streaming or return_attn_probs:
        raise ValueError("Only the FlashVSR inference mask is supported")
    block = 128
    heads, dim = q.shape[-2:]
    assert mask.shape == (1, heads, q_len // block, k_len // block)
    assert q.shape[0] == q_len and k.shape[0] == k_len == v.shape[0]
    scale = softmax_scale if softmax_scale is not None else 1 / math.sqrt(dim)
    # Avoid all-masked softmax. The corresponding output rows are zeroed below.
    empty = ~mask.any(dim=-1, keepdim=True)
    allowed = mask | (empty & (torch.arange(k_len // block, device=q.device) == 0))
    width = int(os.getenv("MASK_Q_BLOCKS", "12"))
    if width < 1:
        raise ValueError("MASK_Q_BLOCKS must be positive")
    parts = []
    for i in range(0, q_len // block, width):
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
    y = torch.cat(parts, dim=0).view(-1, block, heads, dim)
    return y.masked_fill(empty[0].transpose(0, 1).unsqueeze(1), 0).view_as(q)


def real_rope(x, freqs, num_heads):
    b, t, c = x.shape
    a, bpart = x.float().view(b, t, num_heads, -1, 2).unbind(-1)
    cosine, sine = torch.view_as_real(freqs).float().unbind(-1)
    return torch.stack((a*cosine - bpart*sine, a*sine + bpart*cosine), -1).flatten(2).to(x.dtype)
