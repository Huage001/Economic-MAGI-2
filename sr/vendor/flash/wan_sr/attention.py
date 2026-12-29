"""FlashVSR v1.1 per-head masks for MIT Han Lab Block-Sparse-Attention."""
import torch


def masked_attention(q, k, v, cu_q, cu_k, head_types, streaming, mask,
                     q_len, k_len, p_dropout, *, deterministic=False,
                     softmax_scale=None, is_causal=False, exact_streaming=False,
                     return_attn_probs=False):
    if p_dropout or is_causal or exact_streaming or return_attn_probs:
        raise ValueError("Only the FlashVSR inference mask is supported")
    try:
        from block_sparse_attn import block_sparse_attn_func
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Wan FlashVSR requires mit-han-lab/Block-Sparse-Attention "
            "built for the current CUDA/PyTorch environment"
        ) from exc
    block = 128
    heads, dim = q.shape[-2:]
    if not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16) or dim not in (32, 64, 128):
        raise ValueError("FlashVSR sparse attention needs CUDA FP16/BF16 with head_dim 32, 64, or 128")
    if (q_len % block or k_len % block or mask.shape != (1, heads, q_len // block, k_len // block)
            or q.shape[0] != q_len or k.shape[0] != k_len or v.shape != k.shape):
        raise ValueError("Invalid FlashVSR block layout, expected one sequence of complete 128-token tiles")
    # Ties in the original top-k routing can leave a whole row empty. Supply
    # the kernel with a valid first key block and clear those rows afterwards.
    empty = ~mask.any(dim=-1, keepdim=True)
    allowed = mask | (empty & (torch.arange(k_len // block, device=q.device) == 0))
    if streaming is None:
        streaming = torch.zeros(2 * heads, device=q.device, dtype=torch.int32)
    y = block_sparse_attn_func(
        q, k, v, cu_q, cu_k, head_types, streaming, allowed, q_len, k_len, 0.,
        deterministic=deterministic, softmax_scale=softmax_scale, is_causal=False,
    ).view(-1, block, heads, dim)
    return y.masked_fill(empty[0].transpose(0, 1).unsqueeze(1), 0).view_as(q)


def real_rope(x, freqs, num_heads):
    b, t, c = x.shape
    a, bpart = x.float().view(b, t, num_heads, -1, 2).unbind(-1)
    cosine, sine = torch.view_as_real(freqs).float().unbind(-1)
    return torch.stack((a*cosine - bpart*sine, a*sine + bpart*cosine), -1).flatten(2).to(x.dtype)
