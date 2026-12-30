"""Ascend implementation of the FlashAttention calls in MAGI-2. BSND input."""
import torch


def flash_attn_func(q, k, v, softmax_scale=None, return_attn_probs=False):
    if q.device.type != "npu":
        raise ValueError("The diffusion transformer requires Ascend NPU tensors")
    import torch_npu

    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    out, m, s, *_ = torch_npu.npu_fusion_attention(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        head_num=q.shape[2],
        input_layout="BSND",
        scale=scale,
        keep_prob=1.0,
        sparse_mode=0,
    )
    if not return_attn_probs:
        return out
    # CANN returns the lane-replicated softmax max and normalizer as [B,N,S,8].
    return out, m[..., 0] + s[..., 0].log(), None


def flash_attn_with_sink(q, k, v, sinks, softmax_scale=None):
    """Fused CANN FlashAttention with native per-head attention sinks.

    Avoids the post-FA log/sigmoid/FP32 rescaling pass and matches the FP32 exact
    reference slightly more closely than manual LSE rescaling.
    """
    if q.device.type != "npu":
        raise ValueError("The diffusion transformer requires Ascend NPU tensors")
    import torch_npu

    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    out, *_ = torch_npu.npu_fusion_attention(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        head_num=q.shape[2],
        input_layout="BSND",
        scale=scale,
        keep_prob=1.0,
        sparse_mode=0,
        sink=sinks.float().contiguous(),
    )
    return out


if __name__ == "__main__":
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    for S in (253, 1025):
        torch.manual_seed(S)
        q, k, v = [torch.randn(1, S, h, 128).bfloat16() for h in (8, 1, 1)]
        sinks = torch.linspace(-4.0, 6.0, 8)
        out, lse, _ = flash_attn_func(q.npu(), k.npu(), v.npu(), return_attn_probs=True)
        out_sink = flash_attn_with_sink(q.npu(), k.npu(), v.npu(), sinks.npu())
        a = (q.float().transpose(1, 2) @ k.float().transpose(1, 2).transpose(-1, -2)) * 128**-0.5
        ref = (a.softmax(-1) @ v.float().transpose(1, 2)).transpose(1, 2)
        dlse = (lse.cpu() - a.logsumexp(-1)).abs().max().item()
        dout = (out.cpu() - ref).abs().max().item()
        ref_sink = ref * torch.sigmoid(a.logsumexp(-1).transpose(1, 2) - sinks[None, None, :])[..., None]
        dsink = (out_sink.cpu().float() - ref_sink).abs().max().item()
        print(f"S={S} max error lse={dlse} output={dout} native_sink={dsink}", flush=True)
        assert dlse < 0.01 and dout < 0.01 and dsink < 0.01
    print("PASS attention")
