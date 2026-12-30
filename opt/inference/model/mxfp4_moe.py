"""Ascend 950DT native W4A4 MXFP4 + Hadamard-32 MoE backend.

Uses:
  1. Pre-dispatch hardware-fused `npu_rotate_quant(x * inv_head, H32, float4_e2m1fn_x2)` (when gu_inv is None or [1, 512])
  2. Single-pass packed 4-bit routing (`pre_sort` over `[Tc, 272]` uint8)
  3. Native 950DT 4-bit Cube `npu_grouped_matmul(float4_e2m1fn_x2, g=32, glt=0)`
  4. Clipped SwiGLU7 with no down-projection smoothing
  5. Hardware-fused `npu_rotate_quant(hid, H32, float4_e2m1fn_x2)`
  6. Hardware-fused `npu_grouped_matmul_finalize_routing` (GMM2 + weighted token unpermute + scatter-add in ONE kernel!)
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def get_h32(device: torch.device) -> torch.Tensor:
    m = torch.tensor([[1.0]], dtype=torch.float32)
    while m.shape[0] < 32:
        m = torch.cat([torch.cat([m, m], dim=1), torch.cat([m, -m], dim=1)], dim=0)
    return (m / math.sqrt(32.0)).to(device=device, dtype=torch.bfloat16).contiguous()


def mxfp4_run_chunk(
    x_part: torch.Tensor,
    probs_part: torch.Tensor,
    ids_part: torch.Tensor,
    num_experts: int,
    gu_qw: torch.Tensor,
    gu_sw: torch.Tensor,
    gu_inv: torch.Tensor | None,
    dn_qw: torch.Tensor,
    dn_sw: torch.Tensor,
) -> torch.Tensor:
    """Execute one chunk [Tc, 512] of a single MoE head with native 950DT MXFP4+H32 kernels."""
    import torch_npu

    tc = x_part.shape[0]
    if tc == 0:
        return torch.empty_like(x_part)
    k_top = ids_part.shape[1]
    mc = tc * k_top
    dev = x_part.device
    H32 = get_h32(dev)

    # Sort routing assignments on AiCore (float32 argsort avoids AiCpu int32 fallback!)
    flat_e = ids_part.reshape(-1)
    perm = torch.argsort(flat_e.float(), stable=False)
    tok = (perm // k_top).to(torch.int64)
    probs_sorted = probs_part.reshape(-1).to(torch.float32).index_select(0, perm)
    cnt = torch.bincount(flat_e.to(torch.int64), minlength=num_experts).to(torch.int64)
    gl0 = cnt.cumsum(0).contiguous()

    # Stage 1: Rotate + MXFP4 quantize x_part (PRE-DISPATCH when gu_inv is None or [1, 512]!)
    x_in = (x_part * gu_inv) if gu_inv is not None else x_part
    qx_pre, sx_pre = torch_npu.npu_rotate_quant(x_in.contiguous(), H32, dst_dtype=torch_npu.float4_e2m1fn_x2)
    # Route the packed activation and its 16 scale bytes in one index_select.
    packed = torch.cat([qx_pre.view(torch.uint8), sx_pre.view(torch.uint8).reshape(tc, 16)], dim=1)
    packed_sorted = packed.index_select(0, tok)
    qx1 = packed_sorted[:, :256].contiguous()
    sx1 = packed_sorted[:, 256:].contiguous().view(mc, 8, 2)

    # Stage 2: Native 4-bit Cube GMM1 (gate_up)
    y1 = torch_npu.npu_grouped_matmul(
        [qx1],
        [gu_qw],
        scale=[gu_sw],
        per_token_scale=[sx1],
        group_list=gl0,
        split_item=3,
        group_type=0,
        group_list_type=0,
        output_dtype=torch.bfloat16,
        x_dtype=torch_npu.float4_e2m1fn_x2,
        weight_dtype=torch_npu.float4_e2m1fn_x2,
        scale_dtype=torch_npu.float8_e8m0fnu,
        per_token_scale_dtype=torch_npu.float8_e8m0fnu,
    )[0]

    # Stage 3: SwiGLU7.
    hid = torch_npu.npu_clipped_swiglu(y1, dim=-1, alpha=1.702, limit=7.0, bias=1.0, interleaved=False)

    # Stage 4: Hardware-fused Hadamard-32 Rotate + MXFP4 Dynamic Quant
    qx2, sx2 = torch_npu.npu_rotate_quant(hid.contiguous(), H32, dst_dtype=torch_npu.float4_e2m1fn_x2)

    # Stage 5: FUSED GMM2 + Weighted Combine (`npu_grouped_matmul_finalize_routing`)
    out = torch_npu.npu_grouped_matmul_finalize_routing(
        qx2,
        dn_qw,
        group_list=gl0,
        scale=dn_sw,
        pertoken_scale=sx2,
        row_index=tok,
        logit=probs_sorted,
        output_bs=tc,
        group_list_type=0,
        dtype=torch.float32,
        x_dtype=torch_npu.float4_e2m1fn_x2,
        w_dtype=torch_npu.float4_e2m1fn_x2,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
    )
    return out.to(x_part.dtype)
