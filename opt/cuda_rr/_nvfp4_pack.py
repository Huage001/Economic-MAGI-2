"""Fuse BF16 inverse scales, H32 and per-row NVFP4 encoding on Blackwell."""

import torch
import triton
import triton.language as tl

from quant.nvfp4 import _h32


@triton.jit
def _pack_rows(
    X, Inv, Experts, H, Q, Scales, Gains,
    K: tl.constexpr, BLOCK: tl.constexpr, INV_ROWS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * K + cols, mask=cols < K, other=0.0)
    if INV_ROWS:
        if INV_ROWS == 1:
            inv = tl.load(Inv + cols, mask=cols < K, other=0.0)
        else:
            expert = tl.load(Experts + row)
            valid = (expert >= 0) & (expert < INV_ROWS)
            tl.device_assert(valid, "NVFP4 inverse-scale expert out of range")
            inv = tl.load(Inv + expert * K + cols, mask=valid & (cols < K), other=0.0)
        x = (x.to(tl.float32) * inv.to(tl.float32)).to(tl.bfloat16)

    # Use the same pre-rounded BF16 normalization coefficients as rotate_h32.
    # All H32 sub-vectors in a row fit in one CTA. No global rotated tensor.
    lane = tl.arange(0, 32)
    h = tl.load(H + 32 * lane[:, None] + lane[None, :])
    rotated = tl.dot(tl.reshape(x, (BLOCK // 32, 32)), h, out_dtype=tl.float32)
    blocks = tl.reshape(rotated.to(tl.bfloat16).to(tl.float32), (BLOCK // 16, 16))
    peak = tl.max(tl.abs(blocks), axis=1)
    gain = tl.max(peak, axis=0) * (1.0 / (448.0 * 6.0))
    raw = tl.div_rn(peak * (1.0 / 6.0), tl.where(gain > 0.0, gain, 1.0))
    scale = tl.minimum(raw, 448.0).to(tl.float8e4nv)
    factor = scale.to(tl.float32) * gain
    safe = tl.where(factor > 0.0, factor, 1.0)
    normalized = tl.where(factor[:, None] > 0.0, tl.div_rn(blocks, safe[:, None]), 0.0)
    lo, hi = tl.split(tl.reshape(normalized, (BLOCK // 2, 2)))
    # PTX cvt packs its first source into the HIGH nibble. RN is ties-to-even.
    packed = tl.inline_asm_elementwise(
        asm="{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; cvt.u32.u8 $0, p; }",
        constraints="=r,f,f", args=[lo, hi], dtype=tl.uint32, is_pure=True, pack=1,
    )
    qcols = tl.arange(0, BLOCK // 2)
    scols = tl.arange(0, BLOCK // 16)
    tl.store(Q + row * (K // 2) + qcols, packed.to(tl.uint8), mask=qcols < K // 2)
    tl.store(Scales + row * (K // 16) + scols, scale.to(tl.uint8, bitcast=True), mask=scols < K // 16)
    tl.store(Gains + row, gain)


def pack_rows(x, inv=None, experts=None):
    """Pack sorted BF16 rows, optionally applying shared or per-expert inverse scales."""
    if (x.ndim != 2 or not x.is_cuda or x.dtype != torch.bfloat16
            or not x.is_contiguous() or not 0 < x.size(1) <= 4096 or x.size(1) % 32):
        raise ValueError("Expected contiguous CUDA BF16 [M,K] with K divisible by 32 and K <= 4096")
    m, k = x.shape
    if inv is not None and (inv.ndim != 2 or inv.device != x.device or inv.dtype != x.dtype
                            or not inv.size(0) or inv.size(1) != k or not inv.is_contiguous()):
        raise ValueError("Expected contiguous BF16 [1,K] or [E,K] inverse scales")
    inv_rows = 0 if inv is None else inv.size(0)
    if inv_rows > 1 and (experts is None or experts.shape != (m,) or experts.device != x.device
                         or experts.dtype != torch.int64 or not experts.is_contiguous()):
        raise ValueError("Per-expert inverse scales require contiguous CUDA INT64 [M] indices")
    arch = torch.cuda.get_device_capability(x.device)
    if arch not in ((10, 0), (12, 0)) or torch.version.hip:
        raise RuntimeError("NVFP4 encoding requires NVIDIA SM100 or SM120")
    q = x.new_empty((m, k // 2), dtype=torch.uint8)
    scales = x.new_empty((m, k // 16), dtype=torch.uint8)
    gains = x.new_empty((m,), dtype=torch.float32)
    if m:
        block = max(512, triton.next_power_of_2(k))
        # On SM100, keep the small H32 dot warp-local. Triton 3.6 otherwise
        # fails TMem layout optimization when lowering the subsequent reduction.
        warps = min(2, block // 512) if arch == (10, 0) else block // 512
        with torch.cuda.device(x.device):
            _pack_rows[(m,)](
                x, inv if inv_rows else x, experts if inv_rows > 1 else x,
                _h32(x.device, torch.bfloat16), q, scales, gains,
                k, block, inv_rows, num_warps=warps,
            )
    return q, scales, gains
