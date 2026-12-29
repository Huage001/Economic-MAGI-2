"""Optional Triton kernels for the MAGI-2 CUDA branch. Imported lazily by cuda_quant."""

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_mm(
    X, W, SX, SW, Y, ExpertIds, RowEnds, TileEnds, E: tl.constexpr,
    K: tl.constexpr, N: tl.constexpr, SW_E: tl.constexpr, SW_K: tl.constexpr, SW_N: tl.constexpr,
    QUANTIZED: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    expert = tl.load(ExpertIds + pid)
    if expert >= E:
        return
    first = tl.load(RowEnds + expert - 1, mask=expert > 0, other=0)
    last = tl.load(RowEnds + expert)
    start_tile = tl.load(TileEnds + expert - 1, mask=expert > 0, other=0)
    rows = first + (pid - start_tile) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    # All weights for one 256-expert bank fit on a rank. Use 64-bit offsets
    # for flattened weights and long sequences even with 32-bit row counts.
    xb = rows.to(tl.int64) * K
    wb = W + expert.to(tl.int64) * SW_E
    if QUANTIZED:
        acc = tl.zeros((BM, BN), dtype=tl.int32)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for i in range(0, K, BK):
        k = i + tl.arange(0, BK)
        a = tl.load(X + xb[:, None] + k[None, :], mask=rows[:, None] < last, other=0)
        b = tl.load(wb + k[:, None] * SW_K + cols[None, :] * SW_N, mask=cols[None, :] < N, other=0)
        if QUANTIZED:
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        else:
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    if QUANTIZED:
        sx = tl.load(SX + rows, mask=rows < last, other=0).to(tl.float32)
        sw = tl.load(SW + expert * N + cols, mask=cols < N, other=0).to(tl.float32)
        value = acc.to(tl.float32) * sx[:, None] * sw[None, :]
    else:
        value = acc
    tl.store(Y + rows.to(tl.int64)[:, None] * N + cols[None, :], value,
             mask=(rows[:, None] < last) & (cols[None, :] < N))


def grouped_mm(x, w, counts, sx, sw, dtype):
    m, k = x.shape
    e, _, n = w.shape
    bm = 32 if m < 64 * e else 64
    bn, bk = 128, 64
    quantized = x.dtype == torch.int8
    # At most E-1 extra tiles are needed for non-aligned expert boundaries.
    # The overestimate avoids a .item() synchronization per projection.
    slots = min(m, triton.cdiv(m, bm) + e - 1)
    counts = counts.to(device=x.device, dtype=torch.int32).reshape(-1)
    row_ends = counts.cumsum(0, dtype=torch.int32)
    tile_ends = ((counts + bm - 1) // bm).cumsum(0, dtype=torch.int32)
    ids = torch.searchsorted(
        tile_ends, torch.arange(slots, device=x.device, dtype=torch.int32), right=True, out_int32=True,
    )
    y = torch.empty((m, n), device=x.device, dtype=dtype)
    _grouped_mm[(slots, triton.cdiv(n, bn))](
        x.contiguous(), w, sx.contiguous() if quantized else x, sw.contiguous() if quantized else x,
        y, ids, row_ends, tile_ends, e, k, n, *w.stride(), quantized, bm, bn, bk, num_warps=4,
    )
    return y


@triton.jit
def _unpack(Q, SRel, CB, FP8, Y, K: tl.constexpr, N: tl.constexpr,
            BK: tl.constexpr, BN: tl.constexpr):
    expert = tl.program_id(2).to(tl.int64)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.program_id(0) * BK + tl.arange(0, BK)
    row = expert * N + n
    valid = (n[:, None] < N) & (k[None, :] < K)
    byte = tl.load(Q + row[:, None] * (K // 2) + k[None, :] // 2, mask=valid, other=0)
    scale_idx = tl.load(SRel + row[:, None] * (K // 16) + k[None, :] // 16, mask=valid, other=0)
    code_idx = (byte.to(tl.int32) >> ((k[None, :] & 1) * 4)) & 15
    value = tl.load(CB + code_idx) * tl.load(FP8 + scale_idx.to(tl.int32))
    # Round ties to even, matching torch.round for both signs.
    value = tl.minimum(127.0, tl.maximum(-127.0, value))
    lo = tl.floor(value)
    frac = value - lo
    rounded = lo.to(tl.int32)
    up = (frac > 0.5) | ((frac == 0.5) & ((rounded & 1) != 0))
    packed = (rounded + up.to(tl.int32)).to(tl.int8)
    dst = Y + (expert * K + k[:, None]) * N + n[None, :]
    tl.store(dst, tl.trans(packed), mask=(k[:, None] < K) & (n[None, :] < N))


def unpack(q, s_rel, codebook, fp8, out):
    n, half_k = q.shape[-2:]
    k = 2 * half_k
    e = q.numel() // (n * half_k)
    bk, bn = 128, 32
    _unpack[(triton.cdiv(k, bk), triton.cdiv(n, bn), e)](
        q, s_rel, codebook.contiguous(), fp8, out, k, n, bk, bn, num_warps=4,
    )
    return out
