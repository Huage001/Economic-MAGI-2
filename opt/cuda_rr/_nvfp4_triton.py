"""Blackwell grouped NVFP4 projections. Inputs are contiguous in expert-major order."""

import torch
import triton
import triton.language as tl

from ._triton import _schedule


@triton.jit
def _nvfp4_mm(
    A, AS, AG, W, WS, WG, Y, Tiles, Slots, M,
    E: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
):
    # Keep neighboring row tiles of an expert close together for L2 reuse.
    pid = tl.program_id(0)
    blocks_n: tl.constexpr = (N + BN - 1) // BN
    tile = pid // (GROUP_M * blocks_n) * GROUP_M + pid % GROUP_M
    if tile >= Slots:
        return
    expert = tl.load(Tiles + tile)
    if expert >= E:
        return
    first = tl.load(Tiles + Slots + tile)
    last = tl.load(Tiles + 2 * Slots + tile)
    rows = first + tl.arange(0, BM)
    cols = (pid // GROUP_M % blocks_n) * BN + tl.arange(0, BN)
    use_a = (rows >= 0) & (rows < last) & (rows < M)
    use_w = cols < N
    ar = rows.to(tl.int64)
    wr = expert.to(tl.int64) * N + cols
    acc = tl.zeros((BM, BN), tl.float32)
    for step in range(0, (K + BK - 1) // BK):
        packed = step * (BK // 2) + tl.arange(0, BK // 2)
        group = step * (BK // 16) + tl.arange(0, BK // 16)
        a = tl.load(A + ar[:, None] * (K // 2) + packed[None, :],
                    mask=use_a[:, None] & (packed[None, :] < K // 2), other=0)
        w = tl.load(W + wr[:, None] * (K // 2) + packed[None, :],
                    mask=use_w[:, None] & (packed[None, :] < K // 2), other=0)
        sa = tl.load(AS + ar[:, None] * (K // 16) + group[None, :],
                     mask=use_a[:, None] & (group[None, :] < K // 16), other=0)
        sw = tl.load(WS + wr[:, None] * (K // 16) + group[None, :],
                     mask=use_w[:, None] & (group[None, :] < K // 16), other=0)
        # E4M3 bytes encode positive NVFP4 scales for 16 values. Passing uint8
        # to dot_scaled instead would select the E8M0 / 32-value MX format.
        sa = sa.to(tl.float8e4nv, bitcast=True)
        sw = sw.to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a, sa, "e2m1", tl.trans(w), sw, "e2m1", acc)

    ag = tl.load(AG + ar, mask=use_a, other=0.0)
    wg = tl.load(WG + expert)
    out = acc * (ag * wg)[:, None]
    tl.store(Y + ar[:, None] * N + cols[None, :], out.to(tl.bfloat16),
             mask=use_a[:, None] & use_w[None, :])


def grouped_mm(aq, ascale, aglobal, wq, wscale, wglobal, counts):
    """Project sorted rows [M,K] against [E,N,K] using E2M1 and per-16 E4M3.

    Each adjacent pair along K occupies one byte, low nibble first. The caller
    provides expert counts from dispatch and FP32 global dequantization factors.
    """
    if aq.ndim != 2 or wq.ndim != 3 or not aq.is_cuda:
        raise ValueError("Expected CUDA NVFP4 operands [M,K/2] and [E,N,K/2]")
    m, half_k = aq.shape
    e, n, _ = wq.shape
    k = 2 * half_k
    if not e or not n or not k or k % 16 or m >= 2**31 - 128:
        raise ValueError("NVFP4 requires nonempty experts, N and aligned K divisible by 16")
    for t, shape, dtype in (
        (aq, (m, half_k), torch.uint8), (ascale, (m, k // 16), torch.uint8),
        (aglobal, (m,), torch.float32), (wq, (e, n, half_k), torch.uint8),
        (wscale, (e, n, k // 16), torch.uint8), (wglobal, (e,), torch.float32),
    ):
        if t.shape != shape or t.dtype != dtype or t.device != aq.device or not t.is_contiguous():
            raise ValueError(f"Expected contiguous NVFP4 {shape} {dtype} on {aq.device}")
    if counts.shape != (e,) or counts.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected one integer count per NVFP4 expert")
    if not m:
        return aq.new_empty((0, n), dtype=torch.bfloat16)
    arch = torch.cuda.get_device_capability(aq.device)
    if arch not in ((10, 0), (12, 0)) or torch.version.hip:
        raise RuntimeError("NVFP4 grouped matmul requires NVIDIA SM100 or SM120")
    bm, bn, bk = (128, 128, 128) if arch == (10, 0) else (64, 128, 128)
    group_m = 4 if m >= e * bm * 4 else 1
    slots = min(m, triton.cdiv(m, bm) + e - 1)
    out = aq.new_empty((m, n), dtype=torch.bfloat16)
    with torch.cuda.device(aq.device):
        tiles = aq.new_empty((3, slots), dtype=torch.int32)
        _schedule[(e,)](counts.to(aq.device).contiguous(), tiles, slots, e, bm,
                        triton.next_power_of_2(e), 128, num_warps=4)
        grid = (triton.cdiv(slots, group_m) * group_m * triton.cdiv(n, bn),)
        _nvfp4_mm[grid](aq, ascale, aglobal, wq, wscale, wglobal, out, tiles, slots, m,
                        e, k, n, bm, bn, bk, group_m, num_warps=4, num_stages=2)
    return out
