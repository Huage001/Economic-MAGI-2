"""Two fused projections over native s4-g64-v1 weights, imported lazily on CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _schedule(Counts, Tiles, Slots, E: tl.constexpr, BM: tl.constexpr,
              BLOCK_E: tl.constexpr, BLOCK_T: tl.constexpr):
    # A CTA per expert. For a MAGI head the entire input is 256 counts and
    # fits in L1. Emit disjoint (expert, first row, row limit) spans directly,
    # including any partial tiles. No host-visible total or padded X tensor.
    expert = tl.program_id(0)
    idx = tl.arange(0, BLOCK_E)
    prior = tl.load(Counts + idx, mask=idx < expert, other=0).to(tl.int32)
    first = tl.sum(prior, axis=0)
    offset = tl.sum((prior + BM - 1) // BM, axis=0)
    size = tl.load(Counts + expert).to(tl.int32)
    tiles = (size + BM - 1) // BM
    # The last expert fills the unused tail, even if it routed zero rows.
    limit = tl.where(expert == E - 1, Slots - offset, tiles)
    for start in range(0, limit, BLOCK_T):
        j = start + tl.arange(0, BLOCK_T)
        dst = offset + j
        mask = (j < limit) & (dst >= 0) & (dst < Slots)
        tl.store(Tiles + dst, tl.where(j < tiles, expert, E), mask=mask)
        tl.store(Tiles + Slots + dst, first + j * BM, mask=mask)
        tl.store(Tiles + 2 * Slots + dst, first + size, mask=mask)


@triton.jit
def _decode(Q, S, cols, BN: tl.constexpr):
    # One 64-wide K group. Adjacent K positions occupy the low/high nibbles.
    byte = tl.load(Q + cols[:, None] * 32 + tl.arange(0, 32)[None, :]).to(tl.int32)
    lo = ((byte & 15) ^ 8) - 8
    hi = ((byte >> 4) ^ 8) - 8
    q = tl.reshape(tl.join(lo, hi), (BN, 64))
    scales = tl.load(S + cols).to(tl.float32)
    return (q.to(tl.float32) * scales[:, None]).to(S.dtype.element_ty)


@triton.jit
def _grouped(
    X, Q, S, Inv, Y, Tiles, Slots, Base, Active, M,
    E: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    GATE: tl.constexpr, SMOOTH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    WINDOWED: tl.constexpr, GROUP_M: tl.constexpr,
):
    # Adjacent row tiles reuse packed weight blocks in L2. Keep nearby N
    # blocks close too, instead of sweeping all experts for each column.
    pid = tl.program_id(0)
    local = pid // (GROUP_M * (N // BN)) * GROUP_M + pid % GROUP_M
    if local >= Active:
        return
    tile = Base + local
    expert = tl.load(Tiles + tile)
    if expert >= E:
        return
    first = tl.load(Tiles + Slots + tile)
    last = tl.load(Tiles + 2 * Slots + tile)
    rows = first + tl.arange(0, BM)
    valid = (rows >= 0) & (rows < last) & (rows < M)
    scratch_rows = local * BM + tl.arange(0, BM) if WINDOWED else rows
    src = rows if GATE else scratch_rows
    dst = scratch_rows if GATE else rows
    cols = (pid // GROUP_M % (N // BN)) * BN + tl.arange(0, BN)
    pitch: tl.constexpr = 2 * N if GATE else N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if GATE:
        up = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, K // 64):
        k = g * 64 + tl.arange(0, 64)
        a = tl.load(X + src.to(tl.int64)[:, None] * K + k[None, :], mask=valid[:, None], other=0)
        if SMOOTH:
            inv = tl.load(Inv + expert * K + k).to(tl.float32)
            a = a.to(tl.float32) * inv[None, :]
        a16 = a.to(S.dtype.element_ty)
        offset = (expert.to(tl.int64) * (K // 64) + g) * pitch
        b = _decode(Q + offset * 32, S + offset, cols, BN)
        acc = tl.dot(a16, tl.trans(b), acc, out_dtype=tl.float32)
        if GATE:
            b_up = _decode(Q + offset * 32, S + offset, cols + N, BN)
            up = tl.dot(a16, tl.trans(b_up), up, out_dtype=tl.float32)
    if GATE:
        # Match the separate W4A16 matmul rounding before the FP32 activation.
        gate = tl.minimum(acc.to(S.dtype.element_ty).to(tl.float32), 7.0)
        linear = tl.maximum(-7.0, tl.minimum(up.to(S.dtype.element_ty).to(tl.float32), 7.0))
        acc = gate * tl.sigmoid(1.702 * gate) * (linear + 1.0)
    tl.store(Y + dst.to(tl.int64)[:, None] * N + cols[None, :], acc, mask=valid[:, None])


def fused_ffn(x, counts, gate, down, plan):
    m, k = x.shape
    e, d = counts.numel(), down.w.size(1) * 64
    bm, slots, per_pass, scratch_rows = plan
    bn = 64
    group_m = 8 if m >= e * bm * 8 else (4 if m >= e * bm * 4 else 1)
    windowed = per_pass < slots
    tiles = torch.empty((3, slots), device=x.device, dtype=torch.int32)
    _schedule[(e,)](
        counts.to(device=x.device).contiguous(), tiles, slots, e, bm,
        triton.next_power_of_2(e), 128, num_warps=4,
    )
    hidden = x.new_empty((scratch_rows, d), dtype=gate.scale.dtype)
    out = x.new_empty((m, k), dtype=down.scale.dtype)

    def project(rows, bank, y, activation, base, active):
        n = y.shape[1]
        grid = (triton.cdiv(active, group_m) * group_m * (n // bn),)
        _grouped[grid](
            rows, bank.w, bank.scale, bank.inv if bank.inv is not None else rows, y,
            tiles, slots, base, active, m, e, rows.shape[1], n,
            activation, bank.inv is not None, bm, bn, windowed, group_m,
            num_warps=4, num_stages=2,
        )

    for base in range(0, slots, per_pass):
        active = min(per_pass, slots - base)
        project(x, gate, hidden, True, base, active)
        project(hidden, down, out, False, base, active)
    return out
