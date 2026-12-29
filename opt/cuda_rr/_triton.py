"""Two fused projections over native s4-g64-v1 weights, imported lazily on CUDA."""

import torch
import triton
import triton.language as tl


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
    X, Q, S, Inv, Y, TileExpert, RowEnds, TileEnds, M,
    E: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    GATE: tl.constexpr, SMOOTH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    # N is the number of output features after the optional fused SwiGLU.
    pid = tl.program_id(0)
    expert = tl.load(TileExpert + pid)
    if expert >= E:
        return
    first = tl.load(RowEnds + expert - 1, mask=expert > 0, other=0)
    last = tl.load(RowEnds + expert)
    base_tile = tl.load(TileEnds + expert - 1, mask=expert > 0, other=0)
    rows = first + (pid - base_tile) * BM + tl.arange(0, BM)
    valid = (rows < last) & (rows < M)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    pitch: tl.constexpr = 2 * N if GATE else N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if GATE:
        up = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, K // 64):
        k = g * 64 + tl.arange(0, 64)
        a = tl.load(X + rows.to(tl.int64)[:, None] * K + k[None, :], mask=valid[:, None], other=0)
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
    tl.store(Y + rows.to(tl.int64)[:, None] * N + cols[None, :], acc, mask=valid[:, None])


def fused_ffn(x, counts, gate, down):
    m, k = x.shape
    e, d = counts.numel(), down.w.size(1) * 64
    bm, bn = (32 if m < 64 * e else 64), 64
    # At most e-1 partially filled tiles are needed. Excess programs exit
    # before reading any data. Both projections share this GPU-only schedule.
    slots = min(m, triton.cdiv(m, bm) + e - 1)
    sizes = counts.to(device=x.device, dtype=torch.int32)
    row_ends = sizes.cumsum(0, dtype=torch.int32)
    tile_ends = ((sizes + bm - 1) // bm).cumsum(0, dtype=torch.int32)
    tile_expert = torch.searchsorted(
        tile_ends, torch.arange(slots, device=x.device, dtype=torch.int32), right=True, out_int32=True,
    )

    def project(rows, bank, n, activation):
        y = torch.empty((m, n), device=x.device, dtype=bank.scale.dtype)
        _grouped[(slots, n // bn)](
            rows, bank.w, bank.scale, bank.inv if bank.inv is not None else rows, y,
            tile_expert, row_ends, tile_ends, m, e, rows.shape[1], n,
            activation, bank.inv is not None, bm, bn, num_warps=4, num_stages=2,
        )
        return y

    hidden = project(x, gate, d, True)
    return project(hidden, down, k, False)
