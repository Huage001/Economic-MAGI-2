"""MAGI video routing for mit-han-lab/Block-Sparse-Attention.

The sole attention operator is block_sparse_attn.block_sparse_attn_func.
This adapter prepares 128-token tiles and joins their FP32 natural-log
normalizers. The caller handles protected frames, other modalities and sinks.
"""

from functools import lru_cache
import math

import torch


def _load_official(device):
    if device.type != "cuda":
        raise RuntimeError("MAGI Block-Sparse requires the official CUDA Block-Sparse-Attention extension")
    try:
        from block_sparse_attn import block_sparse_attn_func
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Install mit-han-lab/Block-Sparse-Attention for this PyTorch and CUDA build"
        ) from exc
    return block_sparse_attn_func


@lru_cache(maxsize=24)
def tile_layout(grid):
    """Return 128-token [t,h,w] tiles (valid entries compacted to tile front), validity mask, and inverse."""
    shapes = [(1 << i, 1 << j, 128 >> (i + j)) for i in range(8) for j in range(8 - i)]

    def blocks(s):
        return tuple((n + a - 1) // a for n, a in zip(grid, s))

    fit = [s for s in shapes if all(n >= a for n, a in zip(grid, s))]
    shape = min(fit or shapes, key=lambda s: (math.prod(blocks(s)), max(s) / min(s), s))
    t, h, w = shape
    bt, bh, bw = blocks(shape)
    table = torch.full((bt * t, bh * h, bw * w), -1, dtype=torch.long, device="cpu")
    table[: grid[0], : grid[1], : grid[2]] = torch.arange(math.prod(grid), device="cpu").view(grid)
    table = table.view(bt, t, bh, h, bw, w).permute(2, 4, 0, 1, 3, 5).reshape(-1, 128)
    valid = table >= 0
    if not valid.all():
        # Compact valid slots to the front of each 128-token tile so valid_sizes[b] is exact.
        m = table.shape[0]
        compact = torch.zeros((m, 128), dtype=torch.long, device="cpu")
        cvalid = torch.zeros((m, 128), dtype=torch.bool, device="cpu")
        for b in range(m):
            row = table[b]
            v = row[row >= 0]
            c = v.numel()
            if c:
                compact[b, :c] = v
                cvalid[b, :c] = True
        table, valid = compact, cvalid
    else:
        table = table.clamp_min(0)
    inverse = torch.empty(math.prod(grid), dtype=torch.long, device="cpu")
    inverse[table[valid]] = torch.arange(table.numel(), device="cpu").view_as(table)[valid]
    return table, valid, inverse


@lru_cache(maxsize=24)
def _tile_layout_dev(grid, device):
    table, valid, inv = tile_layout(grid)
    counts = valid.sum(1).to(dtype=torch.int32)
    all_full = bool(valid.all())
    return (
        table.reshape(-1).to(device),
        valid.to(device),
        counts.to(device),
        inv.to(device),
        all_full,
    )


def _moments(x, valid, counts):
    y = x.float() * valid[None, :, :, None]
    return y.sum(2) / counts, y.square().sum(2) / counts


def _routes(q, k, valid, counts, real, keep, chunk):
    """Calculate the existing variance-corrected Veda top-k mask, True = attend."""
    heads, m, _, d = q.shape
    group = heads // k.size(0)
    if keep == 1.0 or m == 1:
        return torch.ones(heads, m, m, device=q.device, dtype=torch.bool)

    # Respect the original equal-cost budget including fractional rows. The
    # diagonal must be visible and consumes one of the selected blocks.
    budget = max(1.0, min(float(m), keep * math.ceil(real / 128) ** 2 / m))
    base = math.floor(budget)
    frac = round(budget - base, 12)
    row_budget = None
    if frac:
        edge = (torch.arange(m + 1, dtype=torch.float64, device="cpu") * frac).floor().long()
        row_budget = (base + edge[1:] - edge[:-1]).to(q.device)
    size = base + int(bool(frac))
    cnt = counts.float().view(1, m, 1)
    logs = cnt.log().transpose(1, 2)

    # Keep only moments of K on the unique KV heads. Form Q statistics and
    # routing scores by chunks, without constructing a token-pair matrix.
    km = k.new_empty((k.size(0), m, d), dtype=torch.float32)
    variance = torch.empty_like(km)
    for start in range(0, m, chunk):
        part = slice(start, start + chunk)
        keys = k[:, part].float()
        good = valid[None, part, :, None]
        km[:, part] = (keys * good).sum(2) / cnt[:, part]
        variance[:, part] = ((keys - km[:, part, None, :]).square() * good).sum(2) / cnt[:, part]
    km, variance = (t.repeat_interleave(group, dim=0) for t in (km, variance))
    mask = torch.zeros(heads, m, m, device=q.device, dtype=torch.bool)
    diag = torch.arange(m, device=q.device)
    slot = torch.arange(size, device=q.device)
    for start in range(0, m, chunk):
        part = slice(start, start + chunk)
        qm, q2 = _moments(q[:, part], valid[part], cnt[:, part])
        scores = torch.bmm(qm, km.transpose(1, 2)) * (d**-0.5)
        scores += logs + torch.bmm(q2, variance.transpose(1, 2)) * (0.5 / d)
        scores.scatter_(2, diag[part].view(1, -1, 1).expand(heads, -1, -1), torch.inf)
        ids = scores.topk(size, dim=2, sorted=row_budget is not None).indices
        if row_budget is None:
            mask[:, part].scatter_(2, ids, True)
        else:
            slots = slot[None, :] < row_budget[part, None]
            mask[:, part].scatter_(2, ids, slots[None].expand_as(ids))
    return mask


@lru_cache(maxsize=24)
def _partial_layout(grid, device):
    """Partition ragged tiles into groups with a uniform replication count.

    The official mask is blockwise. A 96-key edge tile, for example, becomes
    64 keys repeated twice and 32 repeated four times in separate launches.
    Subtracting log(repetitions) from each LSE restores its exact softmax mass.
    No padding keys participate. Geometry is cached independently of routing.
    """
    table, valid, _ = tile_layout(grid)
    counts = valid.sum(1)
    pieces = []
    for width in (128, 64, 32, 16, 8, 4, 2, 1):
        tiles = (counts & width).nonzero().flatten()
        if not len(tiles):
            continue
        # Higher bits describe the prefix already assigned to larger pieces.
        start = (counts[tiles] // (2 * width)) * (2 * width)
        offsets = start[:, None] + torch.arange(128, device="cpu") % width
        rows = table[tiles].gather(1, offsets).flatten()
        pieces.append((tiles.to(device), rows.to(device), math.log(128 // width)))
    return tuple(pieces)


@lru_cache(maxsize=64)
def _metadata(device, rows, heads):
    return (torch.tensor([0, rows], device=device, dtype=torch.int32),
            torch.ones(heads, device=device, dtype=torch.int32),
            torch.zeros(2 * heads, device=device, dtype=torch.int32))


def _call(op, q, k, v, mask):
    """Official packed Q/K/V, one sequence per batch, native GQA."""
    q_rows, heads, dim = q.shape
    cu_q, head_types, stream = _metadata(q.device, q_rows, heads)
    cu_k = cu_q if len(k) == q_rows else _metadata(q.device, len(k), heads)[0]
    # With zero dropout the Python API returns the LSE while the CUDA kernel
    # leaves the optional full probability tensor empty.
    y, lse, _ = op(q, k, v, cu_q, cu_k, head_types, stream, mask.unsqueeze(0).contiguous(),
                   q_rows, len(k), 0.0, softmax_scale=dim**-0.5, is_causal=False, return_attn_probs=True)
    if y.shape != q.shape or lse.shape != (1, heads, q_rows) or lse.dtype != torch.float32:
        raise RuntimeError("Unexpected output or LSE layout from mit-han-lab/Block-Sparse-Attention")
    return y.transpose(0, 1).float(), lse[0]


def _ragged(op, q, k, v, routes, grid):
    total = mass = None
    for columns, rows, log_repeat in _partial_layout(grid, q.device):
        keep = routes.index_select(-1, columns)
        active = keep.any(-1)
        # Avoid undefined empty rows in an individual launch. The dummy
        # contribution is discarded before merging disjoint key sets.
        keep[..., 0] |= ~active
        y, lse = _call(op, q, k.index_select(0, rows), v.index_select(0, rows), keep)
        active = active.repeat_interleave(128, dim=-1)
        lse = (lse - log_repeat).masked_fill_(~active, -torch.inf)
        y.masked_fill_(~active[..., None], 0)
        if total is None:
            total, mass = y, lse
            continue
        merged = torch.logaddexp(mass, lse)
        pivot = merged.masked_fill(merged == -torch.inf, 0)
        total.mul_((mass - pivot).exp()[..., None])
        total.addcmul_(y, (lse - pivot).exp()[..., None])
        mass = merged
    return total, mass


@torch.no_grad()
def block_video(q, k, v, grid, plan):
    """[Hq,N,128], [Hkv,N,128] -> FP32 video output [Hq,N,128] and ln Z [Hq,N]."""
    grid = tuple(grid)
    if len(grid) != 3 or min(grid) < 1 or q.ndim != 3 or k.ndim != 3:
        raise ValueError("Expected [heads, T*H*W, 128] and a positive 3D grid")
    heads, n, dim = q.shape
    if (dim != 128 or n != math.prod(grid) or not heads or not k.size(0) or heads % k.size(0)
            or k.shape != v.shape or k.shape[1:] != q.shape[1:] or not q.device == k.device == v.device
            or not q.dtype == k.dtype == v.dtype or q.dtype not in (torch.bfloat16, torch.float16)):
        raise ValueError("Official Block-Sparse requires matching BF16/FP16 video tensors and integral GQA")
    op = _load_official(q.device)
    order, valid, counts, inverse, all_full = _tile_layout_dev(grid, q.device)
    qt, kt = (x.transpose(0, 1).index_select(0, order) for x in (q, k))
    qa, ka = (x.transpose(0, 1).view(x.size(1), -1, 128, dim) for x in (qt, kt))
    routes = _routes(qa, ka, valid, counts, n, plan.block_keep, plan.chunk)
    if all_full:
        vt = v.transpose(0, 1).index_select(0, order)
        y, lse = _call(op, qt, kt, vt, routes)
    else:
        del ka, kt
        y, lse = _ragged(op, qt, k.transpose(0, 1), v.transpose(0, 1), routes, grid)
    return y.index_select(1, inverse), lse.index_select(1, inverse)
