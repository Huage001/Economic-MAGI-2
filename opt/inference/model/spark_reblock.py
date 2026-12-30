"""Content-sensitive Spark-H3 reblocking for MAGI-2, accelerated on Ascend 950.

Algorithm reference: Huage001/Ascend-H3, c1572731d188174cd22155acd30b0ded403608be,
src/h3_ascend/_vendor/spark/backend.py and spark_official/. Only geometry and
NPUGraph launch topology are cached; dynamic partitions rebuild per call.
Set MAGI2_SPARSE_ASCENDC=0 to force the portable PyTorch path.
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from functools import lru_cache
from threading import local

import numpy as np
import torch
import torch.nn.functional as F

from . import ascend_sparse as _as

_BLOCK = 64
_LANDMARKS = 32
_MAX_FANOUT = 16


@lru_cache(maxsize=16)
def _metric_rows(grid: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    """3-D Hilbert midpoint sample on a rectangular raster, one sample per complete block."""
    n = math.prod(grid)
    count = n // _BLOCK
    axes = np.indices(grid, dtype=np.int64).reshape(3, n)
    bits = max(1, (max(grid) - 1).bit_length())
    for bit in range(bits - 1, 0, -1):
        high = 1 << bit
        for axis in range(3):
            reverse = (axes[axis] & high) != 0
            exchange = np.where(reverse, 0, (axes[axis] ^ axes[0]) & (high - 1))
            axes[axis] ^= exchange
            axes[0] ^= np.where(reverse, high - 1, exchange)
    axes[1] ^= axes[0]
    axes[2] ^= axes[1]
    gray_flip = np.zeros(n, dtype=np.int64)
    for bit in range(1, bits):
        gray_flip ^= ((axes[2] >> bit) & 1) * ((1 << bit) - 1)
    axes ^= gray_flip
    distances = np.zeros(n, dtype=np.int64)
    for bit in reversed(range(bits)):
        for axis in axes:
            distances = (distances << 1) | ((axis >> bit) & 1)
    order = np.argsort(distances, kind="stable")
    midpoints = (2 * np.arange(count) + 1) * n // (2 * max(1, count))
    return torch.from_numpy(order[midpoints]).to(device=device, dtype=torch.long)


@lru_cache(maxsize=64)
def _const_tensor(vals: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(vals, dtype=dtype, device=device)


@lru_cache(maxsize=32)
def _upper_mask(m: int, device: torch.device) -> torch.Tensor:
    axis = torch.arange(m, device=device)
    return axis[:, None] < axis[None, :]


@lru_cache(maxsize=64)
def _arange_cache(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.arange(n, dtype=dtype, device=device)


@lru_cache(maxsize=8)
def _eye_cache(d: int, device: torch.device) -> torch.Tensor:
    return torch.eye(d, dtype=torch.float32, device=device).unsqueeze(0)


def _gram_factor_npu(gram: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Symmetric matrix square root G^{1/2} on NPU via Frobenius-scaled Newton-Schulz.

    Since G^{1/2} @ (G^{1/2})^T == G == L @ L^T, pairwise Mahalanobis inner products
    and norms are mathematically invariant (an orthogonal rotation of Cholesky L), while
    avoiding D2H/H2D transfers and CPU Cholesky sync.
    """
    d = gram.shape[-1]
    eye = _eye_cache(d, gram.device)
    three_i = 3.0 * eye
    scale = gram.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1)
    y = gram / scale
    z = eye.expand_as(gram)
    for _ in range(12):
        t = 0.5 * (three_i - torch.bmm(z, y))
        y = torch.bmm(y, t)
        z = torch.bmm(t, z)
    return (y * scale.sqrt()).to(dtype=out_dtype)


def _gram_cholesky(x: torch.Tensor, sample_len: int, out_dtype: torch.dtype) -> torch.Tensor:
    gram = torch.bmm(x.transpose(1, 2), x) / sample_len
    gram = (gram + gram.mT) * 0.5
    diagonal = gram.diagonal(dim1=1, dim2=2)
    jitter = diagonal.mean(dim=-1, keepdim=True).clamp_min(1e-12) * 1e-3
    diagonal.add_(jitter)
    if (
        _as.enabled(x.device)
        and x.shape[-1] == 128
        and os.getenv("MAGI2_SPARK_NPU_SQRT", "1") == "1"
    ):
        return _gram_factor_npu(gram, out_dtype)
    gram_cpu = gram.cpu()
    return torch.linalg.cholesky(gram_cpu).to(device=x.device, dtype=out_dtype)


def _factors(q: torch.Tensor, k: torch.Tensor, sample: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Lower factors of uncentered per-head moments. Only the small Gram matrices leave the NPU."""
    x = torch.cat((q.index_select(1, sample), k.index_select(1, sample)), dim=0).float()
    factors = _gram_cholesky(x, sample.numel(), q.dtype)
    return factors.chunk(2)


def _capacities(leaves: int, max_fanout: int = _MAX_FANOUT) -> list[tuple[int, ...]]:
    """Binary levels of one fanout round. Each child receives an integral number of leaves."""
    levels = [(leaves,)]
    while len(levels[-1]) < max_fanout and min(levels[-1]) >= 2:
        levels.append(tuple(size for n in levels[-1] for size in ((n + 1) // 2, n // 2)))
    return levels


def _stable_partition(ids: torch.Tensor, score: torch.Tensor, left: torch.Tensor) -> torch.Tensor:
    """Keep exactly left low-score rows per group, preserving input order on both sides."""
    cut = score.sort(dim=-1).values.gather(-1, (left - 1).expand(*ids.shape[:-1], 1))
    below, ties = score < cut, score == cut
    rank = torch.cumsum(ties.int(), -1, dtype=torch.int32)
    chosen = below | (ties & (rank <= left - below.sum(-1, keepdim=True, dtype=torch.int32)))
    prefix = torch.cumsum(chosen.int(), -1, dtype=torch.int32)
    old = _arange_cache(ids.size(-1), torch.int32, ids.device)
    destination = torch.where(chosen, prefix - 1, left + old - prefix)
    return torch.empty_like(ids).scatter_(-1, destination.long(), ids)


def _directions(points: torch.Tensor, levels: list[tuple[int, ...]], use_ascendc: bool = False) -> torch.Tensor:
    """Fit a balanced spherical split tree on 32 weighted landmarks per parent."""
    b, m, d = points.shape
    device = points.device
    normalized = F.normalize(points.float(), dim=-1)
    # AscendC on-chip direction kernels for 4-way splits (BF16, d=128, m=32)
    if use_ascendc and d == 128 and m == _LANDMARKS and points.dtype == torch.bfloat16:
        final_caps = levels[-1]
        if len(final_caps) == 4 and (sum(final_caps) * _BLOCK) % 32 == 0 and _as.load("spark_proxy_four"):
            dist_mat = (1.0 - torch.bmm(normalized, normalized.mT)).contiguous()
            c0, c1, c2, c3 = (v * _BLOCK for v in final_caps)
            return torch.ops.spark_proxy_four.directions(
                points.contiguous(), dist_mat, _as.upper_bitmask32(device), c0, c1, c2, c3
            )

    pts = points.float()
    cosine = torch.bmm(normalized, normalized.mT)
    upper = _upper_mask(m, device)
    weight = pts.new_full((b, 1, m), levels[0][0] * _BLOCK // m)
    result = []
    for children in levels[1:]:
        active = weight > 0
        eligible = active.unsqueeze(-1) & active.unsqueeze(-2) & upper
        best = cosine[:, None].masked_fill(~eligible, 2.0).flatten(-2).argmin(dim=-1)
        single = active.sum(-1) == 1
        fallback = active.float().argmax(-1)
        ia = torch.where(single, fallback, best // m)
        ib = torch.where(single, fallback, best % m)
        a = pts.gather(1, ia[..., None].expand(-1, -1, d))
        bvec = pts.gather(1, ib[..., None].expand(-1, -1, d))
        quota = _const_tensor(children, pts.dtype, device).view(1, -1, 2) * _BLOCK
        for _ in range(2):
            direction = F.normalize(bvec, dim=-1) - F.normalize(a, dim=-1)
            projection = torch.bmm(direction, normalized.mT)
            row, col = projection.unsqueeze(-1), projection.unsqueeze(-2)
            earlier = (col < row) | ((col == row) & upper.T)
            prior = (earlier.float() * weight.unsqueeze(-2)).sum(-1)
            left = (quota[..., :1] - prior).clamp_min(0).minimum(weight)
            right = weight - left
            a = torch.bmm(left, pts) / quota[..., :1]
            bvec = torch.bmm(right, pts) / quota[..., 1:]
        result.append(F.normalize(bvec, dim=-1) - F.normalize(a, dim=-1))
        weight = torch.stack((left, right), dim=2).flatten(1, 2)
    return torch.cat(result, dim=1)


@lru_cache(maxsize=96)
def _layout(parents: tuple[int, ...], device: torch.device):
    """Index metadata for batched ragged splits. Only a partial last leaf can need padding per group."""
    lengths = np.asarray(parents, dtype=np.int64) * _BLOCK
    starts = np.cumsum(lengths) - lengths
    col = np.arange(lengths.max())
    valid = col[None] < lengths[:, None]
    source = np.where(valid, starts[:, None] + col, 0)
    capacity = ((lengths // _BLOCK + 1) // 2) * _BLOCK
    restore = np.flatnonzero(valid)
    offsets = np.arange(len(parents)) * lengths.sum()
    return tuple(
        torch.from_numpy(np.ascontiguousarray(x)).to(device)
        for x in (source.reshape(-1), ~valid, capacity[None, :, None], restore, offsets[None, :, None])
    )


def _ascendc_part_2d(ids: torch.Tensor, score: torch.Tensor, left_int: int) -> torch.Tensor:
    cut = score.kthvalue(left_int, dim=-1).values.contiguous()
    oi, _, _ = torch.ops.spark_preproc_v4.partition(
        ids.contiguous(), ids.contiguous(), score.contiguous(), cut, left_int
    )
    return oi


def _cluster(
    features: torch.Tensor,
    unit_all: torch.Tensor,
    rows: torch.Tensor,
    *,
    use_ascendc: bool = False,
    stop_leaves: int = 1,
) -> torch.Tensor:
    """Process like-sized nodes from all heads together. rows holds absolute feature indices."""
    batch, n = rows.shape
    leaves = n // _BLOCK
    if leaves <= stop_leaves:
        return rows
    fanout = int(os.getenv("MAGI2_SPARK_FANOUT", "4")) if use_ascendc else _MAX_FANOUT
    levels = _capacities(leaves, fanout)
    stride = n // _LANDMARKS
    samples = rows[:, stride // 2 :: stride]
    landmarks = features.index_select(0, samples.reshape(-1)).view(batch, _LANDMARKS, -1)
    directions = _directions(landmarks, levels, use_ascendc=use_ascendc)
    unit = unit_all.index_select(0, rows.flatten()).view(batch, n, -1)
    scores = torch.bmm(directions, unit.mT)
    del unit

    if use_ascendc and leaves == 2 and _as.load("spark_terminal"):
        out = torch.empty((batch, 128), dtype=torch.long, device=rows.device)
        hs = _arange_cache(batch, torch.long, rows.device)
        starts = _const_tensor((0,), torch.long, rows.device).expand(batch).contiguous()
        torch.ops.spark_terminal.partition_write(scores[:, 0].contiguous(), rows.contiguous(), hs, starts, out)
        return out

    if use_ascendc and len(levels[-1]) == 4 and n <= 512 and _as.load("spark_small_split"):
        c0, c1, c2, c3 = (v * _BLOCK for v in levels[-1])
        ix = torch.ops.spark_small_split.split(scores[:, :3].contiguous(), c0 + c1, c0, c2)
        children = list(rows.gather(1, ix.long()).split([c0, c1, c2, c3], dim=1))
    elif use_ascendc and _as.load("spark_preproc"):
        pos = _arange_cache(n, torch.long, rows.device).expand(batch, -1)
        for sizes in levels[:-1]:
            groups = len(sizes)
            level = scores[:, groups - 1 : 2 * groups - 1]
            if len(set(sizes)) == 1:
                g_n = sizes[0] * _BLOCK
                cap = ((sizes[0] + 1) // 2) * _BLOCK
                cur = pos.reshape(batch * groups, g_n)
                vals = level.reshape(batch * groups, n).gather(1, cur)
                pos = _ascendc_part_2d(cur, vals, cap).reshape(batch, n)
            else:
                slices = list(pos.split([s * _BLOCK for s in sizes], dim=1))
                out_slices: list[torch.Tensor] = [None] * groups  # type: ignore[list-item]
                for sz in sorted(set(sizes)):
                    if sz <= 1:
                        for gi, s in enumerate(sizes):
                            if s == sz:
                                out_slices[gi] = slices[gi]
                        continue
                    cap = ((sz + 1) // 2) * _BLOCK
                    which = [gi for gi, s in enumerate(sizes) if s == sz]
                    cur = torch.cat([slices[gi] for gi in which], dim=0)
                    lvl = torch.cat([level[:, gi] for gi in which], dim=0)
                    vals = lvl.gather(1, cur)
                    packed = _ascendc_part_2d(cur, vals, cap).split(batch, dim=0)
                    for gi, part in zip(which, packed):
                        out_slices[gi] = part
                pos = torch.cat(out_slices, dim=1)
        del scores
        children = list(rows.gather(1, pos).split([v * _BLOCK for v in levels[-1]], dim=1))
    else:
        pos = _arange_cache(n, torch.long, rows.device).expand(batch, -1)
        for sizes in levels[:-1]:
            groups = len(sizes)
            pick, pad, capacity, unpad, offset = _layout(sizes, rows.device)
            cur = pos.index_select(1, pick).reshape(batch, groups, -1)
            level = scores[:, groups - 1 : 2 * groups - 1].flatten(1)
            values = level.gather(1, (cur + offset).flatten(1)).view_as(cur)
            packed = _stable_partition(cur, values.masked_fill(pad, float("inf")), capacity)
            pos = packed.flatten(1).index_select(1, unpad)
        del scores
        children = list(rows.gather(1, pos).split([v * _BLOCK for v in levels[-1]], dim=1))

    for size in sorted(set(levels[-1])):
        if size <= stop_leaves:
            continue
        which = [i for i, s in enumerate(levels[-1]) if size == s]
        group = torch.cat([children[i] for i in which], dim=0)
        refined = _cluster(features, unit_all, group, use_ascendc=use_ascendc, stop_leaves=stop_leaves).split(batch, dim=0)
        for i, part in zip(which, refined):
            children[i] = part
    return torch.cat(children, dim=1)


def _order_eager(transformed: torch.Tensor, *, use_ascendc: bool = False, stop_leaves: int = 1) -> torch.Tensor:
    heads, n, d = transformed.shape
    valid = n // _BLOCK * _BLOCK
    ids = _arange_cache(n, torch.long, transformed.device).expand(heads, n)
    if valid < n:
        size = _const_tensor((n - valid,), torch.long, ids.device).view(1, 1)
        marked = _stable_partition(ids, -transformed.float().square().sum(-1), size)
        tail, ids = marked.split((n - valid, valid), dim=1)
    flat = transformed.reshape(-1, d)
    unit_all = F.normalize(flat.float(), dim=-1)
    base = _arange_cache(heads, torch.long, ids.device)[:, None] * n
    arranged = _cluster(flat, unit_all, ids + base, use_ascendc=use_ascendc, stop_leaves=stop_leaves) - base
    return torch.cat((arranged, tail), dim=1) if valid < n else arranged


class _TreeGraph:
    def __init__(self, sample_in: torch.Tensor, use_ascendc: bool):
        npu = torch.npu
        self.src = torch.empty_like(sample_in)
        self.src.copy_(sample_in)
        self.stream = npu.Stream(device=sample_in.device)
        self.graph = npu.NPUGraph()
        self.stream.wait_stream(npu.current_stream(sample_in.device))
        with npu.stream(self.stream):
            for _ in range(2):
                _order_eager(self.src, use_ascendc=use_ascendc)
        npu.current_stream(sample_in.device).wait_stream(self.stream)
        npu.synchronize(sample_in.device)
        with npu.graph(self.graph, stream=self.stream, capture_error_mode="thread_local"):
            self.dst = _order_eager(self.src, use_ascendc=use_ascendc)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.src.copy_(x)
        self.graph.replay()
        return self.dst.clone()


_tree_graphs = local()


def _order(transformed: torch.Tensor, *, stop_leaves: int = 1) -> torch.Tensor:
    heads, n, d = transformed.shape
    use_ac = _as.enabled(transformed.device) and d == 128 and transformed.dtype == torch.bfloat16
    if (
        use_ac
        and 1024 <= n <= 65536
        and os.getenv("MAGI2_SPARK_TREE_GRAPH", "0") == "1"
        and not torch.is_grad_enabled()
        and hasattr(torch.npu, "NPUGraph")
        and not torch.npu.is_current_stream_capturing()
    ):
        key = (
            transformed.device,
            torch.npu.current_stream(transformed.device).npu_stream,
            heads,
            n,
            d,
            transformed.dtype,
            int(os.getenv("MAGI2_SPARK_FANOUT", "4")),
            torch.is_inference_mode_enabled(),
        )
        if not hasattr(_tree_graphs, "cache"):
            _tree_graphs.cache = OrderedDict()
        cache: OrderedDict = _tree_graphs.cache
        if key not in cache:
            if len(cache) >= 2:
                old = next(iter(cache))
                torch.npu.synchronize(old[0])
                del cache[old]
            cache[key] = _TreeGraph(transformed, use_ascendc=True)
        cache.move_to_end(key)
        return cache[key](transformed)
    return _order_eager(transformed, use_ascendc=use_ac, stop_leaves=stop_leaves)


@torch.no_grad()
def spark_permutations(q: torch.Tensor, k: torch.Tensor, grid: tuple[int, int, int], *, stop_leaves: int = 1):
    """Return per-head Q and K/V gather indices for target video rows [heads, T*H*W, dim]."""
    grid = tuple(int(axis) for axis in grid)
    if q.ndim != 3 or q.shape != k.shape or q.device != k.device or q.dtype != k.dtype:
        raise ValueError("Expected matching [heads, rows, dim] Q and expanded K on the same device")
    heads, n, d = q.shape
    if len(grid) != 3 or min(grid) <= 0 or math.prod(grid) != n or not heads or not d:
        raise ValueError("Expected nonempty heads and channels, and video rows equal to T*H*W")
    if n < _BLOCK:
        ids = torch.arange(n, device=q.device).expand(heads, -1).contiguous()
        return ids, ids.clone()
    sample = _metric_rows(grid, q.device)
    lq, lk = _factors(q, k, sample)
    cap = max(1, (int(os.getenv("MAGI2_SPARK_CAP_MIB", "512")) * 1024**2) // (n * d))
    if 2 * heads <= cap:
        qk = torch.cat((torch.bmm(q, lk), torch.bmm(k, lq)), dim=0).contiguous()
        perms = _order(qk, stop_leaves=stop_leaves)
        return perms[:heads], perms[heads:]

    def reorder(rows, metric):
        result = []
        for start in range(0, heads, cap):
            batch = slice(start, start + cap)
            result.append(_order(torch.bmm(rows[batch], metric[batch]), stop_leaves=stop_leaves))
        return torch.cat(result, dim=0)

    return reorder(q, lk), reorder(k, lq)


@torch.no_grad()
def spark_permutations_gqa(
    q: torch.Tensor,
    k_uniq: torch.Tensor,
    grid: tuple[int, int, int],
    *,
    shared_kv: bool = False,
    stop_leaves: int = 1,
):
    """GQA-aware Spark permutations avoiding redundant K Gram/Cholesky across repeated KV heads.

    q: [H_q, N, D], k_uniq: [H_kv, N, D].
    When shared_kv=False (exact default), returns qi [H_q, N] and ki [H_q, N] identical to spark_permutations.
    When shared_kv=True, returns qi [H_q, N] and ki [H_kv, N] using group-pooled Q metrics for K.
    """
    grid = tuple(int(axis) for axis in grid)
    h_q, n, d = q.shape
    h_kv = k_uniq.shape[0]
    group = h_q // h_kv
    if n < _BLOCK:
        qi = torch.arange(n, device=q.device).expand(h_q, -1).contiguous()
        ki = torch.arange(n, device=q.device).expand(h_kv if shared_kv else h_q, -1).contiguous()
        return qi, ki
    sample = _metric_rows(grid, q.device)
    x_samp = torch.cat((q.index_select(1, sample), k_uniq.index_select(1, sample)), dim=0).float()
    if shared_kv:
        gram_all = torch.bmm(x_samp.transpose(1, 2), x_samp) / sample.numel()
        gram_q_grp = gram_all[:h_q].view(h_kv, group, d, d).mean(1)
        gram_k = gram_all[h_q:]
        gram = torch.cat((gram_q_grp, gram_k), dim=0)
        gram = (gram + gram.mT) * 0.5
        diagonal = gram.diagonal(dim1=1, dim2=2)
        diagonal.add_(diagonal.mean(dim=-1, keepdim=True).clamp_min(1e-12) * 1e-3)
        if _as.enabled(q.device) and d == 128 and os.getenv("MAGI2_SPARK_NPU_SQRT", "1") == "1":
            factors = _gram_factor_npu(gram, q.dtype)
        else:
            factors = torch.linalg.cholesky(gram.cpu()).to(device=q.device, dtype=q.dtype)
        lq_grp, lk_uniq = factors[:h_kv], factors[h_kv:]
        lk = lk_uniq.repeat_interleave(group, dim=0)
        cap = max(1, (int(os.getenv("MAGI2_SPARK_CAP_MIB", "512")) * 1024**2) // (n * d))
        if h_q + h_kv <= cap:
            qk = torch.cat((torch.bmm(q, lk), torch.bmm(k_uniq, lq_grp)), dim=0).contiguous()
            perms = _order(qk, stop_leaves=stop_leaves)
            return perms[:h_q], perms[h_q:]
        qi_parts = [_order(torch.bmm(q[s0 : s0 + cap], lk[s0 : s0 + cap]), stop_leaves=stop_leaves) for s0 in range(0, h_q, cap)]
        ki_parts = [_order(torch.bmm(k_uniq[s0 : s0 + cap], lq_grp[s0 : s0 + cap]), stop_leaves=stop_leaves) for s0 in range(0, h_kv, cap)]
        return torch.cat(qi_parts, dim=0), torch.cat(ki_parts, dim=0)
    # Exact per-Q-head K metric, but K Gram/Cholesky computed only once per unique KV head!
    factors = _gram_cholesky(x_samp, sample.numel(), q.dtype)
    lq, lk_uniq = factors[:h_q], factors[h_q:]
    lk = lk_uniq.repeat_interleave(group, dim=0)
    k_exp = k_uniq.repeat_interleave(group, dim=0)
    cap = max(1, (int(os.getenv("MAGI2_SPARK_CAP_MIB", "512")) * 1024**2) // (n * d))
    if 2 * h_q <= cap:
        qk = torch.cat((torch.bmm(q, lk), torch.bmm(k_exp, lq)), dim=0).contiguous()
        perms = _order(qk, stop_leaves=stop_leaves)
        return perms[:h_q], perms[h_q:]

    def reorder(rows, metric):
        result = []
        for start in range(0, h_q, cap):
            batch = slice(start, start + cap)
            result.append(_order(torch.bmm(rows[batch], metric[batch]), stop_leaves=stop_leaves))
        return torch.cat(result, dim=0)

    return reorder(q, lk), reorder(k_exp, lq)
