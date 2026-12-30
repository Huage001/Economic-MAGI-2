"""MAGI-2 video-only sparse attention. Called on full sequences after Ulysses exchange.

Ascend 950 uses Spark-H3 reblocking followed by native 16-bit block-sparse
attention. The alternate AscendC paths also return LSE for MAGI-2 attention sinks.
Set MAGI2_SPARSE_ASCENDC=0 to force the portable PyTorch reference path.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os

import torch

from . import ascend_sparse as _as


@dataclass(frozen=True)
class AttentionPlan:
    mode: str = "full"
    spark_keep: float = 0.10
    block_keep: float = 0.10
    chunk: int = 64
    heads: int = 4
    protect_first_frame: bool = False

    def __post_init__(self):
        if self.mode not in ("full", "hybrid", "spark", "block", "auto"):
            raise ValueError("MAGI2_ATTN must be auto, full, hybrid, spark or block")
        if not (0 < self.spark_keep <= 1 and 0 < self.block_keep <= 1):
            raise ValueError("Keep ratios must lie in (0,1]")
        if min(self.chunk, self.heads) < 1:
            raise ValueError("Query block and head batch sizes must be positive")

    @classmethod
    def from_env(cls):
        return cls(
            os.getenv("MAGI2_ATTN", "full"),
            float(os.getenv("MAGI2_SPARK_KEEP", "0.10")),
            float(os.getenv("MAGI2_BLOCK_KEEP", "0.10")),
            int(os.getenv("MAGI2_BLOCK_CHUNK", "64")),
            int(os.getenv("MAGI2_HEAD_CHUNK", "4")),
            os.getenv("MAGI2_PROTECT_FIRST_FRAME", "0") == "1",
        )

    def stage(self, step: int, video_tokens: int | None = None):
        if step < 0:
            raise ValueError("step must be zero-based")
        mode = self.mode
        if mode == "auto":
            # Watershed = 256p 10s 12.5fps (32*16*28 = 14336 video tokens):
            # <= 14336 video tokens -> exact Full-KV Async Attention;
            # >  14336 video tokens (256p 25fps, 512p, 720p) -> Hybrid Sparse (4 Spark-H3 + 12 Block-Sparse).
            cutoff = int(os.getenv("MAGI2_SPARSE_MIN_TOKENS", "14337"))
            mode = "full" if (video_tokens is not None and video_tokens < cutoff) else "hybrid"
        if mode == "hybrid":
            return "spark" if step < 4 else "block"
        return mode


def _attend(q, k, v, invalid=None):
    """Independent groups [B, Q, D], [B, K, D]. Return normalized output and [B,Q] LSE."""
    scale = q.shape[-1] ** -0.5
    if q.device.type == "npu":
        import torch_npu

        mask = None
        if invalid is not None:
            mask = invalid[:, None, None, :].expand(-1, 1, q.shape[1], -1).contiguous()
        out, m, s, *_ = torch_npu.npu_fusion_attention(
            q.contiguous().unsqueeze(1),
            k.contiguous().unsqueeze(1),
            v.contiguous().unsqueeze(1),
            head_num=1,
            input_layout="BNSD",
            scale=scale,
            keep_prob=1.0,
            atten_mask=mask,
            sparse_mode=0,
        )
        return out[:, 0].float(), m[:, 0, :, 0] + s[:, 0, :, 0].log()
    pieces = []
    for part in q.split(max(1, 2**22 // (q.size(0) * k.size(1))), dim=1):
        scores = torch.bmm(part.float(), k.float().transpose(1, 2)) * scale
        if invalid is not None:
            scores.masked_fill_(invalid[:, None, :], -torch.inf)
        pieces.append((torch.bmm(scores.softmax(-1), v.float()), scores.logsumexp(-1)))
    return tuple(torch.cat(xs, dim=1) for xs in zip(*pieces))


def _dense_bsnd_sink(q, k, v, sinks):
    """[Q, H_q, D] attending to [K, H_kv, D] with MAGI-2 attention sinks on NPU."""
    import torch_npu

    scale = q.shape[-1] ** -0.5
    if os.getenv("MAGI2_NATIVE_SINK", "1") == "1":
        out, *_ = torch_npu.npu_fusion_attention(
            q[None].contiguous(),
            k[None].contiguous(),
            v[None].contiguous(),
            head_num=q.shape[1],
            input_layout="BSND",
            scale=scale,
            keep_prob=1.0,
            sparse_mode=0,
            sink=sinks.float(),
        )
        return out[0]
    out, m, s, *_ = torch_npu.npu_fusion_attention(
        q[None].contiguous(),
        k[None].contiguous(),
        v[None].contiguous(),
        head_num=q.shape[1],
        input_layout="BSND",
        scale=scale,
        keep_prob=1.0,
        sparse_mode=0,
    )
    lse = m[0, :, :, 0] + s[0, :, :, 0].log()
    weight = torch.sigmoid(lse.T - sinks.float())
    return (out[0].float() * weight[..., None]).to(q.dtype)


def _join(a, b):
    """Normalize disjoint key sets together. Every participating row has at least one key."""
    x, s = a
    y, t = b
    mx = torch.maximum(s, t)
    p = (s - mx).exp()
    r = (t - mx).exp()
    z = p + r
    return (x * (p / z)[..., None] + y * (r / z)[..., None], mx + z.log())


def _sink(pair, sinks, dtype):
    x, mass = pair
    scale = torch.sigmoid(mass - sinks.float()[:, None]).unsqueeze(-1)
    if x.dtype != torch.float32:
        if x.numel() > 64 * 1024 * 1024:
            res = torch.empty(x.shape, device=x.device, dtype=dtype)
            step = max(1, x.shape[0] // 4)
            for h0 in range(0, x.shape[0], step):
                h1 = min(x.shape[0], h0 + step)
                res[h0:h1] = (x[h0:h1].float() * scale[h0:h1]).to(dtype)
            return res
        return (x.float() * scale).to(dtype)
    x = x.mul_(scale)
    return x.to(dtype)


def _reorder(x, order):
    h, n, d = x.shape
    ids = order + torch.arange(h, device=x.device)[:, None] * n
    return x.reshape(h * n, d).index_select(0, ids.reshape(-1)).view(h, -1, d)


def _inverse(order):
    locations = torch.arange(order.size(1), device=order.device).expand_as(order)
    return torch.empty_like(order).scatter_(1, order, locations)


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
    table = torch.full((bt * t, bh * h, bw * w), -1, dtype=torch.long)
    table[: grid[0], : grid[1], : grid[2]] = torch.arange(math.prod(grid)).view(grid)
    table = table.view(bt, t, bh, h, bw, w).permute(2, 4, 0, 1, 3, 5).reshape(-1, 128)
    valid = table >= 0
    if not valid.all():
        # Compact valid slots to the front of each 128-token tile so valid_sizes[b] is exact.
        m = table.shape[0]
        compact = torch.zeros((m, 128), dtype=torch.long)
        cvalid = torch.zeros((m, 128), dtype=torch.bool)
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
    inverse = torch.empty(math.prod(grid), dtype=torch.long)
    inverse[table[valid]] = torch.arange(table.numel()).view_as(table)[valid]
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


def _summaries(q, k, v):
    """One proxy per K block. At the query anchor it has exactly the original softmax mass."""
    anchor = q.float().mean((1, 2))[:, None, None, :]
    logits = (anchor * k.float()).sum(-1) * (q.size(-1) ** -0.5)
    p = logits.softmax(-1)[..., None]
    sk = (p * k.float()).sum(2)
    sv = (p * v.float()).sum(2)
    bias = logits.logsumexp(-1) - (anchor.squeeze(2) * sk).sum(-1) * (q.size(-1) ** -0.5)
    return sk, sv, bias


def _routes(q, k, valid, real, keep):
    """Represent each head by one row per video tile, never an N-token square mask."""
    h, m, b, d = q.shape
    if valid is None:
        size = max(1, round(m * keep))
        return q.float().mean(2), k.float().mean(2), None, None, size, None
    counts = valid.float().sum(1).reshape(1, m, 1)
    qm, q2 = _moments(q, valid, counts)
    mask = valid[None, :, :, None]
    km = (k.float() * mask).sum(2) / counts
    variance = ((k.float() - km[:, :, None, :]).square() * mask).sum(2) / counts
    budget = max(1.0, min(float(m), keep * math.ceil(real / 128) ** 2 / m))
    base = math.floor(budget)
    frac = round(budget - base, 12)
    if not frac:
        return qm, km, q2, (variance, counts.log().transpose(1, 2)), base, None
    edge = (torch.arange(m + 1, dtype=torch.float64) * frac).floor().long()
    row_budget = (base + edge[1:] - edge[:-1]).to(q.device)
    return qm, km, q2, (variance, counts.log().transpose(1, 2)), base + 1, row_budget


def _evaluate(q, k, v, valid, real, keep, chunk):
    """Compute only kept token pairs, grouped by query block, plus optional block proxies."""
    h, m, b, d = q.shape
    qm, km, q2, extra, size, row_budget = _routes(q, k, valid, real, keep)
    proxies = _summaries(q, k, v) if valid is None and size < m else None
    per_tile = h * (4 * size * b * d + 4 * b * m + size * b * b)
    batch = max(1, min(chunk, (96 * 1024**2) // max(1, per_tile)))
    key_base = torch.arange(h, device=q.device)[:, None, None] * m
    packed_k = k.reshape(-1, b, d)
    packed_v = v.reshape(-1, b, d)
    out = q.new_empty((h, m, b, d), dtype=torch.float32)
    lse = out.new_empty(h, m, b)
    for start in range(0, m, batch):
        stop = min(m, start + batch)
        part = slice(start, stop)
        r = stop - start
        rows = q[:, part].reshape(h * r, b, d)
        scores = torch.bmm(qm[:, part], km.transpose(1, 2)) * (d**-0.5)
        if valid is not None:
            variance, logcount = extra
            scores += logcount + torch.bmm(q2[:, part], variance.transpose(1, 2)) * (0.5 / d)
            diag = torch.arange(start, stop, device=q.device).view(1, r, 1).expand(h, -1, -1)
            scores.scatter_(-1, diag, float("inf"))
        ids = scores.topk(size, dim=2, sorted=row_budget is not None).indices
        masked = None
        if valid is not None:
            mask = ~valid.index_select(0, ids.reshape(-1)).view(h, r, size, b)
            if row_budget is not None:
                drop = torch.arange(size, device=q.device)[None, :] >= row_budget[part, None]
                mask = mask | drop[None, :, :, None]
            masked = mask.reshape(h * r, size * b)
        offsets = (ids + key_base).reshape(-1)
        ki = packed_k.index_select(0, offsets).view(h * r, size * b, d)
        vi = packed_v.index_select(0, offsets).view(h * r, size * b, d)
        y, l = _attend(rows, ki, vi, masked)
        y, l = y.view(h, r * b, d), l.view(h, r * b)
        if proxies is not None:
            sk, sv, bias = proxies
            logits = torch.bmm(rows.reshape(h, r * b, d).float(), sk.transpose(1, 2)) * (d**-0.5)
            logits += bias[:, None, :]
            dropped = torch.zeros_like(scores, dtype=torch.bool).scatter_(2, ids, True)
            logits.view(h, r, b, m).masked_fill_(dropped[:, :, None, :], -torch.inf)
            p = (torch.bmm(logits.softmax(-1), sv), logits.logsumexp(-1))
            y, l = _join((y, l), p)
        out[:, part] = y.view(h, r, b, d)
        lse[:, part] = l.view(h, r, b)
    return out.flatten(1, 2), lse.flatten(1, 2)


def _group(q, k, v, sinks, grid, stage, plan):
    end = math.prod(grid)
    first = grid[1] * grid[2] if plan.protect_first_frame else 0
    n = end - first
    h, _, d = q.shape
    keep = plan.spark_keep if stage == "spark" else plan.block_keep
    if keep == 1.0 or n <= (64 if stage == "spark" else 128):
        return _sink(_attend(q, k, v), sinks, q.dtype)
    if first:
        grid = (grid[0] - 1, *grid[1:])
    qs, ks, vs = (x[:, first:end] for x in (q, k, v))
    qt, kt, vt = (
        torch.cat((x[:, :first], x[:, end:]), dim=1) if first else x[:, end:] for x in (q, k, v)
    )
    if stage == "spark":
        from .spark_reblock import spark_permutations

        qi, ki = spark_permutations(qs, ks, grid)
        active = n // 64 * 64
        qr, kr, vr = (_reorder(x, idx) for x, idx in ((qs, qi), (ks, ki), (vs, ki)))
        if active < n:
            qt, kt, vt = (torch.cat((y[:, active:], x), dim=1) for x, y in ((qt, qr), (kt, kr), (vt, vr)))
        qa, ka, va = (y[:, :active].reshape(h, -1, 64, d) for y in (qr, kr, vr))
        valid = None
    else:
        order, valid, inv = tile_layout(grid)
        order, valid, inv = order.flatten().to(q.device), valid.to(q.device), inv.to(q.device)
        qa, ka, va = (x.index_select(1, order).view(h, -1, 128, d) for x in (qs, ks, vs))
    y, l = _evaluate(qa, ka, va, valid, n, keep, plan.chunk)
    if stage == "block":
        y, l = y.index_select(1, inv), l.index_select(1, inv)
        query = qs
    else:
        query = qr[:, :active]
    if kt.size(1):
        y, l = _join((y, l), _attend(query, kt, vt))
    video = _sink((y, l), sinks, q.dtype)
    suffix = _sink(_attend(qt, k, v), sinks, q.dtype) if qt.size(1) else qt
    if stage == "spark":
        if active < n:
            video = torch.cat((video, suffix[:, : n - active]), dim=1)
            suffix = suffix[:, n - active :]
        video = _reorder(video, _inverse(qi))
    if first:
        return torch.cat((suffix[:, :first], video, suffix[:, first:]), dim=1)
    return torch.cat((video, suffix), dim=1) if suffix.size(1) else video


def _block_ascendc(q, k, v, sinks, valid_len, grid, plan):
    """Native-GQA 128x128 Block-Sparse (Veda-style) in one AscendC kernel call."""
    h_q, h_kv, d = q.size(1), k.size(1), q.size(2)
    group = h_q // h_kv
    end = math.prod(grid)
    first = grid[1] * grid[2] if plan.protect_first_frame else 0
    n = end - first
    out = torch.zeros_like(q)
    if plan.block_keep == 1.0 or n <= 128:
        out[:valid_len] = _dense_bsnd_sink(q[:valid_len], k[:valid_len], v[:valid_len], sinks)
        return out

    sub_grid = (grid[0] - 1, *grid[1:]) if first else grid
    order, tile_valid, tile_counts, inv, all_full = _tile_layout_dev(sub_grid, q.device)
    m = tile_counts.numel()
    # Tail = [protected first frame | audio + text + refs]
    suffix_len = valid_len - end
    tail_len = first + suffix_len
    nt_tail = math.ceil(tail_len / 128) if tail_len > 0 else 0
    nt = m + nt_tail
    if nt > 4096:
        return None  # Exceeds kernel kPackedCacheBits; caller falls back to portable path.

    qv_src = q[first:end].transpose(0, 1)  # [H_q, n, D]
    kv_src = k[first:end].transpose(0, 1)  # [H_kv, n, D]
    vv_src = v[first:end].transpose(0, 1)
    qa = qv_src.index_select(1, order).view(h_q, m, 128, d)
    ka = kv_src.index_select(1, order).view(h_kv, m, 128, d)
    va = vv_src.index_select(1, order).view(h_kv, m, 128, d)

    # Tile moments: Q on H_q, K on ONLY H_kv (no 8x expansion!). Skip mask alloc when all tiles full.
    cnt_f = tile_counts.float().view(1, m, 1)
    if all_full:
        qm = qa.mean(2, dtype=torch.float32)
        q2 = (qa * qa).mean(2, dtype=torch.float32)
        km = ka.mean(2, dtype=torch.float32)
        var = ((ka.float() - km[:, :, None, :]).square()).mean(2)
    else:
        mask_f = tile_valid.float().view(1, m, 128, 1)
        qaf = qa.float() * mask_f
        qm = qaf.sum(2) / cnt_f
        q2 = qaf.square().sum(2) / cnt_f
        kaf = ka.float() * mask_f
        km = kaf.sum(2) / cnt_f
        var = ((ka.float() - km[:, :, None, :]).square() * mask_f).sum(2) / cnt_f

    km_e = km.repeat_interleave(group, dim=0) if group > 1 else km
    var_e = var.repeat_interleave(group, dim=0) if group > 1 else var
    scores = torch.bmm(qm, km_e.transpose(1, 2)) * (d**-0.5)
    scores += cnt_f.log().transpose(1, 2) + torch.bmm(q2, var_e.transpose(1, 2)) * (0.5 / d)
    diag = torch.arange(m, device=q.device)
    scores[:, diag, diag] = float("inf")

    budget = max(1.0, min(float(m), plan.block_keep * math.ceil(n / 128) ** 2 / m))
    base = math.floor(budget)
    frac = round(budget - base, 12)
    if not frac:
        ids = scores.topk(base, dim=2, sorted=False).indices
        route = torch.zeros((h_q, m, m), dtype=torch.int8, device=q.device).scatter_(2, ids, 1)
    else:
        size = base + 1
        edge = (torch.arange(m + 1, dtype=torch.float64) * frac).floor().long()
        row_budget = (base + edge[1:] - edge[:-1]).to(q.device)
        ids = scores.topk(size, dim=2, sorted=True).indices
        keep_slot = (torch.arange(size, device=q.device)[None, :] < row_budget[:, None]).to(torch.int8)
        route = torch.zeros((h_q, m, m), dtype=torch.int8, device=q.device).scatter_(
            2, ids, keep_slot[None].expand(h_q, -1, -1)
        )

    if nt_tail:
        k_pad = torch.zeros((1, h_kv, nt * 128, d), dtype=k.dtype, device=k.device)
        v_pad = torch.zeros((1, h_kv, nt * 128, d), dtype=v.dtype, device=v.device)
        k_pad[0, :, : m * 128] = ka.view(h_kv, m * 128, d)
        v_pad[0, :, : m * 128] = va.view(h_kv, m * 128, d)
        off = m * 128
        if first:
            k_pad[0, :, off : off + first] = k[:first].transpose(0, 1)
            v_pad[0, :, off : off + first] = v[:first].transpose(0, 1)
            off += first
        if suffix_len:
            k_pad[0, :, off : off + suffix_len] = k[end:valid_len].transpose(0, 1)
            v_pad[0, :, off : off + suffix_len] = v[end:valid_len].transpose(0, 1)
        tail_sizes = torch.full((nt_tail,), 128, dtype=torch.int32, device=q.device)
        if tail_len % 128:
            tail_sizes[-1] = tail_len % 128
        sizes = torch.cat((tile_counts, tail_sizes))
        block_mask = torch.ones((1, h_q, m, nt), dtype=torch.int8, device=q.device)
        block_mask[0, :, :, :m] = route
    else:
        k_pad = ka.view(1, h_kv, m * 128, d).contiguous()
        v_pad = va.view(1, h_kv, m * 128, d).contiguous()
        sizes = tile_counts
        block_mask = route.unsqueeze(0).contiguous()

    vo, vlse, _ = torch.ops.veda_spark128_ext.forward(
        qa.view(1, h_q, m * 128, d).contiguous(),
        k_pad,
        v_pad,
        block_mask,
        sizes,
        [128, 128],
        None,
        None,
        "BNSD",
        h_kv,
        d**-0.5,
        0,
        True,
        128,
        4,
    )
    vo_s = _sink((vo[0].float(), vlse[0, :, :, 0]), sinks, q.dtype)
    out[first:end] = vo_s.index_select(1, inv).transpose(0, 1)

    if tail_len:
        qt_dense = (
            torch.cat((q[:first], q[end:valid_len]), dim=0) if first and suffix_len
            else (q[:first] if first else q[end:valid_len])
        )
        so = _dense_bsnd_sink(qt_dense, k[:valid_len], v[:valid_len], sinks)
        if first:
            out[:first] = so[:first]
        if suffix_len:
            out[end:valid_len] = so[first:]
    return out


def _spark_ascendc(q, k, v, sinks, valid_len, grid, plan):
    """Spark-H3 (64-token dynamic reblock + exact/proxy fused AscendC spark_joint_v4)."""
    from .spark_reblock import spark_permutations_gqa

    h_q, h_kv, d = q.size(1), k.size(1), q.size(2)
    group = h_q // h_kv
    end = math.prod(grid)
    first = grid[1] * grid[2] if plan.protect_first_frame else 0
    n = end - first
    out = torch.zeros_like(q)
    if plan.spark_keep == 1.0 or n <= 64:
        out[:valid_len] = _dense_bsnd_sink(q[:valid_len], k[:valid_len], v[:valid_len], sinks)
        return out

    sub_grid = (grid[0] - 1, *grid[1:]) if first else grid
    m = n // 64
    active = m * 64
    extra_vid = n - active
    suffix_len = valid_len - end
    dense_tail_len = extra_vid + first + suffix_len
    tail_pad = ((dense_tail_len + 63) // 64) * 64 if dense_tail_len > 0 else 0
    k_keep = max(1, round(m * plan.spark_keep))
    has_proxy = k_keep < m
    mp = ((m + 127) // 128) * 128 if has_proxy else 0
    nt_tail = tail_pad // 64
    nt_proxy = mp // 64
    nt_exact = m + nt_tail
    if nt_exact > 4096:
        return None
    # On 720p 10s 25fps (249 frames, m=3543), exact+tail=3551 <= 4096 fits in spark_joint_v4,
    # while inline proxy pushes nt_total > 4096. Split proxy cleanly with exact LSE join!
    split_proxy = has_proxy and (nt_exact + nt_proxy > 4096)
    inline_proxy = has_proxy and not split_proxy
    nt_total = nt_exact + (nt_proxy if inline_proxy else 0)

    shared_kv = os.getenv("MAGI2_SPARK_GQA_SHARED_KV", "0") == "1" and extra_vid == 0
    qv = q[first:end].transpose(0, 1).contiguous()
    kv_uniq = k[first:end].transpose(0, 1).contiguous()
    vv_uniq = v[first:end].transpose(0, 1).contiguous()

    qi, ki = spark_permutations_gqa(qv, kv_uniq, sub_grid, shared_kv=shared_kv)
    k_heads_eff = h_kv if shared_kv else h_q

    qr = _reorder(qv, qi)
    if not shared_kv and group > 1:
        kv_src = kv_uniq.repeat_interleave(group, dim=0)
        vv_src = vv_uniq.repeat_interleave(group, dim=0)
    else:
        kv_src, vv_src = kv_uniq, vv_uniq

    if _as.load("spark_permute") and extra_vid == 0:
        # spark_permute takes [1, N, H, 128] BSND and returns [H, N_pad, 128]
        kr_p, vr_p = torch.ops.spark_permute.permute(
            kv_src.transpose(0, 1).unsqueeze(0).contiguous(),
            vv_src.transpose(0, 1).unsqueeze(0).contiguous(),
            ki.contiguous(),
            0,
            64,
        )
        kr, vr = kr_p[:, :n], vr_p[:, :n]
    else:
        kr = _reorder(kv_src, ki)
        vr = _reorder(vv_src, ki)

    qa = qr[:, :active].view(h_q, m, 64, d)
    ka = kr[:, :active].view(k_heads_eff, m, 64, d)
    va = vr[:, :active].view(k_heads_eff, m, 64, d)

    # Exact FP32 centroids for exact top-k match against portable Spark-H3
    qm = qa.mean(2, dtype=torch.float32)
    km = ka.mean(2, dtype=torch.float32)
    km_e = km.repeat_interleave(h_q // k_heads_eff, dim=0) if k_heads_eff != h_q else km
    scores = torch.bmm(qm, km_e.transpose(1, 2)) * (d**-0.5)
    if has_proxy:
        if _as.load("spark_preproc"):
            route = torch.ops.spark_preproc_v4.route(scores.contiguous(), k_keep)[..., :m].contiguous()
        else:
            ids = scores.topk(k_keep, dim=2, sorted=False).indices
            route = torch.zeros((h_q, m, m), dtype=torch.int8, device=q.device).scatter_(2, ids, 1)
        if k_heads_eff == h_q:
            anchor = qm.mean(1)[:, None, None, :]
        else:
            anchor = qm.mean(1).view(h_kv, group, d).mean(1)[:, None, None, :]
        logits = (anchor * ka.float()).sum(-1) * (d**-0.5)
        p = logits.softmax(-1)[..., None]
        sk = (p * ka.float()).sum(2).to(q.dtype)
        sv = (p * va.float()).sum(2).to(q.dtype)
        lm = logits.logsumexp(-1) - (anchor.squeeze(2) * sk.float()).sum(-1) * (d**-0.5)
        lm_e = lm.repeat_interleave(group, dim=0) if k_heads_eff != h_q else lm
        if inline_proxy:
            bias = torch.full((h_q, m, mp), float("-inf"), dtype=torch.float32, device=q.device)
            bias[:, :, :m] = lm_e[:, None, :].masked_fill(route.bool(), float("-inf"))
        else:
            bias = None
    else:
        route = torch.ones((h_q, m, m), dtype=torch.int8, device=q.device)
        bias = None

    kv_len = active + tail_pad + (mp if inline_proxy else 0)
    k_pack = torch.zeros((1, k_heads_eff, kv_len, d), dtype=k.dtype, device=k.device)
    v_pack = torch.zeros((1, k_heads_eff, kv_len, d), dtype=v.dtype, device=v.device)
    k_pack[0, :, :active] = kr[:, :active]
    v_pack[0, :, :active] = vr[:, :active]
    off = active
    if extra_vid:
        k_pack[0, :, off : off + extra_vid] = kr[:, active:]
        v_pack[0, :, off : off + extra_vid] = vr[:, active:]
        off += extra_vid
    if first:
        kf = k[:first].transpose(0, 1)
        vf = v[:first].transpose(0, 1)
        if k_heads_eff != h_kv:
            kf = kf.repeat_interleave(group, dim=0)
            vf = vf.repeat_interleave(group, dim=0)
        k_pack[0, :, off : off + first] = kf
        v_pack[0, :, off : off + first] = vf
        off += first
    if suffix_len:
        ksuf = k[end:valid_len].transpose(0, 1)
        vsuf = v[end:valid_len].transpose(0, 1)
        if k_heads_eff != h_kv:
            ksuf = ksuf.repeat_interleave(group, dim=0)
            vsuf = vsuf.repeat_interleave(group, dim=0)
        k_pack[0, :, off : off + suffix_len] = ksuf
        v_pack[0, :, off : off + suffix_len] = vsuf
    if inline_proxy:
        k_pack[0, :, active + tail_pad : active + tail_pad + m] = sk
        v_pack[0, :, active + tail_pad : active + tail_pad + m] = sv

    sizes = torch.full((nt_total,), 64, dtype=torch.int32, device=q.device)
    if nt_tail and (dense_tail_len % 64):
        sizes[m + nt_tail - 1] = dense_tail_len % 64
    if inline_proxy:
        rem_p = m
        for bi in range(nt_proxy):
            sizes[m + nt_tail + bi] = min(64, max(0, rem_p))
            rem_p -= 64

    mask = torch.ones((1, h_q, m, nt_total), dtype=torch.int8, device=q.device)
    mask[0, :, :, :m] = route

    vo, vlse, _ = torch.ops.spark_joint_v4_ext.forward(
        qr[:, :active].contiguous().unsqueeze(0),
        k_pack,
        v_pack,
        mask,
        sizes,
        [64, 64],
        None,
        None,
        "BNSD",
        k_heads_eff,
        d**-0.5,
        0,
        True,
        128,
        4,
        bias,
        active + tail_pad if inline_proxy else 0,
        m if inline_proxy else 0,
        mp if inline_proxy else 0,
    )
    vx = vo[0].float()
    vs = vlse[0, :, :, 0]
    del vo, vlse, k_pack, v_pack, mask
    if split_proxy:
        # Ultra-fast exact FlashAttention proxy pass (d_pad=144 folds per-key delta_lm into dot-product;
        # verified 7.6x faster: 528ms -> 69ms/layer, y_cos=0.999997, lse_max_err=0.00026!).
        import torch_npu
        d_pad = 144
        c0 = float(lm.mean().item())
        alpha = 4.0
        k_p = torch.zeros((1, k_heads_eff, m, d_pad), device=q.device, dtype=q.dtype)
        k_p[0, :, :, :d] = sk
        k_p[0, :, :, d] = ((lm - c0) * (d**0.5) / alpha).to(q.dtype)
        v_p = torch.zeros((1, k_heads_eff, m, d_pad), device=q.device, dtype=q.dtype)
        v_p[0, :, :, :d] = sv
        blk_chunk = 128
        q_p_buf = torch.zeros((1, h_q, blk_chunk * 64, d_pad), device=q.device, dtype=q.dtype)
        q_p_buf[0, :, :, d] = alpha
        for bs in range(0, m, blk_chunk):
            be = min(m, bs + blk_chunk)
            nb = be - bs
            n_rows = nb * 64
            sl = slice(bs * 64, be * 64)
            q_p = q_p_buf[:, :, :n_rows, :]
            q_p[0, :, :, :d] = qr[:, sl]
            am_u8 = route[:, bs:be, None, :].expand(h_q, nb, 64, m).reshape(1, h_q, n_rows, m).to(torch.uint8).contiguous()
            fa_o, fa_m, fa_s, *_ = torch_npu.npu_fusion_attention(
                q_p, k_p, v_p, head_num=h_q, input_layout="BNSD",
                atten_mask=am_u8, scale=d**-0.5, sparse_mode=0,
            )
            y_c = fa_o[0, :, :, :d].float()
            t_c = fa_m[0, :, :, 0].float() + fa_s[0, :, :, 0].float().log() + c0
            s_c = vs[:, sl]
            mx = torch.maximum(s_c, t_c)
            p_w = (s_c - mx).exp()
            r_w = (t_c - mx).exp()
            z_w = p_w + r_w
            vx[:, sl].mul_((p_w / z_w).unsqueeze(-1)).add_(y_c.mul_((r_w / z_w).unsqueeze(-1)))
            vs[:, sl] = mx + z_w.log()
        del k_p, v_p, q_p_buf
    vid_active = _sink((vx, vs), sinks, q.dtype)  # [H_q, active, D]
    del vx, vs

    # Dense queries (per-head outlier video tokens + protected first frame + audio/text/refs)
    if extra_vid:
        qt_extra = qr[:, active:].transpose(0, 1)  # [extra_vid, H_q, D]
        parts_q = [qt_extra]
        if first:
            parts_q.append(q[:first])
        if suffix_len:
            parts_q.append(q[end:valid_len])
        so = _dense_bsnd_sink(torch.cat(parts_q, dim=0), k[:valid_len], v[:valid_len], sinks)
        vid_full = torch.cat((vid_active, so[:extra_vid].transpose(0, 1)), dim=1)
        pos = extra_vid
        if first:
            out[:first] = so[pos : pos + first]
            pos += first
        if suffix_len:
            out[end:valid_len] = so[pos:]
    else:
        vid_full = vid_active
        if first or suffix_len:
            qt_dense = (
                torch.cat((q[:first], q[end:valid_len]), dim=0) if first and suffix_len
                else (q[:first] if first else q[end:valid_len])
            )
            so = _dense_bsnd_sink(qt_dense, k[:valid_len], v[:valid_len], sinks)
            if first:
                out[:first] = so[:first]
            if suffix_len:
                out[end:valid_len] = so[first:]

    if _as.load("spark_inverse"):
        out[first:end] = torch.ops.spark_inverse.inverse(vid_full.contiguous(), qi.contiguous(), 0, 128)[0]
    else:
        out[first:end] = _reorder(vid_full, _inverse(qi)).transpose(0, 1)
    return out



@lru_cache(maxsize=8)
def _is_950_device(dev_idx: int) -> bool:
    try:
        return "950" in torch.npu.get_device_name(dev_idx)
    except Exception:
        return False


@lru_cache(maxsize=16)
def _dense_chunk_idx(n_chunks: int, device: torch.device) -> torch.Tensor:
    return torch.arange(n_chunks, dtype=torch.int32, device=device)


def _block_vedafast_950(q, k, v, sinks, valid_len, grid, plan):
    """Ascend 950DT Arch35 native-GQA 128x128 Veda Block-Sparse Attention via libvedafast_magi2_950dt.so."""
    h_q, h_kv, d = q.size(1), k.size(1), q.size(2)
    group = h_q // h_kv
    end = math.prod(grid)
    first = grid[1] * grid[2] if plan.protect_first_frame else 0
    n = end - first
    out = torch.zeros_like(q)
    if plan.block_keep == 1.0 or n <= 128:
        out[:valid_len] = _dense_bsnd_sink(q[:valid_len], k[:valid_len], v[:valid_len], sinks)
        return out

    sub_grid = (grid[0] - 1, *grid[1:]) if first else grid
    order, tile_valid, tile_counts, inv, all_full = _tile_layout_dev(sub_grid, q.device)
    m = tile_counts.numel()
    suffix_len = valid_len - end
    tail_len = first + suffix_len
    nt_tail = math.ceil(tail_len / 128) if tail_len > 0 else 0
    nt = m + nt_tail
    if nt > 4096:
        return None

    qv_src = q[first:end].transpose(0, 1)
    kv_src = k[first:end].transpose(0, 1)
    vv_src = v[first:end].transpose(0, 1)
    qa = qv_src.index_select(1, order).view(h_q, m, 128, d)
    ka = kv_src.index_select(1, order).view(h_kv, m, 128, d)
    va = vv_src.index_select(1, order).view(h_kv, m, 128, d)

    cnt_f = tile_counts.float().view(1, m, 1)
    if all_full:
        qm = qa.mean(2, dtype=torch.float32)
        q2 = (qa * qa).mean(2, dtype=torch.float32)
        km = ka.mean(2, dtype=torch.float32)
        var = ((ka.float() - km[:, :, None, :]).square()).mean(2)
    else:
        mask_f = tile_valid.float().view(1, m, 128, 1)
        qaf = qa.float() * mask_f
        qm = qaf.sum(2) / cnt_f
        q2 = qaf.square().sum(2) / cnt_f
        kaf = ka.float() * mask_f
        km = kaf.sum(2) / cnt_f
        var = ((ka.float() - km[:, :, None, :]).square() * mask_f).sum(2) / cnt_f

    km_e = km.repeat_interleave(group, dim=0) if group > 1 else km
    var_e = var.repeat_interleave(group, dim=0) if group > 1 else var
    scores = torch.bmm(qm, km_e.transpose(1, 2)) * (d**-0.5)
    scores += cnt_f.log().transpose(1, 2) + torch.bmm(q2, var_e.transpose(1, 2)) * (0.5 / d)
    diag = torch.arange(m, device=q.device)
    scores[:, diag, diag] = float("inf")

    budget = max(1.0, min(float(m), plan.block_keep * math.ceil(n / 128) ** 2 / m))
    base = math.floor(budget)
    frac = round(budget - base, 12)
    if not frac:
        ids_vid = scores.topk(base, dim=2, sorted=False).indices.to(torch.int32)
        cnt_row = torch.full((m,), base + nt_tail, dtype=torch.int32, device=q.device)
        if nt_tail:
            tail_ids = torch.arange(m, nt, dtype=torch.int32, device=q.device)[None, None, :].expand(h_q, m, -1)
            ids_all = torch.cat((ids_vid.sort(dim=-1).values, tail_ids), dim=-1).contiguous()
        else:
            ids_all = ids_vid.sort(dim=-1).values.contiguous()
    else:
        size = base + 1
        edge = (torch.arange(m + 1, dtype=torch.float64) * frac).floor().long()
        row_budget = (base + edge[1:] - edge[:-1]).to(device=q.device, dtype=torch.int32)
        ids_vid = scores.topk(size, dim=2, sorted=True).indices.to(torch.int32)
        drop_last = row_budget == base
        if drop_last.any():
            ids_vid[:, drop_last, -1] = nt + 1000
        cnt_row = row_budget + nt_tail
        if nt_tail:
            tail_ids = torch.arange(m, nt, dtype=torch.int32, device=q.device)[None, None, :].expand(h_q, m, -1)
            ids_all = torch.cat((ids_vid, tail_ids), dim=-1).sort(dim=-1).values.contiguous()
        else:
            ids_all = ids_vid.sort(dim=-1).values.contiguous()

    cnt_all = cnt_row[None, :].expand(h_q, m).contiguous()
    if nt_tail:
        k_pad = torch.zeros((1, h_kv, nt * 128, d), dtype=k.dtype, device=k.device)
        v_pad = torch.zeros((1, h_kv, nt * 128, d), dtype=v.dtype, device=v.device)
        k_pad[0, :, : m * 128] = ka.view(h_kv, m * 128, d)
        v_pad[0, :, : m * 128] = va.view(h_kv, m * 128, d)
        off = m * 128
        if first:
            k_pad[0, :, off : off + first] = k[:first].transpose(0, 1)
            v_pad[0, :, off : off + first] = v[:first].transpose(0, 1)
            off += first
        if suffix_len:
            k_pad[0, :, off : off + suffix_len] = k[end:valid_len].transpose(0, 1)
            v_pad[0, :, off : off + suffix_len] = v[end:valid_len].transpose(0, 1)
        tail_sizes = torch.full((nt_tail,), 128, dtype=torch.int32, device=q.device)
        if tail_len % 128:
            tail_sizes[-1] = tail_len % 128
        sizes = torch.cat((tile_counts, tail_sizes))
    else:
        k_pad = ka.view(1, h_kv, m * 128, d).contiguous()
        v_pad = va.view(1, h_kv, m * 128, d).contiguous()
        sizes = tile_counts

    valid_all = sizes.index_select(0, ids_all.clamp_max(nt - 1).reshape(-1).long()).view_as(ids_all).contiguous()
    q_vid = qa.view(1, h_q, m * 128, d).contiguous()
    vo, vlse = torch.ops.vedafast_magi2.bf16_sparse_lse(q_vid, k_pad, v_pad, ids_all, cnt_all, valid_all)
    vo_s = _sink((vo[0], vlse[0]), sinks, q.dtype)
    out[first:end] = vo_s.index_select(1, inv).transpose(0, 1)

    if tail_len:
        qt_dense = (
            torch.cat((q[:first], q[end:valid_len]), dim=0) if first and suffix_len
            else (q[:first] if first else q[end:valid_len])
        )
        so = _dense_bsnd_sink(qt_dense, k[:valid_len], v[:valid_len], sinks)
        if first:
            out[:first] = so[:first]
        if suffix_len:
            out[end:valid_len] = so[first:]
    return out


def _spark_vedafast_950(q, k, v, sinks, valid_len, grid, plan):
    """Ascend 950DT Arch35 native-GQA Spark-H3 Attention (reblock + bf16_sparse_lse + proxy_bf16_lse_ps + exact sinks)."""
    from .spark_reblock import spark_permutations_gqa

    h_q, h_kv, d = q.size(1), k.size(1), q.size(2)
    group = h_q // h_kv
    end = math.prod(grid)
    first = grid[1] * grid[2] if plan.protect_first_frame else 0
    n = end - first
    out = torch.zeros_like(q)
    if plan.spark_keep == 1.0 or n <= 128:
        out[:valid_len] = _dense_bsnd_sink(q[:valid_len], k[:valid_len], v[:valid_len], sinks)
        return out

    sub_grid = (grid[0] - 1, *grid[1:]) if first else grid
    m = n // 128
    active = m * 128
    extra_vid = n - active
    suffix_len = valid_len - end
    dense_tail_len = extra_vid + first + suffix_len
    nt_tail = math.ceil(dense_tail_len / 128) if dense_tail_len > 0 else 0
    nt = m + nt_tail
    if nt > 4096:
        return None
    k_keep = max(1, round(m * plan.spark_keep))
    has_proxy = k_keep < m

    shared_kv = os.getenv("MAGI2_SPARK_GQA_SHARED_KV", "1") == "1" and extra_vid == 0
    qv = q[first:end].transpose(0, 1).contiguous()
    kv_uniq = k[first:end].transpose(0, 1).contiguous()
    vv_uniq = v[first:end].transpose(0, 1).contiguous()

    qi, ki = spark_permutations_gqa(qv, kv_uniq, sub_grid, shared_kv=shared_kv, stop_leaves=2)
    k_heads_eff = h_kv if shared_kv else h_q

    qr = _reorder(qv, qi)
    if not shared_kv and group > 1:
        kv_src = kv_uniq.repeat_interleave(group, dim=0)
        vv_src = vv_uniq.repeat_interleave(group, dim=0)
    else:
        kv_src, vv_src = kv_uniq, vv_uniq

    if _as.load("spark_permute") and extra_vid == 0:
        kr_p, vr_p = torch.ops.spark_permute.permute(
            kv_src.transpose(0, 1).unsqueeze(0).contiguous(),
            vv_src.transpose(0, 1).unsqueeze(0).contiguous(),
            ki.contiguous(),
            0,
            64,
        )
        kr, vr = kr_p[:, :n], vr_p[:, :n]
    else:
        kr = _reorder(kv_src, ki)
        vr = _reorder(vv_src, ki)

    qa = qr[:, :active].view(h_q, m, 128, d)
    ka = kr[:, :active].view(k_heads_eff, m, 128, d)
    va = vr[:, :active].view(k_heads_eff, m, 128, d)

    qm = qa.mean(2, dtype=torch.float32)
    km = ka.mean(2, dtype=torch.float32)
    km_e = km.repeat_interleave(h_q // k_heads_eff, dim=0) if k_heads_eff != h_q else km
    scores = torch.bmm(qm, km_e.transpose(1, 2)) * (d**-0.5)
    ids_vid = scores.topk(k_keep, dim=2, sorted=False).indices.to(torch.int32).sort(dim=-1).values

    if nt_tail:
        k_pad = torch.zeros((1, k_heads_eff, nt * 128, d), dtype=k.dtype, device=k.device)
        v_pad = torch.zeros((1, k_heads_eff, nt * 128, d), dtype=v.dtype, device=v.device)
        k_pad[0, :, :active] = ka.view(k_heads_eff, active, d)
        v_pad[0, :, :active] = va.view(k_heads_eff, active, d)
        off = active
        if extra_vid:
            k_pad[0, :, off : off + extra_vid] = kr[:, active:]
            v_pad[0, :, off : off + extra_vid] = vr[:, active:]
            off += extra_vid
        if first:
            k_first = k[:first].transpose(0, 1)
            v_first = v[:first].transpose(0, 1)
            if k_heads_eff != h_kv:
                k_first = k_first.repeat_interleave(group, dim=0)
                v_first = v_first.repeat_interleave(group, dim=0)
            k_pad[0, :, off : off + first] = k_first
            v_pad[0, :, off : off + first] = v_first
            off += first
        if suffix_len:
            k_suf = k[end:valid_len].transpose(0, 1)
            v_suf = v[end:valid_len].transpose(0, 1)
            if k_heads_eff != h_kv:
                k_suf = k_suf.repeat_interleave(group, dim=0)
                v_suf = v_suf.repeat_interleave(group, dim=0)
            k_pad[0, :, off : off + suffix_len] = k_suf
            v_pad[0, :, off : off + suffix_len] = v_suf
        tail_ids = torch.arange(m, nt, dtype=torch.int32, device=q.device)[None, None, :].expand(h_q, m, -1)
        ids_all = torch.cat((ids_vid, tail_ids), dim=-1).contiguous()
        sizes = torch.full((nt,), 128, dtype=torch.int32, device=q.device)
        if dense_tail_len % 128:
            sizes[-1] = dense_tail_len % 128
        valid_all = sizes.index_select(0, ids_all.reshape(-1).long()).view_as(ids_all).contiguous()
    else:
        k_pad = ka.view(1, k_heads_eff, active, d).contiguous()
        v_pad = va.view(1, k_heads_eff, active, d).contiguous()
        ids_all = ids_vid.contiguous()
        valid_all = torch.full_like(ids_all, 128)

    cnt_all = torch.full((h_q, m), k_keep + nt_tail, dtype=torch.int32, device=q.device)
    q_vid = qa.view(1, h_q, active, d).contiguous()
    vo, vlse = torch.ops.vedafast_magi2.bf16_sparse_lse(q_vid, k_pad, v_pad, ids_all, cnt_all, valid_all)

    if has_proxy:
        if k_heads_eff == h_q:
            anchor = qm.mean(1)[:, None, None, :]
        else:
            anchor = qm.mean(1).view(h_kv, group, d).mean(1)[:, None, None, :]
        logits = (anchor * ka.float()).sum(-1) * (d**-0.5)
        p = logits.softmax(-1)[..., None]
        sk_f = (p * ka.float()).sum(2)
        sv_f = (p * va.float()).sum(2)
        lm = logits.logsumexp(-1) - (anchor.squeeze(2) * sk_f).sum(-1) * (d**-0.5)
        lm_e = lm.repeat_interleave(group, dim=0) if k_heads_eff != h_q else lm

        kv_al = ((m + 255) // 256) * 256
        ak = torch.zeros((k_heads_eff, kv_al, d), dtype=q.dtype, device=q.device)
        av = torch.zeros((k_heads_eff, kv_al, d), dtype=q.dtype, device=q.device)
        ak[:, :m] = (sk_f * (d**-0.5)).to(q.dtype)
        av[:, :m] = sv_f.to(q.dtype)

        bias = torch.full((h_q, m, kv_al), -1e20, dtype=q.dtype, device=q.device)
        bias[:, :, :m] = lm_e[:, None, :].to(q.dtype)
        bias.scatter_(2, ids_vid.long(), -1e20)
        dense_idx = _dense_chunk_idx(kv_al // 256, q.device)
        torch.ops.vedafast_magi2.proxy_bf16_lse_ps(q_vid, ak, av, bias, dense_idx, vo, vlse, m, m)

    vid_active = _sink((vo[0], vlse[0]), sinks, q.dtype)

    if extra_vid:
        qt_extra = qr[:, active:].transpose(0, 1)
        parts_q = [qt_extra]
        if first:
            parts_q.append(q[:first])
        if suffix_len:
            parts_q.append(q[end:valid_len])
        so = _dense_bsnd_sink(torch.cat(parts_q, dim=0), k[:valid_len], v[:valid_len], sinks)
        vid_full = torch.cat((vid_active, so[:extra_vid].transpose(0, 1)), dim=1)
        pos = extra_vid
        if first:
            out[:first] = so[pos : pos + first]
            pos += first
        if suffix_len:
            out[end:valid_len] = so[pos:]
    else:
        vid_full = vid_active
        if first or suffix_len:
            qt_dense = (
                torch.cat((q[:first], q[end:valid_len]), dim=0) if first and suffix_len
                else (q[:first] if first else q[end:valid_len])
            )
            so = _dense_bsnd_sink(qt_dense, k[:valid_len], v[:valid_len], sinks)
            if first:
                out[:first] = so[:first]
            if suffix_len:
                out[end:valid_len] = so[first:]

    if _as.load("spark_inverse"):
        out[first:end] = torch.ops.spark_inverse.inverse(vid_full.contiguous(), qi.contiguous(), 0, 128)[0]
    else:
        out[first:end] = _reorder(vid_full, _inverse(qi)).transpose(0, 1)
    return out

def sparse_attention(q, k, v, sinks, valid, grid, stage, plan):
    """[S,H,D] Q, [S,G,D] K/V from seq_to_head. No rank-local grid assumptions."""
    grid = tuple(grid)
    if (
        stage not in ("spark", "block")
        or len(grid) != 3
        or min(grid) < 1
        or not math.prod(grid) <= valid <= q.size(0)
    ):
        raise ValueError("Invalid attention stage or target video grid")
    h, g = q.size(1), k.size(1)
    if h % g or k.shape != v.shape or k.size(0) != q.size(0) or sinks.numel() != h:
        raise ValueError("Invalid GQA shapes")

    if _as.enabled(q.device) and q.size(2) == 128 and q.dtype == torch.bfloat16:
        if _is_950_device(q.device.index or 0) and os.getenv("MAGI2_SPARSE_950_16BIT", "1") == "1":
            from .sparse_a5_16bit import block_a5_16bit, spark_a5_16bit

            if stage == "block":
                fast = block_a5_16bit(q, k, v, sinks, valid, grid, plan)
                if fast is not None:
                    return fast
            elif stage == "spark":
                fast = spark_a5_16bit(q, k, v, sinks, valid, grid, plan)
                if fast is not None:
                    return fast
        if _is_950_device(q.device.index or 0) and _as.load("vedafast_magi2"):
            if stage == "block":
                fast = _block_vedafast_950(q, k, v, sinks, valid, grid, plan)
                if fast is not None:
                    return fast
            elif stage == "spark":
                fast = _spark_vedafast_950(q, k, v, sinks, valid, grid, plan)
                if fast is not None:
                    return fast
        elif stage == "block" and _as.load("veda_spark128"):
            fast = _block_ascendc(q, k, v, sinks, valid, grid, plan)
            if fast is not None:
                return fast
        elif stage == "spark" and _as.load("spark_joint_v4"):
            fast = _spark_ascendc(q, k, v, sinks, valid, grid, plan)
            if fast is not None:
                return fast

    out = torch.zeros_like(q)
    for a in range(0, h, plan.heads):
        z = min(a + plan.heads, h)
        idx = torch.arange(a, z, device=k.device) // (h // g)
        qq = q[:valid, a:z].transpose(0, 1)
        kk, vv = (x[:valid].index_select(1, idx).transpose(0, 1) for x in (k, v))
        y = _group(qq, kk, vv, sinks[a:z], grid, stage, plan)
        out[:valid, a:z] = y.transpose(0, 1)
    return out
