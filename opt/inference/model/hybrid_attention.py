"""Ulysses adapter for official Spark-H3 and Block-Sparse-Attention CUDA kernels."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os

import torch

from inference.cuda_attention import attention_lse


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


def _attend(q, k, v):
    y, lse = attention_lse(q[None], k[None], v[None])
    return y[0].float(), lse[0]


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
    x = x.mul_(torch.sigmoid(mass - sinks.float()[:, None]).unsqueeze(-1))
    return x.to(dtype)


def _group(q, k, v, sinks, grid, stage, plan):
    end = math.prod(grid)
    first = grid[1] * grid[2] if plan.protect_first_frame else 0
    n = end - first
    # With no complete Spark block the entire video is a dense remainder.
    if not n or (stage == "spark" and n < 64):
        return _sink(_attend(q, k, v), sinks, q.dtype)
    if first:
        grid = (grid[0] - 1, *grid[1:])
    qs, ks, vs = (x[:, first:end] for x in (q, k, v))
    qt, kt, vt = (torch.cat((x[:, :first], x[:, end:]), 1) if first else x[:, end:]
                  for x in (q, k, v))
    if stage == "spark":
        from .official_spark import reorder, spark_video
        qr, kr, vr, inv = reorder(qs, ks, vs, grid)
        active = n // 64 * 64
        if kr.shape[0] != kt.shape[0]:
            kt, vt = (x.repeat_interleave(kr.shape[0] // kt.shape[0], 0) for x in (kt, vt))
        if active < n:
            qt, kt, vt = (torch.cat((y[:, active:], x), 1) for x, y in ((qt, qr), (kt, kr), (vt, vr)))
        query = qr[:, :active]
        video = _join(*spark_video(query, kr[:, :active], vr[:, :active], plan.spark_keep))
    else:
        from .official_block import block_video
        query = qs
        video = block_video(qs, ks, vs, grid, plan)
    # Text/audio/reference and protected frame keys always participate exactly.
    if kt.shape[1]:
        video = _join(video, _attend(query, kt, vt))
    video = _sink(video, sinks, q.dtype)
    suffix = _sink(_attend(qt, k, v), sinks, q.dtype) if qt.shape[1] else qt
    if stage == "spark":
        if active < n:
            video = torch.cat((video, suffix[:, :n-active]), 1)
            suffix = suffix[:, n-active:]
        video = video.gather(1, inv.long().unsqueeze(-1).expand_as(video))
    if first:
        return torch.cat((suffix[:, :first], video, suffix[:, first:]), 1)
    return torch.cat((video, suffix), 1) if suffix.shape[1] else video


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
    if not g or not h or h % g or k.shape != v.shape or k.size(0) != q.size(0) or sinks.numel() != h:
        raise ValueError("Invalid GQA shapes")

    # Keep every GQA group whole so Spark can average query metrics across
    # all heads sharing a key. Only the selected key tiles are gathered.
    out = torch.zeros_like(q)
    group = h // g
    batch = max(1, plan.heads // group) * group
    for a in range(0, h, batch):
        z = min(a + batch, h)
        qq = q[:valid, a:z].transpose(0, 1)
        kk, vv = (x[:valid, a // group:z // group].transpose(0, 1) for x in (k, v))
        y = _group(qq, kk, vv, sinks[a:z], grid, stage, plan)
        out[:valid, a:z] = y.transpose(0, 1)
    return out
