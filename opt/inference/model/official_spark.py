"""MAGI adapter to zechengtang/Spark-H3. Pinned upstream API in requirements-sparse.txt.

Spark's H3 processor returns a normalized vector only. Use the upstream
explicit-route primitives so the learned MAGI sink can consume the per-row
log-normalizer. All sparse kernels, tree building and routing are upstream.
"""
from __future__ import annotations

from functools import lru_cache
import os
from types import SimpleNamespace

import torch


@lru_cache(maxsize=1)
def _official():
    try:
        from h3_sparse_attention.processor import H3SparseAttentionConfig, _Controller
        from h3_sparse_attention.spark import spark_reweight
        from h3_sparse_attention.spark_integration import (
            _landmark_tree_v2_qk_block_permutations, _sol_topk_route,
        )
        from h3_sparse_attention.sol_vaware_compensation import exact_attention
        from h3_sparse_attention.sol_numerator_virtual_q import skipped_virtual
        from sol_attn.preprocess import _reduce_kv
    except (ImportError, OSError) as exc:
        raise RuntimeError("Install the pinned Spark-H3 CUDA dependencies in requirements-sparse.txt") from exc
    return SimpleNamespace(
        config=H3SparseAttentionConfig, controller=_Controller,
        permutations=_landmark_tree_v2_qk_block_permutations, route=_sol_topk_route,
        reweight=spark_reweight, reduce=_reduce_kv, exact=exact_attention, skipped=skipped_virtual,
    )


# Upstream controller owns graph buffers. Limit shape retention in the persistent service.
@lru_cache(maxsize=1)
def _controller(device, grid, heads, fanout, shared):
    api = _official()
    cfg = api.config.spark(
        num_denoise_steps=16, mode="full", landmark_tree_v2_children=fanout,
        landmark_tree_v2_layout_reuse="q_from_k" if shared else "independent",
    )
    return api.controller(cfg)


def _bthd(x):
    return x.transpose(0, 1).unsqueeze(0).contiguous()


def _permuted(x, indices):
    return torch.gather(x, 1, indices.long().unsqueeze(-1).expand(-1, -1, x.shape[-1]))


def reorder(q, k, v, grid):
    """Return ordered H,T,D tensors and the Q inverse. Share one K tree per GQA group if requested."""
    if q.device.type != "cuda" or q.dtype != torch.bfloat16 or q.shape[-1] != 128:
        raise RuntimeError("Spark-H3 requires CUDA BF16 and head dimension 128")
    capability = tuple(torch.cuda.get_device_capability(q.device))
    if capability not in {(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)}:
        raise RuntimeError(f"Pinned Spark-H3 lacks a kernel for SM{capability[0]}{capability[1]}")
    api = _official()
    heads, n, d = q.shape
    groups = k.shape[0]
    repeat = heads // groups
    shared = os.getenv("MAGI2_SPARK_GQA_SHARED_KV", "1") == "1"
    if shared:
        # Only the clustering metric uses the group mean. Attention always uses the original Q.
        metric_q = q.reshape(groups, repeat, n, d).mean(1)
    else:
        metric_q = q
        k, v = (x.repeat_interleave(repeat, dim=0) for x in (k, v))
    layout = SimpleNamespace(grid=grid, video_tokens=n, sequence_length=n)
    ctrl = _controller(q.device, grid, k.shape[0], int(os.getenv("MAGI2_SPARK_FANOUT", "4")), shared)
    qi, inv, ki, *_ = api.permutations(ctrl, _bthd(metric_q), _bthd(k), layout)
    qi, inv, ki = qi[0], inv[0], ki[0]
    if shared:
        qi, inv = (x.repeat_interleave(repeat, dim=0) for x in (qi, inv))
    return _permuted(q, qi), _permuted(k, ki), _permuted(v, ki), inv


def spark_video(q, k, v, keep):
    """Complete 64-row blocks. Return both official branches and their natural-log masses."""
    api = _official()
    repeat = q.shape[0] // k.shape[0]
    # Spark-H3 has a matching-head ABI. Expand only the current local head
    # group, after Ulysses and reblocking. Communication stays in GQA layout.
    qb = _bthd(q)
    kb, vb = (_bthd(x.repeat_interleave(repeat, dim=0)) for x in (k, v))
    n = qb.shape[1]
    kc, vs = api.reduce(kb, vb)
    route, _ = api.route(qb, kc, video_tokens=n, sink_tokens=0, topk_ratio=keep)
    exact, log_exact, selected = api.exact(
        qb, kb, vb, kc, vs, route=route, exact_only=True, force_local_blocks=False,
    )
    anchor = qb.mean(1, keepdim=True, dtype=torch.float32).contiguous()
    ak, av, lm = api.reweight(anchor, kb, vb)
    parents = torch.zeros(n // 64, dtype=torch.int64, device=q.device)
    tail, log_tail = api.skipped(qb, parents, ak, av, lm, selected.contiguous())

    def unpack(y, lse):
        return y[0].transpose(0, 1).float(), lse[0].transpose(0, 1).float()

    return unpack(exact, log_exact), unpack(tail, log_tail)
