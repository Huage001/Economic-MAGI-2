"""MAGI integration tests. CUDA case requires the pinned upstream Spark-H3 installation."""
from __future__ import annotations

import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import official_spark as spark
from .hybrid_attention import AttentionPlan, sparse_attention


def _inputs(grid, device="cpu", dtype=torch.float32):
    rng = torch.Generator().manual_seed(26)
    n = math.prod(grid)
    data = [torch.randn(n + 15, h, 128, generator=rng).to(device, dtype) for h in (4, 2, 2)]
    sinks = torch.tensor([0., 3., 6., 8.], device=device)
    return *data, sinks, n + 11


def _reference(q, k, v, sinks, valid):
    qq = q[:valid].transpose(0, 1).float()
    kk, vv = (x[:valid].transpose(0, 1).float().repeat_interleave(2, 0) for x in (k, v))
    logits = qq @ kk.transpose(-1, -2) / math.sqrt(q.shape[-1])
    logits = torch.cat([logits, sinks[:, None, None].expand(-1, valid, 1)], -1)
    out = torch.zeros_like(q)
    out[:valid] = (logits.softmax(-1)[..., :-1] @ vv).transpose(0, 1)
    return out


def _ordered(q, k, v, grid):
    shared = os.getenv("MAGI2_SPARK_GQA_SHARED_KV", "1") == "1"
    if not shared:
        k, v = (x.repeat_interleave(2, 0) for x in (k, v))
    # Use different permutations so dropping or duplicating a remainder is visible.
    rows = torch.arange(q.shape[1])
    qi = torch.stack([rows.roll(7 * (h + 1)) for h in range(q.shape[0])])
    ki = torch.stack([rows.flip(0).roll(3 * h) for h in range(k.shape[0])])
    return spark._permuted(q, qi), spark._permuted(k, ki), spark._permuted(v, ki), qi.argsort(1)


def _mock_api():
    def reduce(k, v):
        return k, v

    def route(q, kc, *, video_tokens, sink_tokens, topk_ratio):
        assert video_tokens == q.shape[1] and not sink_tokens and topk_ratio == .1
        return torch.tensor(1), {}

    def split(q, k, v, offset):
        a, b, c = (x[0].transpose(0, 1) for x in (q, k, v))
        scores = a @ b[:, offset::2].transpose(1, 2) / math.sqrt(a.size(-1))
        y = scores.softmax(-1) @ c[:, offset::2]
        return y.transpose(0, 1)[None], scores.logsumexp(-1).T[None]

    def exact(q, k, v, kc, vs, route, exact_only, force_local_blocks):
        assert q.shape == k.shape == v.shape and q.is_contiguous() and exact_only
        return *split(q, k, v, 0), route

    def reweight(anchor, k, v):
        assert anchor.shape == (1, 1, k.shape[2], 128)
        return k, v, anchor

    def skipped(q, parents, ak, av, lm, selected):
        assert selected.item() == 1 and parents.shape == (q.size(1) // 64,)
        return split(q, ak, av, 1)

    return SimpleNamespace(reduce=reduce, route=route, exact=exact, reweight=reweight, skipped=skipped)


class Integration(unittest.TestCase):
    def test_plan_and_cutoff(self):
        plan = AttentionPlan(mode="auto")
        with patch.dict(os.environ, MAGI2_SPARSE_MIN_TOKENS="14337"):
            self.assertEqual(plan.stage(0, 14336), "full")
            self.assertEqual([plan.stage(i, 14337) for i in range(16)], ["spark"] * 4 + ["block"] * 12)

    def test_two_output_masses_context_remainder_and_gqa(self):
        grid = (4, 7, 9)
        inputs = _inputs(grid)
        expected = _reference(*inputs)
        with patch.object(spark, "reorder", _ordered), patch.object(spark, "_official", _mock_api):
            for shared in ("0", "1"):
                for protect in (False, True):
                    with patch.dict(os.environ, MAGI2_SPARK_GQA_SHARED_KV=shared):
                        result = sparse_attention(*inputs, grid, "spark", AttentionPlan(protect_first_frame=protect))
                        torch.testing.assert_close(result, expected, atol=2e-6, rtol=2e-5)

    def test_requires_official_cuda_backend(self):
        grid = (3, 8, 8)
        with self.assertRaisesRegex(RuntimeError, "CUDA BF16"):
            sparse_attention(*_inputs(grid), grid, "spark", AttentionPlan())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA and Spark-H3")
    def test_cuda_official_reweight_and_all_blocks(self):
        grid = (8, 16, 16)
        inputs = _inputs(grid, "cuda", torch.bfloat16)
        with torch.inference_mode():
            y = sparse_attention(*inputs, grid, "spark", AttentionPlan(spark_keep=1))
            torch.testing.assert_close(y, _reference(*inputs), atol=.012, rtol=.03)
            y = sparse_attention(*inputs, grid, "spark", AttentionPlan(spark_keep=.10))
            self.assertTrue(torch.isfinite(y).all())
            self.assertEqual(y[inputs[-1]:].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
