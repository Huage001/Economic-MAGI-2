"""Block-Sparse adapter checks. Run from opt with
python -B -m unittest -v inference.model.test_official_block
"""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from inference.model import official_block as block


def tensors(grid, device="cpu", dtype=torch.float16, heads=(4, 2)):
    rng = torch.Generator(device="cpu").manual_seed(82)
    n = math.prod(grid)
    return tuple(torch.randn(n, h, 128, generator=rng).to(device=device, dtype=dtype).transpose(0, 1)
                 for h in (heads[0], heads[1], heads[1]))


def dense_reference(q, k, v, grid, keep):
    """Slow per-tile reference on original unpadded rows with explicit token scores."""
    heads, n, d = q.shape
    ratio = heads // k.size(0)
    keys, values = (x.float().repeat_interleave(ratio, 0) for x in (k, v))
    table, valid, inverse = block.tile_layout(grid)
    blocks = [row[good].to(q.device) for row, good in zip(table, valid)]
    m = len(blocks)
    budget = max(1., keep * math.ceil(n / 128) ** 2 / m)
    token_tiles = (inverse // 128).to(q.device)
    keep_mask = torch.zeros(heads, m, m, dtype=torch.bool, device=q.device)
    for i, queries in enumerate(blocks):
        qr = q[:, queries].float()
        count = m if keep == 1 else math.floor((i + 1) * budget) - math.floor(i * budget)
        scores = []
        for j, cols in enumerate(blocks):
            kr = keys[:, cols]
            score = (qr.mean(1) * kr.mean(1)).sum(-1) / math.sqrt(d)
            score += math.log(len(cols)) + (qr.square().mean(1) * kr.var(1, unbiased=False)).sum(-1) / (2 * d)
            scores.append(score if i != j else torch.full_like(score, torch.inf))
        ids = torch.stack(scores, -1).topk(count).indices
        keep_mask[:, i].scatter_(1, ids, True)
    visible = keep_mask[:, token_tiles[:, None], token_tiles]
    logits = (q.float() @ keys.mT) * (d ** -0.5)
    logits.masked_fill_(~visible, -torch.inf)
    return logits.softmax(-1) @ values, logits.logsumexp(-1), keep_mask


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

    def mock_official(self, q, k, v, cu_q, cu_k, head_mask_type, streaming_info, base_blockmask,
                      max_q, max_k, p_dropout, *, softmax_scale, is_causal, return_attn_probs):
        """Only in tests, emulate the official ABI using small dense CPU tensors."""
        heads = q.size(1)
        self.assertEqual((max_q, max_k, p_dropout), (len(q), len(k), 0.0))
        self.assertFalse(is_causal)
        self.assertTrue(return_attn_probs)
        self.assertEqual(softmax_scale, 128 ** -0.5)
        for x in (cu_q, cu_k, head_mask_type, streaming_info):
            self.assertEqual(x.dtype, torch.int32)
        self.assertEqual(cu_q.tolist(), [0, len(q)])
        self.assertEqual(cu_k.tolist(), [0, len(k)])
        self.assertEqual(head_mask_type.tolist(), [1] * heads)
        self.assertEqual(streaming_info.tolist(), [0] * (2 * heads))
        self.assertEqual(base_blockmask.shape, (1, heads, len(q) // 128, len(k) // 128))
        self.assertTrue(base_blockmask.is_contiguous())
        self.assertEqual(base_blockmask.dtype, torch.bool)
        self.assertTrue(base_blockmask.any(-1).all())
        self.calls.append((k.size(1), base_blockmask[0].clone()))
        h = heads // k.size(1)
        keys, values = (t.transpose(0, 1).float().repeat_interleave(h, 0) for t in (k, v))
        scores = (q.transpose(0, 1).float() @ keys.mT) * softmax_scale
        visible = base_blockmask[0].repeat_interleave(128, 1).repeat_interleave(128, 2)
        scores.masked_fill_(~visible, -torch.inf)
        out = (scores.softmax(-1) @ values).transpose(0, 1).to(q.dtype)
        return out, scores.logsumexp(-1)[None], q.new_empty(0)

    def check(self, xs, grid, keep):
        plan = SimpleNamespace(block_keep=keep, chunk=2)
        expected, lse, mask = dense_reference(*xs, grid, keep)
        self.calls.clear()
        with patch.object(block, "_load_official", return_value=self.mock_official):
            actual, normalizer = block.block_video(*xs, grid, plan)
        self.assertTrue(self.calls)
        self.assertTrue(all(h == xs[1].size(0) for h, _ in self.calls))
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.002)
        torch.testing.assert_close(normalizer, lse, atol=3e-5, rtol=1e-6)
        return mask

    def test_fractional_budget_and_native_gqa(self):
        grid = (4, 8, 16)
        mask = self.check(tensors(grid), grid, 0.375)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(mask[0].sum(-1).tolist(), [1, 2, 1, 2])
        torch.testing.assert_close(self.calls[0][1], mask)

    def test_ragged_tiles_and_disjoint_key_sets(self):
        grid = (5, 9, 11)
        for keep in (0.1, 1.0):
            with self.subTest(keep=keep):
                self.check(tensors(grid, heads=(2, 1)), grid, keep)
                self.assertGreater(len(self.calls), 1)

    def test_extreme_negative_logits_exclude_padding(self):
        grid = (1, 1, 97)
        q, k, v = tensors(grid)
        self.check((q.fill_(3), k.fill_(-3), v), grid, 0.1)

    def test_common_presets_need_one_launch(self):
        for grid in ((32, 16, 28), (32, 32, 56), (32, 45, 80)):
            table, valid, inverse = block.tile_layout(grid)
            self.assertTrue(valid.all())
            torch.testing.assert_close(table.flatten()[inverse], torch.arange(math.prod(grid)))

    def test_magi_tail_sink_first_frame_and_rank_padding(self):
        from inference.model.hybrid_attention import AttentionPlan, sparse_attention

        grid = (3, 5, 7)
        first = 35
        end = math.prod(grid)
        n = end + 7
        q, k, v = tensors((1, 1, n + 4))
        plan = AttentionPlan(mode="block", block_keep=0.1, heads=2, protect_first_frame=True)
        sinks = torch.linspace(-3, 6, 4)
        _, _, routes = dense_reference(q[:, first:end], k[:, first:end], v[:, first:end], (2, 5, 7), 0.1)
        tiles = block.tile_layout((2, 5, 7))[2] // 128
        keys = k[:, :n].repeat_interleave(2, 0).float()
        values = v[:, :n].repeat_interleave(2, 0).float()
        logits = q[:, :n].float() @ keys.mT / math.sqrt(128)
        logits[:, first:end, first:end].masked_fill_(~routes[:, tiles[:, None], tiles], -torch.inf)
        with_sink = torch.cat((logits, sinks[:, None, None].expand(-1, n, 1)), -1)
        expected = (with_sink.softmax(-1)[..., :-1] @ values).transpose(0, 1)
        with patch.object(block, "_load_official", return_value=self.mock_official):
            y = sparse_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), sinks, n, grid, "block", plan)
        self.assertTrue(self.calls)
        torch.testing.assert_close(y[:n].float(), expected, atol=0.002, rtol=0.002)
        self.assertEqual(y[n:].count_nonzero(), 0)

    def test_no_nonofficial_fallback(self):
        grid = (1, 1, 8)
        with self.assertRaisesRegex(RuntimeError, "official CUDA"):
            block.block_video(*tensors(grid), grid, SimpleNamespace(block_keep=0.1, chunk=1))

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA and mit-han-lab/Block-Sparse-Attention")
    def test_real_official_cuda(self):
        for grid in ((4, 8, 16), (5, 9, 11)):
            with self.subTest(grid=grid):
                xs = tensors(grid, device="cuda", dtype=torch.bfloat16)
                plan = SimpleNamespace(block_keep=0.375, chunk=2)
                expected, lse, _ = dense_reference(*xs, grid, plan.block_keep)
                actual, normalizer = block.block_video(*xs, grid, plan)
                torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.01)
                torch.testing.assert_close(normalizer, lse, atol=0.01, rtol=0.001)


if __name__ == "__main__":
    unittest.main(verbosity=2)
