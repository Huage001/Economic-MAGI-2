"""Offline CPU checks: from opt run python -B -m unittest inference.model.test_cuda_magi."""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from inference.cuda_attention import _tiled, flash_attn_func, flash_attn_with_sink
from inference.model import cuda_fusions as af
from inference.model.cuda_warmup import warmup
from inference.model.magi2 import Magi2Transformer, attention_with_sinks, GroupedLinear, MultiHeadMoE
from inference.model.teacache import TeaCache


def reference(q, k, v, scale, sinks=None):
    """Tiny independent reference, including an explicit zero-valued sink token."""
    qq = q.transpose(1, 2).float()
    group = q.size(2) // k.size(2)
    kk, vv = (t.transpose(1, 2).float().repeat_interleave(group, 1) for t in (k, v))
    logits = (qq @ kk.mT) * scale
    if sinks is not None:
        extra = sinks[None, :, None, None].expand(*logits.shape[:-1], 1)
        logits = torch.cat([logits, extra], -1)
        vv = torch.cat([vv, torch.zeros_like(vv[:, :, :1])], 2)
    return (logits.softmax(-1) @ vv).transpose(1, 2), logits.logsumexp(-1)


class CudaMagiTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.random.default_generator.manual_seed(57)

    def test_grouped_attention_with_explicit_sink(self):
        q = torch.randn(2, 13, 6, 16)
        k, v = torch.randn(2, 23, 2, 2, 16).unbind(2)  # Noncontiguous after packed KV gather.
        sinks = torch.linspace(-5, 6, 6)
        ref, normalizer = reference(q, k, v, 0.19)
        actual, lse, _ = flash_attn_func(q, k, v, softmax_scale=0.19, return_attn_probs=True)
        torch.testing.assert_close(actual, ref)
        torch.testing.assert_close(lse, normalizer)
        expected, _ = reference(q, k, v, 0.19, sinks)
        torch.testing.assert_close(flash_attn_with_sink(q, k, v, sinks, 0.19), expected)

    def test_tiled_online_softmax_and_empty_key_tiles(self):
        q = torch.randn(2, 2, 9, 8)
        k, v = torch.randn(2, 2, 2, 19, 8)
        invalid = torch.ones(2, 19, dtype=torch.bool)
        invalid[0, 7:16] = False
        y, lse = _tiled(q, k, v, 0.25, invalid, budget=16)
        scores = (q[0] @ k[0, :, 7:16].mT) * 0.25
        torch.testing.assert_close(y[0], scores.softmax(-1) @ v[0, :, 7:16])
        torch.testing.assert_close(lse[0], scores.logsumexp(-1))
        self.assertTrue(torch.isneginf(lse[1]).all())
        self.assertEqual(y[1].count_nonzero(), 0)

    def test_kv_rank_offset_and_padding(self):
        q = torch.randn(12, 8, 16)
        k, v = torch.randn(2, 12, 2, 16)
        sinks = torch.linspace(-5, 9, 8)
        expected, _ = reference(q[None, :7], k[None, :7], v[None, :7], 0.25, sinks)
        y = torch.cat([attention_with_sinks(q[i:i + 4], k, v, sinks, 7, q_start=i) for i in (0, 4, 8)])
        torch.testing.assert_close(y[:7], expected[0])
        self.assertEqual(y[7:].count_nonzero(), 0)

    def test_rope_rmsnorm_and_swiglu(self):
        x = torch.randn(9, 4, 16)
        angles = torch.randn(9, 6)
        sin, cos = angles.sin()[:, None], angles.cos()[:, None]
        table = torch.cat((angles.sin(), angles.cos()), -1)
        a, b, tail = x.split([6, 6, 4], -1)
        expected = torch.cat((a * cos - b * sin, b * cos + a * sin, tail), -1).bfloat16()
        for mode in ("native", "complex64", "lightx2v"):
            with patch.dict(os.environ, MAGI2_ROPE=mode):
                torch.testing.assert_close(af.apply_rope(x, af.prepare_rope(table)), expected)
        w = torch.randn(3, 16)
        norm = x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        gamma = w[torch.tensor([0] * 4 + [2] * 5), None]
        torch.testing.assert_close(af.rms_norm(x, w.flatten(), [4, 0, 5], 1e-6, torch.float32), norm * gamma)
        packed = (torch.randn(9, 32) * 11).bfloat16()
        gate, up = packed.float().chunk(2, -1)
        clipped = gate.clamp(max=7)
        expected = clipped * (clipped * 1.702).sigmoid() * (up.clamp(-7, 7) + 1)
        torch.testing.assert_close(af.swiglu7_bf16(packed), expected.bfloat16())

    @torch.no_grad()
    def test_mhc_projection_and_mixing(self):
        x = torch.randn(9, 4, 16)
        bias = torch.randn(24)
        proj = GroupedLinear(64, 24, 3, dtype=torch.float32)
        proj.weight.normal_(0, 0.03)
        y = af.mhc_projection(x, proj, bias, [4, 0, 5])
        norm = x.flatten(1) / (x.square().mean((1, 2))[:, None] + 1e-6).sqrt()
        expected = torch.cat((norm[:4] @ proj.weight[:24].T, norm[4:] @ proj.weight[-24:].T))
        torch.testing.assert_close(y, expected + bias)
        pre, post, res = y.split([4, 4, 16], -1)
        m = af.sinkhorn(res.view(-1, 4, 4), 20, 1e-12)
        torch.testing.assert_close(m.sum(-1), torch.ones_like(pre))
        torch.testing.assert_close(m.sum(-2), torch.ones_like(pre), atol=2e-5, rtol=1e-5)
        branch = af.mhc_mix_pre(x, pre)
        torch.testing.assert_close(branch, (pre.sigmoid()[..., None] * x).sum(1))
        spread = 2 * post.sigmoid()
        result = af.mhc_mix_post(x, branch, spread, m)
        torch.testing.assert_close(result, m @ x + spread[..., None] * branch[:, None])

    @torch.no_grad()
    def test_moe_empty_expert(self):
        cfg = SimpleNamespace(num_heads=1, num_experts=3, top_k=1, route_scale=1., expert_intermediate_size=8)
        moe = MultiHeadMoE(16, cfg)
        x = torch.randn(9, 16).bfloat16()
        gate_up, down = moe.W_gate_up.normal_(), moe.W_down.normal_()
        y = moe._grouped_ffn(x, torch.tensor([4, 0, 5]), gate_up, down)
        for i, sl in ((0, slice(0, 4)), (2, slice(4, None))):
            expected = af.swiglu7_bf16(x[sl] @ gate_up[i].T) @ down[i].T
            torch.testing.assert_close(y[sl], expected)

    @torch.no_grad()
    def test_full_transformer_both_parallel_paths_and_teacache(self):
        cfg = SimpleNamespace(hidden_size=64, head_dim=16, num_heads_q=4, num_heads_kv=2, num_layers=1,
                              mm_layers=[0], intermediate_size=32, mhc_config=SimpleNamespace(num_stream=4),
                              moe_config=SimpleNamespace(moe_layers=[]), use_multimodal_rope=True,
                              video_in_channels=8, audio_in_channels=16, text_in_channels=24)
        model = Magi2Transformer(cfg).eval()
        for p in model.parameters():
            p.normal_(0, 0.07)
        tags = torch.tensor([0, 0, 0, 0, 1, 1, 2, 0, 2, 1, 2, 2])
        coords = torch.randn(12, 10)
        coords[:, 4:] = 3
        args = (torch.randn(12, 16), torch.randn(4, 24), coords, tags, torch.randn(12, 4), 11)
        with patch.dict(os.environ, MAGI2_ATTN_SP="kv", MAGI2_PARALLEL="classic"):
            expected = model(*args)
        self.assertTrue(torch.isfinite(expected).all())
        self.assertGreater(expected[:4].abs().sum(), 0)
        self.assertEqual(expected[tags == 2].count_nonzero(), 0)
        tea = TeaCache(steps=8, video_rows=4, audio_rows=2, time_channels=4, threshold=0.25)
        with patch.dict(os.environ, MAGI2_ATTN_SP="ulysses", MAGI2_PARALLEL="overlap"):
            for i in range(8):
                y = model(*args, tea=tea, step=i)
                if not tea.history[-1]["skipped"]:
                    torch.testing.assert_close(y, expected)
        self.assertEqual([e["step"] for e in tea.history if e["skipped"]], [5])

    def test_kernel_warmup_on_cpu(self):
        for sp in ("kv", "ulysses"):
            with patch.dict(os.environ, MAGI2_ATTN_SP=sp, MAGI2_MHC="auto", MAGI2_W8A8="1"):
                warmup(torch.device("cpu"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
