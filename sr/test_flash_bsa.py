"""Compare FlashVSR BSA with masked NPU fusion attention on one visible NPU.

Run with python -B sr/test_flash_bsa.py. No model or checkpoint is needed.
"""
import math
import os
from types import SimpleNamespace
import unittest
import warnings
from unittest.mock import Mock, patch

import torch

from vendor.flash.wan_sr import attention as wan


BLOCK, HEADS, DIM = 128, 12, 128


def inputs(nq, nk, empty=False):
    # Generate once on CPU. Both kernels and the FP32 oracle see identical BF16 inputs.
    rng = torch.Generator().manual_seed(2317 + nq * 100 + nk)
    q, k, v = (torch.randn(n * BLOCK, HEADS, DIM, generator=rng).bfloat16()
               for n in (nq, nk, nk))
    mask = torch.rand(1, HEADS, nq, nk, generator=rng) < 0.28
    for h in range(HEADS):
        for i in range(nq):
            mask[0, h, i, (h + 3 * i) % nk] = True
    # Force a row that sees only the last KV block, including in the cached case.
    mask[0, 0, 0] = False
    mask[0, 0, 0, -1] = True
    if empty:
        mask[0, :, 1] = False
        mask[0, 3, -1] = False  # adjacent heads still have nonempty rows
    return q, k, v, mask


def sampled_reference(q, k, v, mask, scale):
    """Independent CPU softmax on the first, interior and last token of each block."""
    rows = torch.arange(mask.size(2))[:, None] * BLOCK + torch.tensor([0, 63, 127])
    rows = rows.flatten()
    keep = mask[0, :, rows // BLOCK].repeat_interleave(BLOCK, dim=-1)
    logits = q[rows].float().transpose(0, 1) @ k.float().permute(1, 2, 0)
    logits *= scale if scale is not None else 1 / math.sqrt(DIM)
    logits.masked_fill_(~keep, -torch.inf)
    logits.masked_fill_(~keep.any(-1, keepdim=True), 0)
    weights = logits.softmax(-1).masked_fill_(~keep, 0)
    return rows, (weights @ v.float().transpose(0, 1)).transpose(0, 1)


class RoutingTests(unittest.TestCase):
    """Exercise kernel selection, ABI packing and error handling without an NPU."""

    def test_cached_kv_and_empty_rows(self):
        q = torch.rand(256, 2, 128)
        k, v = torch.rand(2, 512, 2, 128)
        mask = torch.zeros(1, 2, 2, 4, dtype=torch.bool)
        mask[0, 0, 1, 3] = True
        mask[0, 1, :, 2] = True
        original = mask.clone()

        def op(qb, kb, vb, allowed, blocks, **options):
            self.assertEqual(blocks, [128, 128])
            self.assertEqual(options, dict(q_input_layout="BNSD", kv_input_layout="BNSD",
                                           num_key_value_heads=2, scale_value=0.125,
                                           inner_precise=4, softmax_lse_flag=0))
            self.assertEqual(allowed.dtype, torch.int8)
            self.assertEqual(allowed[0, 0].tolist(), [[1, 0, 0, 0], [0, 0, 0, 1]])
            for packed, src in zip((qb, kb, vb), (q, k, v)):
                self.assertTrue(packed.is_contiguous())
                torch.testing.assert_close(packed[0], src.transpose(0, 1))
            return torch.ones_like(qb), None

        with patch.object(wan, "_backend", return_value=op):
            out = wan.masked_attention(q, k, v, None, None, None, None, mask,
                                       len(q), len(k), 0., softmax_scale=0.125)
        self.assertTrue(torch.equal(mask, original))
        self.assertEqual(out[:128, 0].count_nonzero().item(), 0)
        self.assertTrue(out[128:].eq(1).all() and out[:, 1].eq(1).all())

    def test_preflight_and_strict_mode(self):
        q = SimpleNamespace(device=SimpleNamespace(type="npu", index=0), dtype=torch.bfloat16, size=lambda _: 128)
        too_long = SimpleNamespace(size=lambda _: 4097 * BLOCK)
        with patch.dict(os.environ, FLASHVSR_ATTN="auto"), patch.object(wan, "_load_bsa") as load:
            wan._warn_once.cache_clear()
            # assertWarns scans lazy modules and can import optional vision backends.
            with warnings.catch_warnings(record=True) as emitted:
                warnings.simplefilter("always", RuntimeWarning)
                self.assertIsNone(wan._backend(q, too_long))
            self.assertTrue(any(w.category is RuntimeWarning and "4096 KV blocks" in str(w.message)
                                for w in emitted))
            load.assert_not_called()
        with patch.dict(os.environ, FLASHVSR_ATTN="bsa"):
            with self.assertRaisesRegex(RuntimeError, "4096 KV blocks"):
                wan._backend(q, too_long)
            with patch.object(wan, "_load_bsa", return_value=(None, "no library")):
                with self.assertRaisesRegex(RuntimeError, "no library"):
                    wan._backend(q, q)

    def test_invalid_mask_and_kernel_failure(self):
        q = torch.zeros(128, 1, 128)
        mask = torch.ones(1, 1, 1, 1, dtype=torch.bool)
        args = (q, q, q, None, None, None, None)
        with self.assertRaisesRegex(ValueError, "boolean"):
            wan.masked_attention(*args, mask.byte(), 128, 128, 0.)
        with patch.dict(os.environ, FLASHVSR_ATTN="invalid"), self.assertRaisesRegex(ValueError, "FLASHVSR_ATTN"):
            wan.masked_attention(*args, mask, 128, 128, 0.)
        before = wan.attention_counts()
        broken = Mock(side_effect=RuntimeError("launch failed"))
        with patch.dict(os.environ, FLASHVSR_ATTN="auto"), patch.object(wan, "_backend", return_value=broken):
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                wan.masked_attention(*args, mask, 128, 128, 0.)
        self.assertEqual(wan.attention_counts(), before)


class TestBSA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch_npu
        except ModuleNotFoundError as exc:
            if exc.name != 'torch_npu':
                raise
            raise unittest.SkipTest('torch_npu is not installed') from exc
        if not torch.npu.is_available():
            raise unittest.SkipTest('No visible NPU')
        cls.npu = torch_npu
        cls.device = torch.device('npu:0')
        torch.npu.set_device(cls.device)
        torch.npu.set_compile_mode(jit_compile=False)

    def compare(self, actual, expected, label):
        delta = actual - expected
        rel = float(delta.norm() / expected.norm().clamp_min(1e-12))
        max_abs = float(delta.abs().max())
        print(f'  {label}: rel_l2={rel:.6g} max_abs={max_abs:.6g}', flush=True)
        # Allow BF16 accumulation/rounding differences while bounding isolated outliers.
        self.assertLess(rel, 0.025, label)
        self.assertLess(max_abs, 0.04, label)

    @torch.no_grad()
    def check_case(self, nq, nk, *, empty=False, scale=None):
        q, k, v, mask = inputs(nq, nk, empty)
        rows, oracle = sampled_reference(q, k, v, mask, scale)
        empty_rows = (~mask[0].any(-1)).T.repeat_interleave(BLOCK, dim=0)
        qn, kn, vn, mn = (x.to(self.device) for x in (q, k, v, mask))
        print(f'Q={len(q)} KV={len(k)} scale={scale} empty_rows={int(empty_rows.sum())}',
              flush=True)
        results = {}
        for mode in ('dense', 'bsa'):
            # A dense fallback in both modes must not look like a numerical pass.
            with patch.dict(os.environ, FLASHVSR_ATTN=mode, MASK_Q_BLOCKS='2'), \
                    patch.object(self.npu, 'npu_fusion_attention',
                                 wraps=self.npu.npu_fusion_attention) as fusion:
                before = wan.attention_counts()
                y = wan.masked_attention(qn, kn, vn, None, None, None, None, mn,
                                         len(q), len(k), 0., softmax_scale=scale)
                torch.npu.synchronize()
                self.assertEqual(wan.attention_counts()[mode], before.get(mode, 0) + 1)
                self.assertEqual(fusion.called, mode == 'dense',
                                 f'{mode} unexpectedly made {fusion.call_count} dense calls')
            self.assertEqual(y.shape, q.shape)
            self.assertEqual(y.dtype, torch.bfloat16)
            self.assertEqual(y.device, self.device)
            out = y.cpu().float()
            self.assertTrue(torch.isfinite(out).all().item(), mode)
            if empty:
                self.assertEqual(torch.count_nonzero(out[empty_rows]).item(), 0, mode)
            results[mode] = out
            self.compare(out[rows], oracle, mode + ' vs sampled FP32')
        self.compare(results['bsa'], results['dense'], 'BSA vs dense, all tokens')

    def test_equal_length(self):
        self.check_case(3, 3)

    def test_streaming_kv_cache(self):
        # Two current time steps attend to themselves plus six cached steps.
        self.check_case(5, 20)

    def test_empty_head_and_query_rows(self):
        self.check_case(4, 16, empty=True)

    def test_custom_scale(self):
        self.check_case(3, 12, scale=0.045)


if __name__ == '__main__':
    unittest.main(verbosity=2)
