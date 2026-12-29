"""CPU mask/packing tests. Set LTX_TEST_CUDA=cuda:0 to test the actual MIT kernel."""

from math import prod
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import ltx_block_sparse as bsa
from vendor.flash.wan_sr import attention as wan


def dense_oracle(q, k, v, cu_q, cu_k, kinds, streaming, mask, max_q, max_k, dropout,
                 *, softmax_scale=None, is_causal=False, **kwargs):
    """Test-only dense reference for the public block_sparse_attn_func ABI."""
    assert not dropout and not is_causal
    assert q.shape[-2:] == k.shape[-2:] and k.shape == v.shape
    assert q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
    assert cu_q.dtype == cu_k.dtype == kinds.dtype == torch.int32
    assert len(cu_q) == len(cu_k) and cu_q[0] == cu_k[0] == 0
    assert cu_q[-1] == len(q) and cu_k[-1] == len(k)
    assert kinds.shape == (q.size(1),) and torch.all(kinds == 1)
    assert mask.shape == (len(cu_q)-1, q.size(1), (max_q+127)//128, (max_k+127)//128)
    assert mask.dtype == torch.bool
    if streaming is not None:
        assert streaming.shape == (q.size(1)*2,) and streaming.dtype == torch.int32
    output = []
    for i in range(len(cu_q)-1):
        a, b = cu_q[i:i+2].tolist()
        c, d = cu_k[i:i+2].tolist()
        assert 0 < b-a <= max_q and 0 < d-c <= max_k
        keep = mask[i].repeat_interleave(128, 1).repeat_interleave(128, 2)
        result = F.scaled_dot_product_attention(
            q[a:b].transpose(0, 1).float(), k[c:d].transpose(0, 1).float(),
            v[c:d].transpose(0, 1).float(), attn_mask=keep[:, :b-a, :d-c], scale=softmax_scale,
        )
        output.append(result.transpose(0, 1))
    return torch.cat(output).to(q.dtype)


class WanAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        torch.set_num_threads(1)

    def inputs(self, kv=512):
        q = torch.randn(256, 2, 32)
        k, v = torch.randn(2, kv, 2, 32)
        mask = torch.ones(1, 2, 2, kv // 128, dtype=torch.bool)
        mask[0, 0, 0] = False
        mask[0, 1, 0, :-1] = False
        mask[0, 0, 1, -1] = False
        return [q, k, v, torch.tensor([0, 256], dtype=torch.int32),
                torch.tensor([0, kv], dtype=torch.int32), torch.ones(2, dtype=torch.int32),
                None, mask, 256, kv, 0.]

    def test_dense_and_auto(self):
        for mode, kv, scale in (("auto", 256, None), ("dense", 512, 0.045)):
            args = self.inputs(kv)
            before = wan.attention_counts().get("dense", 0)
            with patch.dict(os.environ, FLASHVSR_ATTN=mode, MASK_Q_BLOCKS="1"):
                result = wan.masked_attention(*args, softmax_scale=scale)
            torch.testing.assert_close(result, dense_oracle(*args, softmax_scale=scale))
            self.assertEqual(result[:128, 0].count_nonzero(), 0)
            self.assertEqual(wan.attention_counts()["dense"], before + 1)

    def test_sparse_call_contract(self):
        args = self.inputs()
        before = wan.attention_counts().get("bsa", 0)
        with patch.object(wan, "_backend", return_value=dense_oracle):
            result = wan.masked_attention(*args, softmax_scale=0.045)
        torch.testing.assert_close(result, dense_oracle(*args, softmax_scale=0.045))
        self.assertEqual(wan.attention_counts()["bsa"], before + 1)

    def test_strict_and_auto(self):
        args = self.inputs()
        with patch.dict(os.environ, FLASHVSR_ATTN="bsa"), self.assertRaisesRegex(RuntimeError, "CUDA"):
            wan.masked_attention(*args)
        q = SimpleNamespace(is_cuda=True, device="cuda:0", dtype=torch.bfloat16, size=lambda _: 128)
        with patch("torch.cuda.get_device_capability", return_value=(8, 0)), \
                patch.dict("sys.modules", {"block_sparse_attn": None}), patch.dict(os.environ):
            os.environ.pop("FLASHVSR_ATTN", None)
            with self.assertRaisesRegex(RuntimeError, "Block-Sparse-Attention"):
                wan._backend(q)
            os.environ["FLASHVSR_ATTN"] = "auto"
            wan._warn_once.cache_clear()
            with self.assertWarnsRegex(RuntimeWarning, "tiled masked SDPA"):
                self.assertIsNone(wan._backend(q))

    def test_launch_errors_propagate(self):
        def broken(*args, **kwargs):
            raise RuntimeError("launch failed")

        before = wan.attention_counts()
        with patch.dict(os.environ, FLASHVSR_ATTN="auto"), patch.object(wan, "_backend", return_value=broken):
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                wan.masked_attention(*self.inputs())
        self.assertEqual(wan.attention_counts(), before)

    def test_invalid_inputs(self):
        args = self.inputs()
        with patch.dict(os.environ, FLASHVSR_ATTN="dense"):
            for index, value in ((0, args[0][0]), (1, args[1][:, :1]), (2, args[2].double()),
                                 (7, args[7].byte()), (7, args[7][..., :-1]), (8, 0), (9, 511)):
                bad = args.copy()
                bad[index] = value
                with self.subTest(index=index), self.assertRaises(ValueError):
                    wan.masked_attention(*bad)
            with patch.dict(os.environ, MASK_Q_BLOCKS="0"), self.assertRaisesRegex(ValueError, "MASK_Q_BLOCKS"):
                wan.masked_attention(*args)
        with patch.dict(os.environ, FLASHVSR_ATTN="typo"), self.assertRaisesRegex(ValueError, "FLASHVSR_ATTN"):
            wan.masked_attention(*args)


class RoutingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def _parity(self, device):
        # With a 20% budget and three nominal tiles, each row keeps its
        # own tile. Include incomplete 3D tiles and SP-padded queries.
        for grid in ((3, 8, 16), (3, 7, 15), (3, 9, 15)):
            n = prod(grid)
            table, valid, _ = bsa.tile_layout(grid)
            ids = torch.empty(n, dtype=torch.long)
            for i in range(len(table)):
                ids[table[i][valid[i]]] = i
            q, k, v = torch.randn(3, 2, n, 2, 128, device=device, dtype=torch.bfloat16)
            keep = (ids[:, None] == ids[None, :]).to(device)
            ref = F.scaled_dot_product_attention(
                q.transpose(1, 2).float(), k.transpose(1, 2).float(),
                v.transpose(1, 2).float(), attn_mask=keep,
            ).transpose(1, 2).flatten(2).to(q.dtype)
            pad = -n % 8
            q = q.flatten(2)
            if pad:
                idx = bsa._strip_restore_indices(n + pad, 8, pad, torch.device(device))
                q = q.new_zeros((2, n + pad, 256)).index_copy_(1, idx, q)
                ref = ref.new_zeros((2, n + pad, 256)).index_copy_(1, idx, ref)
            mgr = SimpleNamespace(world_size=8, key_padding=pad)
            got = bsa.LtxBlockSparseAttention(grid, sp_mgr=mgr)(q, k.flatten(2), v.flatten(2), 2)
            torch.testing.assert_close(got, ref, rtol=0.02, atol=0.005)

    def test_packing(self):
        with patch.object(bsa, "_official_bsa", return_value=dense_oracle):
            self._parity("cpu")

    def test_fractional_budget(self):
        grid = (7, 8, 16)
        n = prod(grid)
        q, k, v = torch.randn(3, 1, n, 256, dtype=torch.bfloat16)
        calls = []

        def record(*args, **kwargs):
            calls.append(args[7])
            return dense_oracle(*args, **kwargs)

        with patch.object(bsa, "_official_bsa", return_value=record):
            bsa.LtxBlockSparseAttention(grid)(q, k, v, 2)
        mask, = calls
        self.assertTrue(mask.diagonal(dim1=-2, dim2=-1).all())
        self.assertEqual(mask.sum((-2, -1)).tolist(), [[9, 9]])
        self.assertTrue((mask.sum(-1) <= 2).all())

    def _ragged_parity(self, device):
        # Mixed edge tiles with varying per-head selections, including
        # packed K lengths crossing 128. Force multiple workspace chunks.
        q = torch.randn(384, 2, 128, device=device, dtype=torch.bfloat16)
        k, v = torch.randn(2, 512, 2, 128, device=device, dtype=q.dtype)
        ids = torch.tensor([[[0, 2, 3], [1, 0, 2], [3, 2, 1]],
                            [[3, 2, 1], [0, 2, 1], [1, 0, 3]]], device=device)
        slots = torch.ones_like(ids, dtype=torch.bool)
        slots[:, 1, 2] = False
        counts = torch.tensor([128, 73, 15, 64], device=device)
        valid = torch.arange(128, device=device)[None] < counts[:, None]
        keep = torch.zeros((2, 3, 4), dtype=torch.bool, device=device).scatter_(2, ids, slots)
        mask = keep.repeat_interleave(128, 1).repeat_interleave(128, 2) & valid.flatten()
        ref = F.scaled_dot_product_attention(
            q.transpose(0, 1).float(), k.transpose(0, 1).float(), v.transpose(0, 1).float(), attn_mask=mask,
        ).transpose(0, 1).to(q.dtype)
        op = bsa._official_bsa(q.device) if q.is_cuda else dense_oracle
        got = bsa._partial_tiles(op, q, k, v, ids, slots, valid, 512 * 1024)
        torch.testing.assert_close(got, ref, rtol=.02, atol=.005)

    def test_ragged_packing(self):
        self._ragged_parity("cpu")

    @unittest.skipUnless(os.environ.get("LTX_TEST_CUDA"), "requires CUDA and block_sparse_attn")
    def test_cuda(self):
        device = torch.device(os.environ["LTX_TEST_CUDA"])
        torch.cuda.set_device(device)
        self._parity(device)
        self._ragged_parity(device)
        q = torch.randn(256, 2, 128, dtype=torch.bfloat16, device=device)
        k, v = torch.randn(2, 512, 2, 128, dtype=q.dtype, device=device)
        cu_q = torch.tensor([0, 256], dtype=torch.int32, device=device)
        cu_k = torch.tensor([0, 512], dtype=torch.int32, device=device)
        kinds = torch.ones(2, device=device, dtype=torch.int32)
        mask = torch.rand(1, 2, 2, 4, device=device) > 0.25
        mask[0, 0, 0].zero_()
        args = q, k, v, cu_q, cu_k, kinds, None, mask, 256, 512, 0.
        for mode in ("bsa", "dense"):
            before = wan.attention_counts().get(mode, 0)
            with patch.dict(os.environ, FLASHVSR_ATTN=mode, MASK_Q_BLOCKS="1"):
                result = wan.masked_attention(*args)
            self.assertEqual(wan.attention_counts()[mode], before + 1)
            torch.testing.assert_close(result, dense_oracle(*args), rtol=.02, atol=.005)


if __name__ == "__main__":
    unittest.main(verbosity=2)
