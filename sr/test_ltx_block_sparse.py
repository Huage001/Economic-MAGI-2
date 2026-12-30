"""Check the A5 sparse-attention route and LSE padding correction on CPU."""

import math
import unittest
from unittest.mock import patch

import torch

import ltx_block_sparse as bsa


class SparseAttention(unittest.TestCase):
    @torch.no_grad()
    def test_native_matches_unpadded_reference(self):
        rng = torch.Generator().manual_seed(704)
        for grid, padded in (((2, 8, 16), False), ((3, 7, 13), True), ((5, 11, 13), True)):
            with self.subTest(grid=grid):
                heads = 2
                inputs = torch.randn(3, 1, math.prod(grid), heads * 128, generator=rng).bfloat16()
                layer = bsa.LtxBlockSparseAttention(grid, keep=0.65)
                expected = layer(*inputs, heads)

                def attention(q, k, v, route, blocks, **kwargs):
                    self.assertEqual(route.dtype, torch.int8)
                    self.assertEqual(blocks, [128, 128])
                    self.assertEqual(kwargs["softmax_lse_flag"], int(padded))
                    self.assertEqual(kwargs["num_key_value_heads"], heads)
                    self.assertEqual(kwargs["q_input_layout"], "BNSD")
                    self.assertEqual(kwargs["kv_input_layout"], "BNSD")
                    allowed = route.bool().repeat_interleave(128, -1).repeat_interleave(128, -2)
                    logits = (q.float() @ k.float().transpose(-1, -2)) * kwargs["scale_value"]
                    logits.masked_fill_(~allowed, -torch.inf)
                    return (logits.softmax(-1) @ v.float()).bfloat16(), logits.logsumexp(-1, keepdim=True)

                with patch.object(bsa, "_npu_bsa", return_value=attention):
                    actual = layer(*inputs, heads)
                torch.testing.assert_close(actual.float(), expected.float(), atol=0.015, rtol=0.01)


if __name__ == "__main__":
    unittest.main()
