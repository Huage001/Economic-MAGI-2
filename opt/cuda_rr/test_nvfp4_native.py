"""Hardware tests call native kernels directly, bypassing all automatic fallbacks."""

import unittest

import torch

from quant.nvfp4 import dequantize_fp4, quantize_fp4, rotate_h32


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip
                     and torch.cuda.get_device_capability() in ((10, 0), (12, 0)),
                     "NVIDIA SM100 or SM120 required")
class NativeNVFP4(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)

    @torch.no_grad()
    def test_activation_pack(self):
        from ._nvfp4_pack import pack_rows

        for k in (64, 512, 768, 2048):
            for e in (0, 1, 5):
                x = torch.randn((51, k), device="cuda", dtype=torch.bfloat16)
                x[0].zero_()
                x[1, :32].zero_()
                inv = (torch.rand((e, k), device="cuda") + .5).bfloat16() if e else None
                experts = torch.arange(len(x), device="cuda") % e if e > 1 else None
                scaled = x if not e else x * (inv if e == 1 else inv[experts])
                q, s, g = pack_rows(x, inv, experts)
                self.assertEqual((q.shape, s.shape, g.shape), ((51, k // 2), (51, k // 16), (51,)))
                self.assertTrue(all(torch.count_nonzero(t[0]).item() == 0 for t in (q, s, g)))
                expected = quantize_fp4(rotate_h32(scaled)[:, None, :])
                ref = dequantize_fp4(*expected)
                actual = dequantize_fp4(q[:, None, :], s[:, None, :], g)
                # Rare boundary codes can differ when BF16 GEMM reduction order changes.
                self.assertLess(((actual - ref).norm() / ref.norm()).item(), .01)

    @torch.no_grad()
    def test_grouped_projection(self):
        from ._nvfp4_triton import grouped_mm

        # Binary scales and half-integer FP4 values make the FP32 sums exact.
        def operands(shape):
            *batch, k = shape
            raw = torch.randint(256, (*batch, k // 2), dtype=torch.uint8)
            scales = torch.randint(7, 10, (*batch, k // 16), dtype=torch.uint8) * 8
            gains = torch.tensor([0.5, 1., 2.])[torch.arange(shape[0]) % 3]
            return raw, scales, gains

        for sizes, k, n in (([0, 3, 141, 0], 80, 77),
                            ([513, 0, 1025], 512, 256),
                            ([1, 0, 33], 2048, 512)):
            m, e = sum(sizes), len(sizes)
            a = operands((m, 1, k))
            w = operands((e, n, k))
            x = dequantize_fp4(*a)[:, 0]
            weight = dequantize_fp4(*w)
            expected = torch.cat([rows @ weight[i].T for i, rows in enumerate(x.split(sizes))])
            q, s, g = a
            args = q[:, 0], s[:, 0], g, *w, torch.tensor(sizes)
            actual = grouped_mm(*(v.cuda() for v in args))
            torch.testing.assert_close(actual.cpu(), expected.bfloat16(), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
