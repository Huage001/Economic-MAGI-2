"""RedRoman FFN scratch limits and packed-kernel parity. Run from opt/."""

import importlib.util
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from .kernels import _tile_plan, _torch_ffn, grouped_ffn


def _bank(e, n, k, dtype, device, smooth=False):
    return SimpleNamespace(
        w=torch.randint(256, (e, k // 64, n, 32), device=device, dtype=torch.uint8),
        scale=(torch.rand((e, k // 64, n), device=device) * 0.01).to(dtype),
        inv=(torch.rand((e, k), device=device) + 0.5) if smooth else None,
    )


class GroupedFFN(unittest.TestCase):
    def test_tile_budget(self):
        # 32768 tokens at top-8, 2048 intermediate channels and FP16.
        m = 32768 * 8
        bm, slots, per_pass, rows = _tile_plan(m, 256, 2048, 2, 256)
        self.assertEqual((bm, slots, per_pass, rows), (64, 4351, 1024, 65536))
        self.assertEqual(_tile_plan(m, 256, 2048, 2, 0), (64, slots, slots, m))
        self.assertEqual(_tile_plan(3, 256, 2048, 2, 1), (32, 3, 3, 3))
        with self.assertRaises(ValueError):
            _tile_plan(m, 256, 2048, 2, -1)

    def test_interleaved_empty_experts(self):
        # Only the three nonempty experts may contribute, in expert-major order.
        e = 256
        active = torch.tensor([1, 89, 254])
        counts = torch.zeros(e, dtype=torch.int32)
        counts[active] = torch.tensor([31, 1, 65], dtype=counts.dtype)
        x = torch.randn(97, 64)
        gate = _bank(e, 128, 64, torch.float16, "cpu")
        down = _bank(e, 64, 64, torch.float16, "cpu")
        actual = grouped_ffn(x, counts, gate, down)
        for bank in (gate, down):
            bank.w = bank.w[active]
            bank.scale = bank.scale[active]
        torch.testing.assert_close(actual, grouped_ffn(x, counts[active], gate, down), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
                         and importlib.util.find_spec("triton"), "CUDA SM80+ and Triton required")
    @torch.no_grad()
    def test_schedule_and_windows(self):
        from ._triton import _schedule
        import triton

        # Partial tiles, extreme skew, empty final experts and both block sizes.
        # The second shape also tests grouped M traversal and a split mid-expert.
        for e, d, active, dtype in (
            (256, 128, {1: 1, 128: 31, 254: 4417}, torch.float16),
            (4, 256, {0: 63, 2: 4103, 3: 129}, torch.bfloat16),
        ):
            x = torch.randn(sum(active.values()), 64, device="cuda", dtype=dtype)
            counts = torch.tensor([active.get(i, 0) for i in range(e)], device="cuda")
            bm, slots, per_pass, _ = _tile_plan(len(x), e, d, 2, 1)
            self.assertLess(per_pass, slots)
            meta = torch.full((3, slots), -1, device="cuda", dtype=torch.int32)
            _schedule[(e,)](counts, meta, slots, e, bm, triton.next_power_of_2(e), 128, num_warps=4)
            expected = []
            start = 0
            for idx, size in active.items():
                expected.extend([idx, row, start + size] for row in range(start, start + size, bm))
                start += size
            self.assertEqual(meta[:, :len(expected)].T.tolist(), expected)
            self.assertTrue((meta[0, len(expected):] == e).all().item())

            gate = _bank(e, 2 * d, 64, dtype, x.device, smooth=True)
            down = _bank(e, 64, d, dtype, x.device, smooth=True)
            reference = _torch_ffn(x, counts, gate, down)
            with patch.dict(os.environ, {"MAGI2_CUDA_GMM": "1", "MAGI2_CUDA_TRITON": "1",
                                         "MAGI2_RR_HIDDEN_MIB": "1"}):
                limited = grouped_ffn(x, counts, gate, down)
                os.environ["MAGI2_RR_HIDDEN_MIB"] = "0"
                full = grouped_ffn(x, counts, gate, down)
            torch.testing.assert_close(limited, full, rtol=0, atol=0)
            rel = (limited.float() - reference.float()).norm() / reference.float().norm()
            self.assertLess(rel.item(), 0.03 if dtype == torch.bfloat16 else 0.006)


if __name__ == "__main__":
    unittest.main()
