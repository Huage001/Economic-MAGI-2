"""Run from opt with python -B -m unittest inference.model.test_cuda_quant.

CPU is the default. Set MAGI2_TEST_DEVICE=cuda:0 for the same checks on a GPU,
and optionally MAGI2_CUDA_TRITON=1 to require the optimized kernels.
"""

import os
from types import SimpleNamespace as NS
import unittest

import torch

from .cuda_quant import grouped_linear, int8_linear
from .expert_pool import _host_head, limits
from .moe_route import combine, dispatch, dispatch_quant, group_slices
from .w4a8_convrot import W4A8MoEPool, pack_from_raw, rotate_convrot256, unpack_to_int8_kn, w4a8_dense_forward
from .w8a8_dense import dense_forward
from .w8a8_moe import quantize_module, quantize_rows, stage_head, w8a8_ffn, w8a8_ffn_quantized


def _reference_rows(x):
    rows = x.float().cpu()
    scales = rows.abs().amax(-1) / 127
    scales[scales == 0] = 1.0
    return (rows / scales[:, None]).round().clamp(-127, 127).to(torch.int8), scales


def _reference_mm(x, w, s):
    q, sx = _reference_rows(x)
    return ((q.int() @ w.cpu().int()).float() * sx[:, None] * s.float().cpu()).to(x.dtype)


def _swiglu(x):
    gate, up = x.float().chunk(2, -1)
    return (torch.nn.functional.silu(gate.clamp(max=7)) * up.clamp(-7, 7)).to(x.dtype)


class QuantTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device(os.getenv("MAGI2_TEST_DEVICE", "cpu"))
        self.rng = torch.Generator().manual_seed(134)

    def data(self, *shape):
        return torch.randn(*shape, generator=self.rng).bfloat16()

    def test_dispatch_and_restore(self):
        x = self.data(5, 2, 64)[:, 1].to(self.device)
        x[1].zero_()
        ids = torch.tensor([[3, 0], [3, 2], [3, 0], [2, 2], [3, 3]], device=self.device)
        probs = torch.rand(5, 2, generator=self.rng).to(self.device)
        rows, counts, route = dispatch(x, ids, 6)
        self.assertEqual(counts.tolist(), [2, 0, 3, 5, 0, 0])
        expected_rows = x.repeat_interleave(2, 0)
        self.assertTrue(torch.equal(rows.index_select(0, route.to(self.device)), expected_rows))
        q, sx, qcounts, inverse = dispatch_quant(x, ids, 6)
        qr, sr = _reference_rows(rows)
        self.assertTrue(torch.equal(qr, q.cpu()) and torch.equal(sr, sx.cpu()))
        self.assertTrue(torch.equal(counts, qcounts) and torch.equal(inverse, route))
        expected = (x.float().unsqueeze(1) * probs[..., None]).sum(1).to(x.dtype)
        self.assertTrue(torch.equal(combine(rows, probs, route), expected))
        empty, _, counts, route = dispatch_quant(x[:0], ids[:0], 6)
        self.assertEqual(counts.tolist(), [0] * 6)
        self.assertEqual(combine(empty, probs[:0], route).shape, (0, 64))

    def test_dense_and_integer_dot(self):
        x = self.data(5, 4096).to(self.device)
        x[0].fill_(1)
        weights = torch.randint(-127, 128, (3, 4096, 16), generator=self.rng, dtype=torch.int8)
        weights[0, :, 0].fill_(127)
        scales = self.data(3, 16).abs()
        layer = NS(packed_weight=weights.to(self.device), output_scale=scales.to(self.device),
                   num_modality=3, out_features=16)
        got = dense_forward(layer, x, [1, 0, 4])
        ref = torch.cat((_reference_mm(x[:1], weights[0], scales[0]), _reference_mm(x[1:], weights[2], scales[2])))
        self.assertTrue(torch.equal(got.cpu(), ref))
        # Odd dimensions exercise the portable fallback. This sum exceeds 2**24.
        a = torch.full((1, 4097), 127, device=self.device, dtype=torch.int8)
        y = int8_linear(a, a.T, a.new_ones(1, dtype=torch.float32),
                        a.new_ones(1, dtype=torch.float32), torch.float32)
        self.assertEqual(y.item(), torch.tensor(4097 * 127 * 127).float().item())

    def test_grouped_and_ffn(self):
        m = torch.nn.Module()
        m.num_experts = 6
        m.W_gate_up = torch.nn.Parameter(self.data(6, 128, 64) * 0.125, requires_grad=False)
        m.W_down = torch.nn.Parameter(self.data(6, 64, 64) * 0.125, requires_grad=False)
        x = self.data(110, 64)
        counts = torch.tensor([0, 1, 65, 0, 44, 0], dtype=torch.long)
        reference = torch.cat([rows @ w.T for w, rows in zip(m.W_gate_up, x.split(counts.tolist()))])
        actual = grouped_linear(x.to(self.device), m.W_gate_up.to(self.device).transpose(1, 2), counts.to(self.device))
        torch.testing.assert_close(actual.cpu(), reference, atol=0.02, rtol=0.01)
        quantize_module(m, self.device)
        gate, down = stage_head(m, slice(None), self.device)
        host = _host_head(m, slice(None))
        ref = []
        for i, rows in enumerate(x.split(counts.tolist())):
            if len(rows):
                hidden = _swiglu(_reference_mm(rows, host[0].q[i], host[0].scale[i]))
                ref.append(_reference_mm(hidden, host[1].q[i], host[1].scale[i]))
        ref = torch.cat(ref)
        x, counts = x.to(self.device), counts.to(self.device)
        actual = w8a8_ffn(x, counts, gate, down, _swiglu)
        q, sx = quantize_rows(x)
        direct = w8a8_ffn_quantized(q, sx, counts, gate, down, _swiglu)
        self.assertTrue(torch.equal(actual, direct))
        torch.testing.assert_close(actual.cpu(), ref, atol=0.02 if x.is_cuda else 0, rtol=0)
        self.assertEqual([(a.stop, b.stop) for a, b in group_slices(counts, len(x), 2)], [(2, 1), (4, 66), (6, 110)])

    def test_convrot_unpack_and_dense(self):
        q = torch.randint(0, 256, (2, 7, 128), generator=self.rng, dtype=torch.uint8)
        rel = (self.data(2, 7, 16).float().abs() * 3).to(torch.float8_e4m3fn)
        ch = self.data(2, 7).abs() / 127
        cb = torch.linspace(-90, 90, 16)
        idx = torch.stack((q & 15, q >> 4), -1).flatten(-2)
        ref = (cb[idx.long()] * rel.float().repeat_interleave(16, -1)).round().clamp(-127, 127).char().transpose(1, 2)
        packed = pack_from_raw(q.view(torch.int8), rel, ch, cb, self.device)
        buf = torch.empty(ref.shape, device=self.device, dtype=torch.int8)
        out = unpack_to_int8_kn(packed.q, packed.s_rel, packed.codebook, packed.pair_lut, out=buf)
        self.assertIs(out, buf)
        self.assertTrue(torch.equal(out.cpu(), ref))
        x = self.data(3, 256).to(self.device)
        layer = NS(w4a8_weight=packed, num_modality=2, out_features=7)
        got = w4a8_dense_forward(layer, x, [2, 1])
        rotated = rotate_convrot256(x)
        expected = torch.cat((_reference_mm(rotated[:2], ref[0], ch[0]), _reference_mm(rotated[2:], ref[1], ch[1])))
        self.assertTrue(torch.equal(got.cpu(), expected))
        host = pack_from_raw(q, rel, ch, cb, torch.device("cpu"))
        module = NS(num_experts=1, local_heads=2, num_heads=2, head_start=0,
                    W_gate_up_w4a8=host, W_down_w4a8=host)
        pool = W4A8MoEPool([module], self.device, reserve_gib=0)
        try:
            for _ in range(2):
                pool.begin()
                for i in range(2):
                    bank, _ = pool.take(module, i)
                    self.assertTrue(torch.equal(bank.q[0].cpu(), ref[i]))
                    pool.release(module, i)
                pool.end()
        finally:
            pool.close()
        self.assertEqual(limits(72, 1 << 30, 32 << 30, 24, 10, True, 2), (20, 2))


if __name__ == "__main__":
    unittest.main()
