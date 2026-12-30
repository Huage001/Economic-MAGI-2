"""CPU regression tests for packing, shard slices and the EP8 expert call contract.

Run with python -m ascend_rr.test_int4 from opt/. These tests simulate the two
CANN ops in software and do not measure device performance or CANN precision.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from magi2_int4.quant import quantize_bank, unpack
from . import kernels
from .loader import bind_moe


def _decode(q):
    shifts = torch.arange(8) * 4
    values = ((q.long().unsqueeze(-1) >> shifts) & 15).flatten(-2)
    return ((values ^ 8) - 8).to(torch.int8)


def _grouped_mm(rows, weights, *, antiquant_scale, group_list, group_type, split_item, group_list_type):
    x, w, s = rows[0], weights[0], antiquant_scale[0]
    assert (group_type, split_item, group_list_type) == (0, 3, 1)
    assert s.dtype == x.dtype and w.dtype == torch.int32 and group_list.dtype == torch.int64
    dense = _decode(w).double() * s.repeat_interleave(64, dim=1).double()
    values = [r.double() @ dense[i] for i, r in enumerate(x.split(group_list.tolist()))]
    return [torch.cat(values).to(x.dtype)]


def _act(gu, *, group_index, dim, alpha, limit, bias, interleaved):
    assert group_index is None and dim == -1 and not interleaved
    g, u = gu.float().chunk(2, dim=-1)
    g = g.clamp(max=limit)
    return (g * torch.sigmoid(g * alpha) * (u.clamp(-limit, limit) + bias)).to(gu.dtype)


def _checkpoint(root, smooth):
    desc = {"smooth": smooth, "banks": {}}
    original = {}
    # Three heads with three experts each. Local heads 1, 2 span file boundaries.
    for leaf, n, k in (("W_gate_up", 256, 64), ("W_down", 64, 128)):
        w = torch.randn(9, n, k) / 8
        raw = quantize_bank(w, amax=torch.rand(9, k) + .1 if smooth else None)
        original[leaf] = raw
        parts = []
        for a, b in ((0, 4), (4, 7), (7, 9)):
            path = root / f"{leaf}.{a}.safetensors"
            save_file({key: value[a:b] for key, value in raw.items()}, str(path))
            parts.append((a, b, path.name))
        desc["banks"]["moe." + leaf] = {"shape": list(w.shape), "parts": parts}
    if smooth:
        save_file({"transform": torch.eye(64, dtype=torch.bfloat16).flip(0)}, str(root / "t.safetensors"))
        desc["input_matrices"] = {"moe.W_gate_up": {"1": "t.safetensors"}}
    return desc, original


def _reference(x, probs, ids, banks, dtype):
    def project(rows, expert, name):
        bank = banks[name]
        if "inv" in bank:
            rows = (rows.float() * bank["inv"][expert].float()).to(dtype)
        q = unpack(bank["q"][expert]).double()
        scale = bank["scale"][expert].to(dtype).double()
        w = (q * scale[..., None]).transpose(0, 1).flatten(1)
        return (rows.to(dtype).double() @ w.T).to(dtype)

    y = torch.empty_like(x)
    for h in range(2):
        for i, row in enumerate(x[:, h]):
            if h == 0 and "inv" in banks["W_gate_up"]:
                row = row.flip(0)
            total = torch.zeros(row.numel())
            for p, e in zip(probs[h, i], ids[h, i]):
                expert = (h + 1) * 3 + int(e)
                gate, up = project(row, expert, "W_gate_up").float().chunk(2)
                gate = gate.clamp(max=7)
                hidden = (gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7, 7) + 1)).to(dtype)
                total += p * project(hidden, expert, "W_down").float()
            y[i, h] = total.to(dtype)
    return y


class ExpertTests(unittest.TestCase):
    def test_nz_workspace_stream_order(self):
        from .rust_pool import RedRomanFP16NZPool

        # Simulate a request, reuse within the request, then a rebuild after SR.
        producer = object()
        calls = []

        def stream(name):
            def wait(source):
                self.assertIs(source, producer)
                calls.append(name)
            return SimpleNamespace(wait_stream=wait)

        pool = RedRomanFP16NZPool.__new__(RedRomanFP16NZPool)
        pool.device = torch.device("cpu")
        pool.num_slots = 1
        pool._dims = (1, 64, 64, 64, 64)
        pool.items, pool.slots, pool.h2d_slots = [None], [], []
        pool.ready_events, pool.done_events, pool.h2d_done_events = {}, {}, {}
        pool.unpack_stream, pool.h2d_stream = stream("unpack"), stream("h2d")
        pool._schedule_unpack = lambda idx: calls.append("schedule")
        npu = SimpleNamespace(current_stream=lambda device: producer)
        driver = SimpleNamespace(npu_format_cast=lambda x, fmt: calls.append("cast") or x)
        with patch.object(torch, "npu", npu, create=True), patch.dict(sys.modules, torch_npu=driver):
            pool.host_count = 0
            pool.begin()
            self.assertEqual(calls, ["cast", "cast", "unpack", "schedule"])
            calls.clear()
            pool.begin()
            self.assertEqual(calls, ["schedule"])
            calls.clear()
            pool.release_workspace()
            pool.host_count = 1
            pool.begin()
            self.assertEqual(calls, ["cast", "cast", "unpack", "h2d", "schedule"])

    def test_host_staging(self):
        # Use meta as a distinct destination to check the transfer contract without CANN.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            desc, _ = _checkpoint(root, smooth=True)
            m = torch.nn.Module()
            m.num_experts, m.num_heads, m.local_heads, m.head_start = 3, 3, 2, 1
            m.d_head, m.d_expert = 64, 128
            bind_moe(m, "moe", root, desc, "cpu", compute_dtype=torch.float16)
            head = m.rr_heads[0]
            original = {k: (v.data_ptr(), v.clone()) for k, v in head.named_buffers()}
            self.assertIs(head.for_device(torch.device("cpu"))[0], head.gate)
            with patch("ascend_rr.loader.repack_to_int4pack", side_effect=AssertionError):
                for _ in range(2):
                    gate, down, transform = head.for_device(torch.device("meta"))
                    self.assertTrue(transform.is_meta)
                    for bank in (gate, down):
                        self.assertTrue(bank.w.is_meta and bank.scale.is_meta and bank.inv.is_meta)
                        self.assertEqual(bank.w.dtype, torch.int32)
                    for key, buf in head.named_buffers():
                        ptr, value = original[key]
                        self.assertEqual(buf.data_ptr(), ptr)
                        self.assertTrue(torch.equal(buf, value))

    def test_repack(self):
        # Exercise the compiled path when present, and always exercise the fallback.
        for n in (8, 24, 64, 512):
            q = torch.randint(256, (2, 3, n, 64), dtype=torch.uint8)[..., ::2]
            q[0, 0, :8] = torch.arange(256, dtype=torch.uint8).reshape(8, 32)
            expected = unpack(q).transpose(-1, -2).reshape(2, 192, n)
            actual = kernels.repack_to_int4pack(q, threads=2)
            self.assertTrue(torch.equal(_decode(actual), expected))
            with patch.object(kernels, "_repack_lib", return_value=None):
                self.assertTrue(torch.equal(actual, kernels.repack_to_int4pack(q)))

    @patch.dict(os.environ, MAGI2_RR_INV="torch")
    def test_expert_execution(self):
        torch.manual_seed(42)
        x = torch.randn(5, 2, 64).to(torch.bfloat16)
        probs = torch.rand(2, 5, 2)
        ids = torch.tensor([[[1, 0], [0, 1], [2, 0], [2, 1], [1, 2]]]).repeat(2, 1, 1)
        ops = SimpleNamespace(npu_grouped_matmul=_grouped_mm, npu_clipped_swiglu=_act)
        for smooth in (False, True):
            with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"torch_npu": ops}):
                root = Path(tmp)
                desc, raw = _checkpoint(root, smooth)
                for dtype in (torch.float16, torch.bfloat16):
                    m = torch.nn.Module()
                    m.num_experts, m.num_heads, m.local_heads, m.head_start = 3, 3, 2, 1
                    m.d_head, m.d_expert = 64, 128
                    bind_moe(m, "moe", root, desc, "cpu", compute_dtype=dtype)
                    self.assertEqual(m.rr_heads[0].gate.w.dtype, torch.int32)
                    self.assertEqual(len(list(m.rr_heads.buffers())), 13 if smooth else 8)
                    expected = _reference(x, probs, ids, raw, dtype)
                    for m.chunk in (0, 2):
                        torch.testing.assert_close(m._experts(x, probs, ids), expected, rtol=0, atol=0)
                    if dtype == torch.float16:
                        widths = []

                        def inverse(rows, inv, counts):
                            self.assertEqual(counts.dtype, torch.int64)
                            self.assertEqual(inv.dtype, torch.float32)
                            self.assertEqual(int(counts.sum()), len(rows))
                            widths.append(rows.shape[1])
                            return (rows.float() * torch.repeat_interleave(inv, counts, dim=0)).half()

                        with patch.dict(os.environ, MAGI2_RR_INV="ascendc"), patch("g64_invop.scale_counts", inverse):
                            torch.testing.assert_close(m._experts(x, probs, ids), expected, rtol=0, atol=0)
                        # Two heads, three chunks each, both projections per chunk.
                        self.assertEqual(widths, [64, 128] * 6 if smooth else [])
                    with self.assertRaises(RuntimeError):
                        m._experts(x, probs, ids, pool=object())


if __name__ == "__main__":
    unittest.main()
