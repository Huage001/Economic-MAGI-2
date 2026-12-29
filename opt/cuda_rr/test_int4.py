"""Run from opt/ with python -B -m cuda_rr.test_int4. CUDA tests need Ampere+ and Triton."""

import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from inference.common.magi2_config import ModelConfig, MoEConfig, load_config
from inference.infra import parallel
from inference.model.magi2 import Magi2Transformer, MoELayer
from magi2_int4.convert import INDEX, MANIFEST
from magi2_int4.quant import FORMAT, quantize_bank, unpack
from . import kernels, loader


def _checkpoint(root, smooth):
    desc = dict(format=FORMAT, rank=0, smooth=smooth, banks={})
    original = {}
    # Three heads with three experts each. Both local heads span file boundaries.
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
    (root / MANIFEST).write_text(json.dumps(desc))
    return loader.manifest(root), original


def _module(root, desc, dtype=torch.float16):
    m = torch.nn.Module()
    m.num_experts, m.num_heads, m.local_heads, m.head_start = 3, 3, 2, 1
    m.d_head, m.d_expert, m.chunk = 64, 128, 0
    loader.bind_moe(m, "moe", root, desc, "cpu", compute_dtype=dtype)
    return m


def _reference(x, probs, ids, banks, dtype):
    # Independent ungrouped W4A16 oracle, one token and expert at a time.
    def project(row, expert, name):
        bank = banks[name]
        if "inv" in bank:
            row = row.float() * bank["inv"][expert].float()
        q = unpack(bank["q"][expert]).float()
        scale = bank["scale"][expert].to(dtype).float()
        w = (q * scale[..., None]).to(dtype).double()
        return torch.einsum("gk,gnk->n", row.to(dtype).double().view(-1, 64), w).to(dtype)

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


class RedRomanTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_ep8_meta_layout(self):
        cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs/magi2.json"))
        with patch.object(parallel, "world_size", return_value=8), patch.object(parallel, "rank", return_value=7):
            with torch.device("meta"):
                keys = Magi2Transformer(cfg.arch_config).state_dict()
            banks = {k: {} for k in keys if k.endswith((".W_gate_up", ".W_down"))}
            index = {k: "dense.safetensors" for k in keys if k not in banks}
            (self.root / INDEX).write_text(json.dumps({"weight_map": index}))
            model, owners, files = loader.layout(cfg.arch_config, self.root, {"banks": banks})
        self.assertIs(model._expert_pool, False)
        self.assertEqual((len(banks), len(owners), len(index), len(files)), (72, 36, 784, 1))
        for _, m in owners:
            self.assertEqual((m.head_start, m.local_heads, m.W_gate_up, m.W_down), (14, 2, None, None))

    def test_packed_host_staging(self):
        desc, raw = _checkpoint(self.root, True)
        head = _module(self.root, desc).rr_heads[0]
        original = {k: (v.data_ptr(), v.clone()) for k, v in head.named_buffers()}
        self.assertIs(head.for_device(torch.device("cpu"))[0], head.gate)
        self.assertTrue(torch.equal(head.gate.w, raw["W_gate_up"]["q"][3:6]))
        self.assertTrue(torch.equal(head.down.w, raw["W_down"]["q"][3:6]))
        # A distinct device without a GPU. No old tensor references in any
        # persistent cache, no in-place change to the streamed CPU head.
        for _ in range(2):
            gate, down, transform = head.for_device(torch.device("meta"))
            self.assertTrue(transform.is_meta)
            for bank in (gate, down):
                self.assertTrue(bank.w.is_meta and bank.scale.is_meta and bank.inv.is_meta)
                self.assertEqual(bank.w.dtype, torch.uint8)
            for key, buf in head.named_buffers():
                ptr, value = original[key]
                self.assertEqual(buf.data_ptr(), ptr)
                self.assertTrue(torch.equal(buf, value))

    def test_validation(self):
        desc, _ = _checkpoint(self.root, False)
        (self.root / MANIFEST).write_text(json.dumps(dict(desc, rank=4)))
        with self.assertRaises(ValueError):
            loader.manifest(self.root)
        part = desc["banks"]["moe.W_gate_up"]["parts"][1]
        part[2] = "../outside.safetensors"
        with self.assertRaisesRegex(ValueError, "outside checkpoint"):
            _module(self.root, desc)
        part[0] += 1
        with self.assertRaisesRegex(ValueError, "invalid expert intervals"):
            _module(self.root, desc)
        with patch.dict(os.environ, {"MAGI2_RR_BITS": "8"}), self.assertRaises(ValueError):
            loader.settings()

    def test_expert_execution(self):
        x = torch.randn(5, 2, 64).to(torch.bfloat16)
        probs = torch.rand(2, 5, 2)
        ids = torch.tensor([[[1, 0], [0, 1], [2, 0], [2, 1], [1, 2]]]).repeat(2, 1, 1)
        for smooth in (False, True):
            desc, raw = _checkpoint(self.root, smooth)
            for dtype in (torch.float16, torch.bfloat16):
                m = _module(self.root, desc, dtype)
                self.assertEqual(len(list(m.rr_heads.buffers())), 13 if smooth else 8)
                expected = _reference(x, probs, ids, raw, dtype)
                for m.chunk in (0, 2):
                    result = m._experts(x, probs, ids)
                    rel = torch.linalg.vector_norm(result.float() - expected.float()) / expected.float().norm()
                    self.assertLess(rel.item(), .002)
                self.assertEqual(m._experts(x[:0], probs[:, :0], ids[:, :0]).shape, x[:0].shape)
                with self.assertRaises(RuntimeError):
                    m._experts(x, probs, ids, pool=object())

    def test_torch_skips_inactive_experts(self):
        desc, _ = _checkpoint(self.root, True)
        m = _module(self.root, desc)
        x = torch.randn(5, 64).half()
        ids = torch.ones(5, 1, dtype=torch.long)
        with patch.object(kernels, "_weight", wraps=kernels._weight) as decode:
            y = m._run_head(x, torch.ones(5, 1), ids, 0)
            self.assertEqual([c.args[1] for c in decode.call_args_list], [1, 1])
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(y.dtype, x.dtype)

    @torch.no_grad()
    def test_real_moe_dense8(self):
        cfg = ModelConfig(hidden_size=192, moe_config=MoEConfig(
            num_experts=3, top_k=2, num_heads=3, expert_intermediate_size=128,
            shared_expert_intermediate_size=64, modality_specific_expert_intermediate_size=64,
        ))
        with torch.device("meta"):
            layer = MoELayer(cfg)
        layer.moe_mlp.W_gate_up = layer.moe_mlp.W_down = None
        dense = {k: (torch.randn(v.shape) * .1).to(v.dtype) for k, v in layer.state_dict().items()}
        path = self.root / "dense.safetensors"
        save_file(dense, str(path))
        loader.load_dense(layer, {path: list(dense)}, "cpu", dense8=True)
        self.assertEqual(layer.split_linear.packed_weight.dtype, torch.int8)
        self.assertEqual(layer.moe_mlp.router.weight.dtype, torch.float32)
        desc, _ = _checkpoint(self.root, True)
        loader.bind_moe(layer.moe_mlp, "moe", self.root, desc, "cpu", compute_dtype=torch.float16)
        ctx = SimpleNamespace(sizes=[3, 0, 2])
        x = torch.randn(5, 192).bfloat16()
        # Empty middle modality must still use the correct output scales for text.
        from inference.model.w8a8_dense import dense_forward_quantized
        with patch("inference.model.w8a8_dense.dense_forward_quantized", wraps=dense_forward_quantized) as shared:
            actual = layer(x, ctx)
            self.assertEqual(shared.call_count, 3)
        from inference.model import cuda_fusions as af
        norm = layer.pre_norm(x, ctx.sizes)
        split = layer.split_linear(norm)
        routed = layer.merge_linear(layer.moe_mlp(split))
        base = layer.shared_down_proj(af.swiglu7_bf16(layer.shared_gate_up_proj(norm)))
        specific = af.swiglu7_bf16(layer.modality_gate_up_proj(norm, ctx.sizes))
        expected = routed + (base + layer.modality_down_proj(specific, ctx.sizes))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
                         and importlib.util.find_spec("triton"), "CUDA SM80+ and Triton required")
    def test_triton_vs_torch(self):
        # Force mode 1: compiler failures must not silently exercise the fallback.
        for k, d, smooth, dtype in ((64, 128, True, torch.bfloat16), (512, 2048, False, torch.float16)):
            def bank(n, width):
                q = torch.randint(256, (4, width // 64, n, 32), device="cuda", dtype=torch.uint8)
                scale = (torch.rand(4, width // 64, n, device="cuda") * .01).to(dtype)
                inv = torch.rand(4, width, device="cuda") + .5 if smooth else None
                return loader.PackedInt4Bank(q, scale, inv)
            gate, down = bank(2 * d, k), bank(k, d)
            for sizes in ([0, 3, 0, 37], [0, 191, 1, 97]):
                counts = torch.tensor(sizes, device="cuda")
                rows = torch.randn(sum(sizes), k, device="cuda", dtype=torch.bfloat16)
                expected = kernels._torch_ffn(rows, counts, gate, down)
                with patch.dict(os.environ, {"MAGI2_CUDA_TRITON": "1", "MAGI2_CUDA_GMM": "1"}):
                    actual = kernels.grouped_ffn(rows, counts, gate, down)
                rel = torch.linalg.vector_norm(actual.float() - expected.float()) / expected.float().norm()
                self.assertLess(rel.item(), .03 if dtype == torch.bfloat16 else .006)


if __name__ == "__main__":
    unittest.main()
