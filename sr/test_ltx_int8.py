"""Run python test_ltx_int8.py. LTX_TEST_CUDA=cuda:0 enables the CUDA parity test."""

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn
from safetensors.torch import save_file

from ltx_stage import enable_eager_compat
enable_eager_compat()
from ltx_core.loader.sd_ops import SDOps
from ltx_core.model.transformer.attention import Attention
import ltx_int8
from ltx_int8 import ConvRotBuilder, Int8ConvRotLinear, SimpleBuilder, prepare_prompt_encoder


def quantized(name, weight, size=4):
    settings = {"format": "int8_tensorwise", "convrot": bool(size), "convrot_groupsize": size}
    return {
        name + ".weight": weight,
        name + ".weight_scale": torch.arange(1, len(weight) + 1, dtype=torch.float32)[:, None] / 128,
        name + ".comfy_quant": torch.tensor(list(json.dumps(settings).encode()), dtype=torch.uint8),
    }


class Tiny:
    @classmethod
    def from_metadata(cls, metadata):
        return nn.Sequential(nn.Linear(metadata["config"]["width"], 3), nn.Linear(3, 1, bias=False))


class TinyPrompt:
    @classmethod
    def from_metadata(cls, metadata):
        model = nn.Module()
        model.video_connector = Attention(8, heads=1, dim_head=8)
        model.audio_connector = nn.Linear(8, 8, bias=False)
        model.feature_extractor = nn.Linear(8, 8, bias=False)
        return model


class TinyAttention:
    @classmethod
    def from_metadata(cls, metadata):
        return Attention(8, heads=2, dim_head=4, apply_gated_attention=True)


class Int8Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "quant.safetensors"
        self.weight = torch.randint(-127, 128, (3, 8), dtype=torch.int8)
        self.state = quantized("0", self.weight)
        self.state["0.bias"] = torch.randn(3)
        self.state["1.weight"] = torch.randn(1, 3)

    def build(self):
        save_file(self.state, self.path, metadata={"config": json.dumps({"width": 8})})
        return ConvRotBuilder(Tiny, (self.path,), compute_dtype=torch.float32).with_module_ops(()).build()

    @torch.inference_mode()
    def test_rotation_projection_and_chunking(self):
        model = self.build()
        self.assertIsInstance(model[0], Int8ConvRotLinear)
        self.assertEqual(model[0].weight.dtype, torch.int8)
        self.assertEqual(model[0].weight_scale.dtype, torch.float32)
        self.assertEqual(model[1].weight.dtype, torch.float32)
        x = torch.randn(3, 8, 2733).transpose(1, 2)
        x[0, 0].zero_()
        h = torch.ones(4, 4) / 2 - torch.eye(4).flip(0)
        rotated = (x.reshape(-1, 4) @ h).reshape_as(x)
        scale = rotated.abs().amax(-1, keepdim=True) / 127
        dx = (rotated / scale.clamp_min(1e-20)).round() * scale
        weight = self.weight.float() * self.state["0.weight_scale"]
        expected = nn.functional.linear(dx, weight, self.state["0.bias"])
        torch.testing.assert_close(model[0](x), expected, atol=2e-6, rtol=1e-5)
        self.assertEqual(model(x[:, :0]).shape, (3, 0, 1))

    def test_bad_payloads(self):
        self.state.pop("0.weight_scale")
        with self.assertRaisesRegex(ValueError, "weight_scale"):
            self.build()
        self.state.update(quantized("0", self.weight, size=8))
        with self.assertRaisesRegex(ValueError, "ConvRot group"):
            self.build()
        self.state.update(quantized("0", self.weight))
        self.state["0.weight_scale"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid INT8 scale"):
            self.build()

    def test_exact_w8a8_fallback(self):
        from ltx_int8 import _chunked_int_mm
        q = torch.randint(-127, 128, (9, 4099), dtype=torch.int8)
        w = torch.randint(-127, 128, (4099, 7), dtype=torch.int8)
        q[0].fill_(127)
        w[:, 0].fill_(127)
        ref = q.int() @ w.int()
        self.assertGreater(ref[0, 0].item(), 2**24)
        self.assertTrue(torch.equal(_chunked_int_mm(q, w), ref))

    def test_prompt_connectors_and_split_projection(self):
        state = TinyPrompt.from_metadata({}).state_dict()
        for name in ("video_connector.to_q", "audio_connector"):
            state.update(quantized(name, torch.randint(-127, 128, (8, 8), dtype=torch.int8), size=0))
        text_path = self.path.with_name("gemma.safetensors")
        save_file({"projection.weight": state.pop("feature_extractor.weight")}, text_path)
        save_file(state, self.path)
        ops = SDOps("prompt").with_replacement("projection.", "feature_extractor.")
        builder = SimpleBuilder(TinyPrompt, (self.path, text_path), (ops,))
        encoder = SimpleNamespace(_embeddings_processor_builder=builder, _text_encoder_builder=object())
        text_builder = encoder._text_encoder_builder
        attention = object()
        prepare_prompt_encoder(encoder, attention=attention)
        self.assertIs(encoder._text_encoder_builder, text_builder)
        model = encoder._embeddings_processor_builder.build(dtype=torch.bfloat16)
        self.assertIs(model.video_connector.attention_function, attention)
        self.assertIs(model.video_connector.masked_attention_function, attention)
        self.assertEqual(model.video_connector.to_q.weight.dtype, torch.int8)
        self.assertEqual(model.audio_connector.weight.dtype, torch.int8)
        self.assertEqual(model.feature_extractor.weight.dtype, torch.bfloat16)
        self.assertEqual(model.audio_connector(torch.ones(8, dtype=torch.bfloat16)).shape, (8,))

    def _make_attention(self):
        state = TinyAttention.from_metadata({}).state_dict()
        for name in ("to_q", "to_k", "to_v", "to_gate_logits"):
            weight = torch.randint(-127, 128, state[name + ".weight"].shape, dtype=torch.int8)
            state.update(quantized(name, weight))
        save_file(state, self.path)
        return ConvRotBuilder(TinyAttention, (self.path,), compute_dtype=torch.float32).build()

    @torch.inference_mode()
    def test_attention_quantization_scope(self):
        attn = self._make_attention()
        self.assertEqual(ltx_int8._attach_attention_quant_cache(attn), 0)
        x = torch.randn(1, 8, 7).transpose(1, 2)
        context = torch.randn(1, 5, 8)
        for ctx, chunk, expected, budget in ((None, 8, 1, 1), (context, 8, 2, 1),
                                             (None, 3, 3, 1), (context, 3, 5, 1), (None, 3, 12, 0)):
            with self.subTest(cross=ctx is not None, chunk=chunk, budget=budget), patch.dict(
                os.environ, LTX_INT8_CHUNK=str(chunk), LTX_SHARED_QUANT_MIB=str(budget), LTX_SHARED_QUANT="0"
            ):
                reference = attn(x, context=ctx)
                os.environ["LTX_SHARED_QUANT"] = "1"
                with patch.object(ltx_int8, "_dynamic_quant", wraps=ltx_int8._dynamic_quant) as quant:
                    result = attn(x, context=ctx)
                    self.assertEqual(quant.call_count, expected)
                    self.assertTrue(torch.equal(result, reference))
                    self.assertFalse(ltx_int8._QUANT_SCOPES.get())
                    x.add_(0.5)
                    attn(x, context=ctx)
                    self.assertEqual(quant.call_count, expected*2)

    def test_attention_failure_and_different_groups(self):
        attn = self._make_attention()
        x = torch.randn(1, 4, 8)
        attn.to_q.group_size = 0
        with patch.dict(os.environ, LTX_SHARED_QUANT="1", LTX_SHARED_QUANT_MIB="1", LTX_INT8_CHUNK="32"):
            with patch.object(attn.to_q, "forward", side_effect=RuntimeError("projection failed")):
                with self.assertRaisesRegex(RuntimeError, "projection failed"):
                    attn(x)
            self.assertFalse(ltx_int8._QUANT_SCOPES.get())
            with patch.object(ltx_int8, "_dynamic_quant", wraps=ltx_int8._dynamic_quant) as quant:
                actual = attn(x)
                self.assertEqual(quant.call_count, 2)
            with patch.dict(os.environ, LTX_SHARED_QUANT="0"):
                self.assertTrue(torch.equal(attn(x), actual))

    def test_convrot_fallback_and_strict_mode(self):
        x = SimpleNamespace(device=torch.device("cuda:0"), is_cuda=True, dtype=torch.bfloat16,
                            size=lambda axis: 512)
        op = Mock(side_effect=RuntimeError("compiler unavailable"))
        with patch.dict(os.environ, LTX_CONVROT_FUSED="auto"), patch.object(
            ltx_int8, "_FAILED_FUSIONS", set()
        ), patch.dict(sys.modules, {"ltx_convrot": SimpleNamespace(convrot256=op)}), patch.object(
            torch.cuda, "get_device_capability", return_value=(8, 0)
        ):
            with self.assertWarnsRegex(RuntimeWarning, "compiler unavailable"):
                self.assertIsNone(ltx_int8._fused_convrot256(x, 256, quantize=True))
            self.assertIsNone(ltx_int8._fused_convrot256(x, 256, quantize=True))
            self.assertEqual(op.call_count, 1)
            with patch.dict(os.environ, LTX_CONVROT_FUSED="1"):
                with self.assertRaisesRegex(RuntimeError, "compiler unavailable"):
                    ltx_int8._fused_convrot256(x, 256, quantize=True)
            op.side_effect = torch.cuda.OutOfMemoryError("out of memory")
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                ltx_int8._fused_convrot256(x, 256, quantize=False)

    @unittest.skipUnless(os.environ.get("LTX_TEST_CUDA"), "set LTX_TEST_CUDA=cuda:0 for Triton parity")
    @torch.inference_mode()
    def test_fused_convrot256_parity(self):
        device = torch.device(os.environ["LTX_TEST_CUDA"])
        with patch.dict(os.environ, LTX_CONVROT_FUSED="1"):
            for dtype in (torch.bfloat16, torch.float16):
                for m, k in ((0, 256), (1, 256), (19, 512), (17, 3072), (9, 4096), (7, 8192), (5, 16384)):
                    x = torch.randn(k, m, device=device, dtype=dtype).t()
                    if m > 0:
                        x[0].zero_()
                    if m > 1:
                        x[1] *= 1e-4
                        if dtype == torch.bfloat16:
                            x[2] *= 1e4
                    q, scale = ltx_int8._fused_convrot256(x, 256, quantize=True)
                    rotated, peak = ltx_int8._fused_convrot256(x, 256, quantize=False)
                    self.assertEqual((q.shape, scale.shape), ((m, k), (m, 1)))
                    self.assertEqual((q.dtype, scale.dtype), (torch.int8, torch.float32))
                    self.assertEqual(rotated.dtype, x.dtype)
                    ref_q, ref_scale = ltx_int8._dynamic_quant(rotated, peak)
                    torch.testing.assert_close(scale, ref_scale, rtol=2e-7, atol=0)
                    if not m:
                        continue
                    # Fast CUDA division can straddle a half-integer boundary.
                    self.assertLessEqual((q.int() - ref_q.int()).abs().max().item(), 1)
                    self.assertEqual(q[0].abs().max().item(), 0)
                    h = ltx_int8._rotation(256, "cpu", torch.float32)
                    ref = (x.cpu().float().reshape(-1, 256) @ h).reshape(m, k)
                    actual = q.float().cpu() * scale.cpu()
                    rel = (actual - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-20)
                    self.assertLess(rel.max().item(), 0.03, (dtype, m, k))

    @unittest.skipUnless(os.environ.get("LTX_TEST_CUDA"), "set LTX_TEST_CUDA=cuda:0 for hardware parity")
    @torch.inference_mode()
    def test_cuda_parity(self):

        device = torch.device(os.environ["LTX_TEST_CUDA"])
        torch.cuda.set_device(device)
        x = torch.randn(2, 19, 512, dtype=torch.bfloat16)
        x[0, 0].zero_()
        layer = Int8ConvRotLinear(nn.Linear(512, 256), {
            "format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256,
        })
        layer.load_state_dict({
            "weight": torch.randint(-127, 128, (256, 512), dtype=torch.int8),
            "weight_scale": torch.rand(256) / 2048,
            "bias": torch.randn(256, dtype=torch.bfloat16) / 128,
        }, assign=True)
        reference = layer(x).float()
        actual = layer.to(device)(x.to(device)).cpu().float()
        rel = float((actual - reference).norm() / reference.norm())
        print(f"[LTX] GPU W8A8 ConvRot relative L2 {rel:.6f}")
        self.assertLess(rel, 0.02)


if __name__ == "__main__":
    unittest.main()
