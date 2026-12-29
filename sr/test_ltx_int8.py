"""Run python test_ltx_int8.py. LTX_TEST_CUDA=cuda:0 enables the CUDA parity test."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import nn
from safetensors.torch import save_file

from ltx_stage import enable_eager_compat
enable_eager_compat()
from ltx_core.loader.sd_ops import SDOps
from ltx_core.model.transformer.attention import Attention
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
