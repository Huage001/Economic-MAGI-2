"""Small CPU-only MAGI checkpoints. Run from opt with python -B -m unittest inference.infra.test_bf16."""

import json
import os
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

from inference.infra.precision import int8_enabled, text_encoder_mode


def _cpu_attention(q, k, v, *, softmax_scale, return_attn_probs):
    # Ascend FlashAttention has no CPU implementation. Keep the real MAGI sink and projections.
    logits = (q.float().transpose(1, 2) @ k.float().transpose(1, 2).mT) * softmax_scale
    out = logits.softmax(-1) @ v.float().transpose(1, 2)
    return out.transpose(1, 2).to(q.dtype), logits.logsumexp(-1), None


class BF16Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(sys.modules, torch_npu=sys.modules.get("torch_npu", SimpleNamespace())))
        cls.checkpoint = import_module("inference.infra.checkpoint")

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(
            os.environ, MAGI2_QUANT="bf16", MAGI2_W8A8="1", MAGI2_W8A8_DENSE="1",
            MAGI2_W8A8_CACHE=str(self.root / "cache"), MAGI2_TEXT_MODE="pp_w8a8",
            MAGI2_KV_COMM_INT8="1", MAGI2_MOE_FUSED_QUANT="1", MAGI2_DUMMY_WEIGHTS="1",
            MAGI2_PARTIAL_LAYERS="cycle40", MAGI2_ATTN_SP="kv", MAGI2_MHC="eager",
        ))
        self.cfg = self.checkpoint.ModelConfig(
            num_layers=1, hidden_size=64, num_heads_q=4, num_heads_kv=4, head_dim=16,
            video_in_channels=8, audio_in_channels=16, text_in_channels=24, mm_layers=[0],
            moe_config={
                "moe_layers": [0], "num_heads": 4, "num_experts": 3, "top_k": 2,
                "expert_intermediate_size": 16, "shared_expert_intermediate_size": 16,
                "modality_specific_expert_intermediate_size": 16,
            },
        )

    def write_index(self, weights):
        index = {"weight_map": dict.fromkeys(weights, "model.safetensors")}
        (self.root / self.checkpoint.INDEX_FILE).write_text(json.dumps(index))

    def load(self):
        return self.checkpoint.load_model(self.cfg, str(self.root), torch.device("cpu"))

    @torch.no_grad()
    def test_raw_weights_and_forward(self):
        self.enterContext(patch("inference.model.magi2.flash_attn_func", _cpu_attention))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)
        original = self.checkpoint.Magi2Transformer(self.cfg).eval()
        for param in original.parameters():
            param.normal_(0, 0.07)
        self.write_index(original.state_dict())
        save_file(original.state_dict(), str(self.root / "model.safetensors"))

        loaded = self.load()
        self.assertEqual(loaded._loaded_layer_info["quant_mode"], "bf16")
        self.assertFalse(loaded._loaded_layer_info["partial"])
        self.assertFalse((self.root / "cache").exists())
        layer = loaded.block.layers[0]
        self.assertEqual(layer.attention.linear_qkv.weight.dtype, torch.bfloat16)
        self.assertEqual(layer.mlp.moe_mlp.W_gate_up.dtype, torch.bfloat16)
        self.assertEqual(layer.mlp.moe_mlp.W_down.dtype, torch.bfloat16)
        self.assertEqual(layer.mlp.moe_mlp.router.weight.dtype, torch.float32)
        torch.testing.assert_close(loaded.state_dict(), original.state_dict(), rtol=0, atol=0)

        tags = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2])
        coords = torch.randn(8, 10)
        coords[:, 4:] = 3
        args = torch.randn(8, 16), torch.randn(2, 24), coords, tags, torch.randn(8, 4), 8
        actual = loaded(*args)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertGreater(actual.abs().sum(), 0)
        torch.testing.assert_close(actual, original(*args), rtol=0, atol=0)

    def test_reject_quantized_checkpoints(self):
        self.write_index(["block.layers.0.attention.linear_qkv.comfy_quant"])
        with self.assertRaisesRegex(ValueError, "BF16.*W4A8-ConvRot"):
            self.load()
        for name in ("magi2_int4.json", "nvfp4_manifest.json", "mxfp4_manifest.json"):
            with self.subTest(name=name):
                manifest = self.root / name
                manifest.write_text("{}")
                with self.assertRaisesRegex(ValueError, name):
                    self.load()
                manifest.unlink()

    def test_large_teacache_snapshots_use_host_on_small_worlds(self):
        from inference.model import teacache

        rows = SimpleNamespace(device=SimpleNamespace(type="npu"), nbytes=2**30)
        with patch.dict(os.environ, MAGI2_W8A8="0"), patch.object(teacache.dist, "is_initialized", return_value=True):
            for size in (1, 2, 4, 8):
                with patch.object(teacache.dist, "get_world_size", return_value=size):
                    self.assertEqual(teacache._offload_cache(rows), size <= 2)

    def test_text_and_kv_modes(self):
        self.assertFalse(int8_enabled("MAGI2_KV_COMM_INT8"))
        self.assertEqual(text_encoder_mode("pp_w8a8"), "pp_bf16")
        self.assertEqual(text_encoder_mode("stream"), "stream")
        with patch.dict(os.environ):
            os.environ.pop("MAGI2_TEXT_MODE")
            self.assertEqual(text_encoder_mode("pp_w8a8"), "pp_bf16")
            self.assertEqual(text_encoder_mode("stream"), "stream")
        for mode in ("stream", "cpu"):
            with patch.dict(os.environ, MAGI2_TEXT_MODE=mode):
                self.assertEqual(text_encoder_mode("pp_w8a8"), mode)
        with patch.dict(os.environ, MAGI2_QUANT="w8a8"):
            self.assertTrue(int8_enabled("MAGI2_KV_COMM_INT8"))
            self.assertEqual(text_encoder_mode("pp_w8a8"), "pp_w8a8")

    def test_qwen_keeps_bf16_projections(self):
        from inference.infra import parallel
        from inference.model import text_encoder

        # Simulate a nonzero pipeline rank with tiny decoder layers and no vision tower.
        layer = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
        model = torch.nn.Module()
        model.language_model = SimpleNamespace(
            config=SimpleNamespace(num_hidden_layers=64, hidden_size=text_encoder.FEATURE_DIM),
            layers=[layer] * 64, rotary_emb=torch.nn.Identity(),
        )
        factory = Mock()
        factory.from_pretrained.return_value = model
        transformers = SimpleNamespace(__version__=text_encoder.TRANSFORMERS_VERSION,
                                       AutoProcessor=None, Qwen3_5Model=factory)
        with (patch.dict(sys.modules, transformers=transformers),
              patch.object(parallel, "world_size", return_value=4), patch.object(parallel, "rank", return_value=1),
              patch.object(text_encoder, "_quantize_qwen_mlp_attn") as quantize):
            encoder = text_encoder.DistributedPPTextEncoder("local", torch.device("cpu"))
        self.assertEqual(encoder.mode, "pp_bf16")
        self.assertEqual(factory.from_pretrained.call_args.kwargs["dtype"], torch.bfloat16)
        quantize.assert_not_called()
