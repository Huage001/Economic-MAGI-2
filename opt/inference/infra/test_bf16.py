"""Small Ascend950 BF16 checkpoint and expert tests that run without an NPU."""
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from inference.common.magi2_config import Magi2Config, ModelConfig, MoEConfig
from inference.infra import parallel
from inference.infra.checkpoint import canonical_quant, load_model
from inference.infra.mxfp4_manifest import INDEX
from inference.model import magi2
from inference.pipeline import pipeline


class BF16Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "custom"
        self.root.mkdir()
        self.config = ModelConfig(
            num_layers=1, hidden_size=64, head_dim=16, num_heads_q=4, num_heads_kv=2,
            text_in_channels=16, intermediate_size=16, mm_layers=[],
            moe_config=MoEConfig(
                num_heads=4, num_experts=4, top_k=2, moe_layers=[0], expert_intermediate_size=16,
                shared_expert_intermediate_size=16, modality_specific_expert_intermediate_size=16,
                split_merge_intermediate_size=64,
            ),
        )
        # Deliberately retain settings from an INT8 service.
        env = patch.dict(os.environ, MAGI2_QUANT="bf16", MAGI2_W8A8="1", MAGI2_W8A8_DENSE="1",
                         MAGI2_MOE_FUSED_QUANT="1", MAGI2_PREFETCH="1", MAGI2_MOE_CHUNK="2",
                         MAGI2_W8A8_CACHE=str(self.root / "cache"), MAGI2_TEXT_MODE="pp_w8a8")
        env.start()
        self.addCleanup(env.stop)
        self.weights = magi2.Magi2Transformer(self.config).state_dict()
        rng = torch.Generator().manual_seed(42)
        for value in self.weights.values():
            value.normal_(0, 0.1, generator=rng)
        save_file(self.weights, str(self.root / "model.safetensors"))
        (self.root / INDEX).write_text(json.dumps({"weight_map": dict.fromkeys(self.weights, "model.safetensors")}))

    def test_rank_local_original_weights(self):
        self.assertEqual(canonical_quant(" BF16 "), "bf16")
        with (patch.object(parallel, "world_size", return_value=2), patch.object(parallel, "rank", return_value=1),
              patch("inference.model.w8a8_dense.prepare_dense", side_effect=AssertionError),
              patch("inference.model.w8a8_moe.pack_experts", side_effect=AssertionError)):
            model = load_model(self.config, str(self.root), torch.device("cpu"))
        self.assertEqual(model._loaded_layer_info["quant_mode"], "bf16")
        self.assertFalse((self.root / "cache").exists())
        with patch.object(magi2.ExpertPool, "for_model", side_effect=AssertionError):
            self.assertFalse(model.init_expert_pool(SimpleNamespace(type="npu")))
        self.assertEqual(model.state_dict().keys(), self.weights.keys())
        for name, actual in model.state_dict().items():
            expected = self.weights[name]
            if name.endswith((".W_gate_up", ".W_down")):
                expected = expected[8:]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_routed_heads_match_per_token_reference(self):
        model = load_model(self.config, str(self.root), torch.device("cpu"))
        layer = model.block.layers[0].mlp
        moe = layer.moe_mlp
        x = torch.randn(5, 4, 16, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(7))
        probs, ids = moe._route(x)
        expected = torch.zeros_like(x, dtype=torch.float32)
        for t in range(len(x)):
            for h in range(moe.local_heads):
                for p, e in zip(probs[h, t], ids[h, t]):
                    expert = h * moe.num_experts + int(e)
                    gu = F.linear(x[t, h], moe.W_gate_up[expert])
                    output = F.linear(magi2.swiglu7(gu).bfloat16(), moe.W_down[expert])
                    expected[t, h] += p * output.float()
        with (patch.object(magi2, "dispatch_quant", side_effect=AssertionError),
              patch.object(magi2, "stage_head", side_effect=AssertionError),
              patch.object(magi2, "quantize_rows", side_effect=AssertionError)):
            torch.testing.assert_close(moe._experts(x), expected.bfloat16())
            y = layer(x.flatten(1), SimpleNamespace(sizes=[2, 1, 2]))
            self.assertEqual(y.dtype, torch.bfloat16)
            self.assertTrue(torch.isfinite(y).all())

    def test_bf16_text_mode(self):
        npu = SimpleNamespace(type="npu")
        for ranks in (1, 2, 4, 8):
            with patch.object(parallel, "world_size", return_value=ranks):
                self.assertEqual(pipeline._text_mode("bf16", npu), "stream" if ranks < 4 else "pp_bf16")
                self.assertEqual(pipeline._text_mode("w8a8", npu), "pp_w8a8")
                for mode in ("pp_bf16", "stream", "cpu"):
                    with patch.dict(os.environ, MAGI2_TEXT_MODE=mode):
                        self.assertEqual(pipeline._text_mode("bf16", npu), mode)

    def test_grouped_matmul_handles_empty_experts_and_group_boundaries(self):
        calls = []

        def gmm(xs, weights, *, group_list, split_item, group_type):
            self.assertEqual((split_item, group_type), (3, 0))
            self.assertEqual(xs[0].dtype, torch.bfloat16)
            self.assertEqual(weights[0].dtype, torch.bfloat16)
            ends = group_list.tolist()
            calls.append(ends)
            starts = [0, *ends[:-1]]
            parts = [xs[0][a:b] @ weight for a, b, weight in zip(starts, ends, weights[0], strict=True)]
            return [torch.cat(parts)]

        counts = torch.tensor([2, 0, 0, 0, 1, 3])
        x = torch.randn(6, 16, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(123))
        key = "block.layers.0.mlp.moe_mlp."
        gu, down = (self.weights[key + attr][:6] for attr in ("W_gate_up", "W_down"))
        with (patch.dict("sys.modules", torch_npu=SimpleNamespace(npu_grouped_matmul=gmm)),
              patch.dict(os.environ, MAGI2_GMM_MAX_GROUPS="2")):
            y = magi2._grouped_bf16_ffn(x, counts, gu, down)
        self.assertEqual(calls, [[2, 2], [2, 2], [1, 4], [1, 4]])
        torch.testing.assert_close(y, magi2._bf16_ffn(x, counts, gu, down, grouped=False))

    def test_pipeline_uses_custom_base_and_audio_stats(self):
        stats = self.root / "audio_latent_stats.safetensors"
        stats.touch()
        config = Magi2Config(arch_config=self.config)
        with (patch.dict(os.environ, HOME=str(self.root.parent), MAGI2_BF16_DIR="~/custom",
                         MAGI2_MXFP4_DIR="/unused", MAGI2_TEXT_MODE="stream"),
              patch.object(pipeline, "JointTextEncoder") as encoder):
            pipe = pipeline.Magi2Pipeline(config, torch.device("cpu"), calibration=True)
        self.assertEqual(pipe.quant, "bf16")
        self.assertEqual(pipe.ec.model_path, str(self.root))
        self.assertEqual(pipe.ec.audio_latent_stats_path, str(stats))
        self.assertEqual(encoder.call_args.kwargs["mode"], "stream")
