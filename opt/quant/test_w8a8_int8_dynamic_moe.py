"""CPU checks: cd opt && python -m unittest quant.test_w8a8_int8_dynamic_moe"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

from inference.model import expert_pool, teacache, w8a8_moe as moe
from inference.model.w8a8_dense import prepare_dense
from inference.model.w8a8_recipe import quantize_channels
from .w8a8_int8_dynamic_moe import bank_shapes, prepare


class Recipe(unittest.TestCase):
    def test_static_weights_and_dynamic_activations(self):
        x = torch.tensor([[-127.5, 127.5, 3.5], [-255, 255, 5], [0, 0, 0]], dtype=torch.bfloat16)
        original = x.clone()
        q, s = quantize_channels(x)
        self.assertEqual(q.tolist(), [[-128, 127, 4], [-128, 127, 2], [0, 0, 0]])
        self.assertEqual(s.tolist(), [1, 2, torch.finfo(x.dtype).eps])
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(s.dtype, torch.float32)
        tokens, multipliers = moe.quantize_rows(x)
        _, changed = moe.quantize_rows(x * 2)
        self.assertEqual(tokens[2].tolist(), [0, 0, 0])
        torch.testing.assert_close(changed[:2], 2 * multipliers[:2])
        torch.testing.assert_close(multipliers[1], multipliers[0] * 2)
        torch.testing.assert_close(x, original)

    def test_dense_selection_and_mixed_mode(self):
        class GroupedLinear(torch.nn.Module):
            num_modality, in_features, out_features = 2, 3, 1

            def __init__(self, dtype):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([[-127.5, 3, 4], [-255, 6, 8]], dtype=dtype))

        model = torch.nn.Module()
        model.project = GroupedLinear(torch.bfloat16)
        model.gate = GroupedLinear(torch.float32)
        model.router = torch.nn.Linear(3, 5)
        model.head = torch.nn.Linear(3, 2)
        mixed = GroupedLinear(torch.bfloat16)
        with patch.dict(sys.modules, {"inference.model.magi2": SimpleNamespace(GroupedLinear=GroupedLinear)}), \
                patch.dict(os.environ, {"MAGI2_QUANT": "w8a8"}):
            self.assertEqual(prepare_dense(model, vllm_recipe=True), 1)
            self.assertEqual(prepare_dense(model, vllm_recipe=True), 0)
            self.assertEqual(prepare_dense(mixed), 1)
        self.assertEqual(model.project.packed_weight[:, 0, 0].tolist(), [-128, -128])
        self.assertEqual(model.project.output_scale.tolist(), [[1], [2]])
        self.assertEqual(mixed.packed_weight[:, 0, 0].tolist(), [-127, -127])
        for layer in (model.gate, model.router, model.head):
            self.assertFalse(hasattr(layer, "packed_weight"))


class ExpertCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.cache = self.base / "cache"
        self.path = self.base / "weights.safetensors"
        self.shapes = bank_shapes(dict(moe_layers=[2], num_heads=16, num_experts=2,
                                       split_merge_intermediate_size=128, expert_intermediate_size=16))
        generator = torch.Generator().manual_seed(42)
        self.weights = {name: torch.randn(shape, dtype=torch.bfloat16, generator=generator)
                        for name, shape in self.shapes.items()}
        self.index = self.base / "model.safetensors.index.json"
        self.index.write_text(json.dumps({"weight_map": dict.fromkeys(self.weights, self.path.name)}))
        save_file(self.weights, str(self.path))

    def run_cache(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            prepare(self.base, self.cache, self.shapes, **kwargs)

    def test_rank_independent_cache(self):
        self.run_cache()
        self.run_cache(check=True)
        for name, weight in self.weights.items():
            expected = moe.pack_experts(weight, "cpu", cache_dir="")
            with patch.object(moe, "_pack", side_effect=AssertionError("unexpected requantization")):
                self.run_cache()
                for world in (1, 2, 4, 8):
                    for rank, chunk in enumerate(weight.chunk(world)):
                        head = rank * 16 // world
                        packed = moe.pack_experts(chunk, "cpu", source=(self.path, name, head),
                                                  full_bank=(16, 2), cache_dir=self.cache)
                        for got, ref in zip(packed, expected):
                            self.assertTrue(got.is_contiguous())
                            self.assertTrue(torch.equal(got, ref.chunk(world)[rank]))
        self.assertEqual(len(list(self.cache.iterdir())), 2)

    def test_rank_local_resume_and_invalid_cache(self):
        name, weight = next(iter(self.weights.items()))
        with patch.dict(os.environ, {"MAGI2_W8A8_CACHE": str(self.cache)}):
            expected = moe.pack_experts(weight[8:16], "cpu", source=(self.path, name, 4), full_bank=(16, 2))
            with patch.object(moe, "_pack", side_effect=AssertionError("unexpected requantization")):
                got = moe.pack_experts(weight[8:16], "cpu", source=(self.path, name, 4), full_bank=(16, 2))
            torch.testing.assert_close(got.q, expected.q)
        with self.assertRaises(FileNotFoundError):
            self.run_cache(check=True)
        self.run_cache()
        key = moe._cache_key(self.path, name, 0, weight.shape, weight.dtype)
        file = self.cache / f"{key}.safetensors"
        save_file({"q": expected.q, "scale": expected.scale}, str(file), metadata={"key": key})
        with self.assertRaisesRegex(ValueError, "cache layout"):
            self.run_cache(check=True)

    def test_verify_inputs_before_writing(self):
        bad = self.weights.copy()
        name = list(bad)[-1]
        bad[name] = bad[name].float()
        save_file(bad, str(self.path))
        with self.assertRaisesRegex(ValueError, "BF16"):
            self.run_cache()
        self.assertFalse(self.cache.exists())
        self.index.write_text(json.dumps({"weight_map": dict.fromkeys(self.weights, "../x.safetensors")}))
        with self.assertRaisesRegex(ValueError, "invalid BF16 shard"):
            self.run_cache()

    @torch.no_grad()
    def test_checkpoint_and_expert_forward(self):
        # Exercise real MAGI checkpoint binding and CPU FFNs. No accelerator
        # attention or collectives run in this per-rank numerical test.
        env = dict(MAGI2_QUANT="w8a8", MAGI2_W8A8="1", MAGI2_W8A8_DENSE="1",
                   MAGI2_W8A8_CACHE=str(self.cache), MAGI2_DUMMY_WEIGHTS="0")
        with patch.dict(os.environ, env), redirect_stdout(io.StringIO()), torch.random.fork_rng(devices=[]), \
                patch.dict(sys.modules, {"torch_npu": sys.modules.get("torch_npu", SimpleNamespace())}):
            from inference.infra import parallel
            from inference.infra.checkpoint import ModelConfig, Magi2Transformer, load_model

            torch.random.default_generator.manual_seed(42)
            cfg = ModelConfig(
                num_layers=1, hidden_size=64, num_heads_q=8, head_dim=8, num_heads_kv=8,
                video_in_channels=8, audio_in_channels=16, text_in_channels=24,
                intermediate_size=32, mm_layers=[0],
                moe_config=dict(moe_layers=[0], num_heads=16, num_experts=2, top_k=1,
                                split_merge_intermediate_size=128, expert_intermediate_size=16,
                                shared_expert_intermediate_size=16, modality_specific_expert_intermediate_size=16),
            )
            model = Magi2Transformer(cfg).eval()
            for param in model.parameters():
                param.normal_(0, 0.01)
            save_file(model.state_dict(), str(self.path))
            self.index.write_text(json.dumps({"weight_map": dict.fromkeys(model.state_dict(), self.path.name)}))
            prepare(self.base, self.cache, bank_shapes(cfg.moe_config.model_dump()))
            x = torch.randn(3, 16, 8).bfloat16()
            for world in (1, 2, 4, 8):
                outputs = []
                for rank, part in enumerate(x.chunk(world, dim=1)):
                    with patch.object(parallel, "world_size", return_value=world), \
                            patch.object(parallel, "rank", return_value=rank), \
                            patch.object(moe, "_pack", side_effect=AssertionError("cache miss")):
                        loaded = load_model(cfg, str(self.base), torch.device("cpu"))
                    self.assertEqual(loaded._loaded_layer_info["quant_scheme"], "INT8")
                    layer = loaded.block.layers[0]
                    self.assertEqual(layer.attention.linear_qkv.packed_weight.dtype, torch.int8)
                    self.assertEqual(layer.attention.linear_g.weight.dtype, torch.float32)
                    bank = layer.mlp.moe_mlp
                    self.assertEqual(bank.W_down.shape, (32 // world, 8, 16))
                    torch.testing.assert_close(bank.router.weight, model.block.layers[0].mlp.moe_mlp.router.weight)
                    outputs.append(bank._experts(part, *bank._route(part)))
                actual = torch.cat(outputs, dim=1)
                if world == 1:
                    self.assertTrue(torch.isfinite(actual).all())
                    self.assertGreater(actual.abs().sum().item(), 0)
                    expected = actual
                else:
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

            # A short bank must not silently turn into zero-padded experts.
            weights = model.state_dict()
            key = "block.layers.0.mlp.moe_mlp.W_down"
            weights[key] = weights[key][:-1]
            save_file(weights, str(self.base / "truncated.safetensors"))
            mapping = dict.fromkeys(weights, self.path.name)
            mapping[key] = "truncated.safetensors"
            self.index.write_text(json.dumps({"weight_map": mapping}))
            with self.assertRaisesRegex(ValueError, "full source tensor"):
                load_model(cfg, str(self.base), torch.device("cpu"))
            mapping[key] = "missing.safetensors"
            self.index.write_text(json.dumps({"weight_map": mapping}))
            with self.assertRaisesRegex(FileNotFoundError, "BF16 shard"):
                load_model(cfg, str(self.base), torch.device("cpu"))
            self.index.write_text(json.dumps({"weight_map": {"x.comfy_quant": self.path.name}}))
            with self.assertRaisesRegex(ValueError, "original BF16"):
                load_model(cfg, str(self.base), torch.device("cpu"))


class Streaming(unittest.TestCase):
    def test_reserve_and_teacache(self):
        gib = expert_pool.GIB
        large = SimpleNamespace(device=SimpleNamespace(type="npu"), nbytes=2 * gib)
        with patch.dict(os.environ, MAGI2_HBM_RESERVE_GIB="auto", MAGI2_QUANT="w8a8"):
            for world, reserve in ((8, 15.5), (4, 18), (2, 24), (1, 40)):
                local = 16 // world
                self.assertEqual(expert_pool.reserve_gib(local), reserve)
                for prefetch in (True, False):
                    keep, slots = expert_pool.limits(36 * local, gib, 50 * gib, 50, reserve, prefetch, 2)
                    self.assertLessEqual(keep + max(1, slots), 50 - reserve)
                with patch.object(teacache.dist, "is_initialized", return_value=True), \
                        patch.object(teacache.dist, "get_world_size", return_value=world):
                    self.assertEqual(teacache._offload_cache(large), world <= 2)
            # About 42 GiB free after loading the dense model on a single 910B3.
            keep, slots = expert_pool.limits(576, int(0.755 * gib), 42 * gib, 42,
                                             expert_pool.reserve_gib(16), True, 2)
            self.assertEqual((keep, slots), (0, 2))
        with patch.dict(os.environ, MAGI2_HBM_RESERVE_GIB="12.5"):
            self.assertEqual(expert_pool.reserve_gib(16), 12.5)

    def test_staging_fences(self):
        # Host refill must wait for the previous DMA, not for the accelerator
        # to finish computing. The stream itself must wait for the consumer.
        def pair(n):
            return [moe.Weight(torch.full((2, 3), n, dtype=torch.int8), torch.full((3,), float(n)))]

        pool = expert_pool.ExpertPool.__new__(expert_pool.ExpertPool)
        pool.device, pool.stream = torch.device("cpu"), Mock()
        pool.slots, pool._pinned_staging = [pair(0)], [pair(0)]
        pool.items = [(None, None, None, pair(1)), (None, None, None, pair(2))]
        pool._last_dma = {}
        runtime, consumed = Mock(), Mock()
        runtime.stream.side_effect = lambda _: nullcontext()
        runtime.Event.side_effect = [Mock(), Mock()]
        with patch.object(torch, "npu", runtime, create=True):
            first = pool._load(0, None)
            second = pool._load(1, consumed)
        first.synchronize.assert_called_once_with()
        consumed.synchronize.assert_not_called()
        pool.stream.wait_event.assert_called_once_with(consumed)
        self.assertIs(pool._last_dma[0], second)
        torch.testing.assert_close(pool.slots[0], pair(2))


if __name__ == "__main__":
    unittest.main()
