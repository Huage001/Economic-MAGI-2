"""CPU checks: cd opt && python -m unittest quant.test_w8a8_int8_dynamic_moe"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from inference.model import w8a8_moe as moe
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
