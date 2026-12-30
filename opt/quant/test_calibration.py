"""CPU tests using the real W8A8 MAGI dispatch and SwiGLU, without checkpoints."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from inference.common.magi2_config import MoEConfig, load_config
from inference.model.magi2 import MultiHeadMoE, TEXT
from quant.collect_calib_amax import (
    CALIB_PROMPTS, ROOT, SAMPLE_STEPS, SCHEMA, Collector, configure, merge, save_rank,
)


class TinyTransformer(torch.nn.Module):
    """Supply known router IDs to the unmodified head execution for an independent oracle."""

    def __init__(self):
        super().__init__()
        self.moe = m = MultiHeadMoE(6, MoEConfig(num_experts=3, top_k=2, num_heads=2,
                                                  expert_intermediate_size=4))
        m.chunk = 2
        for name, shape in (("W_gate_up", (6, 8, 3)), ("W_down", (6, 3, 4))):
            w = (torch.arange(torch.tensor(shape).prod()).view(shape) % 7 - 2).to(torch.int8)
            setattr(m, name, torch.nn.Parameter(w, requires_grad=False))
            m.register_buffer(name + "_scale", torch.full(shape[:2], .125))

    def forward(self, x, ids, probs, modality, time, valid, *, step, tea=None, skip=False):
        return x if skip else self.moe._experts(x, probs, ids)


class Observations(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"MAGI2_QUANT": "nvfp4", "MAGI2_RR_ENGINE": "wrong",
                                      "MAGI2_TEACACHE_THRESHOLD": "100", "MAGI2_PREFETCH": "0"})
        env.start()
        self.addCleanup(env.stop)
        configure()
        self.model = TinyTransformer()
        self.collector = Collector(self.model, [0, 2], "cpu")
        # Fourth token is padding, routed to an otherwise untouched expert.
        self.x = torch.tensor([[[1, 2, -1], [-2, 1, 3]], [[2, -1, -3], [3, 5, -1]],
                               [[1, 0, 2], [4, -1, 3]], [[100, 150, 100], [450, 400, -300]]],
                              dtype=torch.bfloat16)
        self.ids = torch.tensor([[[1, 0], [0, 1], [1, 0], [2, 0]], [[2, 0], [1, 2], [2, 0], [0, 2]]])
        self.args = (self.ids, torch.full((2, 4, 2), .5), torch.tensor([0, 1, TEXT, TEXT]), None, 3)

    def test_real_projection_inputs(self):
        self.assertEqual(os.environ["MAGI2_QUANT"], "w8a8")
        self.assertNotIn("MAGI2_RR_ENGINE", os.environ)
        self.assertEqual(os.environ["MAGI2_PREFETCH"], "1")
        self.assertEqual(os.environ["MAGI2_TEACACHE_THRESHOLD"], "0")
        baseline = self.model(self.x, *self.args, step=0)
        with self.collector.prompt():
            actual = self.model(self.x, *self.args, step=0)
            self.model(99*self.x, *self.args, step=1)
            self.model(-2*self.x, *self.args, step=2)
        self.assertTrue(torch.equal(actual, baseline))
        self.assertFalse(hasattr(self.model.moe, "_calibrate_w8a8"))
        expected_gu, expected_dn = torch.zeros(6, 3), torch.zeros(6, 4)
        # Per-token, per-expert W8A8 reference independent of the group sort.
        for x in (self.x, -2*self.x):
            for head in range(2):
                for token in range(3):
                    row = x[token, head].float()
                    sx = row.abs().max()/127
                    q = (row/sx).round()
                    for expert in self.ids[head, token].tolist():
                        e = 3*head + expert
                        weights = self.model.moe.W_gate_up[e].float()
                        gate, up = ((weights @ q) * sx * .125).bfloat16().float().chunk(2)
                        g = gate.clamp(max=7)
                        hidden = (g * torch.sigmoid(1.702*g) * (1+up.clamp(-7, 7))).bfloat16()
                        expected_gu[e] = torch.maximum(expected_gu[e], row.abs())
                        expected_dn[e] = torch.maximum(expected_dn[e], hidden.float().abs())
        self.assertTrue(torch.equal(self.collector.tensors["moe.W_gate_up"], expected_gu))
        self.assertTrue(torch.equal(self.collector.tensors["moe.W_down"], expected_dn))
        self.assertEqual(expected_dn[2].count_nonzero(), 0)
        self.assertGreater(expected_dn[3:].count_nonzero(), 0)

    def test_missing_and_cached_steps_abort(self):
        for kwargs, message in (({}, "Missing calibration steps"), ({"skip": True}, "Incomplete"),
                                ({"tea": SimpleNamespace(enabled=True)}, "TeaCache")):
            with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                with self.collector.prompt():
                    self.model(self.x, *self.args, step=0, **kwargs)
            self.assertFalse(hasattr(self.model.moe, "_calibrate_w8a8"))
            self.assertFalse(self.model._forward_pre_hooks)

    def test_real_sampler_with_text_only_pipeline(self):
        from inference.pipeline import pipeline

        class Denoiser(TinyTransformer):
            def forward(self, x, *args, **kwargs):
                y = self.moe(x[:, :6].bfloat16())
                return torch.nn.functional.pad(y.float(), (0, 58))

        model = Denoiser()
        model.moe.chunk = 0
        torch.nn.init.zeros_(model.moe.router.weight)
        config = load_config(ROOT / "opt/configs/magi2.json")
        with (patch.object(pipeline, "load_model", return_value=model),
              patch("inference.model.text_encoder.DistributedPPTextEncoder") as text,
              patch.object(pipeline, "AudioVAE") as audio,
              patch.object(pipeline, "get_turbo_vaed") as video, redirect_stdout(io.StringIO())):
            text.return_value.encode_distributed.return_value = torch.ones(2, 8)
            pipe = pipeline.Magi2Pipeline(config, torch.device("cuda"), calibration=True)
            pipe.device = torch.device("cpu")
            collector = Collector(model, SAMPLE_STEPS, pipe.device)
            for _, prompt, seed in CALIB_PROMPTS:
                req = pipeline.Request(prompt, seed=seed, resolution="16x16", seconds=.08, fps=12.5,
                                       enhance_prompt=False)
                with collector.prompt():
                    self.assertIsNone(pipe.generate(req))
                self.assertEqual(collector.seen, set(SAMPLE_STEPS))
            self.assertEqual(text.return_value.encode_distributed.call_count, len(CALIB_PROMPTS))
            self.assertTrue(all(t.max() > 0 for t in collector.tensors.values()))
            audio.assert_not_called()
            video.assert_not_called()


class Merge(unittest.TestCase):
    def test_72_tensors_in_rank_order(self):
        self.assertEqual(len(SCHEMA), 72)
        self.assertEqual(SCHEMA["block.layers.2.mlp.moe_mlp.W_gate_up"], (4096, 512))
        self.assertEqual(SCHEMA["block.layers.37.mlp.moe_mlp.W_down"], (4096, 2048))
        schema = {key: (4, width//512) for key, (_, width) in SCHEMA.items()}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output = root / "amax.safetensors"
            for rank in (1, 0):
                tensors = {key: torch.full((2, dim), rank+1.) for key, (_, dim) in schema.items()}
                save_rank(tensors, root, rank, 2)
            merge(root, 2, output, {}, schema)
            final = load_file(str(output))
            self.assertEqual(final.keys(), SCHEMA.keys())
            for tensor in final.values():
                self.assertEqual(tensor.dtype, torch.float32)
                self.assertEqual(tensor[:, 0].tolist(), [1, 1, 2, 2])

    def test_invalid_shard_preserves_destination(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output = root / "amax.safetensors"
            output.write_bytes(b"earlier calibration")
            schema = {"x.W_down": (4, 3)}
            save_rank({"x.W_down": torch.ones(2, 3)}, root, 0, 2)
            for bad in (torch.ones(3, 2), torch.full((2, 3), float("nan")), torch.full((2, 3), -1.)):
                save_rank({"x.W_down": bad}, root, 1, 2)
                with self.assertRaises(ValueError):
                    merge(root, 2, output, {}, schema)
                self.assertEqual(output.read_bytes(), b"earlier calibration")


if __name__ == "__main__":
    unittest.main()
