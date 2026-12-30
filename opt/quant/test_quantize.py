"""CPU checks for calibration, head smoothing, and the MXFP4 shard plan."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from quant import collect_calib_amax as collect
from quant import quantize_mxfp4 as convert


class QuantizationTests(unittest.TestCase):
    def test_route_maxima(self):
        rows = torch.tensor([[[-1, 2], [3, 4]], [[-5, 1], [2, -8]]], dtype=torch.bfloat16)
        ids = torch.tensor([[[0, 1], [1, 2]], [[2, 1], [1, 2]]])
        buf = torch.zeros(2, 3, 2)
        collect.update_amax(buf, rows, ids)
        collect.update_amax(buf, rows / 2, ids)
        self.assertEqual(buf.tolist(), [[[1, 2], [5, 2], [5, 1]], [[0, 0], [3, 8], [3, 8]]])

    def test_sampling_and_publication(self):
        class MoE(torch.nn.Module):
            head_start, local_heads, d_head, num_experts = 0, 1, 2, 3

            def _route(self, x):
                return None, torch.tensor([[[0, 1], [1, 2]]])

        moe = MoE()

        class TinyModel(torch.nn.Module):
            block = SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(moe_mlp=moe))])

            def forward(self, x, step):
                return moe._route(x)

        key = "block.layers.0.mlp.moe_mlp.W_gate_up"
        config = {key: [3, 4, 2]}
        model = TinyModel()
        x = torch.tensor([[[1., 3.]], [[-4., 0.]]])
        parallel = SimpleNamespace(is_main=lambda: True, rank=lambda: 0, world_size=lambda: 1,
                                   barrier=lambda: None, broadcast_object=lambda obj: obj)
        with (patch.object(collect, "KEYS", (key,)), patch.object(collect, "BANK_SHAPES", config),
              patch.object(collect, "HEADS", 1), patch.object(collect, "EXPERTS_PER_HEAD", 3),
              patch.object(convert, "BANK_SHAPES", config), patch.object(convert, "EXPERTS_PER_HEAD", 3),
              tempfile.TemporaryDirectory() as tmp):
            with collect.sample_routes(model, 0, 1) as (buffers, hits):
                model(x, step=0)
                model(x * 99, step=1)
                model(x * 2, step=15)
            self.assertEqual(hits[key], 2)
            self.assertNotIn("_route", vars(moe))
            output = Path(tmp) / "calib.safetensors"
            collect.publish(buffers, output, parallel)
            self.assertEqual(load_file(output)[key].tolist(), [[2, 6], [8, 6], [8, 0]])
            save_file({key: torch.full((3, 2), float("nan"))}, str(output))
            with self.assertRaises(ValueError):
                convert.validate_calibration(output)

    def test_smoothing(self):
        w = torch.tensor([[[16., 4., 1.]], [[8., 0., 1.]]])
        a = torch.tensor([[1., 0., 16.], [0., 0., 2.]])
        self.assertEqual(convert.smooth_inverse(w, a, "head025").tolist(), [[2., 1., 0.5]])
        self.assertEqual(convert.smooth_inverse(w, a, "head050").tolist(), [[4., 1., 0.25]])

    def test_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            mapping = {key: "experts.safetensors" for key in convert.BANK_SHAPES}
            mapping["dense"] = "dense.safetensors"
            (src / convert.INDEX).write_text(json.dumps({"weight_map": mapping}))
            shards, dense, manifest = convert.plan(src, "head025")
            self.assertEqual(len(shards), 2)
            self.assertEqual(list(dense), ["dense"])
            names = set()
            for key, bank in manifest["banks"].items():
                self.assertEqual(bank["smooth"], "none" if key.endswith("W_down") else "head025")
                for i, (lo, hi, name) in enumerate(bank["parts"]):
                    self.assertEqual((lo, hi), (256 * i, 256 * (i + 1)))
                    names.add(name)
            self.assertEqual(len(names), 1152)


if __name__ == "__main__":
    unittest.main()
