"""Small CPU checkpoint, layout and numerical tests. No original weights required."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from . import nvfp4 as fp
from . import quantize_magi2_4bit as convert


class Reference(unittest.TestCase):
    def test_nibbles_rounding_and_scale(self):
        x = torch.tensor([0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, -6.])
        x = torch.stack([x, -x]).unsqueeze(0)
        q, scale, gain = fp.quantize_fp4(x)
        self.assertEqual(q[0, 0].tolist(), [0x00, 0x21, 0x22, 0x43, 0x44, 0x65, 0x66, 0xf7])
        self.assertTrue(torch.equal(q[0, 1], q[0, 0] ^ 0x88))
        self.assertEqual(scale.tolist(), [[[126], [126]]])  # 448 as E4M3FN
        torch.testing.assert_close(gain, torch.tensor([1 / 448]))
        expected = torch.tensor([0, 0, .5, 1, 1, 1, 1.5, 2, 2, 2, 3, 4, 4, 4, 6, -6.])
        torch.testing.assert_close(fp.dequantize_fp4(q, scale, gain), torch.stack([expected, -expected])[None])

    def test_groups_and_zero_experts(self):
        x = torch.zeros(3, 2, 32)
        x[1, :, :16] = 3
        x[1, 0, 16:] = -6
        x[2] = x[1] * 8
        q, scale, gain = fp.quantize_fp4(x)
        self.assertEqual(gain.tolist()[0], 0)
        self.assertFalse(q[0].any() or scale[0].any())
        self.assertTrue(torch.equal(q[1], q[2]))
        self.assertEqual(scale[1].view(torch.float8_e4m3fn).float().tolist(), [[224, 448], [224, 0]])
        self.assertEqual(gain[2], 8 * gain[1])
        torch.testing.assert_close(fp.dequantize_fp4(q, scale, gain), x)
        with self.assertRaises(ValueError):
            fp.quantize_fp4(torch.ones(3, 2, 31))
        with self.assertRaises(ValueError):
            fp.dequantize_fp4(q, scale, gain[:, None])

    def test_hadamard_order_and_norm(self):
        h = fp.rotate_h32(torch.eye(32))
        expected = torch.tensor([[(-1.) ** ((i & j).bit_count()) for i in range(32)] for j in range(32)])
        torch.testing.assert_close(h, expected / 32**.5)
        x = torch.randn(2, 64, 3).transpose(1, 2)
        torch.testing.assert_close(fp.rotate_h32(fp.rotate_h32(x)), x)
        with self.assertRaises(ValueError):
            fp.rotate_h32(torch.randn(1, 48))

    def test_smooth_modes_and_chunk_invariance(self):
        w = torch.rand(256, 2, 32).bfloat16()
        w[0, 0, 0] = 16
        a = torch.rand(256, 32)
        a[:, 0] = 1
        a[:, 1] = 0
        a[9, 2] = 0
        for mode in convert.MODES:
            with self.subTest(mode=mode):
                part = convert.quantize_head(w, a, mode, "cpu", 39)
                full = convert.quantize_head(w, a, mode, "cpu", 256)
                self.assertTrue(all(torch.equal(part[k], full[k]) for k in full))
                if mode == "none":
                    self.assertNotIn("inv", part)
                else:
                    inv = part["inv"]
                    self.assertEqual(inv.dtype, torch.bfloat16)
                    self.assertEqual(inv.shape, (1 if mode.startswith("head") else 256, 32))
                    self.assertEqual(inv[0, 0], 2 if mode.endswith("025") else 4)
                    self.assertTrue((inv[:, 1] == 1).all())
                    if mode.startswith("expert"):
                        self.assertEqual(inv[9, 2], 1)


class Checkpoint(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, WORLD_SIZE="1", RANK="0")
        env.start()
        self.addCleanup(env.stop)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        src = Path(temp.name)
        self.dest = src / "converted"
        self.calib = src / "calib.safetensors"
        self.gu = "block.layers.3.mlp.moe_mlp.W_gate_up"
        self.dn = "block.layers.3.mlp.moe_mlp.W_down"
        self.dense = torch.randn(32).bfloat16()
        self.audio = torch.rand(3)
        save_file({"mean": self.audio}, src / convert.AUDIO)
        save_file({self.gu: torch.rand(512, 64, 32).bfloat16(), "norm": self.dense}, src / "gu.safetensors")
        save_file({self.dn: torch.rand(512, 32, 32).bfloat16()}, src / "dn.safetensors")
        save_file({self.gu: torch.rand(512, 32)}, self.calib)
        (src / convert.INDEX).write_text(json.dumps({"weight_map": {
            self.gu: "gu.safetensors", "norm": "gu.safetensors", self.dn: "dn.safetensors",
        }}))
        self.argv = ["--source", str(src), "--dest", str(self.dest), "--device", "cpu"]

    @patch.dict(os.environ, MAGI2_NVFP4_BACKEND="reference")
    def test_checkpoint_to_routed_output(self):
        from types import SimpleNamespace
        from cuda_rr import nvfp4 as nv
        from inference.model.cuda_fusions import swiglu7
        convert.convert(convert.parse_args(self.argv + ["--calib", str(self.calib)]))
        m = SimpleNamespace(num_experts=256, d_head=32, d_expert=32, num_heads=2)
        desc = nv.manifest(self.dest)
        head = nv.read_head(self.dest, desc, self.gu.rsplit(".", 1)[0], m, 1, torch.bfloat16)
        gu, dn, _ = head.unpack_views(head.slab)
        x = (torch.randn(4, 32) / 10).bfloat16()
        probs = torch.tensor([[.5, .5], [.2, .8], [0., 1.], [.25, .75]])
        ids = torch.tensor([[255, 0], [2, 0], [2, 255], [255, 2]])
        out = nv.run_chunk(x, probs, ids, gu, dn, 256, torch.bfloat16, torch.bfloat16)

        def decode(key):
            buf = load_file(self.dest / desc["banks"][key]["parts"][1][-1])
            return fp.dequantize_fp4(buf["q"], buf["scale"], buf["global_scale"]), buf.get("inv")

        def act(a):
            return fp.dequantize_fp4(*fp.quantize_fp4(fp.rotate_h32(a)[None]))[0]

        # Slow token order, without the inference loader or expert grouping.
        gate, inv = decode(self.gu)
        down, _ = decode(self.dn)
        expected = torch.zeros_like(x, dtype=torch.float32)
        for i, choices in enumerate(ids.tolist()):
            for j, e in enumerate(choices):
                g = (act(x[i:i+1]*inv) @ gate[e].T).bfloat16()
                h = swiglu7(g).bfloat16()
                value = (act(h) @ down[e].T).bfloat16()
                expected[i] += value[0].float() * probs[i, j]
        self.assertTrue(out.isfinite().all() and out.abs().max() > 0)
        torch.testing.assert_close(out, expected.bfloat16(), rtol=.01, atol=.001)

    def test_complete_resume_and_reject_mixed_recipe(self):
        args = convert.parse_args(self.argv + ["--calib", str(self.calib), "--chunk-experts", "23"])
        convert.convert(args)
        doc = json.loads((self.dest / fp.MANIFEST).read_text())
        self.assertEqual((doc["format"], doc["hadamard"], doc["block_size"]), (fp.FORMAT, 32, 16))
        self.assertEqual((doc["smooth_gu"], doc["smooth_dn"]), ("head025", "none"))
        for key in (self.gu, self.dn):
            bank = doc["banks"][key]
            self.assertEqual([(a,b) for a,b,_ in bank["parts"]], [(0,256), (256,512)])
            for _, _, name in bank["parts"]:
                part = load_file(self.dest / name)
                self.assertEqual(part["q"].shape, (256, bank["shape"][1], 16))
                self.assertEqual(part["global_scale"].shape, (256,))
                self.assertEqual(part["scale"].dtype, torch.uint8)
                self.assertEqual("inv" in part, key == self.gu)
        dense = json.loads((self.dest / convert.INDEX).read_text())["weight_map"]
        self.assertEqual(set(dense), {"norm"})
        self.assertTrue(torch.equal(load_file(self.dest / dense["norm"])["norm"], self.dense))
        self.assertTrue(torch.equal(load_file(self.dest / convert.AUDIO)["mean"], self.audio))
        target = self.dest / doc["banks"][self.gu]["parts"][1][2]
        # Snapshot the tensors before corrupting the file backing their memory map.
        saved = {k: t.clone() for k, t in load_file(target).items()}
        # Keep the original header, corrupt one payload byte and simulate an interrupted final commit.
        with target.open("r+b") as f:
            f.seek(-1, 2)
            byte = f.read(1)[0]
            f.seek(-1, 2)
            f.write(bytes([byte ^ 1]))
        (self.dest / fp.MANIFEST).unlink()
        args.chunk_experts = 64
        with patch.object(convert, "quantize_head", wraps=convert.quantize_head) as call:
            convert.convert(args)
            self.assertEqual(call.call_count, 1)
        repaired = load_file(target)
        self.assertTrue(all(torch.equal(saved[k], repaired[k]) for k in saved))
        args.smooth_gu = "expert050"
        with self.assertRaisesRegex(ValueError, "settings changed"):
            convert.convert(args)
        args.smooth_gu = "head025"
        save_file({self.gu: torch.ones(512, 32)}, self.calib)
        with self.assertRaisesRegex(ValueError, "settings changed"):
            convert.convert(args)
        self.assertTrue((self.dest / fp.MANIFEST).exists())

    def test_explicit_no_calibration_and_bad_calibration(self):
        with self.assertRaisesRegex(ValueError, "requires --calib"):
            convert.convert(convert.parse_args(self.argv))
        with self.assertRaisesRegex(ValueError, "Missing calibration"):
            convert.convert(convert.parse_args(self.argv + ["--calib", str(self.calib), "--smooth-dn", "head050"]))
        self.assertFalse((self.dest / fp.MANIFEST).exists())
        convert.convert(convert.parse_args(self.argv + ["--smooth-gu", "none"]))
        for path in self.dest.glob("experts-*.safetensors"):
            self.assertNotIn("inv", load_file(path))


if __name__ == "__main__":
    unittest.main()
