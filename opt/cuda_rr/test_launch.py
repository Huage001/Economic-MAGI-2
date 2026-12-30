"""Offline launch, sharding and streamed Qwen tests. No GPU or weights required."""

from collections import OrderedDict
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from inference.model.text_encoder import JointTextEncoder
from .check import check, launch_settings
from .streaming import stream_settings


ROOT = Path(__file__).resolve().parents[2]


class Launch(unittest.TestCase):
    def test_shell_and_meta_plan_agree(self):
        for devices, text, reserve in (
            ("5", "stream", "20"),
            ("GPU-12a,GPU-ab4", "stream", "16"),
            ("0,2,5,7", "pp_w8a8", "14"),
            ("0,1,2,3,4,5,6,7", "pp_w8a8", "10.5"),
        ):
            with self.subTest(devices=devices):
                env = dict(PATH=os.environ["PATH"], MAGI2_ASSETS="/test", MAGI2_CKPT_ROOT="/test/ckpt",
                           CUDA_VISIBLE_DEVICES=devices, MAGI2_QUANT="int4")
                settings = subprocess.check_output([
                    "bash", "-ec", 'source opt/int4_env.sh; '
                    'echo "$CUDA_VISIBLE_DEVICES $MAGI2_RR_ENGINE $MAGI2_TEXT_MODE $MAGI2_RR_RESERVE_GIB"',
                ], cwd=ROOT, env=env, text=True)
                self.assertEqual(settings.strip(), f"{devices} cuda_stream {text} {reserve}")
                ws = len(devices.split(","))
                out = io.StringIO()
                with patch.dict(os.environ, env, clear=True), redirect_stdout(out):
                    check(None, plan=True)
                self.assertIn(f"SP{ws} EP{ws} 36 MoE layers", out.getvalue())
                self.assertIn(f"engine=cuda_stream text={text}", out.getvalue())
                self.assertIn(f"({576 // ws} heads)", out.getvalue())
                self.assertIn("smooth=True inv=gate_up+down", out.getvalue())
                self.assertIn(f"local experts={410.5 * (576 // ws) / 1024:.3f} GiB", out.getvalue())
                self.assertIn(f"reserve={reserve} GiB", out.getvalue())

    def test_explicit_settings_and_invalid_layouts(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "MAGI2_DEVICES": "1,5",
                                    "MAGI2_RR_RESERVE_GIB": "19.5", "MAGI2_TEXT_MODE": "cpu"}, clear=True):
            self.assertEqual(launch_settings(), (2, "cuda_stream", "cpu"))
            self.assertEqual(stream_settings(2), (19.5, 2, 4, True))
        for override in ({"MAGI2_RR_ENGINE": "w4a16"}, {"MAGI2_TEXT_MODE": "invalid"}):
            with patch.dict(os.environ, {"MAGI2_DEVICES": "0", **override}, clear=True):
                with self.assertRaises(ValueError):
                    launch_settings()

    def test_staging_limits(self):
        for override in ({"MAGI2_RR_RESERVE_GIB": "nan"}, {"MAGI2_RR_RESERVE_GIB": "-1"},
                         {"MAGI2_RR_PREFETCH": "5"}, {"MAGI2_RR_LOAD_THREADS": "0"},
                         {"MAGI2_RR_PIN": "false"}):
            with patch.dict(os.environ, override, clear=True):
                with self.assertRaises(ValueError):
                    stream_settings(4)
        with patch.dict(os.environ, {"MAGI2_RR_PIN": "0"}, clear=True):
            self.assertEqual(stream_settings(8), (10.5, 2, 2, False))

    def test_invalid_visible_ids(self):
        for ids in ("0,1,2", "1,1", "0,", "", "-1", "GPU-abc,GPU-abc"):
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ids}, clear=True):
                with self.assertRaises(ValueError):
                    launch_settings()


class StreamedQwen(unittest.TestCase):
    def test_pipeline_parallel_text_only(self):
        from inference.model.text_encoder import DistributedPPTextEncoder
        enc = object.__new__(DistributedPPTextEncoder)
        enc.processor = None
        enc.embed_tokens = torch.nn.Embedding(8, 4)
        enc.device = torch.device("cpu")
        enc._compute_3d_pos = Mock(return_value=None)
        inputs = {"input_ids": torch.tensor([[1, 3, 2]]), "attention_mask": torch.ones(1, 3)}
        with patch.object(JointTextEncoder, "_inputs", return_value=(inputs, 1)):
            _, positions, mask, start = enc._build_inputs_rank0("fox", [])
        self.assertIsNone(enc._compute_3d_pos.call_args.kwargs["mm_token_type_ids"])
        self.assertTrue(torch.equal(positions, torch.arange(3).expand(3, 1, 3)))
        self.assertEqual((mask.shape, start), ((1, 3), 1))

    def test_text_positions_are_independent_of_previous_visual_input(self):
        enc = object.__new__(JointTextEncoder)
        enc.model = SimpleNamespace(
            get_input_embeddings=lambda: torch.nn.Embedding(8, 4),
            compute_3d_position_ids=Mock(return_value=None),
            rope_deltas=torch.tensor([[-9]]),
        )
        ids = torch.tensor([[1, 4, 5]])
        _, positions = enc._embed({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
        self.assertTrue(torch.equal(positions, torch.tensor([[0, 1, 2]])))

    @torch.inference_mode()
    def test_cache_is_bounded_and_sensitive_to_reference_changes(self):
        enc = object.__new__(JointTextEncoder)
        enc.device, enc.cache_max, enc._cache = torch.device("cpu"), 1, OrderedDict()
        enc._inputs = Mock(return_value=({"attention_mask": torch.ones(1, 2)}, 1))
        enc._embed = Mock(return_value=(None, None))
        enc.model = Mock(return_value=SimpleNamespace(hidden_states=[torch.ones(1, 2, 8), None, None]))
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "reference.png"
            ref.write_bytes(b"a")
            groups = [{"image_path": str(ref)}]
            first = enc.encode("fox", groups)
            first.zero_()
            self.assertTrue(enc.encode("fox", groups).eq(1).all())
            self.assertEqual(enc.model.call_count, 1)
            ref.write_bytes(b"ab")
            enc.encode("fox", groups)
            self.assertEqual(enc.model.call_count, 2)
            enc.encode("wood", groups)
            self.assertEqual(len(enc._cache), 1)
            enc.encode("fox", groups)
            self.assertEqual(enc.model.call_count, 4)
            enc.cache_max = 0
            enc.encode("fox", groups)
            self.assertEqual(enc.model.call_count, 5)


if __name__ == "__main__":
    unittest.main()
