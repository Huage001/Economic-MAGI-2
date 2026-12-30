"""CPU regression tests for cold postprocessing; no NPU or checkpoints."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_sr as sr
import torch


class ColdPost(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.job = Path(temp.name).resolve()
        (self.job / sr.SOURCE).touch()
        env = patch.dict(os.environ, {"SR_FORCE_COLD": "1"}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def cli(self, task, count, *flags):
        argv = ["run_sr.py", task, "--job", str(self.job), "--workers", str(count), *flags]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as stream:
            sr.main()
        return stream.getvalue()

    def test_ten_second_geometry(self):
        for count in (1, 2, 4, 8):
            for w, h in ((448, 256), (896, 512), (1280, 720)):
                for backend, scale in (("ltx", 2), ("wan21", 2), ("wan21", 4)):
                    result = self.cli("plan", count, "--size", f"{w}x{h}", "--backend", backend,
                                      "--scale", str(scale), "--fps", "12.5", "--seconds", "10")
                    geo = json.loads(result)
                    self.assertEqual(geo["output"], [w * scale, h * scale])
                    self.assertEqual(geo["frames"], 125)
                    self.assertEqual(geo["output_frames"], 249 if backend == "ltx" else 125)
                    self.assertEqual(geo["output_fps"], 25 if backend == "ltx" else 12.5)

    @patch.object(sr, "preflight")
    @patch.object(sr, "reserve_card", side_effect=lambda card: nullcontext())
    @patch.object(sr.subprocess, "run", return_value=SimpleNamespace(returncode=0))
    def test_wan_no_ltx_or_magi_files(self, run, reserve, preflight):
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "7,6,5,4,3,2,1,0"
        (self.job / sr.OUTPUT).touch()
        for count in (1, 2, 4, 8):
            for scale in (2, 4):
                reserve.reset_mock()
                self.cli("post", count, "--backend", "wan21", "--scale", str(scale))
                preflight.assert_called_with(("wan21",), None)
                cmd = run.call_args.args[0]
                self.assertIn(f"--nproc_per_node={count}", cmd)
                self.assertEqual(cmd[-4:], [str(sr.BASE / "wan21_cli.py"), str(self.job), "--scale", str(scale)])
                cards = list(range(7, 7 - count, -1))
                self.assertEqual(run.call_args.kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"], ",".join(map(str, cards)))
                self.assertEqual([x.args[0] for x in reserve.call_args_list], sorted(cards))
        (self.job / sr.wan_outputs(2)[0]).touch()
        with self.assertRaises(FileExistsError):
            self.cli("post", 1, "--backend", "wan21")

    @patch.object(sr, "preflight")
    @patch.object(sr, "reserve_card", side_effect=lambda card: nullcontext())
    @patch.object(sr.subprocess, "run", return_value=SimpleNamespace(returncode=0))
    def test_ltx_workers_and_flags(self, run, reserve, preflight):
        (self.job / sr.wan_outputs(2)[0]).touch()
        self.cli("post", 2, "--backend", "ltx")
        self.assertEqual([x.args[0][2] for x in run.call_args_list], ["map", "refine"])
        for count in (2, 4, 8):
            self.cli("map", count)
            self.assertIn(str(sr.BASE / "uni_sp.py"), run.call_args.args[0])
            mapped = self.job / sr.MAPPED
            mapped.touch()
            self.cli("refine", count, "--ltx-steps", "3", "--ltx-noise", "0.75")
            cmd = run.call_args.args[0]
            self.assertIn(str(sr.BASE / "ltx_sp_cli.py"), cmd)
            self.assertIn(f"--nproc_per_node={count}", cmd)
            self.assertEqual(cmd[-4:], ["--ltx-noise", "0.75", "--ltx-steps", "3"])
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["LTX_PARALLEL"], "tp")
            self.assertEqual(env["LTX_TP_ROW"], "reduce")
            self.assertEqual(env["LTX_TP_NORM"], "reduce")
            self.assertEqual(env["LTX_TP_PREFETCH"], "0")
            self.assertEqual(env["LTX_INT8_NZ"], "0")
            mapped.unlink()

    @patch.object(sr, "preflight")
    @patch.object(sr, "reserve_card", side_effect=lambda card: nullcontext())
    @patch.object(sr.subprocess, "run", return_value=SimpleNamespace(returncode=0))
    def test_ltx_explicit_layout(self, run, reserve, preflight):
        (self.job / sr.MAPPED).touch()
        options = dict(LTX_TP_ROW="exchange", LTX_TP_NORM="exchange",
                       LTX_TP_PREFETCH="0", LTX_INT8_NZ="1")
        with patch.dict(os.environ, options):
            self.cli("refine", 2)
        env = run.call_args.kwargs["env"]
        self.assertEqual({key: env[key] for key in options}, options)

    def test_single_and_invalid_visibility(self):
        args = SimpleNamespace(workers=1, npu=None)
        self.assertEqual(sr.worker_cards(args), [7])
        os.environ["MAGI2_DEVICES"] = "5,6"
        self.assertEqual(sr.worker_cards(args), [5])
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "3,4"
        self.assertEqual(sr.worker_cards(args), [3])
        args.npu = 4
        self.assertEqual(sr.worker_cards(args), [4])
        args.workers = 2
        for invalid in ("1", "0,0", "7,8", "0,foo"):
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = invalid
            with self.assertRaises(SystemExit):
                sr.worker_cards(args)

    @patch.object(sr.subprocess, "run")
    def test_a5_checks_physical_card_and_honours_locks(self, run):
        run.return_value = SimpleNamespace(returncode=0, stdout="| No running processes found in NPU 3 |")
        os.environ.update(MAGI2_LOCK_DIR=str(self.job), MAGI2_DEVICE_LOCK_DIRS=str(self.job))
        (self.job / "npu3.lock").touch()
        with sr.reserve_card(3), redirect_stderr(io.StringIO()):
            self.assertEqual(run.call_args.args[0], ["npu-smi", "info"])
            with self.assertRaises(SystemExit) as busy, sr.reserve_card(3):
                self.fail("Acquired a locked card twice")
            self.assertEqual(busy.exception.code, 75)
        for error, text in ((0, "No running processes found in NPU 30"),
                            (0, "No running processes found in NPU 4"),
                            (1, "No running processes found in NPU 3")):
            run.return_value = SimpleNamespace(returncode=error, stdout=text)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as busy, sr.reserve_card(3):
                self.fail("Should fail closed if the selected card is not confirmed idle")
            self.assertEqual(busy.exception.code, 75)

    @patch.object(sr, "preflight")
    @patch.object(sr, "reserve", side_effect=lambda card: nullcontext("npu:0"))
    @patch.object(sr, "run_workers", side_effect=AssertionError("Single LTX worker needs no process group"))
    def test_ltx_single_cold(self, workers, reserve, preflight):
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "4,2"
        with patch.object(sr, "map_video") as map_video:
            self.cli("map", 1)
            map_video.assert_called_once_with(self.job, "npu:0")
        reserve.assert_called_once_with(4)
        (self.job / sr.MAPPED).touch()
        with patch.object(sr, "render", return_value={}) as render:
            self.cli("refine", 1, "--npu", "2", "--ltx-steps", "2")
            render.assert_called_once_with(self.job, "npu:0", sr.CONTEXT, ltx_noise=None, ltx_steps=2)
        reserve.assert_called_with(2)


class LowMemoryLTX(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(107)
        torch.set_num_threads(1)

    def test_sparse_head_chunks(self):
        from ltx_block_sparse import LtxBlockSparseAttention

        # Non-square partial tiles, multiple active tiles and a short last group.
        grid = (7, 9, 11)
        fn = LtxBlockSparseAttention(grid, keep=.45)
        q, k, v = (torch.randn(1, fn.n, 5*128).bfloat16() for _ in range(3))
        with patch.dict(os.environ, LTX_BLOCK_HEAD_CHUNK="0"):
            reference = fn(q, k, v, 5)
        with patch.dict(os.environ, LTX_BLOCK_HEAD_CHUNK="2"):
            torch.testing.assert_close(fn(q, k, v, 5), reference, atol=0, rtol=0)

    def test_cross_attention_keeps_global_keys_and_mask(self):
        import ltx_stage

        q = torch.randn(1, 73, 16)
        k, v = torch.randn(2, 1, 19, 16)
        mask = torch.rand(1, 1, 73, 19) > .4
        observed = []

        def attention(q, k, v, heads, mask):
            observed.append((q.size(1), k.size(1), mask.size(-2)))
            tensors = [x.unflatten(-1, (heads, -1)).transpose(1, 2) for x in (q, k, v)]
            out = torch.nn.functional.scaled_dot_product_attention(*tensors, attn_mask=mask)
            return out.transpose(1, 2).flatten(-2)

        reference = attention(q, k, v, 2, mask)
        observed.clear()
        with patch.dict(os.environ, LTX_ATTN_QUERY_CHUNK="32"), patch.object(
            ltx_stage, "_npu_attention_impl", side_effect=attention
        ):
            actual = ltx_stage._npu_attention(q, k, v, 2, mask)
        self.assertEqual(observed, [(32, 19, 32), (32, 19, 32), (9, 19, 9)])
        torch.testing.assert_close(actual, reference)

    def test_ffn_chunk(self):
        from ltx_stage import enable_eager_compat
        enable_eager_compat()
        from ltx_int8 import _VideoFFN
        from ltx_core.model.transformer.feed_forward import FeedForward

        ff = FeedForward(64, 64)
        x = torch.randn(1, 73, 64)
        expected = ff(x)
        keys = list(ff.state_dict())
        ff.net = _VideoFFN(*ff.net)
        with patch.dict(os.environ, LTX_FFN_CHUNK="32"):
            torch.testing.assert_close(ff(x), expected)
        self.assertEqual(keys, list(ff.state_dict()))


if __name__ == "__main__":
    unittest.main()
