"""CPU regression tests for cold postprocessing; no GPU or checkpoints."""
from contextlib import nullcontext, redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_sr as sr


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
        os.environ["CUDA_VISIBLE_DEVICES"] = "7,6,5,4,3,2,1,0"
        (self.job / sr.OUTPUT).touch()
        for count in (1, 2, 4, 8):
            for scale in (2, 4):
                reserve.reset_mock()
                self.cli("post", count, "--backend", "wan21", "--scale", str(scale))
                preflight.assert_called_with(("wan21",), None)
                cmd = run.call_args.args[0]
                self.assertIn(f"--nproc_per_node={count}", cmd)
                self.assertEqual(cmd[-4:], [str(sr.BASE / "wan21_cli.py"), str(self.job), "--scale", str(scale)])
                cards = list(map(str, range(7, 7 - count, -1)))
                self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], ",".join(map(str, cards)))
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
            self.assertEqual(env["LTX_TP_ROW"], "exchange")
            self.assertEqual(env["LTX_TP_NORM"], "exchange")
            self.assertEqual(env["LTX_TP_PREFETCH"], "1")
            mapped.unlink()

    def test_single_and_invalid_visibility(self):
        args = SimpleNamespace(workers=1, gpu=None)
        self.assertEqual(sr.worker_cards(args), ["0"])
        os.environ["MAGI2_DEVICES"] = "5,6"
        self.assertEqual(sr.worker_cards(args), ["5"])
        os.environ["CUDA_VISIBLE_DEVICES"] = "3,4"
        self.assertEqual(sr.worker_cards(args), ["3"])
        args.gpu = "4"
        self.assertEqual(sr.worker_cards(args), ["4"])
        args.workers = 2
        for invalid in ("1", "0,0", "-1", ""):
            os.environ["CUDA_VISIBLE_DEVICES"] = invalid
            with self.assertRaises(SystemExit):
                sr.worker_cards(args)


if __name__ == "__main__":
    unittest.main()
