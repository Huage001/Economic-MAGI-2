"""Exercise the shared launcher without devices, a server or a network."""
import contextlib
import io
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import example


class ExampleTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        sockets = patch.object(example.socket, "socket")
        sockets.start().return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 8088)
        self.addCleanup(sockets.stop)

    def test_defaults(self):
        req, plan, controls, dry, resident, workers = example.prepare(["--dry-run"])
        self.assertTrue(dry and resident and req["teacache"])
        self.assertEqual((req["seconds"], req["fps"], req["seed"]), (10, 12.5, 42))
        self.assertEqual((plan["size"], plan["frames"]), ([896, 512], 125))
        self.assertEqual((plan["output"], plan["output_frames"], plan["output_fps"]), ([1792, 1024], 249, 25))
        self.assertEqual(plan["ltx_sigmas"], [0.725, 0.421875, 0.0])
        self.assertEqual(controls, {})
        a5 = (example.ROOT / "opt/a5_env.sh").is_file()
        self.assertEqual((req["quant"], workers), ("mxfp4", 4) if a5 else ("int4", 8))
        if (example.ROOT / "opt/cuda_rr").is_dir():
            self.assertEqual(os.environ["MAGI2_RR_ACT_BITS"], "4")

    def test_example_prompt(self):
        request = example.prepare(["--dry-run"])[0]
        self.assertIn("jellyfish", request["prompt"])
        custom = "Waves breaking on the shore."
        request = example.prepare(["--dry-run", "--prompt", custom])[0]
        self.assertEqual(request["prompt"], custom)

    def test_early_wan(self):
        req, plan, _, _, resident, workers = example.prepare([
            "--devices", "1,3", "--quant", "int8", "--source", "local",
            "--sr-backend", "wan21", "--sr-scale", "4", "--sr-start", "75%",
            "--resolution", "256p", "--fps", "25", "--no-teacache", "--no-sparse"])
        self.assertEqual((workers, resident), (2, False))
        self.assertEqual((plan["base_steps"], plan["output"], plan["output_fps"]), (12, [1792, 1024], 25))
        self.assertEqual(req["quant"], "w8a8")
        self.assertFalse(req["teacache"] or req["sparse_attention"])
        self.assertEqual(os.environ["MAGI2_QUANT_SOURCE"], "local")

    def test_export_only(self):
        req, plan, _, _, resident, _ = example.prepare(["--export-latent", "--sr-start", "0.75"])
        self.assertTrue(req["enable_sr"] and plan["export_latent"])
        self.assertFalse(resident)
        self.assertIsNone(plan["sr_backend"])

    def test_supported_precisions(self):
        for mode in example.supported():
            with self.subTest(mode=mode), patch.dict(os.environ, {}, clear=True):
                req, plan, _, dry, _, _ = example.prepare(["--quant", mode, "--dry-run"])
                self.assertTrue(dry)
                self.assertEqual(req["quant"], "w8a8" if mode == "int8" else mode)
                self.assertEqual(plan["ltx_steps"], 2)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            example.prepare(["--quant", "int8", "--source", "download"])

    def test_bf16_service_and_shell(self):
        for n in (1, 2, 4, 8):
            ids = ",".join(map(str, range(n)))
            with self.subTest(n=n), patch.dict(os.environ, {}, clear=True):
                req, plan, _, _, resident, workers = example.prepare([
                    "--devices", ids, "--quant", "bf16", "--source", "local", "--dry-run"])
                self.assertEqual((req["quant"], workers, plan["sr_backend"]), ("bf16", n, "ltx"))
                self.assertEqual(os.environ["MAGI2_QUANT"], "bf16")
                self.assertEqual(resident, n == 8 or (example.ROOT / "opt/a5_env.sh").is_file())
                shell = """source opt/bf16_env.sh
                    echo "$MAGI2_TEXT_MODE $MAGI2_W8A8 $MAGI2_W8A8_DENSE $MAGI2_KV_COMM_INT8 $MAGI2_PREFETCH"
                    test -z "${MAGI2_W8A8_CACHE:-}"
                """
                env = dict(os.environ, NPROC=str(n), MAGI2_TEXT_MODE="pp_w8a8", MAGI2_W8A8="1",
                           MAGI2_W8A8_DENSE="1", MAGI2_KV_COMM_INT8="1", MAGI2_W8A8_CACHE="stale")
                result = subprocess.check_output(["bash", "-ec", shell], cwd=example.ROOT, env=env, text=True)
                self.assertEqual(result.split(), ["pp_bf16" if n >= 4 else "stream", "0", "0", "0", "0"])
        for mode in ("quantize", "download"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                example.prepare(["--quant", "bf16", "--source", mode])

    def test_devices(self):
        for ids in ("0,0", "0,1,2", "0,", "-1"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                example.prepare(["--devices", ids])

    def test_release_before_cold_sr(self):
        os.environ["MAGI2_RESIDENT_SR"] = "0"
        os.environ["MAGI2_SR_SOURCE"] = "local"
        req, plan, controls, _, resident, n = example.prepare(["--devices", "0,1", "--ltx-steps", "1"])
        calls = []
        def shell(cmd, **kwargs):
            calls.append(cmd[-1])
            if cmd[-1] == "start":
                example.PID.write_text("100")
        def post(*args, **kwargs):
            self.assertEqual(calls, ["--check", "start", "stop"])
            self.assertEqual(kwargs, {"workers": 2, "ltx_steps": 1})
            return "test.mp4", {}
        with TemporaryDirectory() as d, patch.object(example, "PID", Path(d)/"pid"), \
                patch.object(example, "alive", return_value=True), \
                patch.object(example.subprocess, "run", side_effect=shell), \
                patch.object(example.generate, "request", return_value={"world_size": 2}), \
                patch.object(example.generate, "generate", return_value={"generation": {}}) as gen, \
                patch.object(example.generate, "postprocess", side_effect=post), contextlib.redirect_stdout(io.StringIO()):
            result = example.once(req, plan, controls, resident, n)
            gen.assert_called_once_with(req, None, 2)
            self.assertEqual(result["output_path"], "test.mp4")

    def test_resident_wan_prepares_both_and_stops_on_error(self):
        os.environ["MAGI2_RESIDENT_SR"] = "1"
        req, plan, controls, _, resident, n = example.prepare(["--sr-backend", "wan21", "--devices", "0,1,2,3,4,5,6,7"])
        calls = []
        def shell(cmd, **kwargs):
            calls.append(cmd[-1])
            if cmd[-1] == "start":
                example.PID.write_text("100")
        with TemporaryDirectory() as d, patch.object(example, "PID", Path(d)/"pid"), \
                patch.object(example, "alive", return_value=True), \
                patch.object(example.subprocess, "run", side_effect=shell), \
                patch.object(example.generate, "request", return_value={"world_size": 4}), \
                self.assertRaisesRegex(RuntimeError, "ranks"):
            example.once(req, plan, controls, resident, n)
        self.assertEqual(calls, ["all", "start", "stop"])


if __name__ == "__main__":
    unittest.main()
