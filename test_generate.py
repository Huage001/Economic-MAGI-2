"""Offline CLI tests. Run with python3 -BS -m unittest -v test_generate."""

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import generate
else:
    import generate


def response(data, status=200):
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    return Mock(status=status, reason="bad response", read=Mock(return_value=body))


class GenerateTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, MAGI2_API_PORT="8088")
        env.start()
        os.environ.pop("MAGI2_QUANT", None)
        self.addCleanup(env.stop)
        # No test may open a network connection or launch the shell.
        connection = patch.object(generate, "HTTPConnection")
        shell = patch.object(generate.subprocess, "run")
        self.connection = connection.start()
        self.run = shell.start()
        self.addCleanup(connection.stop)
        self.addCleanup(shell.stop)
        self.client = self.connection.return_value
        self.job = Path("/local/output/with spaces/ab123")
        self.health = {"chain_version": 1, "status": "ok"}
        self.reply = dict(status="completed", job_id=self.job.name, job_dir=str(self.job),
                          output_path=str(self.job / "sample_000.mp4"))
        self.args = ["--prompt", "  秋林里的赤狐。  "]

    def invoke(self, *extra, rc=0):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = generate.main(self.args + list(extra))
        self.assertEqual(code, rc, err.getvalue())
        if rc:
            self.assertEqual(out.getvalue(), "")
            self.assertTrue(err.getvalue())
            return err.getvalue()
        return json.loads(out.getvalue())

    def offline(self, *args):
        data = self.invoke(*args, "--dry-run")
        self.connection.assert_not_called()
        self.run.assert_not_called()
        return data["request"], data["expected"]

    def queue(self, *responses):
        self.client.getresponse.side_effect = list(responses)

    def test_int8_alias_and_custom_port(self):
        self.queue(response({**self.health, "quant": "w8a8"}), response(self.reply))
        with patch.dict(os.environ, MAGI2_API_PORT="18792"):
            self.invoke("--quant", "int8")
        self.assertEqual(self.connection.call_args.args, ("127.0.0.1", 18792))
        self.assertEqual(json.loads(self.client.request.call_args.args[2])["quant"], "w8a8")

    def test_int4_requires_exact_service(self):
        for metadata in ({}, {"quant": "w8a8"}):
            self.client.reset_mock()
            self.queue(response({**self.health, **metadata}))
            self.assertIn("Requested int4", self.invoke("--quant", "int4", rc=1))
            self.assertEqual(self.client.request.call_count, 1)
            self.run.assert_not_called()

    def test_quant_forwarded(self):
        for mode in ("bf16", "int4", "w8a8", "nvfp4"):
            self.queue(response({**self.health, "quant": mode}), response(self.reply))
            self.invoke("--quant", mode)
            self.assertEqual(json.loads(self.client.request.call_args.args[2])["quant"], mode)

    def test_nvfp4_both_sr_paths(self):
        for backend in ("ltx", "wan21"):
            payload, plan = self.offline("--quant", "nvfp4", "--sr-backend", backend, "--sr-start", "75%")
            self.assertEqual(payload["quant"], "nvfp4")
            self.assertEqual(plan["base_steps"], 12)
            self.assertEqual(plan["output"], [1792, 1024])

    def test_int4_wan21_preview(self):
        payload, plan = self.offline("--quant", "int4", "--sr-backend", "wan21",
                                     "--sr-scale", "4", "--sr-start", "75%")
        self.assertEqual(payload["quant"], "int4")
        self.assertEqual(plan["base_steps"], 12)
        self.assertEqual(plan["output"], [3584, 2048])

    def test_defaults_auto_omitted(self):
        payload, plan = self.offline()
        self.assertEqual(payload, dict(prompt="秋林里的赤狐。", resolution="512p", fps=12.5,
                                       seconds=10.0, seed=42, teacache=True, enable_sr=False))
        self.assertEqual((plan["size"], plan["output"]), ([896, 512], [896, 512]))
        self.assertEqual((plan["output_frames"], plan["output_fps"]), (125, 12.5))
        self.assertEqual((plan["sr_start"], plan["base_steps"]), (1.0, 16))

    def test_explicit_flags_and_seed(self):
        for yes in (True, False):
            prefix = "--" if yes else "--no-"
            with self.subTest(enabled=yes):
                payload, _ = self.offline(prefix+"sparse", prefix+"teacache", prefix+"sr", "--seed", "0")
                for key in ("sparse_attention", "teacache", "enable_sr"):
                    self.assertIs(payload[key], yes)
                self.assertEqual(payload["seed"], 0)

    def test_sizes_and_temporal_doubling(self):
        for name, size in (("256p", [448, 256]), ("540p", [896, 512]), ("720p", [1280, 720]),
                           ("656x368", [656, 368]), ("368 × 656", [368, 656])):
            with self.subTest(name=name):
                payload, plan = self.offline("--sr", "--resolution", name)
                self.assertNotIn("sparse_attention", payload)
                self.assertEqual(plan["size"], size)
                self.assertEqual(plan["output"], [n*2 for n in size])
                self.assertEqual((plan["frames"], plan["output_frames"]), (125, 249))
                self.assertEqual((plan["output_fps"], plan["output_video_seconds"], plan["audio_seconds"]),
                                 (25, 9.96, 10))

    def test_25fps_sr_is_spatial_only(self):
        payload, plan = self.offline("--fps", "25", "--resolution", "656x368", "--sr")
        self.assertEqual(payload["fps"], 25)
        self.assertEqual(plan["output"], [1312, 736])
        self.assertEqual((plan["frames"], plan["output_frames"], plan["temporal_factor"]), (250, 250, 1))
        self.assertEqual((plan["output_fps"], plan["output_video_seconds"]), (25, 10))

    def test_unsnapped_duration(self):
        payload, plan = self.offline("--seconds", "2.01", "--sr")
        self.assertEqual(payload["seconds"], 2.01)
        self.assertEqual((plan["frames"], plan["output_frames"], plan["audio_seconds"]), (29, 57, 2.32))

    def test_ltx_selector_is_identical_to_sr(self):
        default = self.offline("--sr")
        self.assertEqual(self.offline("--sr-backend", "ltx"), default)
        self.assertEqual(self.offline("--sr", "--sr-backend", "ltx", "--sr-scale", "2"), default)
        self.assertEqual(default[1]["sr_backend"], "ltx")
        self.assertEqual(default[1]["output_name"], "sample_000.x2.mp4")

    def test_ltx_preview_resolves_schedule_without_changing_generation(self):
        request, default = self.offline("--sr")
        self.assertEqual((default["ltx_noise"], default["ltx_steps"]), (0.725, 2))
        self.assertEqual(default["ltx_sigmas"], [0.725, 0.421875, 0.0])
        for flags, noise, steps in ((("--ltx-noise", "0.5"), 0.5, 2), (("--ltx-steps", "1"), 0.421875, 1),
                                    (("--ltx-noise", "1", "--ltx-steps", "2"), 1.0, 2)):
            with self.subTest(flags=flags):
                payload, plan = self.offline("--sr-backend", "ltx", *flags)
                self.assertEqual(payload, request)
                self.assertEqual((plan["ltx_noise"], plan["ltx_steps"]), (noise, steps))
                self.assertEqual(plan["ltx_sigmas"], generate.ltx_schedule(noise, steps)["ltx_sigmas"])
        _, longest = self.offline("--sr", "--ltx-steps", "2048")
        self.assertEqual(len(longest["ltx_sigmas"]), 2049)
        self.assertEqual(longest["ltx_sigmas"][-1], 0.0)
        for flags in ((), ("--sr-backend", "wan21", "--sr-scale", "4")):
            payload, plan = self.offline(*flags)
            self.assertFalse(any(k.startswith("ltx_") for k in (*payload, *plan)))

    def test_ltx_matches_vendored_constants_and_resamples_between_knots(self):
        constants = (Path(generate.__file__).parent / "sr/vendor/ltx/packages/ltx-pipelines"
                     / "src/ltx_pipelines/utils/constants.py")
        tree = ast.parse(constants.read_text())
        anchors = next(ast.literal_eval(stmt.value) for stmt in tree.body
                       if isinstance(stmt, ast.Assign)
                       and getattr(stmt.targets[0], "id", None) == "STAGE_2_DISTILLED_SIGMA_VALUES")
        self.assertEqual(generate.ltx_schedule()["ltx_sigmas"], anchors[-3:])
        self.assertEqual(generate.ltx_schedule(ltx_steps=2)["ltx_sigmas"], anchors[-3:])
        self.assertEqual(generate.ltx_schedule(ltx_steps=3)["ltx_sigmas"], anchors)
        self.assertEqual(generate.ltx_schedule(anchors[0], 3)["ltx_sigmas"], anchors)
        self.assertEqual(generate.ltx_schedule(0.4, 1)["ltx_sigmas"], [0.4, 0.0])
        scaled = generate.ltx_schedule(anchors[0] / 2, 6)["ltx_sigmas"]
        self.assertEqual(scaled[::2], [s/2 for s in anchors])
        for i, val in enumerate(scaled[1::2]):
            self.assertAlmostEqual(val, (anchors[i]+anchors[i+1])/4)
        for opt in (dict(ltx_steps=True), dict(ltx_steps=3.5), dict(ltx_noise=False),
                    dict(ltx_noise=float("nan")), dict(ltx_noise=1e-50)):
            with self.assertRaises(ValueError):
                generate.ltx_schedule(**opt)

    def test_ltx_zero_means_upsample_only(self):
        for opts in (("--ltx-steps", "0"), ("--ltx-noise", "0"), ("--ltx-noise", "0", "--ltx-steps", "0")):
            with self.subTest(opts=opts):
                payload, plan = self.offline("--sr", "--sr-start", "75%", *opts)
                self.assertIs(payload["enable_sr"], True)
                self.assertEqual((plan["ltx_noise"], plan["ltx_steps"]), (0.0, 0))
                self.assertEqual(plan["ltx_sigmas"], [0.0])
                self.assertEqual((plan["output"], plan["output_frames"], plan["base_steps"]), ([1792, 1024], 249, 12))

    def test_invalid_ltx_controls_rejected_before_health(self):
        for opts in (("--ltx-steps", "3"), ("--no-sr", "--ltx-noise", "0"),
                     ("--sr-backend", "wan21", "--ltx-noise", "0.5"), ("--sr-backend", "wan21", "--ltx-steps", "0"),
                     ("--sr", "--ltx-steps", "-1"), ("--sr", "--ltx-steps", "2.5"),
                     ("--sr", "--ltx-steps", "2049"), ("--sr", "--ltx-noise", "1e-50"),
                     ("--sr", "--ltx-noise", "nan"), ("--sr", "--ltx-noise", "-0.1"), ("--sr", "--ltx-noise", "1.1"),
                     ("--sr", "--ltx-noise", "0", "--ltx-steps", "1"), ("--sr", "--ltx-noise", ".3", "--ltx-steps", "0")):
            with self.subTest(opts=opts), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    generate.main(self.args + list(opts))
                self.assertEqual(error.exception.code, 2)
        self.connection.assert_not_called()
        self.run.assert_not_called()

    def test_explicit_ltx_controls_require_health_capability(self):
        for opt in (("--ltx-noise", "0"), ("--ltx-steps", "3")):
            for extra in ({}, {"ltx_controls": {}}, {"ltx_controls": True}, {"ltx_controls": ["steps"]}):
                with self.subTest(opt=opt, extra=extra):
                    self.client.reset_mock()
                    self.queue(response({**self.health, **extra}))
                    error = self.invoke("--sr", *opt, rc=1)
                    self.assertIn("ltx_controls", error)
                    self.client.request.assert_called_once()
                    self.assertEqual(self.client.request.call_args.args[:2], ("GET", "/health"))
        self.run.assert_not_called()

    def test_export_latent_only(self):
        args = ("--export-latent", "--sr-start", "75%")
        payload, geo = self.offline(*args)
        self.assertTrue(payload["enable_sr"])
        self.assertEqual(geo["base_steps"], 12)
        self.assertEqual(geo["output"], [896, 512])
        self.assertIsNone(geo["sr_backend"])
        for flags in (("--sr",), ("--no-sr",), ("--sr-backend", "wan21"), ("--ltx-steps", "2")):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                generate.arguments(self.args + list(args + flags))
        self.queue(response({**self.health, "world_size": 1, "sr_start": True, "sr_backends": []}),
                   response({**self.reply, "wan_path": str(self.job / "sample_000.wan.safetensors")}))
        result = self.invoke(*args)
        self.assertNotIn("post", result)
        self.assertEqual(result["generation"]["wan_path"], str(self.job / "sample_000.wan.safetensors"))
        self.run.assert_not_called()

    def test_sr_uses_active_world_size(self):
        for size in (1, 2, 4, 8):
            with self.subTest(size=size):
                self.queue(response({**self.health, "world_size": size}), response(self.reply))
                self.run.return_value = Mock(returncode=0, stdout='{"ok":true}')
                with patch.object(Path, "is_file", return_value=True), patch.object(Path, "stat", return_value=Mock(st_size=512)):
                    self.invoke("--sr")
                self.assertEqual(self.run.call_args.args[0][-2:], ["--workers", str(size)])

    def test_only_explicit_ltx_controls_reach_postprocess(self):
        base = ["bash", "sr/run_sr.sh", "post", "--job", str(self.job), "--workers", "8"]
        health = {**self.health, "ltx_controls": {"noise": True, "steps": True}, "sr_start": True}
        for flags in (["--ltx-noise", "0.0"], ["--ltx-steps", "0"], ["--ltx-steps", "3"],
                      ["--ltx-noise", "0.909375"], ["--ltx-noise", "0.5", "--ltx-steps", "2"]):
            with self.subTest(flags=flags):
                self.client.reset_mock()
                self.run.reset_mock()
                self.queue(response(health), response(self.reply))
                self.run.return_value = Mock(returncode=0, stdout='{"ok":true}')
                with patch.object(Path, "is_file", return_value=True), patch.object(Path, "stat", return_value=Mock(st_size=512)):
                    result = self.invoke("--sr-backend", "ltx", "--sr-start", "75%", *flags)
                _, post = self.client.request.call_args_list
                self.assertEqual(json.loads(post.args[2]), dict(prompt="秋林里的赤狐。", resolution="512p", fps=12.5,
                                                                seconds=10, seed=42, teacache=True, enable_sr=True,
                                                                sr_start=0.75))
                self.run.assert_called_once()
                self.assertEqual(self.run.call_args.args[0], base + flags)
                self.assertEqual(result["output_path"], str(self.job / "sample_000.x2.mp4"))

    def test_wan21_spatial_scale_preserves_timing_and_audio(self):
        for fps, seconds, frames in ((12.5, 10, 125), (25, 10, 250), (12.5, 2.01, 29), (25, 2.01, 54)):
            source = ("--resolution", "656x368", "--fps", str(fps), "--seconds", str(seconds))
            base, _ = self.offline(*source)
            for scale, switch in ((2, ()), (4, ("--sr-scale", "4"))):
                with self.subTest(fps=fps, seconds=seconds, scale=scale):
                    payload, plan = self.offline(*source, "--sr-backend", "wan21", *switch)
                    self.assertEqual(payload, {**base, "enable_sr": True})
                    self.assertEqual(plan["sr_backend"], "wan21")
                    self.assertEqual(plan["output"], [656 * scale, 368 * scale])
                    self.assertEqual(plan["output_name"], f"sample_000.wan21.x{scale}.mp4")
                    self.assertEqual((plan["frames"], plan["output_frames"]), (frames, frames))
                    self.assertEqual((plan["output_fps"], plan["temporal_factor"]), (fps, 1))
                    self.assertEqual((plan["output_video_seconds"], plan["audio_seconds"]), (frames/fps, frames/fps))
                    pixels = 656 * 368 * scale**2 * frames
                    self.assertEqual(plan["output_total_pixels"], pixels)
                    self.assertEqual(plan["output_rgb8_bytes"], 3 * pixels)

    def test_invalid_sr_options_fail_before_health(self):
        for opts in (("--sr-backend", "other"), ("--sr-backend", "wan21", "--sr-scale", "3"),
                     ("--sr-scale", "4"), ("--sr", "--sr-scale", "4"), ("--sr-backend", "ltx", "--sr-scale", "4"),
                     ("--no-sr", "--sr-backend", "ltx"), ("--sr-backend", "wan21", "--no-sr"),
                     ("--no-sr", "--sr", "--sr-backend", "wan21"),
                     ("--sr-backend", "wan21", "--resolution", "112x272")):
            with self.subTest(opts=opts), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    generate.main(self.args + list(opts))
                self.assertEqual(error.exception.code, 2)
        self.connection.assert_not_called()
        self.run.assert_not_called()

    def test_sr_start_accepts_ratio_and_percent_for_both_backends(self):
        for backend in ("ltx", "wan21"):
            for value in ("0.75", "75", "75%"):
                with self.subTest(backend=backend, value=value):
                    payload, plan = self.offline("--sr-backend", backend, "--sr-start", value)
                    self.assertIs(payload["enable_sr"], True)
                    self.assertIsInstance(payload["sr_start"], float)
                    self.assertEqual(payload["sr_start"], 0.75)
                    self.assertEqual((plan["sr_start"], plan["base_steps"]), (0.75, 12))
                    self.assertEqual(plan["output_frames"], 125 if backend == "wan21" else 249)

    def test_sr_start_ceil_and_default(self):
        default = self.offline()
        for value in ("1", "100", "100%"):
            self.assertEqual(self.offline("--sr-start", value), default)
        for value, steps in (("1%", 1), ("6.25%", 1), ("6.26%", 2), ("75.1%", 13), ("99%", 16), ("100%", 16)):
            with self.subTest(value=value):
                payload, plan = self.offline("--sr", "--sr-start", value)
                self.assertEqual(plan["base_steps"], steps)
                self.assertEqual("sr_start" in payload, value != "100%")

    def test_invalid_sr_start_fails_before_health(self):
        for opts in (("--sr-start", "75%"), ("--no-sr", "--sr-start", "99%"), ("--sr", "--sr-start", "0"),
                     ("--sr", "--sr-start", "-0.25"), ("--sr", "--sr-start", "101%"),
                     ("--sr", "--sr-start", "nan"), ("--sr", "--sr-start", "invalid")):
            with self.subTest(opts=opts), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    generate.main(self.args + list(opts))
                self.assertEqual(error.exception.code, 2)
        self.connection.assert_not_called()
        self.run.assert_not_called()

    def test_early_sr_requires_service_support_before_post(self):
        for backend in ("ltx", "wan21"):
            for extra in ({}, {"sr_start": False}, {"sr_start": 1}, {"sr_start": "true"}):
                with self.subTest(backend=backend, extra=extra):
                    self.client.reset_mock()
                    self.queue(response({**self.health, "sr_backends": ["ltx", "wan21"], **extra}))
                    error = self.invoke("--sr-backend", backend, "--sr-start", "75%", rc=1)
                    self.assertIn("sr_start", error)
                    self.client.request.assert_called_once()
                    self.assertEqual(self.client.request.call_args.args[:2], ("GET", "/health"))
        self.run.assert_not_called()

    def test_sr_start_on_generation_only(self):
        self.queue(response({**self.health, "sr_backends": ["wan21"], "sr_start": True}), response(self.reply))
        self.run.return_value = Mock(returncode=0, stdout='{"ok":true}')
        with patch.object(Path, "is_file", return_value=True), patch.object(Path, "stat", return_value=Mock(st_size=2048)):
            self.invoke("--sr-backend", "wan21", "--sr-start", "75%")
        payload = json.loads(self.client.request.call_args.args[2])
        self.assertEqual(payload["sr_start"], 0.75)
        self.assertNotIn("base_steps", payload)
        self.assertNotIn("--sr-start", self.run.call_args.args[0])

    def test_invalid_input_fails_locally(self):
        for flag, value in (("--prompt", "   "), ("--resolution", "656x367"), ("--resolution", "0x720"),
                            ("--resolution", "abc"), ("--fps", "24"), ("--seconds", "nan"),
                            ("--seconds", "0.49"), ("--seconds", "20.01"), ("--seed", str(2**64))):
            with self.subTest(flag=flag, value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    generate.main(self.args + [flag, value])
                self.assertEqual(error.exception.code, 2)
        self.connection.assert_not_called()
        self.run.assert_not_called()

    def test_health_required_before_post(self):
        for health in ({}, {"chain_version": 0}, {"chain_version": True}, {"chain_version": "1"},
                       {"chain_version": 2}, {"chain_version": 1, "status": "restart_required"}):
            with self.subTest(health=health):
                self.client.reset_mock()
                self.queue(response(health))
                self.invoke("--sr", rc=1)
                self.client.request.assert_called_once()
                self.assertEqual(self.client.request.call_args.args[:2], ("GET", "/health"))
        self.run.assert_not_called()

    def test_sync_json_and_no_sr(self):
        self.queue(response(self.health), response(dict(status="completed", job_id="abc", output_path="/out/abc.mp4")))
        result = self.invoke("--no-sr", "--no-sparse", "--teacache")
        self.assertEqual(result["output_path"], "/out/abc.mp4")
        self.assertNotIn("post", result)
        self.assertEqual(self.connection.call_count, 2)
        for connection in self.connection.call_args_list:
            self.assertEqual(connection.args, ("127.0.0.1", 8088))
        get, post = self.client.request.call_args_list
        self.assertEqual(get.args[:2], ("GET", "/health"))
        self.assertEqual(post.args[:2], ("POST", "/v1/videos/generations"))
        self.assertEqual(post.args[3]["Content-Type"], "application/json")
        payload = json.loads(post.args[2])
        self.assertEqual(payload["prompt"], "秋林里的赤狐。")
        self.assertIs(payload["sparse_attention"], False)
        self.assertIs(payload["teacache"], True)
        self.assertIs(payload["enable_sr"], False)
        self.run.assert_not_called()

    def test_wan21_requires_advertised_backend_before_post(self):
        for extra in ({}, {"sr_backends": ["ltx"]}, {"sr_backends": ["wan21-disabled"]},
                      {"sr_backends": "wan21"}, {"sr_backends": None}):
            with self.subTest(extra=extra):
                self.client.reset_mock()
                self.queue(response({**self.health, **extra}))
                self.assertIn("sr_backends", self.invoke("--sr-backend", "wan21", rc=1))
                self.client.request.assert_called_once()
                self.assertEqual(self.client.request.call_args.args[:2], ("GET", "/health"))
        self.run.assert_not_called()

    def test_wan21_post_command_and_output_for_both_scales(self):
        for scale, opts in ((2, ()), (4, ("--sr", "--sr-scale", "4"))):
            with self.subTest(scale=scale):
                self.run.reset_mock()
                self.client.reset_mock()
                self.queue(response({**self.health, "sr_backends": ["ltx", "wan21"]}), response(self.reply))
                self.run.return_value = Mock(returncode=0, stdout='{"ok":true,"wall_s":3.456}')
                with patch.object(Path, "is_file", return_value=True), patch.object(Path, "stat", return_value=Mock(st_size=2048)):
                    result = self.invoke("--sr-backend", "wan21", *opts)
                self.run.assert_called_once()
                command = ["bash", "sr/run_sr.sh", "post", "--job", str(self.job), "--workers", "8",
                           "--backend", "wan21", "--scale", str(scale)]
                self.assertEqual(self.run.call_args.args[0], command)
                self.assertEqual(self.run.call_args.kwargs["cwd"], generate.ROOT)
                self.assertEqual(result["output_path"], str(self.job / f"sample_000.wan21.x{scale}.mp4"))
                self.assertEqual(result["post"]["wall_s"], 3.456)
                _, post = self.client.request.call_args_list
                self.assertEqual(post.args[:2], ("POST", "/v1/videos/generations"))
                self.assertEqual(json.loads(post.args[2]), dict(prompt="秋林里的赤狐。", resolution="512p", fps=12.5,
                                                                seconds=10, seed=42, teacache=True, enable_sr=True))

    def test_wan21_never_accepts_an_ltx_file(self):
        self.queue(response({**self.health, "sr_backends": ["wan21"]}), response(self.reply))
        self.run.return_value = Mock(returncode=0, stdout='{"ok":true}')
        with patch.object(Path, "is_file", lambda p: p.name == "sample_000.x2.mp4"):
            error = self.invoke("--sr-backend", "wan21", rc=1)
        self.assertIn("sample_000.wan21.x2.mp4", error)

    def test_post_after_generation(self):
        self.queue(response(self.health), response(self.reply))
        self.run.return_value = Mock(returncode=0, stdout='progress\n{"ok": true, "wall_s": 1.125}\n')
        with patch.object(Path, "is_file", return_value=True), patch.object(Path, "stat", return_value=Mock(st_size=2048)):
            result = self.invoke("--sr", "--no-teacache", "--fps", "25", "--sparse")
        self.run.assert_called_once()
        self.assertEqual(self.run.call_args.args[0],
                         ["bash", "sr/run_sr.sh", "post", "--job", str(self.job), "--workers", "8"])
        self.assertEqual(self.run.call_args.kwargs["cwd"], generate.ROOT)
        self.assertEqual(result["generation"], self.reply)
        self.assertEqual(result["post"]["wall_s"], 1.125)
        self.assertEqual(result["output_path"], str(self.job / "sample_000.x2.mp4"))
        self.assertIs(json.loads(self.client.request.call_args.args[2])["enable_sr"], True)

    def test_api_errors_never_start_sr_or_resubmit(self):
        for answer in (response({"error":"device busy"},503), response({"status":"running"},202),
                       response(b"unexpected reply"), response([]), response({"status":"failed"}),
                       response({**self.reply, "job_dir": None}), response({**self.reply, "job_dir": "/wrong"}),
                       ConnectionRefusedError("refused")):
            with self.subTest(answer=answer):
                self.client.reset_mock()
                self.queue(response(self.health), answer)
                self.invoke("--sr", rc=1)
                self.assertEqual(self.client.request.call_count, 2)
        self.run.assert_not_called()

    def test_nonzero_sr_exit_reports_job(self):
        self.queue(response(self.health), response(self.reply))
        self.run.return_value = Mock(returncode=17, stdout="SR failed")
        error = self.invoke("--sr", rc=1)
        self.assertIn(str(self.job), error)
        self.assertIn("17", error)

    def test_no_false_success_without_video(self):
        self.queue(response(self.health), response(self.reply))
        self.run.return_value = Mock(returncode=0, stdout='{"ok":true}')
        with patch.object(Path, "is_file", return_value=False):
            self.assertIn("sample_000.x2.mp4", self.invoke("--sr", rc=1))


if __name__ == "__main__":
    unittest.main()
