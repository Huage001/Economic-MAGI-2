"""Offline unit tests for W4A8-ConvRot + Pure-Rust 1/2/4/8-card runtime, API server, and CLI."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

ROOT = Path(__file__).resolve().parent
if str(ROOT / "opt") not in sys.path:
    sys.path.insert(0, str(ROOT / "opt"))

import generate

try:
    from inference.server import api_server
except ModuleNotFoundError as exc:
    if exc.name != "torch_npu":
        raise
    from importlib.machinery import ModuleSpec

    sys.modules["torch_npu"] = ModuleType("torch_npu")
    sys.modules["torch_npu"].__spec__ = ModuleSpec("torch_npu", loader=None)
    try:
        from inference.server import api_server
    finally:
        del sys.modules["torch_npu"]


class W4A8RustApiTests(unittest.IsolatedAsyncioTestCase):
    def _build_routes(self, pool):
        submit = Mock(return_value=SimpleNamespace(job_id="w4a8-job", status="queued"))
        dispatcher = SimpleNamespace(needs_restart=False, jobs={}, started_ts=time.time(), submit=submit)
        model = SimpleNamespace(
            _expert_pool=pool,
            _loaded_layer_info={
                "total_layers": 40,
                "real_layers": 40,
                "reused_layers": [],
                "partial": False,
                "quant_mode": "w4a8_convrot",
                "dense_mode": "hybrid_attn_mlps",
                "rust_moe": bool(getattr(pool, "is_rust_engine", False)),
            },
        )
        pipeline = SimpleNamespace(device="cpu", model=model, pp_text_encoder=None)
        app = api_server._create_app(dispatcher, pipeline, load_sec=19.3)
        routes = {(r.method, r.resource.canonical): r.handler for r in app.router.routes()}
        return routes["GET", "/health"], routes["POST", "/v1/videos/generations"], submit

    async def test_health_reports_rust_w4a8_pool_without_items_attr(self):
        pool = SimpleNamespace(
            is_rust_engine=True,
            numa_node=6,
            hbm_count=56,
            host_count=88,
            total_heads=144,
            unique_hbm_gib=23.87,
            max_chunk_m=131072,
        )
        health, _, _ = self._build_routes(pool)
        gib = 2**30
        device = SimpleNamespace(
            memory_allocated=lambda _: 18 * gib,
            mem_get_info=lambda _: (18 * gib, 64 * gib),
            get_device_name=lambda _: "Ascend910B3",
        )
        with patch.object(api_server.torch, "npu", device, create=True):
            response = await health(None)
        self.assertEqual(response.status, 200)
        data = json.loads(response.body)
        self.assertEqual(data["quant"], "w4a8")
        self.assertEqual(
            data["expert_pool"],
            {
                "type": "RustW4A8MoEPool",
                "numa_node": 6,
                "hbm_resident_heads": 56,
                "host_overflow_heads": 88,
                "total_local_heads": 144,
                "unique_hbm_gib": 23.87,
                "max_chunk_m": 131072,
            },
        )

    async def test_health_reports_python_w4a8_pool(self):
        pool = SimpleNamespace(
            hbm_count=72,
            host_count=0,
            items=[None] * 72,
            unique_hbm_gib=30.53,
            slots=[None, None],
        )
        health, _, _ = self._build_routes(pool)
        gib = 2**30
        device = SimpleNamespace(
            memory_allocated=lambda _: 44 * gib,
            mem_get_info=lambda _: (14 * gib, 64 * gib),
            get_device_name=lambda _: "Ascend910B3",
        )
        with patch.object(api_server.torch, "npu", device, create=True):
            response = await health(None)
        self.assertEqual(response.status, 200)
        data = json.loads(response.body)
        self.assertEqual(data["quant"], "w4a8")
        self.assertEqual(data["expert_pool"]["type"], "W4A8MoEPool")
        self.assertEqual(data["expert_pool"]["total_local_heads"], 72)

    async def test_quant_w4a8_accepts_match_and_rejects_mismatch(self):
        pool = SimpleNamespace(is_rust_engine=True, numa_node=0, hbm_count=56, host_count=88, total_heads=144)
        _, submit_video, submit = self._build_routes(pool)
        bad = await submit_video(
            SimpleNamespace(json=AsyncMock(return_value={"async": True, "prompt": "Fox.", "quant": "int4"}))
        )
        self.assertEqual(bad.status, 409)
        submit.assert_not_called()

        ok = await submit_video(
            SimpleNamespace(
                json=AsyncMock(return_value={"async": True, "prompt": "Fox.", "resolution": "540p", "fps": 12.5, "quant": "w4a8"})
            )
        )
        self.assertEqual(ok.status, 202)
        submit.assert_called_once()


class W4A8CliAndCheckpointTests(unittest.TestCase):
    def test_generate_cli_accepts_quant_w4a8_dry_run(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = generate.main(["--quant", "w4a8", "--prompt", "A fox.", "--resolution", "540p", "--dry-run"])
        self.assertEqual(rc, 0, err.getvalue())
        data = json.loads(out.getvalue())
        self.assertEqual(data["request"]["quant"], "w4a8")
        self.assertEqual(data["expected"]["size"], [896, 512])

    def test_dense_upgrade_auto_falls_back_and_explicit_errors(self):
        from inference.infra.checkpoint import _maybe_upgrade_w4a8_dense
        import torch

        dummy_model = SimpleNamespace(named_modules=lambda: iter(()))
        with tempfile.TemporaryDirectory() as empty_dir:
            with patch.dict(os.environ, {"MAGI2_W4A8_DENSE_MODE": "auto", "MAGI2_W4A8_BF16_DIR": empty_dir}):
                self.assertEqual(_maybe_upgrade_w4a8_dense(dummy_model, torch.device("cpu")), "w4a8")
            with patch.dict(os.environ, {"MAGI2_W4A8_DENSE_MODE": "hybrid_attn_mlps", "MAGI2_W4A8_BF16_DIR": empty_dir}):
                with self.assertRaises(FileNotFoundError):
                    _maybe_upgrade_w4a8_dense(dummy_model, torch.device("cpu"))
            with patch.dict(os.environ, {"MAGI2_W4A8_DENSE_MODE": "bogus"}):
                with self.assertRaises(ValueError):
                    _maybe_upgrade_w4a8_dense(dummy_model, torch.device("cpu"))

    def test_run_sh_w4a8_plan_selects_rust_for_1_2_4_and_hbm_for_8(self):
        for devices, expected_engine, expected_tq in (
            ("0", "RustW4A8MoEPool", "TASK_QUEUE_ENABLE=0"),
            ("0,1", "RustW4A8MoEPool", "TASK_QUEUE_ENABLE=0"),
            ("0,1,4,5", "RustW4A8MoEPool", "TASK_QUEUE_ENABLE=0"),
            ("0,1,2,3,4,5,6,7", "W4A8MoEPool", "TASK_QUEUE_ENABLE=default"),
        ):
            with self.subTest(devices=devices):
                env = {
                    **os.environ,
                    "MAGI2_DEVICES": devices,
                    "MAGI2_VENV": str(Path(sys.executable).parent.parent),
                }
                env.pop("MAGI2_RUST_MOE", None)
                env.pop("TASK_QUEUE_ENABLE", None)
                proc = subprocess.run(
                    ["bash", "run.sh", "--quant", "w4a8", "--plan"],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn(f"engine={expected_engine}", proc.stdout)
                self.assertIn(expected_tq, proc.stdout)

        bad = subprocess.run(
            ["bash", "run.sh", "--quant", "w4a8", "--plan"],
            cwd=ROOT,
            env={**os.environ, "MAGI2_DEVICES": "0,1,2"},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
