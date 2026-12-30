"""Exercise the real HTTP handlers without sockets, accelerators or weights."""

import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

try:
    from inference.server import api_server
except ModuleNotFoundError as exc:
    if exc.name != "torch_npu":
        raise
    # Parallel and attention import the driver even when no process group is started.
    import sys
    from importlib.machinery import ModuleSpec
    from types import ModuleType

    sys.modules["torch_npu"] = ModuleType("torch_npu")
    sys.modules["torch_npu"].__spec__ = ModuleSpec("torch_npu", loader=None)
    try:
        from inference.server import api_server
    finally:
        del sys.modules["torch_npu"]


class RedRomanApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.submit = Mock(return_value=SimpleNamespace(job_id="test-job", status="queued"))
        dispatcher = SimpleNamespace(needs_restart=False, jobs={}, started_ts=time.time(), submit=self.submit)
        layers = [SimpleNamespace(rr_heads=[None, None]) for _ in range(36)]
        model = SimpleNamespace(_expert_pool=False, _rr_resident_heads=68, modules=lambda: iter(layers))
        pipeline = SimpleNamespace(device="cpu", model=model, pp_text_encoder=None)
        app = api_server._create_app(dispatcher, pipeline, load_sec=1)
        routes = {(r.method, r.resource.canonical): r.handler for r in app.router.routes()}
        self.health = routes["GET", "/health"]
        self.submit_video = routes["POST", "/v1/videos/generations"]

    async def test_bf16_health_and_mode_guard(self):
        model = SimpleNamespace(_expert_pool=False, _loaded_layer_info={"quant_mode": "bf16"},
                                modules=lambda: [SimpleNamespace(local_heads=2)])
        dispatcher = SimpleNamespace(needs_restart=False, jobs={}, started_ts=time.time(), submit=self.submit)
        pipeline = SimpleNamespace(device="cpu", model=model, pp_text_encoder=None)
        app = api_server._create_app(dispatcher, pipeline, load_sec=1)
        routes = {(r.method, r.resource.canonical): r.handler for r in app.router.routes()}
        self.submit_video = routes["POST", "/v1/videos/generations"]
        device = SimpleNamespace(memory_allocated=lambda _: 0, mem_get_info=lambda _: (2**30, 2**31),
                                 get_device_name=lambda _: "test")
        with patch.object(api_server.torch, "npu", device, create=True):
            data = json.loads((await routes["GET", "/health"](None)).body)
        self.assertEqual(data["quant"], "bf16")
        self.assertEqual(data["expert_pool"]["type"], "BF16HostStream")
        self.assertEqual(data["expert_pool"]["streamed_heads"], 2)
        self.assertEqual((await self.post(quant="w8a8")).status, 409)
        self.assertEqual((await self.post(quant="bf16")).status, 202)

    async def post(self, **options):
        body = {"async": True, "prompt": "A red fox.", "resolution": "512p", "fps": 12.5, **options}
        return await self.submit_video(SimpleNamespace(json=AsyncMock(return_value=body)))

    def test_streaming_pool_waits_for_qwen_offload(self):
        for attr in ("_is_rr_fp16_nz", "_is_rust_rr"):
            with self.subTest(attr=attr):
                model = SimpleNamespace(_expert_pool=None, **{attr: True})
                api_server._init_api_pool(model, "cpu")
                self.assertIsNone(model._expert_pool)

    async def test_health_keeps_head_counts_separate_from_memory(self):
        gib = 2**30
        device = SimpleNamespace(
            memory_allocated=lambda _: 45 * gib,
            mem_get_info=lambda _: (12 * gib, 64 * gib),
            get_device_name=lambda _: "test",
        )
        with patch.object(api_server.torch, "npu", device, create=True):
            response = await self.health(None)
        self.assertEqual(response.status, 200)
        data = json.loads(response.body)
        self.assertEqual(data["quant"], "int4")
        self.assertEqual(data["rank0_hbm_gib"], {"allocated": 45, "free": 12, "total": 64})
        self.assertEqual(data["expert_pool"], {
            "type": "RedRomanW4A16", "resident_heads": 68, "streamed_heads": 4, "total_local_heads": 72,
        })

    async def test_quant_mismatch_rejected_before_enqueue(self):
        response = await self.post(quant="w8a8")
        self.assertEqual(response.status, 409)
        self.assertIn("int4", json.loads(response.body)["error"])
        self.submit.assert_not_called()

    async def test_quant_match_and_legacy_request(self):
        for options in ({"quant": "int4"}, {}):
            with self.subTest(options=options):
                self.submit.reset_mock()
                response = await self.post(**options)
                self.assertEqual(response.status, 202)
                self.assertEqual(json.loads(response.body)["job_id"], "test-job")
                self.submit.assert_called_once()
                params = self.submit.call_args.args[0]
                self.assertEqual(params["resolution"], "540p")
                self.assertEqual(params["fps"], 12.5)
                self.assertNotIn("quant", params)

    async def test_invalid_shared_kv_flag_is_not_truthy(self):
        response = await self.post(quant="int4", spark_gqa_shared_kv="false")
        self.assertEqual(response.status, 400)
        self.submit.assert_not_called()

class AuxiliaryFilesTests(unittest.TestCase):
    def test_missing_auxiliary_shards_are_reported_before_launch(self):
        from ascend_rr.check import check_assets
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            config = SimpleNamespace(txt_model_path=root, audio_vae_model_path=root, turbo_vae_model_path=root)
            with self.assertRaises(ValueError) as caught:
                check_assets(config)
            message = str(caught.exception)
            self.assertIn("model.safetensors-00011-of-00011.safetensors", message)
            self.assertIn("ear_vae_44k.pyt", message)
            self.assertNotIn("model-00001-of-00041.safetensors", message)


class RedRomanHardwareEngineTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_reports_redroman_rust_and_fp16_nz_pools(self):
        gib = 2**30
        device = SimpleNamespace(
            memory_allocated=lambda _: 49 * gib,
            mem_get_info=lambda _: (11 * gib, 64 * gib),
            get_device_name=lambda _: "Ascend910B3",
        )
        cases = (
            (
                "RustRedRomanW4A16Pool",
                type("RustRedRomanW4A16Pool", (), {
                    "is_rust_engine": True,
                    "is_rust_rr_engine": True,
                    "is_rr_pool": True,
                    "numa_node": 6,
                    "hbm_count": 43,
                    "host_count": 101,
                    "total_heads": 144,
                    "unique_hbm_gib": 17.13,
                    "max_chunk_m": 131072,
                    "slots": (),
                })(),
                {"_is_rust_rr": True, "_is_rr_fp16_nz": False},
                0,
            ),
            (
                "RedRomanFP16NZPool",
                type("RedRomanFP16NZPool", (), {
                    "is_rust_engine": False,
                    "is_rust_rr_engine": False,
                    "is_rr_pool": True,
                    "numa_node": -1,
                    "hbm_count": 72,
                    "host_count": 0,
                    "total_heads": 72,
                    "unique_hbm_gib": 28.69,
                    "max_chunk_m": 0,
                    "slots": (None, None),
                })(),
                {"_is_rust_rr": False, "_is_rr_fp16_nz": True},
                2,
            ),
        )
        for expected_name, pool, flags, expected_slots in cases:
            with self.subTest(pool=expected_name):
                dispatcher = SimpleNamespace(needs_restart=False, jobs={}, started_ts=time.time(), submit=Mock())
                model = SimpleNamespace(
                    _expert_pool=pool,
                    _loaded_layer_info={
                        "total_layers": 40,
                        "real_layers": 40,
                        "reused_layers": [],
                        "partial": False,
                        "quant_mode": "int4_redroman",
                    },
                    **flags,
                )
                pipeline = SimpleNamespace(device="cpu", model=model, pp_text_encoder=None)
                app = api_server._create_app(dispatcher, pipeline, load_sec=15.0)
                routes = {(r.method, r.resource.canonical): r.handler for r in app.router.routes()}
                with patch.object(api_server.torch, "npu", device, create=True):
                    response = await routes["GET", "/health"](None)
                self.assertEqual(response.status, 200)
                data = json.loads(response.body)
                self.assertEqual(data["quant"], "int4")
                self.assertEqual(data["expert_pool"]["type"], expected_name)
                self.assertEqual(data["expert_pool"]["unpack_slots"], expected_slots)

    def test_run_sh_int4_plan_selects_engine_for_1_2_4_8_and_sr(self):
        import os
        import subprocess
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parent
        for devices, sr_flag, engine_override, expected_tag in (
            ("0", "0", None, "EP1 36 MoE layers W4A16 torch.float16 rust_w4a16_nz"),
            ("0,1", "0", None, "EP2 36 MoE layers W4A16 torch.float16 rust_w4a16_nz"),
            ("0,1,4,5", "0", None, "EP4 36 MoE layers W4A16 torch.float16 rust_w4a16_nz"),
            ("0,1,2,3,4,5,6,7", "0", None, "EP8 36 MoE layers W4A16 torch.float16 w4a16_nz"),
            ("0,1,2,3,4,5,6,7", "1", None, "EP8 36 MoE layers W4A16 torch.float16 w4a16_nz"),
            ("0,1,2,3,4,5,6,7", "1", "w4a16", "EP8 36 MoE layers W4A16 torch.float16 resident"),
        ):
            with self.subTest(devices=devices, sr=sr_flag, engine=engine_override):
                env = {
                    **os.environ,
                    "MAGI2_DEVICES": devices,
                    "MAGI2_RESIDENT_SR": sr_flag,
                    "MAGI2_VENV": str(Path(sys.executable).parent.parent),
                }
                if engine_override is None:
                    env.pop("MAGI2_RR_ENGINE", None)
                else:
                    env["MAGI2_RR_ENGINE"] = engine_override
                env.pop("TASK_QUEUE_ENABLE", None)
                proc = subprocess.run(
                    ["bash", "run.sh", "--quant", "int4", "--plan"],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn(expected_tag, proc.stdout)

        bad = subprocess.run(
            ["bash", "run.sh", "--quant", "int4", "--plan"],
            cwd=root,
            env={**os.environ, "MAGI2_DEVICES": "0,1,2", "MAGI2_VENV": str(Path(sys.executable).parent.parent)},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad.returncode, 0)
