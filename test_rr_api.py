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

    async def post(self, **options):
        body = {"async": True, "prompt": "A red fox.", "resolution": "512p", "fps": 12.5, **options}
        return await self.submit_video(SimpleNamespace(json=AsyncMock(return_value=body)))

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
