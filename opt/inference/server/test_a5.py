"""A5 dispatch, sparse scheduling and MXFP4 packaging tests without an NPU."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

import torch
from safetensors.torch import save_file

from inference.common.magi2_config import ModelConfig, MoEConfig
from inference.infra.checkpoint import load_model
from inference.model.w8a8_dense import quantize_rows

from inference.infra import parallel
from inference.infra.mxfp4_manifest import BANK_SHAPES, INDEX, MANIFEST, read_manifest
from inference.model import magi2
from inference.model.hybrid_attention import AttentionPlan
from inference.server import api_server as api
from quant.quantize_mxfp4 import plan, smooth_inverse


class A5ApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.submit = Mock(return_value=NS(job_id="test-job", status="queued", job_dir="test", wan_path="test.wan"))
        dispatcher = NS(needs_restart=False, jobs={}, started_ts=time.time(), submit=self.submit)
        stats = dict(resident_heads=120, streamed_heads=24, engine="rust_mxfp4")
        self.pipe = NS(device="cpu", pp_text_encoder=None, model=NS(_rust_mxfp4_pool=NS(residency_stats=lambda: stats)))
        app = api._create_app(dispatcher, self.pipe, load_sec=1)
        self.routes = {r.resource.canonical: r.handler for r in app.router.routes()}

    async def post(self, **options):
        body = {"async": True, "prompt": "A fox.", "resolution": "512p", "fps": 12.5, **options}
        return await self.routes["/v1/videos/generations"](NS(json=AsyncMock(return_value=body)))

    async def test_health_exposes_rust_pool_and_live_python_residency(self):
        npu = NS(memory_allocated=lambda _: 2**30, mem_get_info=lambda _: (2**30, 2**31))
        with patch.object(torch, "npu", npu, create=True):
            data = json.loads((await self.routes["/health"](None)).body)
            self.assertEqual(data["quant"], "mxfp4")
            self.assertEqual(data["expert_pool"]["type"], "RustMXFP4Pool")
            self.assertEqual(data["expert_pool"]["streamed_heads"], 24)
            def head(device):
                return NS(device=NS(type=device)), None, None
            layer = NS(_mx_gu=[head("cpu"), head("npu")])
            self.pipe.model = NS(modules=lambda: [layer])
            data = json.loads((await self.routes["/health"](None)).body)
            self.assertEqual(data["expert_pool"]["type"], "PythonMXFP4")
            self.assertEqual(data["expert_pool"]["resident_heads"], 1)
            self.assertEqual(data["expert_pool"]["streamed_heads"], 1)

    async def test_int8_alias_and_w8a8_health(self):
        pool = NS(resident={1: object()}, items=[1, 2], slots=[0, 1])
        self.pipe.quant = "int8"
        self.pipe.model = NS(_expert_pool=pool)
        dispatcher = NS(needs_restart=False, jobs={}, started_ts=time.time(), submit=self.submit)
        app = api._create_app(dispatcher, self.pipe, load_sec=1)
        self.routes = {r.resource.canonical: r.handler for r in app.router.routes()}
        npu = NS(memory_allocated=lambda _: 2**30, mem_get_info=lambda _: (2**30, 2**31))
        with patch.object(torch, "npu", npu, create=True):
            data = json.loads((await self.routes["/health"](None)).body)
        self.assertEqual(data["quant"], "w8a8")
        self.assertEqual(data["expert_pool"]["total_local_heads"], 3)
        for mode in ("w8a8", "int8"):
            self.assertEqual((await self.post(quant=mode)).status, 202)
        self.assertEqual((await self.post(quant="mxfp4")).status, 409)

    async def test_bf16_health_and_mode_guard(self):
        self.pipe.quant = "bf16"
        self.pipe.model = NS(_expert_pool=False, modules=lambda: [NS(local_heads=2)])
        dispatcher = NS(needs_restart=False, jobs={}, started_ts=time.time(), submit=self.submit)
        app = api._create_app(dispatcher, self.pipe, load_sec=1)
        self.routes = {r.resource.canonical: r.handler for r in app.router.routes()}
        npu = NS(memory_allocated=lambda _: 2**30, mem_get_info=lambda _: (2**30, 2**31))
        with patch.object(torch, "npu", npu, create=True):
            data = json.loads((await self.routes["/health"](None)).body)
        self.assertEqual(data["quant"], "bf16")
        self.assertEqual(data["expert_pool"]["type"], "BF16HostStream")
        self.assertEqual(data["expert_pool"]["streamed_heads"], 2)
        self.assertEqual((await self.post(quant="int8")).status, 409)
        self.assertEqual((await self.post(quant="bf16")).status, 202)

    async def test_api_rejects_wrong_model_or_invalid_settings(self):
        self.assertEqual((await self.post(quant="unsupported")).status, 409)
        self.assertEqual((await self.post(spark_gqa_shared_kv="false")).status, 400)
        self.assertEqual((await self.post(sr_start=0.75)).status, 400)
        self.submit.assert_not_called()

    async def test_dispatch_switches_and_early_handoff(self):
        for options in ({"quant": "mxfp4"}, {}):
            response = await self.post(enable_sr=True, sr_start="75%", sparse_attention=True, teacache=False, **options)
            self.assertEqual(response.status, 202)
            params = self.submit.call_args.args[0]
            self.assertEqual(params["resolution"], "540p")
            self.assertEqual(params["sr_start"], 0.75)
            env = api._build_env_overrides(params)
            self.assertEqual(env["MAGI2_TEACACHE_THRESHOLD"], "0")
            with patch.dict("os.environ", env):
                schedule = AttentionPlan.from_env()
                self.assertEqual([schedule.stage(i) for i in range(16)], ["spark"] * 4 + ["block"] * 12)

    async def test_single_memory_decision_before_forward(self):
        req = NS(resolution="720p", aspect_ratio="16:9", fps=12.5, seconds=10.0)
        self.pipe.ec = NS(vae_stride=(4, 16, 16))
        sr = self.pipe.resident_sr = NS(min_generate=10.0, before_generate=Mock())
        margins = []
        for ranks in (1, 2, 4, 8):
            sr.before_generate.reset_mock()
            with patch.object(parallel, "world_size", return_value=ranks):
                api._prepare_large_request(self.pipe, req)
            sr.before_generate.assert_called_once()
            margins.append(sr.before_generate.call_args.args[0])
        self.assertEqual(margins, sorted(margins, reverse=True))


class MXFP4Tests(unittest.TestCase):
    def test_head_staging_is_once_per_forward_without_mutating_host(self):
        host = NS(device=torch.device("cpu"), to=Mock(return_value=object()))
        gu, dn = (host, host, host), (host, host, None)
        moe = NS(_mx_gu=[gu], _mx_dn=[dn], chunk=2, num_experts=256)
        x = torch.empty(5, 512, device="meta")
        with patch.object(magi2, "mxfp4_run_chunk", side_effect=lambda part, *_: part) as op:
            out = magi2.MultiHeadMoE._run_head(moe, x, x, x, 0)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(op.call_count, 3)
        self.assertEqual(host.to.call_count, 5)
        self.assertIs(moe._mx_gu[0], gu)
        self.assertIs(moe._mx_dn[0], dn)

    def test_converter_and_reader_agree_on_1152_shards(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = {key: "source.safetensors" for key in BANK_SHAPES}
            weights["pre_adapter.weight"] = "source.safetensors"
            (root / INDEX).write_text(json.dumps({"weight_map": weights}))
            _, dense, manifest = plan(root, "head025")
            self.assertEqual(set(dense), {"pre_adapter.weight"})
            (root / MANIFEST).write_text(json.dumps(manifest))
            with self.assertRaises(FileNotFoundError):
                read_manifest(root)
            names = {name for bank in manifest["banks"].values() for _, _, name in bank["parts"]}
            self.assertEqual(len(names), 1152)
            for name in names:
                (root / name).touch()
            self.assertEqual(read_manifest(root), manifest)
            manifest["smooth_dn"] = "expert050"
            (root / MANIFEST).write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                read_manifest(root)

    def test_head025_inverse_is_one_vector_and_ignores_unobserved_channels(self):
        weight = torch.tensor([[[8.0, 16.0]], [[16.0, 20.0]]])
        peak = torch.tensor([[1.0, 0.0], [0.5, 0.0]])
        inv = smooth_inverse(weight, peak, "head025")
        torch.testing.assert_close(inv, torch.tensor([[2.0, 1.0]], dtype=torch.bfloat16))

class DynamicInt8Tests(unittest.TestCase):
    def test_activations_are_symmetric_and_requantized_per_token(self):
        rows = torch.tensor([[127., -127., 1.], [-254., 254., 2.], [0., 0., 0.]])
        q, scales = quantize_rows(rows)
        self.assertEqual(q.dtype, torch.int8)
        torch.testing.assert_close(scales, torch.tensor([1., 2., 1.]))
        torch.testing.assert_close(q.float() * scales[:, None], rows)
        q2, scales2 = quantize_rows(rows[:2] * 4)
        torch.testing.assert_close(q2, q[:2])
        torch.testing.assert_close(scales2, scales[:2] * 4)

    @torch.no_grad()
    def test_local_weight_packing_and_cache_reuse(self):
        config = ModelConfig(
            num_layers=1, hidden_size=64, head_dim=16, num_heads_q=4, num_heads_kv=2,
            text_in_channels=16, intermediate_size=16, mm_layers=[],
            moe_config=MoEConfig(
                num_heads=4, num_experts=4, top_k=2, moe_layers=[0], expert_intermediate_size=16,
                shared_expert_intermediate_size=16, modality_specific_expert_intermediate_size=16,
                split_merge_intermediate_size=64,
            ),
        )
        model = magi2.Magi2Transformer(config)
        weights = model.state_dict()
        for value in weights.values():
            value.normal_(0, 0.1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file(weights, str(root / "weights.safetensors"))
            (root / INDEX).write_text(json.dumps({"weight_map": {name: "weights.safetensors" for name in weights}}))
            env = {"MAGI2_QUANT": "int8", "MAGI2_W8A8_CACHE": str(root / "cache"), "MAGI2_W8A8_DENSE": "1"}
            with (patch.dict("os.environ", env), patch.object(parallel, "world_size", return_value=2),
                  patch.object(parallel, "rank", return_value=1)):
                loaded = load_model(config, str(root), torch.device("cpu"))
                moe = loaded.block.layers[0].mlp.moe_mlp
                original = model.block.layers[0].mlp.moe_mlp
                self.assertEqual(moe.head_start, 2)
                self.assertEqual(moe.W_gate_up.dtype, torch.int8)
                self.assertEqual(loaded.block.layers[0].attention.linear_qkv.packed_weight.dtype, torch.int8)
                torch.testing.assert_close(moe.router.weight, original.router.weight)
                for attr in ("W_gate_up", "W_down"):
                    local = getattr(original, attr)[8:]
                    expected = (local.abs().amax(-1).float() / 127.5).to(local.dtype)
                    expected = torch.where(expected == 0, torch.finfo(local.dtype).eps, expected)
                    torch.testing.assert_close(getattr(moe, attr + "_scale"), expected.float())
                    q = (local / expected[:, :, None]).float().round().clamp(-128, 127).to(torch.int8)
                    torch.testing.assert_close(getattr(moe, attr), q)
                x = torch.randn((3, 2, 16), dtype=torch.bfloat16)
                y = moe._experts(x)
                self.assertTrue(torch.isfinite(y).all())
                with patch("inference.model.w8a8_moe._pack", side_effect=AssertionError("unexpected re-pack")):
                    warm = load_model(config, str(root), torch.device("cpu"))
                torch.testing.assert_close(y, warm.block.layers[0].mlp.moe_mlp._experts(x))
