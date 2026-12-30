"""CPU-only MXFP4 residency tests. Meta buffers model accelerator placement."""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from mxfp4_residency import MXFP4Residency


HERE = Path(__file__).resolve().parent
DEVICE = torch.device("meta")


def model(count):
    m = nn.Module()
    m._is_mxfp4_model = True
    m._is_mxfp4 = True
    m._mx_gu = [(torch.ones(4), torch.ones(2), None) for _ in range(count)]
    m._mx_dn = [(torch.ones(8), torch.ones(4), torch.ones(2)) for _ in range(count)]
    return m


def load_service(root, ws=8):
    # Run the real integrated_sr state machine with synthetic rank reports and
    # no NPU/CUDA imports, process groups, sockets or model files.
    spec = spec_from_file_location("_sr_test", HERE / "integrated_sr.py")
    mod = module_from_spec(spec)
    fake = {
        "fixed_sr": NS(CONTEXT="cache", TAG="fixed", validate=lambda p: p),
        "inference.pipeline.sr_bundle": NS(geometry=None, read=lambda *_: (None, None, {}),
                                            write=None, RATE=44100),
        "ltx_hot": NS(HotModels=lambda: NS(stats=lambda: {"loads": {"dit": 1}})),
        "ltx_sp_cli": NS(prepare_runtime=lambda: None, run_job=None),
        "models": NS(ROOT=root, locate_temporal_upscaler=lambda: "temporal"),
        "run_sr": NS(SOURCE="source", preflight=lambda *_: None, workspace_gib=lambda geo: 26),
        "uni_sp": NS(ResidentMapper=lambda *_: None),
    }
    with patch.dict(sys.modules, fake):
        spec.loader.exec_module(mod)
    mod.dist = NS(get_rank=lambda: 0, get_world_size=lambda: ws, new_group=lambda **kw: object(),
                  broadcast_object_list=lambda *a, **kw: None,
                  all_gather_object=lambda out, x, **kw: out.__setitem__(slice(None), [x]*len(out)))
    acc = NS(max_memory_allocated=lambda *_: 0, synchronize=lambda *_: None)
    mod.torch = NS(npu=acc, cuda=acc, get_num_threads=lambda: 1, set_num_threads=lambda _: None,
                   inference_mode=torch.inference_mode)
    cls = mod.IntegratedSR
    cls.synthetic_warmup = staticmethod(lambda *_: None)

    def release(sr):
        if sr.quant in ("bf16", "w8a8"):
            pool = sr.pipeline.model._expert_pool
            return sr.pipeline.capacity - (len(pool.resident) if pool else 0)
        sr.residency.sizes[:] = [1] * len(sr.residency.sizes)
        return sr.pipeline.capacity - len(sr.residency.resident)

    def render(sr, job, **kwargs):
        sr.prefetch = {}
        started = perf_counter()
        if sr.mode == "loading":
            sr.pipeline.capacity = 30
        elif sr.enable_overlap:
            sr.overlap_mux(lambda: None)
        return started, perf_counter(), dict(ltx_noise=.5, ltx_steps=1, ltx_sigmas=[.5, 0.], audio_forward=True,
                            audio_noise=0, audio_update=False, total_refine_s=1., mux_s=0.)

    cls.release_cache, cls.render = release, render
    return cls


class Service(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "logs").mkdir()
        self.cls = load_service(self.root)
        self.pipe = NS(model=model(30), device=DEVICE, capacity=40)
        env = patch.dict(os.environ, {"LTX_PARALLEL": "tp", "MAGI2_SR_WARM_JOB": "",
                                      "MAGI2_RESTORE_FLOOR_GIB": "10.5", "LTX_TP_CHECK": "0"})
        env.start()
        self.addCleanup(env.stop)

    def test_bf16_needs_no_resident_expert_pool(self):
        self.pipe.quant = "bf16"
        moe = NS(num_heads=16, local_heads=2, head_start=0)
        self.pipe.model = NS(_expert_pool=False, _loaded_layer_info={"quant_mode": "bf16"},
                             block=NS(layers=[NS(mlp=NS(moe_mlp=moe))]))
        sr = self.cls(self.pipe)
        for enabled in (False, True):
            sr.enable_overlap = enabled
            result = sr.run(self.root)
            self.assertGreaterEqual(result["min_free_gib"], 26)
            self.assertEqual(sr.before_generate(), 0)
            self.assertEqual(sr.status()["parked_heads"], 0)
            self.assertIs(self.pipe.model._expert_pool, False)
            self.assertEqual(sr.status()["bf16"]["engine"], "bf16")
            self.assertEqual(sr.status()["bf16"]["streamed_heads"], 2)

    def test_warmup_ltx_and_large_generation(self):
        sr = self.cls(self.pipe)
        self.assertEqual(sr.status()["mxfp4"]["resident_heads"], 19)
        for enabled in (False, True):
            sr.enable_overlap = enabled
            metrics = sr.run(self.root)
            self.assertEqual(metrics["min_free_gib"], 26)
            self.assertEqual(metrics["restored_heads"], [15] * 8)
            self.assertEqual(sr.status()["mxfp4"]["resident_heads"], 19)
            self.assertFalse(sr._restore_pending)
            sr.before_generate(floor=18)
            self.assertEqual(sr.status()["mxfp4"]["resident_heads"], 12)
            self.assertEqual(sr.before_generate(), 7)

    def test_failure_recovery_and_wan(self):
        sr = self.cls(self.pipe)
        sr.render = Mock(side_effect=ValueError("mapper failed"))
        with self.assertRaisesRegex(ValueError, "mapper failed"):
            sr.run(self.root)
        self.assertEqual(sr.mode, "ready")
        self.assertEqual(sr.status()["mxfp4"]["resident_heads"], 19)

        def run_flash(worker, job, scale):
            worker.lend_experts(21)
            self.assertEqual(sr.status()["mxfp4"]["resident_heads"], 9)
            worker.overlap_mux(lambda: None)
            return scale

        with patch.dict(sys.modules, {"flash_backend": NS(run_flash=run_flash)}):
            for scale in (2, 4):
                self.assertEqual(sr.run(self.root, backend="wan21", scale=scale), scale)
                self.assertEqual(sr.status()["mxfp4"]["resident_heads"], 19)
        self.pipe.capacity = 16
        with self.assertRaisesRegex(RuntimeError, "Insufficient SR workspace"):
            sr.run(self.root)
        self.assertEqual(sr.status()["mxfp4"]["resident_heads"], 5)

    def test_rust_mxfp4_tp_sizes(self):
        for ws, cold, margin in ((1, 54, 14), (2, 44, 8), (4, 36, 4), (8, 24, 0)):
            with self.subTest(world_size=ws):
                pool = Mock()
                pool.lend.return_value = 60
                pool.restore.return_value = 3
                pool.residency_stats.return_value = dict(engine="rust_mxfp4", resident_heads=2, streamed_heads=5)
                self.pipe.model = NS(_rust_mxfp4_pool=pool)
                sr = load_service(self.root, ws)(self.pipe)
                self.assertIsInstance(sr.residency, MXFP4Residency)
                pool.lend.assert_called_once_with(cold, sr.release_cache)
                self.assertEqual(sr.status()["parked_heads"], 5)
                result = sr.run(self.root)
                self.assertEqual(result["restored_heads"], [3] * ws)
                pool.lend.assert_called_with(26 + margin, sr.release_cache)
                pool.restore.assert_called_with(10.5, sr.release_cache)
                self.assertEqual(sr.mode, "ready")
                self.assertFalse(sr._restore_pending)
                def run_flash(worker, job, scale):
                    worker.lend_experts(21)
                    worker.overlap_mux(lambda: None)
                    return scale, worker.ws

                with patch.dict(sys.modules, {"flash_backend": NS(run_flash=run_flash)}):
                    for scale in (2, 4):
                        self.assertEqual(sr.run(self.root, backend="wan21", scale=scale), (scale, ws))
                        pool.lend.assert_called_with(21, sr.release_cache)
                        self.assertFalse(sr._restore_pending)

    def test_mxfp4_python_head_mirrors(self):
        moe = model(1)
        state = MXFP4Residency(moe, DEVICE)
        self.assertEqual(state.stats()["streamed_heads"], 1)
        original = moe._mx_gu[0], moe._mx_dn[0]
        self.assertEqual(state.restore(0, lambda: 100), 1)
        self.assertTrue(moe._mx_gu[0][0].is_meta)
        self.assertIsNone(moe._mx_gu[0][2])
        state.lend(1, lambda: 0)
        self.assertIs(moe._mx_gu[0], original[0])
        self.assertIs(moe._mx_dn[0], original[1])
        for bad in (float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                state.lend(bad, lambda: 0)
            with self.assertRaises(ValueError):
                state.restore(bad, lambda: 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
