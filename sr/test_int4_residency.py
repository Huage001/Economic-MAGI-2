"""CPU-only RedRoman residency tests. Meta buffers model accelerator placement."""
from __future__ import annotations

from importlib import import_module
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

from int4_residency import GIB, Int4Residency


HERE = Path(__file__).resolve().parent
DEVICE = torch.device("meta")


def model(count=4, device="cpu"):
    m = nn.Module()
    m._expert_pool = False
    m._rr_resident_heads = 0
    m.moe = nn.Module()
    m.moe.rr_heads = nn.ModuleList()
    for i in range(count):
        head = nn.Module()
        head.register_buffer("transform", torch.eye(2, device=device) if i % 2 else None)
        for attr in ("gate", "down"):
            bank = nn.Module()
            bank.register_buffer("w", torch.full((2, 4, 8), i, dtype=torch.int32, device=device))
            bank.register_buffer("scale", torch.ones(2, 4, 1, dtype=torch.float16, device=device))
            bank.register_buffer("inv", None)
            setattr(head, attr, bank)
        m.moe.rr_heads.append(head)
    return m


class Placement(unittest.TestCase):
    def test_first_offload_and_host_reuse(self):
        m = model(device="meta")
        state = Int4Residency(m, DEVICE)
        keys = list(m.state_dict())
        size = state.sizes[-1]
        self.assertEqual(size * GIB, sum(t.nbytes for t in m.moe.rr_heads[-1].buffers()))

        def free():
            return sum(state.sizes[i] for i in state.parked)

        # Meta has no physical storage, so stand in only for its first D2H.
        def copy_to_host(t):
            return torch.ones_like(t, device="cpu")

        with patch.object(torch.Tensor, "cpu", copy_to_host):
            self.assertEqual(state.lend(size, free), size)
        self.assertEqual(state.parked, [3])
        head = m.moe.rr_heads[3]
        mirror = tuple(head.buffers())
        self.assertTrue(all(buf.device.type == "cpu" for buf in mirror))
        self.assertEqual(state.restore(0, free), 1)
        self.assertEqual(m._rr_resident_heads, 4)
        # A second D2H would raise on a meta tensor.
        with torch.inference_mode():
            state.lend(size, free)
        self.assertTrue(all(a is b for a, b in zip(mirror, head.buffers(), strict=True)))
        self.assertIsNone(head.gate.inv)
        self.assertEqual(keys, list(m.state_dict()))

    def test_floor_and_allocator_rounding(self):
        m = model()
        state = Int4Residency(m, DEVICE)
        self.assertEqual(state.parked, list(range(4)))
        # Simulate GiB-scale allocations using tiny tensors.
        state.sizes[:] = [1] * 4
        free = lambda: 14 - len(state.resident) * 1.2
        self.assertEqual(state.restore(11, free), 2)
        self.assertEqual(state.stats()["resident_heads"], 2)
        self.assertEqual(state.stats()["streamed_heads"], 2)
        self.assertGreaterEqual(free(), 11)
        self.assertEqual(state.restore(13, free), 0)
        self.assertEqual(state.lend(99, free), 14)
        self.assertEqual(m._rr_resident_heads, 0)
        self.assertEqual(sorted(state.parked), list(range(4)))
        for bad in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                state.lend(bad, free)
            with self.assertRaises(ValueError):
                state.restore(bad, free)

    def test_oom_does_not_split_a_head(self):
        m = model()
        state = Int4Residency(m, DEVICE)
        original = torch.Tensor.to
        seen = []

        def fail(t, *args, **kwargs):
            seen.append(t)
            if len(seen) == 3:
                raise torch.OutOfMemoryError("test OOM during scale copy")
            return original(t, *args, **kwargs)

        with patch.object(torch.Tensor, "to", fail):
            self.assertEqual(state.restore(1, lambda: 8), 0)
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(t.device.type == "cpu" for t in m.buffers()))
        self.assertEqual(state.parked, list(range(4)))
        self.assertEqual(m._rr_resident_heads, 0)
        self.assertEqual(state.restore(1, lambda: 8), 4)
        self.assertTrue(all(t.device == DEVICE for t in m.buffers()))

    def test_loader_round_trip(self):
        # Use the branch's real packed head class and a tiny synthetic
        # checkpoint split across expert boundaries.
        opt = HERE.parent / "opt"
        package = "ascend_rr" if (opt / "ascend_rr").is_dir() else "cuda_rr"
        with patch.object(sys, "path", [str(opt), *sys.path]):
            checkpoint = import_module(f"{package}.test_int4")._checkpoint
            bind = import_module(f"{package}.loader").bind_moe
            for smooth in (True, False):
                with self.subTest(smooth=smooth), TemporaryDirectory(dir=HERE) as tmp:
                    desc, _ = checkpoint(Path(tmp), smooth)
                    m = nn.Module()
                    m.num_experts, m.num_heads, m.local_heads, m.head_start = 3, 3, 2, 1
                    m.d_head, m.d_expert = 64, 128
                    bind(m, "moe", Path(tmp), desc, "cpu", compute_dtype=torch.float16)
                    initial = {name: (t.clone(), t.data_ptr()) for name, t in m.named_buffers()}
                    state = Int4Residency(m, DEVICE)
                    free = lambda: sum(state.sizes[i] for i in state.parked)
                    for _ in range(3):
                        self.assertEqual(state.restore(0, free), 2)
                        self.assertTrue(all(t.is_meta for t in m.buffers()))
                        state.lend(1, free)
                        for name, t in m.named_buffers():
                            self.assertTrue(torch.equal(t, initial[name][0]))
                            self.assertEqual(t.data_ptr(), initial[name][1])
                        for head in m.rr_heads:
                            gate, down, _ = head.for_device(DEVICE)
                            self.assertTrue(gate.w.is_meta and down.scale.is_meta)
                            self.assertEqual(head.gate.w.device.type, "cpu")

    def test_invalid_layout(self):
        with self.assertRaisesRegex(ValueError, "No RedRoman"):
            Int4Residency(nn.Module(), DEVICE)
        mixed = model()
        mixed.moe.rr_heads[1].gate.w = mixed.moe.rr_heads[1].gate.w.to(DEVICE)
        with self.assertRaisesRegex(ValueError, "one device"):
            Int4Residency(mixed, DEVICE)


def load_service(root):
    # Run the real integrated_sr state machine with synthetic rank reports and
    # no NPU/CUDA imports, process groups, sockets or model files.
    spec = spec_from_file_location("_sr_test", HERE / "integrated_sr.py")
    mod = module_from_spec(spec)
    fake = {
        "fixed_sr": NS(CONTEXT="cache", TAG="fixed", validate=lambda p: p),
        "inference.model.expert_pool": NS(ExpertPool=type("ExpertPool", (), {})),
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
    mod.dist = NS(get_rank=lambda: 0, get_world_size=lambda: 8, new_group=lambda **kw: object(),
                  broadcast_object_list=lambda *a, **kw: None,
                  all_gather_object=lambda out, x, **kw: out.__setitem__(slice(None), [x]*len(out)))
    acc = NS(max_memory_allocated=lambda *_: 0, synchronize=lambda *_: None)
    mod.torch = NS(npu=acc, cuda=acc, get_num_threads=lambda: 1, set_num_threads=lambda _: None,
                   inference_mode=torch.inference_mode)
    cls = mod.IntegratedSR
    cls.synthetic_warmup = staticmethod(lambda *_: None)

    def release(sr):
        if sr.int4 is None:
            return 40
        sr.int4.sizes[:] = [1] * len(sr.int4.sizes)
        return sr.pipeline.capacity - len(sr.int4.resident)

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

    def test_warmup_ltx_and_large_generation(self):
        sr = self.cls(self.pipe)
        self.assertEqual(sr.status()["int4"]["resident_heads"], 19)
        for enabled in (False, True):
            sr.enable_overlap = enabled
            metrics = sr.run(self.root)
            self.assertEqual(metrics["min_free_gib"], 26)
            self.assertEqual(metrics["restored_heads"], [15] * 8)
            self.assertEqual(self.pipe.model._rr_resident_heads, 19)
            self.assertFalse(sr._int4_restore_pending)
            sr.before_generate(floor=18)
            self.assertEqual(self.pipe.model._rr_resident_heads, 12)
            self.assertEqual(sr.before_generate(), 7)

    def test_failure_recovery_and_wan(self):
        sr = self.cls(self.pipe)
        sr.render = Mock(side_effect=ValueError("mapper failed"))
        with self.assertRaisesRegex(ValueError, "mapper failed"):
            sr.run(self.root)
        self.assertEqual(sr.mode, "ready")
        self.assertEqual(self.pipe.model._rr_resident_heads, 19)

        def run_flash(worker, job, scale):
            worker.lend_experts(21)
            self.assertEqual(self.pipe.model._rr_resident_heads, 9)
            worker.overlap_mux(lambda: None)
            return scale

        with patch.dict(sys.modules, {"flash_backend": NS(run_flash=run_flash)}):
            for scale in (2, 4):
                self.assertEqual(sr.run(self.root, backend="wan21", scale=scale), scale)
                self.assertEqual(self.pipe.model._rr_resident_heads, 19)
        self.pipe.capacity = 16
        with self.assertRaisesRegex(RuntimeError, "Insufficient SR workspace"):
            sr.run(self.root)
        self.assertEqual(self.pipe.model._rr_resident_heads, 5)

    def test_w8_initialization(self):
        self.pipe.model = NS(_expert_pool=None)
        sr = self.cls(self.pipe)
        self.assertIsNone(sr.int4)
        self.assertEqual(sr.before_generate(), 0)
        self.assertNotIn("int4", sr.status())


class FP16NZPoolResidency(unittest.TestCase):
    def test_lend_releases_workspace_and_restore_reserves_transient_slots(self):
        # Model 4 packed RedRoman heads (~1.0 GiB each for clean accounting) inside a mock RedRomanFP16NZPool.
        head_items = [
            (
                (torch.empty((2, 4, 8), dtype=torch.uint8, device="meta"), torch.empty((2, 4), dtype=torch.float16, device="meta")),
                (torch.empty((2, 4, 4), dtype=torch.uint8, device="meta"), torch.empty((2, 4), dtype=torch.float16, device="meta")),
            )
            for _ in range(4)
        ]
        released = {"calls": 0}

        class FakeNZPool:
            is_rr_pool = True
            is_rust_engine = False
            def __init__(self):
                self.items = list(head_items)
                self.slots = [object(), object()]
                self.h2d_slots = []
                self.hbm_count = len(self.items)
                self.host_count = 0
                self.unique_hbm_gib = 0.0
            def release_workspace(self):
                released["calls"] += 1
                self.slots.clear()
                self.h2d_slots.clear()

        pool = FakeNZPool()
        m = NS(_expert_pool=pool, _is_rr_fp16_nz=True, _rr_resident_heads=4)
        state = Int4Residency(m, DEVICE)
        state.sizes = [1.0, 1.0, 1.0, 1.0]
        self.assertEqual(len(state.resident), 4)
        self.assertEqual(pool.hbm_count, 4)

        workspace_freed = {"gib": 0.0}
        def free():
            # Lending releases 3.0 GiB transient NZ slots + 1.0 GiB per parked head.
            return (3.0 if not pool.slots else 0.0) + sum(state.sizes[i] for i in state.parked)

        def copy_to_host(t):
            return torch.ones(t.shape, dtype=t.dtype, device="cpu")

        def copy_to_meta(t, dev):
            return torch.empty(t.shape, dtype=t.dtype, device=dev)

        with patch.object(torch.Tensor, "cpu", copy_to_host):
            # Target 5.0 GiB = 3.0 GiB transient NZ slots + 2 parked heads (2.0 GiB).
            got = state.lend(5.0, free)
        self.assertEqual(released["calls"], 1)
        self.assertEqual(got, 5.0)
        self.assertEqual(len(state.resident), 2)
        self.assertEqual(len(state.parked), 2)
        self.assertEqual(pool.hbm_count, 2)
        self.assertEqual(pool.host_count, 2)
        self.assertEqual(m._rr_resident_heads, 2)

        # With floor=1.0 GiB and slots currently released (3.0 GiB) + 1 remaining parked head (0.8 GiB):
        # free=5.0 -> can restore 1 head (leaving 4.0 >= 1.0 + 3.0 + 0.8? No, 4.0 < 4.8!),
        # while with extra free headroom (e.g. +1.5 GiB after SR finishes = 6.5 GiB), both heads restore cleanly!
        with patch.object(torch.Tensor, "to", copy_to_meta):
            restored_tight = state.restore(1.0, free)
            self.assertEqual(restored_tight, 0)
            restored_full = state.restore(1.0, lambda: free() + 2.0)
        self.assertEqual(restored_full, 2)
        self.assertEqual(len(state.resident), 4)
        self.assertEqual(len(state.parked), 0)
        self.assertEqual(pool.hbm_count, 4)
        self.assertEqual(pool.host_count, 0)
        self.assertEqual(m._rr_resident_heads, 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
