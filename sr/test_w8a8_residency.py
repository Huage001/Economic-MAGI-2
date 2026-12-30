"""Native ExpertPool handoff tests with small CPU tensors and synthetic HBM capacity."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from inference.model.expert_pool import ExpertPool
from test_mxfp4_residency import load_service
from w8a8_residency import GIB, W8A8Residency


def model(heads=12):
    moe = NS(local_heads=heads, num_heads=heads, num_experts=2, head_start=0)
    for name in ("W_gate_up", "W_down"):
        q = torch.arange(2 * heads * 8 * 4, dtype=torch.int8).view(-1, 8, 4)
        setattr(moe, name, q.transpose(1, 2))
        setattr(moe, name + "_scale", torch.ones(2 * heads, 4))
    return NS(_expert_pool=None, block=NS(layers=[NS(mlp=NS(moe_mlp=moe))]))


def initialize(model):
    npu = NS(mem_get_info=lambda _: (GIB, GIB))
    with patch.object(torch, "npu", npu, create=True), patch.dict(os.environ, MAGI2_PREPIN_RESTORE="0"):
        pool = ExpertPool([model.block.layers[0].mlp.moe_mlp], torch.device("cpu"),
                          resident=1, reserve=0, prefetch=False)
    model._expert_pool = pool
    return pool


class W8A8Tests(unittest.TestCase):
    def test_shared_ltx_and_wan(self):
        for ws, target in ((1, 40), (2, 34), (4, 30), (8, 26)):
            with self.subTest(ws=ws), TemporaryDirectory(dir=Path(__file__).parent) as tmp, patch.dict(
                    os.environ, LTX_PARALLEL="tp", LTX_TP_CHECK="0", MAGI2_SR_WARM_JOB="",
                    MAGI2_RESTORE_FLOOR_GIB="10.5"):
                root = Path(tmp)
                (root / "logs").mkdir()
                pipe = NS(model=model(), device=torch.device("cpu"), capacity=80)
                sr = load_service(root, ws)(pipe)
                self.assertIsNone(pipe.model._expert_pool)
                self.assertIsInstance(sr.residency, W8A8Residency)
                pool = initialize(pipe.model)
                original = set(pool.resident)
                sr.residency.head_gib = 1  # scale the small synthetic heads to 1 GiB each
                pipe.capacity = target + 5
                result = sr.run(root)
                self.assertEqual(result["min_free_gib"], target)
                self.assertEqual(result["restored_heads"], [7] * ws)
                self.assertEqual(result["hbm"][0]["w8a8"]["resident_heads"], 12)

                def run_flash(worker, job, scale):
                    worker.lend_experts(target)
                    self.assertEqual(worker.status()["parked_heads"], 7)
                    worker.overlap_mux(lambda: None)
                    return scale

                with patch.dict(sys.modules, {"flash_backend": NS(run_flash=run_flash)}):
                    for scale in (2, 4):
                        self.assertEqual(sr.run(root, backend="wan21", scale=scale), scale)
                        self.assertEqual(set(pool.resident), original)
                        self.assertIs(pipe.model._expert_pool, pool)
                        self.assertFalse(sr._restore_pending)

                sr.before_generate(target)
                self.assertEqual(len(pool.resident), 5)
                self.assertEqual(len(pool.items), 7)
                self.assertEqual(set(pool.positions) | set(pool.resident), original)
                self.assertEqual(sr.status()["parked_heads"], 0)
                self.assertEqual(sr.status()["w8a8"]["streamed_heads"], 7)

    def test_oom_demotes_and_preserves_weights(self):
        m = model(3)
        pool = initialize(m)
        residency = W8A8Residency(m)
        unit = 2 * (2 * 8 * 4 + 2 * 4 * 2) / GIB
        free = lambda: (3 - len(pool.resident)) * unit
        expected = dict(pool.resident)
        self.assertEqual(residency.lend(2 * unit, free), 2 * unit)
        self.assertEqual(residency.head_gib, unit)
        with patch.object(pool, "restore_resident", side_effect=torch.OutOfMemoryError()):
            self.assertEqual(residency.restore(0, free), 0)
        self.assertEqual(len(pool.items), 2)
        for (_, h), pair in expected.items():
            actual = pool.take(m.block.layers[0].mlp.moe_mlp, h)
            for old, new in zip(pair, actual, strict=True):
                torch.testing.assert_close(old.q, new.q)
                torch.testing.assert_close(old.scale, new.scale)

    def test_no_pool_and_busy_pool(self):
        m = model()
        state = W8A8Residency(m)
        m._expert_pool = False
        self.assertEqual(state.lend(19, lambda: 22), 22)
        self.assertEqual(state.restore(10, lambda: 22), 0)
        pool = initialize(m)
        pool.pending[0] = object()
        with self.assertRaisesRegex(RuntimeError, "during a forward"):
            state.lend(5, lambda: 0)
        self.assertEqual(len(pool.resident), 12)


if __name__ == "__main__":
    unittest.main()
