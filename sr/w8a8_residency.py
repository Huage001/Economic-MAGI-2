"""Temporarily lend native INT8 experts to SR without rebuilding the DMA pool."""

from __future__ import annotations

import math

import torch

GIB = 1 << 30


class W8A8Residency:
    """ExpertPool is initialized after the LTX warmup and owns all host weights."""

    def __init__(self, model, *, engine="w8a8"):
        self.engine = engine
        if engine == "bf16" and model._expert_pool is not False:
            raise RuntimeError("BF16 experts must stream directly from host memory")
        self.model = model
        self.parked = []
        self.modules = {
            id(layer.mlp.moe_mlp): layer.mlp.moe_mlp
            for layer in model.block.layers if hasattr(layer.mlp, "moe_mlp")
        }
        self.count = sum(min(m.local_heads, max(0, m.num_heads - m.head_start))
                         for m in self.modules.values())
        # ExpertPool checks that all local heads have the same size.
        self.head_gib = 0.0

    def _measure_head(self, pool):
        if pool and not self.head_gib:
            pair = next(iter(pool.resident.values()), None)
            if pair is not None:
                self.head_gib = sum(w.q.nbytes + w.scale.nbytes for w in pair) / GIB

    def _pool(self):
        pool = self.model._expert_pool
        if pool is None:
            raise RuntimeError("Initialize the W8A8 expert pool after resident SR warmup")
        if pool is not False and pool.pending:
            raise RuntimeError("Cannot move W8A8 experts during a forward")
        self._measure_head(pool)
        return pool

    def stats(self):
        # HTTP health checks may run concurrently with a forward or a handoff.
        pool = self.model._expert_pool
        self._measure_head(pool)
        resident = len(pool.resident) if pool else 0
        return dict(engine=self.engine, resident_heads=resident, streamed_heads=self.count - resident,
                    resident_gib=round(resident * self.head_gib, 3), parked_heads=len(self.parked))

    @torch.inference_mode()
    def lend(self, target, release_cache):
        if not math.isfinite(target) or target < 0:
            raise ValueError("Invalid W8A8 workspace target")
        pool = self._pool()
        free = release_cache()
        # False selects synchronous host streaming with no permanent HBM heads.
        while pool and pool.resident and free < target:
            estimate = free
            while pool.resident and estimate < target:
                key = next(reversed(pool.resident))
                module = self.modules[key[0]]
                start = key[1] * module.num_experts
                self.parked.append((key, module, slice(start, start + module.num_experts)))
                del pool.resident[key]
                estimate += self.head_gib
            free = release_cache()
        return free

    @torch.inference_mode()
    def restore(self, floor, release_cache):
        if not math.isfinite(floor) or floor < 0:
            raise ValueError("Invalid W8A8 generation memory floor")
        pool = self._pool()
        if pool is False:
            return 0
        initial = len(pool.resident)
        free = release_cache()
        while self.parked and free - self.head_gib >= floor:
            try:
                pool.restore_resident(*self.parked[-1])
            except RuntimeError as exc:
                if not isinstance(exc, torch.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                    raise
                break
            self.parked.pop()
            free -= self.head_gib
        # Account for allocator rounding and larger subsequent generation grids.
        if len(pool.resident) != initial:
            free = release_cache()
        if free < floor:
            self.lend(floor, release_cache)
        if self.parked:
            # Every key must have a valid execution path before the next forward.
            pool.demote_parked(self.model, self.parked)
            self.parked.clear()
        return max(0, len(pool.resident) - initial)
