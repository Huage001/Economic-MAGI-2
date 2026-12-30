"""Lend complete packed RedRoman heads to SR without repacking or rereading the checkpoint."""
from __future__ import annotations

import math
import os

import torch

GIB = 1 << 30


class Int4Residency:
    """Rank-local placement of immutable, independently streamable RedRoman heads."""

    def __init__(self, model, device):
        self.model = model
        self.device = torch.device(device)
        self.parked = []
        self.resident = []
        self.slots = []
        self.sizes = []
        self.host = {}
        pool = getattr(model, "_expert_pool", None)
        self.pool = pool if getattr(pool, "is_rr_pool", False) else None
        for moe in model.modules():
            for head in getattr(moe, "rr_heads", ()):
                # Remember buffer slots, never the accelerator tensors. Retaining
                # old tensors here would prevent the allocator from reclaiming them.
                # named_buffers skips optional None transforms and inverse scales.
                slots = [(module, name) for module in head.modules()
                         for name, _ in module.named_buffers(recurse=False)]
                tensors = tuple(getattr(module, name) for module, name in slots)
                if not tensors or len({t.device for t in tensors}) != 1:
                    raise ValueError("Expected a complete RedRoman head on one device")
                i = len(self.slots)
                self.slots.append(slots)
                self.sizes.append(sum(t.nbytes for t in tensors) / GIB)
                if tensors[0].device.type == "cpu":
                    self.host[i] = tensors
                    self.parked.append(i)
                elif tensors[0].device == self.device:
                    self.resident.append(i)
                else:
                    raise ValueError(f"Unexpected RedRoman head device {tensors[0].device}")
        if not self.slots:
            raise ValueError("No RedRoman heads found")
        model._rr_resident_heads = len(self.resident)

    def _mirror(self, tensor):
        if self.pool is None or self.device.type != "cuda" or os.getenv("MAGI2_RR_PIN", "1") != "1":
            return tensor.cpu()
        from cuda_rr.streaming import _storage
        # Streaming heads have exactly one contiguous uint8 buffer. A blocking
        # D2H completes before changing ownership. Future loans reuse the mirror.
        return _storage(tensor.numel(), True).copy_(tensor)

    def _workspace(self, parked):
        return self.pool.workspace_gib(parked) if self.pool is not None else 0.0

    def _refresh(self):
        self.model._rr_resident_heads = len(self.resident)
        if self.pool is not None:
            self.pool.refresh()

    def stats(self):
        # The HTTP status handler can run while the worker moves a head.
        resident, mirrored = tuple(self.resident), tuple(self.host)
        return dict(resident_heads=len(resident), streamed_heads=len(self.slots) - len(resident),
                    resident_gib=round(sum(self.sizes[i] for i in resident), 3),
                    host_mirror_gib=round(sum(self.sizes[i] for i in mirrored), 3))

    def _assign(self, i, tensors):
        for (module, name), value in zip(self.slots[i], tensors, strict=True):
            setattr(module, name, value)

    @torch.inference_mode(False)
    @torch.no_grad()
    def lend(self, target, release_cache):
        """Return measured free GiB after lending only the necessary whole heads."""
        if not math.isfinite(target) or target < 0:
            raise ValueError("Invalid INT4 workspace target")
        if self.pool is not None:
            self.pool.release_workspace()
        free = release_cache()
        try:
            while self.resident and free < target:
                estimate = free
                while self.resident and estimate < target:
                    i = self.resident[-1]
                    if i not in self.host:
                        # A blocking copy completes every buffer before changing
                        # placement. Later requests can reuse the same host mirror.
                        self.host[i] = tuple(self._mirror(getattr(module, name)) for module, name in self.slots[i])
                    self._assign(i, self.host[i])
                    self.parked.append(self.resident.pop())
                    estimate += self.sizes[i]
                free = release_cache()
        finally:
            self._refresh()
        return free

    @torch.inference_mode(False)
    @torch.no_grad()
    def restore(self, floor, release_cache):
        """Stage whole heads above the free-memory floor. Overflow stays streamable."""
        if not math.isfinite(floor) or floor < 0:
            raise ValueError("Invalid INT4 generation memory floor")
        initial = len(self.resident)
        if self.pool is not None:
            self.pool.release_workspace()
        free = release_cache()
        if free < floor + self._workspace(len(self.parked)):
            # Parking a first head also creates demand for the staging ring.
            self.lend(floor + self._workspace(len(self.slots)), release_cache)
            return 0
        try:
            while self.parked:
                i = self.parked[-1]
                # The last promotion removes the last staging slot too.
                if free - self.sizes[i] < floor + self._workspace(len(self.parked)-1):
                    break
                try:
                    self._assign(i, tuple(t.to(self.device, non_blocking=self.pool is not None)
                                          for t in self.host[i]))
                except RuntimeError as exc:
                    if not isinstance(exc, torch.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                        raise
                    break
                self.resident.append(self.parked.pop())
                free -= self.sizes[i]
        finally:
            self._refresh()
        # Include allocator rounding and concurrent communication workspaces.
        if release_cache() < floor + self._workspace(len(self.parked)):
            self.lend(floor + self._workspace(len(self.slots)), release_cache)
        return max(0, len(self.resident) - initial)
