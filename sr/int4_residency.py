"""Lend complete packed RedRoman heads to SR without repacking or rereading the checkpoint.

Supports both:
  - Legacy PackedHead (MAGI2_RR_ENGINE=w4a16): buffers registered on moe.rr_heads
  - Ascend C FP16-NZ pool (MAGI2_RR_ENGINE=w4a16_nz): raw packed heads in RedRomanFP16NZPool.items
    plus transient 3.00 GiB FP16-NZ unpack slots freed before lending and reserved on restore.
"""
from __future__ import annotations

import math

import torch

GIB = 1 << 30
RR_NZ_SLOTS_GIB = 3.0
RR_H2D_SLOTS_GIB = 0.8


def _to_host_mirror(tensor: torch.Tensor, *, pin: bool) -> torch.Tensor:
    host = tensor.cpu()
    if pin and host.device.type == "cpu":
        try:
            host = host.pin_memory()
        except Exception:
            pass
    return host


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
        self._pool = None

        pool = getattr(model, "_expert_pool", None)
        if pool is not None and pool is not False and getattr(pool, "is_rr_pool", False) and not getattr(pool, "is_rust_engine", False):
            self._pool = pool
            for i, item in enumerate(pool.items):
                (gu_q, gu_s), (dn_q, dn_s) = item
                tensors = (gu_q, gu_s, dn_q, dn_s)
                if len({t.device for t in tensors}) != 1:
                    raise ValueError("Expected a complete RedRoman FP16-NZ head on one device")
                self.sizes.append(sum(t.nbytes for t in tensors) / GIB)
                if tensors[0].device.type == "cpu":
                    self.host[i] = item
                    self.parked.append(i)
                elif tensors[0].device == self.device:
                    self.resident.append(i)
                else:
                    raise ValueError(f"Unexpected RedRoman head device {tensors[0].device}")
            if not self.sizes:
                raise ValueError("No RedRoman heads found in RedRomanFP16NZPool")
            self._sync_pool_counts()
            return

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

    def _sync_pool_counts(self):
        if self._pool is not None:
            self._pool.hbm_count = len(self.resident)
            self._pool.host_count = len(self.parked)
            self._pool.unique_hbm_gib = sum(self.sizes[i] for i in self.resident)
        self.model._rr_resident_heads = len(self.resident)

    def _head_count(self):
        return len(self.sizes)

    def stats(self):
        # The HTTP status handler can run while the worker moves a head.
        resident, mirrored = tuple(self.resident), tuple(self.host)
        return dict(resident_heads=len(resident), streamed_heads=self._head_count() - len(resident),
                    resident_gib=round(sum(self.sizes[i] for i in resident), 3),
                    host_mirror_gib=round(sum(self.sizes[i] for i in mirrored), 3))

    def _assign(self, i, tensors):
        if self._pool is not None:
            self._pool.items[i] = tensors
            return
        for (module, name), value in zip(self.slots[i], tensors, strict=True):
            setattr(module, name, value)

    def _snapshot_host(self, i):
        if self._pool is not None:
            (gu_q, gu_s), (dn_q, dn_s) = self._pool.items[i]
            pin = self.device.type == "npu"
            return (
                (_to_host_mirror(gu_q, pin=pin), _to_host_mirror(gu_s, pin=pin)),
                (_to_host_mirror(dn_q, pin=pin), _to_host_mirror(dn_s, pin=pin)),
            )
        return tuple(getattr(module, name).cpu() for module, name in self.slots[i])

    def _stage_to_device(self, i):
        if self._pool is not None:
            (gu_q, gu_s), (dn_q, dn_s) = self.host[i]
            return (
                (gu_q.to(self.device), gu_s.to(self.device)),
                (dn_q.to(self.device), dn_s.to(self.device)),
            )
        return tuple(t.to(self.device) for t in self.host[i])

    @torch.inference_mode(False)
    @torch.no_grad()
    def lend(self, target, release_cache):
        """Return measured free GiB after lending only the necessary whole heads."""
        if not math.isfinite(target) or target < 0:
            raise ValueError("Invalid INT4 workspace target")
        if self._pool is not None and hasattr(self._pool, "release_workspace"):
            self._pool.release_workspace()
        free = release_cache()
        while self.resident and free < target:
            estimate = free
            while self.resident and estimate < target:
                i = self.resident[-1]
                if i not in self.host:
                    # A blocking copy completes every buffer before changing
                    # placement. Later requests can reuse the same host mirror.
                    self.host[i] = self._snapshot_host(i)
                self._assign(i, self.host[i])
                self.parked.append(self.resident.pop())
                self._sync_pool_counts()
                estimate += self.sizes[i]
            free = release_cache()
        return free

    @torch.inference_mode(False)
    @torch.no_grad()
    def restore(self, floor, release_cache):
        """Stage whole heads above the free-memory floor. Overflow stays streamable."""
        if not math.isfinite(floor) or floor < 0:
            raise ValueError("Invalid INT4 generation memory floor")
        initial = len(self.resident)
        # For RedRomanFP16NZPool, reserve room for the transient 3.0 GiB FP16-NZ unpack slots
        # (+ 0.8 GiB H2D staging whenever any heads remain parked) when slots are currently released.
        slots_reserve = 0.0
        if self._pool is not None and not getattr(self._pool, "slots", None):
            slots_reserve = RR_NZ_SLOTS_GIB
        eff_floor = floor + slots_reserve + (RR_H2D_SLOTS_GIB if (self._pool is not None and self.parked) else 0.0)
        free = release_cache()
        if free < eff_floor:
            self.lend(eff_floor, release_cache)
            return 0
        if not self.parked or free - self.sizes[self.parked[-1]] < eff_floor:
            return 0
        while self.parked:
            i = self.parked[-1]
            remaining_after = len(self.parked) - 1
            need_floor = floor + slots_reserve + (RR_H2D_SLOTS_GIB if (self._pool is not None and remaining_after > 0) else 0.0)
            if free - self.sizes[i] < need_floor:
                break
            try:
                # Build the complete tuple before touching any module/slot. A failed
                # partial transfer must leave a complete CPU head.
                self._assign(i, self._stage_to_device(i))
            except RuntimeError as exc:
                if not isinstance(exc, torch.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                    raise
                break
            self.resident.append(self.parked.pop())
            self._sync_pool_counts()
            free -= self.sizes[i]
        # Recheck after restaging: allocator rounding and communication
        # workspaces can reduce free memory below the calculated estimate.
        final_floor = floor + slots_reserve + (RR_H2D_SLOTS_GIB if (self._pool is not None and self.parked) else 0.0)
        if release_cache() < final_floor:
            self.lend(final_floor, release_cache)
        return max(0, len(self.resident) - initial)
