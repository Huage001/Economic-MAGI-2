"""Lend whole MXFP4 heads to resident SR without rereading the checkpoint."""
from __future__ import annotations

import math

import torch

GIB = 1 << 30


class MXFP4Residency:
    """Lend complete MXFP4+H32 heads (Python or Pure-Rust engine) to SR on 1/2/4/8 Ascend 950 devices."""

    def __init__(self, model, device):
        self.model = model
        self.device = torch.device(device)
        self.rust_pool = getattr(model, "_rust_mxfp4_pool", None)
        self.parked = []
        self.resident = []
        self.entries = []  # (moe_mod, h)
        self.sizes = []
        self.host = {}
        if self.rust_pool is not None:
            # The Rust arena owns both the HBM allocation and the pinned host mirror.
            return
        for moe in model.modules():
            if not getattr(moe, "_is_mxfp4", False):
                continue
            for h in range(len(moe._mx_gu)):
                gu = moe._mx_gu[h]
                dn = moe._mx_dn[h]
                if gu is None or dn is None:
                    continue
                tensors = tuple(t for t in (*gu, *dn) if t is not None)
                if not tensors or len({t.device for t in tensors}) != 1:
                    raise ValueError("Expected a complete MXFP4 head on one device")
                i = len(self.entries)
                self.entries.append((moe, h))
                self.sizes.append(sum(t.nbytes for t in tensors) / GIB)
                if tensors[0].device.type == "cpu":
                    self.host[i] = (gu, dn)
                    self.parked.append(i)
                elif tensors[0].device == self.device:
                    self.resident.append(i)
                else:
                    raise ValueError(f"Unexpected MXFP4 head device {tensors[0].device}")
        if not self.entries:
            raise ValueError("No MXFP4 heads found")

    def stats(self):
        if self.rust_pool is not None:
            return self.rust_pool.residency_stats()
        resident, mirrored = tuple(self.resident), tuple(self.host)
        return dict(
            resident_heads=len(resident),
            streamed_heads=len(self.entries) - len(resident),
            resident_gib=round(sum(self.sizes[i] for i in resident), 3),
            host_mirror_gib=round(sum(self.sizes[i] for i in mirrored), 3),
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def lend(self, target, release_cache):
        if not math.isfinite(target) or target < 0:
            raise ValueError("Invalid MXFP4 workspace target")
        if self.rust_pool is not None:
            return self.rust_pool.lend(target, release_cache)
        free = release_cache()
        while self.resident and free < target:
            est = free
            while self.resident and est < target:
                i = self.resident[-1]
                moe, h = self.entries[i]
                if i not in self.host:
                    gu = tuple(t.cpu() if t is not None else None for t in moe._mx_gu[h])
                    dn = tuple(t.cpu() if t is not None else None for t in moe._mx_dn[h])
                    self.host[i] = (gu, dn)
                moe._mx_gu[h], moe._mx_dn[h] = self.host[i]
                self.parked.append(self.resident.pop())
                est += self.sizes[i]
            free = release_cache()
        return free

    @torch.inference_mode(False)
    @torch.no_grad()
    def restore(self, floor, release_cache):
        if not math.isfinite(floor) or floor < 0:
            raise ValueError("Invalid MXFP4 generation memory floor")
        if self.rust_pool is not None:
            return self.rust_pool.restore(floor, release_cache)
        initial = len(self.resident)
        free = release_cache()
        if free < floor:
            self.lend(floor, release_cache)
            return 0
        while self.parked:
            i = self.parked[-1]
            if free - self.sizes[i] < floor:
                break
            moe, h = self.entries[i]
            hgu, hdn = self.host[i]
            try:
                dgu = tuple(t.to(self.device) if t is not None else None for t in hgu)
                ddn = tuple(t.to(self.device) if t is not None else None for t in hdn)
                moe._mx_gu[h], moe._mx_dn[h] = dgu, ddn
            except RuntimeError as exc:
                if not isinstance(exc, torch.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                    raise
                break
            self.resident.append(self.parked.pop())
            free -= self.sizes[i]
        if release_cache() < floor:
            self.lend(floor, release_cache)
        return max(0, len(self.resident) - initial)
