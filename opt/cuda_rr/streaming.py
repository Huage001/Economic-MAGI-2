"""Bounded RedRoman staging for CUDA. One immutable byte slab per local head.

The CUDA GMM unpacks S4 inside the kernel. Only host-resident heads need
staging slots. Each slot has a DMA completion event and a last-reader event.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
import time
from typing import NamedTuple
import warnings

import torch
from torch import nn
from safetensors import safe_open

from magi2_int4.convert import confined
from magi2_int4.quant import shapes

GIB = 1 << 30


class Projection(NamedTuple):
    w: torch.Tensor
    scale: torch.Tensor
    inv: torch.Tensor | None


@dataclass(frozen=True)
class Layout:
    fields: tuple
    nbytes: int

    @classmethod
    def for_head(cls, moe, dtype, smooth, transform):
        offset, fields = 0, []
        for key, n, k in (("W_gate_up", 2*moe.d_expert, moe.d_head),
                          ("W_down", moe.d_head, moe.d_expert)):
            for field, (shape, src) in shapes(moe.num_experts, n, k, smooth=smooth).items():
                dst = {"q": torch.uint8, "scale": dtype, "inv": torch.float32}[field]
                size = math.prod(shape) * dst.itemsize
                fields.append((key, field, shape, src, dst, offset, size))
                offset += size
        if transform:
            size = moe.d_head**2 * 2
            fields.append(("transform", "transform", (moe.d_head, moe.d_head),
                           torch.bfloat16, torch.bfloat16, offset, size))
            offset += size
        return cls(tuple(fields), offset)

    def views(self, slab):
        if slab.ndim != 1 or slab.dtype != torch.uint8 or not slab.is_contiguous() or slab.numel() < self.nbytes:
            raise ValueError("Invalid RedRoman head storage")
        result = {}
        for key, field, shape, _, dtype, offset, size in self.fields:
            result.setdefault(key, {})[field] = slab.narrow(0, offset, size).view(dtype).view(shape)
        return result


class SlabHead(nn.Module):
    def __init__(self, layout, slab, dtype):
        super().__init__()
        self.layout, self.compute_dtype = layout, dtype
        self.register_buffer("slab", slab)

    def unpack_views(self, slab):
        fields = self.layout.views(slab)
        def projection(bank):
            return Projection(bank["q"], bank["scale"], bank.get("inv"))
        return (projection(fields["W_gate_up"]), projection(fields["W_down"]),
                fields.get("transform", {}).get("transform"))

    def for_device(self, device):
        return self.unpack_views(self.slab.to(device, non_blocking=True))


def _storage(nbytes, pin):
    if pin:
        try:
            return torch.empty(nbytes, dtype=torch.uint8, device="cpu", pin_memory=True)
        except RuntimeError as exc:
            warnings.warn(f"Pinned allocation failed, using pageable RedRoman memory: {exc}", stacklevel=2)
    return torch.empty(nbytes, dtype=torch.uint8, device="cpu")


def read_head(root, desc, name, moe, head, dtype, *, pin=False, reader=None):
    """Read shards into their final locations, including partial head intervals."""
    from .loader import _fill_bank
    matrix = desc.get("input_matrices", {}).get(name+".W_gate_up", {}).get(str(head))
    layout = Layout.for_head(moe, dtype, desc["smooth"], matrix is not None)
    slab = _storage(layout.nbytes, pin)
    views = layout.views(slab)
    for key, n, k in (("W_gate_up", 2*moe.d_expert, moe.d_head), ("W_down", moe.d_head, moe.d_expert)):
        _fill_bank(root, desc, name+"."+key, (moe.num_heads*moe.num_experts, n, k),
                   head*moe.num_experts, moe.num_experts, views[key], reader=reader)
    if matrix is not None:
        with safe_open(str(confined(root, matrix)), framework="pt", device="cpu") as f:
            t = f.get_tensor("transform")
            if t.shape != (moe.d_head, moe.d_head) or t.dtype != torch.bfloat16 or not torch.isfinite(t).all():
                raise ValueError(f"Invalid transform for {name} head {head}")
            views["transform"]["transform"].copy_(t)
    return SlabHead(layout, slab, dtype)


def placement(count, head_bytes, budget, depth):
    """Interleave the resident heads across layers and account for DMA slots."""
    if min(count, head_bytes, depth) <= 0 or budget < 0:
        raise ValueError("Invalid RedRoman memory budget or staging depth")
    capacity = budget // head_bytes
    if capacity >= count:
        return set(range(count))
    if capacity < min(depth, count):
        raise RuntimeError("Insufficient CUDA memory for the RedRoman prefetch ring and activation reserve")
    keep = max(0, capacity-depth)
    return {i*count//keep for i in range(keep)}


def bounded_map(fn, inputs, workers):
    """Executor.map on Python 3.12 retains an unbounded queue of 408 MiB slabs."""
    it = iter(inputs)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rr-read") as pool:
        tasks = deque()
        for _ in range(min(workers, len(inputs))):
            tasks.append(pool.submit(fn, next(it)))
        while tasks:
            yield tasks.popleft().result()
            item = next(it, None)
            if item is not None:
                tasks.append(pool.submit(fn, item))


class CudaHeadPool:
    is_rr_pool = True

    def __init__(self, heads, device, depth):
        self.heads, self.device, self.depth = tuple(heads), device, depth
        self.total_heads = len(heads)
        self.max_bytes = max(h.layout.nbytes for h in heads)
        self.copy_stream = torch.cuda.Stream(device=device)
        self.slots, self.ready, self.free = [], [], []
        self.pending = {}
        self.active = None
        self.steps = self.copies = self.bytes_copied = 0
        self.refresh()

    def refresh(self):
        # Int4Residency replaces module buffers, never the owning modules.
        self.streamed = tuple(h for h in self.heads if h.slab.device.type == "cpu")
        self.host_count = len(self.streamed)
        self.hbm_count = self.total_heads-self.host_count
        self.pinned = sum(h.slab.is_pinned() for h in self.streamed)

    def stats(self):
        return dict(type=type(self).__name__, resident_heads=self.hbm_count, streamed_heads=self.host_count,
                    total_local_heads=self.total_heads, pinned_heads=self.pinned, slots=len(self.slots),
                    slot_bytes=self.max_bytes, depth=self.depth, compute_steps=self.steps,
                    h2d_heads=self.copies, h2d_bytes=self.bytes_copied)

    def workspace_gib(self, host_count):
        return min(host_count, self.depth)*self.max_bytes/GIB

    def _schedule(self, slot):
        if self.cursor >= self.host_count:
            return
        head = self.streamed[self.cursor]
        stream = self.copy_stream
        with torch.cuda.stream(stream):
            if self.free[slot] is not None:
                stream.wait_event(self.free[slot])
            self.slots[slot][:head.slab.numel()].copy_(head.slab, non_blocking=True)
            self.ready[slot].record(stream)
        self.cursor += 1
        self.copies += 1
        self.bytes_copied += head.slab.nbytes
        self.pending[head] = slot

    def begin(self):
        if self.pending or self.active is not None:
            raise RuntimeError("Unfinished RedRoman step")
        self.steps += 1
        self.cursor = 0
        if not self.host_count:
            return
        # Allocate on the producer stream. On reuse wait for the consumer's
        # last kernel, including across denoising steps.
        needed = min(self.depth, self.host_count)
        if not self.slots:
            with torch.cuda.stream(self.copy_stream):
                self.slots = [torch.empty(self.max_bytes, dtype=torch.uint8, device=self.device) for _ in range(needed)]
                self.ready = [torch.cuda.Event() for _ in self.slots]
                self.free = [None] * needed
        for slot in range(needed):
            self._schedule(slot)

    def take(self, head):
        if head.slab.device == self.device:
            return head.unpack_views(head.slab)
        if self.active is not None or head not in self.pending:
            raise RuntimeError("Unexpected RedRoman head order")
        slot = self.pending.pop(head)
        self.active = (head, slot)
        torch.cuda.current_stream(self.device).wait_event(self.ready[slot])
        return head.unpack_views(self.slots[slot])

    def release(self, head):
        if head.slab.device == self.device:
            return
        if self.active is None or self.active[0] is not head:
            raise RuntimeError("Unpaired RedRoman release")
        _, slot = self.active
        self.active = None
        if self.free[slot] is None:
            self.free[slot] = torch.cuda.Event()
        self.free[slot].record(torch.cuda.current_stream(self.device))
        self._schedule(slot)

    def end(self, aborted=False):
        if aborted:
            self.release_workspace()
        elif self.pending or self.active is not None or self.cursor != self.host_count:
            self.release_workspace()
            raise RuntimeError("RedRoman step did not consume all prefetched heads")

    def release_workspace(self):
        if not self.slots:
            return
        # A failed kernel launch may have skipped release(). A request boundary
        # is the only place we drain both queues, never per layer or per head.
        torch.cuda.synchronize(self.device)
        self.pending.clear()
        self.active = None
        self.slots.clear()
        self.ready.clear()
        self.free.clear()

    close = release_workspace


def stream_settings(ws):
    """Resolve the staging budget identically for preflight and the live pool."""
    if ws not in (1, 2, 4, 8):
        raise ValueError("RedRoman streaming requires 1, 2, 4 or 8 ranks")
    reserve = float(os.getenv("MAGI2_RR_RESERVE_GIB", str({1: 20, 2: 16, 4: 14, 8: 10.5}[ws])))
    depth = int(os.getenv("MAGI2_RR_PREFETCH", "2"))
    threads = int(os.getenv("MAGI2_RR_LOAD_THREADS", str(max(2, 8 // ws))))
    pin = os.getenv("MAGI2_RR_PIN", "1")
    if pin not in ("0", "1"):
        raise ValueError("MAGI2_RR_PIN must be 0 or 1")
    if not math.isfinite(reserve) or reserve < 0 or not 1 <= depth <= 4 or not 1 <= threads <= 16:
        raise ValueError("Expected nonnegative RR reserve, prefetch depth 1..4 and load threads 1..16")
    return reserve, depth, threads, pin == "1"


def materialize(model, device):
    """Called once, after Qwen/VAEs and optional resident SR establish their budgets."""
    from .loader import bind_methods
    from inference.infra import parallel
    from inference.utils import print_rank_0
    from .reader import native_reader
    root, desc, owners, dtype = model._rr_pending
    start = time.perf_counter()
    device = torch.device(device)
    ws = parallel.world_size()
    reserve, depth, threads, pin = stream_settings(ws)
    reader = native_reader()
    tasks = [(name, m, h) for name, m in owners
             for h in range(m.head_start, min(m.head_start + m.local_heads, m.num_heads))]
    if getattr(model, "_is_nvfp4", False):
        from .nvfp4 import layout_for, read_head as load
        max_bytes = max(layout_for(m.num_experts, m.d_expert, m.d_head, desc).nbytes for _, m in owners)
    else:
        load = read_head
        max_bytes = max(Layout.for_head(m, dtype, desc["smooth"], bool(desc.get("input_matrices"))).nbytes
                        for _, m in owners)
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info(device)[0]
    resident = placement(len(tasks), max_bytes, free-math.ceil(reserve*GIB), depth)
    for name, m in owners:
        bind_methods(m, dtype)
        m.rr_heads = nn.ModuleList()

    def read(task):
        name, m, h = task
        with torch.cuda.device(device), torch.no_grad():
            return load(root, desc, name, m, h, dtype, pin=pin, reader=reader)

    heads, uploads = [], deque()
    for i, head in enumerate(bounded_map(read, tasks, threads)):
        if i in resident:
            if len(uploads) == 2:
                uploads.popleft().synchronize()
            try:
                head.slab = head.slab.to(device, non_blocking=True)
            except torch.cuda.OutOfMemoryError:
                # Keep this complete immutable slab on the host. Do not
                # retry a partially uploaded bank or reread from disk.
                resident.discard(i)
                torch.cuda.empty_cache()
            else:
                uploads.append(torch.cuda.current_stream(device).record_event())
        tasks[i][1].rr_heads.append(head)
        heads.append(head)
    torch.cuda.current_stream(device).synchronize()
    model._expert_pool = pool = CudaHeadPool(heads, device, depth)
    model._rr_resident_heads = pool.hbm_count
    del model._rr_pending
    print_rank_0(f"[cuda_stream] EP{ws} {pool.hbm_count}/{len(heads)} GPU, {pool.pinned}/{pool.host_count} pinned, "
                 f"reader={'rust' if reader else 'safetensors'}, slots={depth}, load={time.perf_counter()-start:.2f}s")
    return pool
