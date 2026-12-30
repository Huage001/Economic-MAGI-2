"""Bounded W8A8 expert residency and high-bandwidth pinned async host-to-NPU staging.

Extreme Ascend 950 W8A8 optimizations (inspired by SGLang & MindIE-SD):
- Uniformly Interleaved Residency (MAGI2_EXPERT_RESIDENT_LAYOUT=interleave):
  Spreads resident MoE heads evenly across all 36 MoE layers (head h=0 of every layer first,
  then h=1 uniformly) so every layer computes resident head 0 + Attention + shared MLP while
  streaming head 1 asynchronously over PCIe — hiding nearly 100% of PCIe transfer latency!
- Direct Pinned Host Experts + Pure Hardware Stream Pipelining (MAGI2_PIN_EXPERTS=auto|all):
  On 8 cards (<=48 streamed heads/rank), pins streamed INT8 weights directly once at startup
  and schedules non-blocking DMA directly on self.stream with hardware wait_event — eliminating
  the 0.75 GiB/head CPU memcpy AND CPU synchronize stall of staging buffers!
- Adaptive max HBM residency (MAGI2_EXPERT_RESIDENT_GIB=auto or numeric GiB).
- Pre-cast BF16 scales once at init (eliminating per-step CPU allocations).
"""

from concurrent.futures import ThreadPoolExecutor
import os
import math
from statistics import median
import torch

from .w8a8_moe import Weight, stage_head

GIB = 1 << 30


def limits(n, per_head, free, resident, reserve, prefetch, max_slots=None):
    if not (math.isfinite(resident) and math.isfinite(reserve) and resident >= 0 and reserve >= 0):
        raise ValueError("Invalid expert memory budget")
    usable = max(0, int((free - reserve * GIB) // per_head))
    target = min(n, int(resident * GIB // per_head))
    if usable >= n and target == n:
        return n, 0
    if max_slots is None:
        max_slots = max(2, int(os.getenv("MAGI2_PREFETCH_SLOTS", "3" if ("950" in (torch.npu.get_device_name(0) if hasattr(torch, "npu") and torch.npu.is_available() else "")) else "2")))
    slots = min(max_slots, n) if prefetch and usable >= 2 else 0
    if slots and usable < slots:
        slots = usable
    keep = min(target, max(0, usable - max(1, slots))) if slots else min(target, usable)
    return keep, min(slots, n - keep)


def _select_resident_indices(items: list, keep: int, layout: str) -> set[int]:
    """Select `keep` indices into `items` to keep permanently in HBM."""
    n = len(items)
    if keep <= 0:
        return set()
    if keep >= n:
        return set(range(n))
    if layout != "interleave":
        return set(range(keep))

    # Group indices by local head index h (0, 1, ...) preserving layer order within each group.
    by_h: dict[int, list[int]] = {}
    for idx, (key, _m, _span, _parts) in enumerate(items):
        h = key[1]
        by_h.setdefault(h, []).append(idx)

    chosen: set[int] = set()
    rem = keep
    for h in sorted(by_h):
        if rem <= 0:
            break
        group = by_h[h]
        g_len = len(group)
        take = min(rem, g_len)
        if take == g_len:
            chosen.update(group)
        else:
            # Uniform Bresenham spacing across all layers for maximum PCIe overlap window.
            for k in range(take):
                pos = int((k + 0.5) * g_len / take)
                pos = min(g_len - 1, max(0, pos))
                chosen.add(group[pos])
        rem = keep - len(chosen)

    # Defensive top-up if rounding collided (cannot happen for take <= g_len, kept for safety).
    for idx in range(n):
        if len(chosen) >= keep:
            break
        chosen.add(idx)
    return chosen


def _host_head(module, span):
    """Keep host views in GMM order and convert the scales once per streamed head."""
    parts = []
    for name in ("W_gate_up", "W_down"):
        q = getattr(module, name)[span].transpose(1, 2)
        scale = getattr(module, name + "_scale")[span].to(torch.bfloat16).contiguous()
        if q.device.type != "cpu" or not q.is_contiguous():
            raise ValueError("Expected host W8A8 expert weights in contiguous K,N order")
        parts.append(Weight(q, scale))
    return parts


class ExpertPool:
    @staticmethod
    def for_model(model, device):
        res_env = os.getenv("MAGI2_EXPERT_RESIDENT_GIB", "0").strip().lower()
        prefetch = os.getenv("MAGI2_PREFETCH", "0") == "1"
        if res_env in ("0", "0.0", "") and not prefetch:
            return False
        modules = [layer.mlp.moe_mlp for layer in model.block.layers if hasattr(layer.mlp, "moe_mlp")]
        if not modules or any(getattr(m, "W_gate_up", None) is None or m.W_gate_up.dtype != torch.int8 for m in modules):
            return False
        default_res = "11" if modules[0].local_heads <= 2 else "18"
        reserve = float(os.getenv("MAGI2_HBM_RESERVE_GIB", default_res))
        if res_env == "auto":
            free, _ = torch.npu.mem_get_info(device)
            resident = max(0.0, free / GIB - reserve)
        else:
            resident = float(res_env)
        return ExpertPool(modules, device, resident, reserve, prefetch)

    def __init__(self, modules, device, resident, reserve, prefetch):
        self.device = device
        self.stream = None
        self.executor = None
        self.positions, self.items, self.resident = {}, [], {}
        self.pending, self.done = {}, {}
        self.slots = []
        self._pinned_staging = []
        self._direct_async = False
        self._wait_events = []
        self._profile_wait = (
            os.getenv("MAGI2_PROFILE_MOE_WAIT", "0") == "1"
            and (torch.distributed.get_rank() == 0 if torch.distributed.is_initialized()
                 else os.getenv("RANK", "0") == "0")
        )
        self.step = 0
        size = None
        for m in modules:
            for h in range(min(m.local_heads, max(0, m.num_heads - m.head_start))):
                span = slice(h * m.num_experts, (h + 1) * m.num_experts)
                key = id(m), h
                parts = _host_head(m, span)
                nbytes = sum(w.q.nbytes + w.scale.nbytes for w in parts)
                if size is not None and size != nbytes:
                    raise ValueError("Mixed expert sizes cannot share slots")
                size = nbytes
                self.items.append((key, m, span, parts))

        free, _ = torch.npu.mem_get_info(device)
        keep, count = limits(len(self.items), size or 1, free, resident, reserve, prefetch)
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            # Align resident head count across all ranks so interleaved layer schedules stay in lockstep at HCCL.
            kc = torch.tensor([keep, count], dtype=torch.int64, device=device)
            torch.distributed.all_reduce(kc, op=torch.distributed.ReduceOp.MIN)
            keep, count = int(kc[0].item()), int(kc[1].item())
        layout = os.getenv("MAGI2_EXPERT_RESIDENT_LAYOUT", "interleave").strip().lower()
        chosen = _select_resident_indices(self.items, keep, layout)

        streamed = []
        for idx, item in enumerate(self.items):
            key, m, span, _ = item
            if idx in chosen:
                self.resident[key] = stage_head(m, span, device, nz=True)
            else:
                streamed.append(item)
        # Avoid page-locking GBs of host memory during the handoff after SR.
        # Keep only the heads still resident in this dictionary. When a head
        # becomes streamed, transfer its buffers into items without copying.
        self._restore_host = {}
        if (os.getenv("MAGI2_RESIDENT_SR", "0") == "1"
                and os.getenv("MAGI2_PREPIN_RESTORE", "1") == "1"
                and os.getenv("MAGI2_PIN_EXPERTS", "auto") == "all"):
            for key, _module, _span, parts in self.items:
                if key not in self.resident:
                    continue
                try:
                    self._restore_host[key] = tuple(Weight(w.q.pin_memory(), w.scale.pin_memory()) for w in parts)
                except RuntimeError as exc:
                    print(f"[magi2] pinned restore limited after {len(self._restore_host)} heads: {exc}", flush=True)
                    break
            print(f"[magi2] prepared restore buffers for {len(self._restore_host)} resident heads", flush=True)
        self.items = streamed
        self.positions = {item[0]: i for i, item in enumerate(self.items)}

        pin_env = os.getenv("MAGI2_PIN_EXPERTS", "auto").strip().lower()
        if pin_env == "auto":
            # On 950DT (2.2 TiB RAM, 48.6 GB/s pinned DMA), pin all streamed heads directly.
            is_950 = device.type == "npu" and "950" in torch.npu.get_device_name(device)
            pin_mode = "all" if (len(self.items) <= 48 or is_950) else "staging"
        else:
            pin_mode = pin_env

        pinned_direct = 0
        if count and self.items:
            if pin_mode == "all":
                # Pin streamed host INT8 tensors directly (dedup by data_ptr for cycle40!),
                # enabling ZERO CPU memcpy and pure hardware stream pipelining!
                pin_cache: dict[tuple[int, int], torch.Tensor] = {}

                def _pin_once(t: torch.Tensor) -> torch.Tensor:
                    ck = (t.data_ptr(), t.nbytes)
                    hit = pin_cache.get(ck)
                    if hit is not None:
                        return hit
                    pt = t.pin_memory()
                    pin_cache[ck] = pt
                    return pt

                new_items = []
                all_ok = True
                for key, m, span, parts in self.items:
                    try:
                        p_parts = [Weight(_pin_once(w.q), _pin_once(w.scale)) for w in parts]
                        pinned_direct += 1
                    except Exception:
                        all_ok = False
                        p_parts = parts
                    new_items.append((key, m, span, p_parts))
                self.items = new_items
                if all_ok:
                    self._direct_async = True
                else:
                    pin_mode = "staging"

            if pin_mode == "staging" and not self._direct_async:
                try:
                    for _ in range(count):
                        self._pinned_staging.append(
                            tuple(
                                Weight(
                                    torch.empty_like(w.q, pin_memory=True),
                                    torch.empty_like(w.scale, pin_memory=True),
                                )
                                for w in self.items[0][3]
                            )
                        )
                except Exception:
                    self._pinned_staging.clear()

            self.stream = torch.npu.Stream(device=device)
            if not self._direct_async:
                self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi2_h2d")
            with torch.npu.stream(self.stream):
                for _ in range(count):
                    self.slots.append(
                        tuple(
                            Weight(
                                torch.empty_like(w.q, device=device),
                                torch.empty_like(w.scale, device=device, dtype=torch.bfloat16),
                            )
                            for w in self.items[0][3]
                        )
                    )
        pin_desc = (
            f"pinned_direct={pinned_direct}"
            if self._direct_async
            else (f"pinned_staging={len(self._pinned_staging)}" if self._pinned_staging else "unpinned")
        )
        print(
            f"[magi2] expert heads resident={len(self.resident)}/{len(self.resident) + len(self.items)} "
            f"(layout={layout}), slots={count} ({pin_desc}), "
            f"additional HBM={(len(self.resident) + count) * (size or 0) / GIB:.2f} GiB, reserve={reserve:g} GiB",
            flush=True,
        )

    @torch.inference_mode()
    def restore_resident(self, key, module, span):
        if key in self.resident or self.pending:
            raise RuntimeError("Expected an idle pool and a previously lent head")
        parts = self._restore_host.get(key)
        if parts is None:
            self.resident[key] = stage_head(module, span, self.device, nz=True)
            return
        use_nz = self.device.type == "npu" and os.getenv("MAGI2_MOE_RESIDENT_NZ", "0" if "950" in torch.npu.get_device_name(self.device) else "1") == "1"
        weights = []
        for part in parts:
            q = part.q.to(device=self.device, non_blocking=True)
            if use_nz:
                import torch_npu
                q = torch_npu.npu_format_cast(q, 29)
            weights.append(Weight(q, part.scale.to(device=self.device, non_blocking=True)))
        self.resident[key] = tuple(weights)

    @torch.inference_mode()
    def demote_parked(self, model, parked):
        """Add borrowed heads back as streamed heads between jobs, retaining the running DMA pool."""
        if self.pending:
            raise RuntimeError("Cannot change the expert schedule during a forward")
        if not parked:
            return 0
        order = {id(layer.mlp.moe_mlp): i for i, layer in enumerate(model.block.layers)
                 if hasattr(layer.mlp, "moe_mlp")}
        seen = set(self.positions) | set(self.resident)
        added = []
        for key, module, span in parked:
            mid, h = key
            if (mid != id(module) or mid not in order or key in seen
                    or not 0 <= h < min(module.local_heads, module.num_heads - module.head_start)
                    or span != slice(h * module.num_experts, (h + 1) * module.num_experts)):
                raise ValueError(f"Invalid or duplicate parked expert {key}")
            seen.add(key)
            parts = self._restore_host.get(key)
            if parts is None:
                parts = _host_head(module, span)
                if self._direct_async:
                    parts = [Weight(w.q.pin_memory(), w.scale.pin_memory()) for w in parts]
            added.append((key, module, span, parts))

        # Commit only after all pins succeed. Reuse every existing item and preserve
        # the per-slot consumer events so the next begin() still fences slot reuse.
        items = sorted(self.items + added, key=lambda item: (order[item[0][0]], item[0][1]))
        positions = {item[0]: i for i, item in enumerate(items)}
        self.items[:] = items
        self.positions = positions
        for key, _, _, _ in added:
            self._restore_host.pop(key, None)
        return len(added)

    @torch.inference_mode()
    def _load(self, i, consumed):
        torch.npu.set_device(self.device)
        slot_idx = i % len(self.slots)
        dest = self.slots[slot_idx]
        srcs = self.items[i][3]
        if self._pinned_staging:
            stage = self._pinned_staging[slot_idx]
            if consumed is not None:
                consumed.synchronize()
            for st, src in zip(stage, srcs):
                st.q.copy_(src.q)
                st.scale.copy_(src.scale)
            srcs = stage
            consumed = None
        with torch.npu.stream(self.stream):
            if consumed is not None:
                self.stream.wait_event(consumed)
            for dst, src in zip(dest, srcs):
                dst.q.copy_(src.q, non_blocking=True)
                dst.scale.copy_(src.scale, non_blocking=True)
            event = torch.npu.Event()
            event.record(self.stream)
            return event

    def _enqueue(self, i):
        k = i % len(self.slots)
        consumed = self.done.pop(k, None)
        if self._direct_async:
            # Pure hardware stream pipelining: zero Python thread / GIL / CPU memcpy overhead!
            dest = self.slots[k]
            srcs = self.items[i][3]
            with torch.npu.stream(self.stream):
                if consumed is not None:
                    self.stream.wait_event(consumed)
                for dst, src in zip(dest, srcs):
                    dst.q.copy_(src.q, non_blocking=True)
                    dst.scale.copy_(src.scale, non_blocking=True)
                event = torch.npu.Event()
                event.record(self.stream)
            self.pending[i] = event
        else:
            self.pending[i] = self.executor.submit(self._load, i, consumed)

    def begin(self):
        if self.pending:
            raise RuntimeError("A previous MoE forward is still active")
        self.step += 1
        for i in range(len(self.slots)):
            self._enqueue(i)

    def is_resident(self, m, head) -> bool:
        return (id(m), head) in self.resident

    def take(self, m, head):
        key = id(m), head
        if key in self.resident:
            return self.resident[key]
        i = self.positions[key]
        if not self.slots:
            return stage_head(m, self.items[i][2], self.device)
        handle = self.pending.pop(i)
        event = handle if self._direct_async else handle.result()
        compute = torch.npu.current_stream(self.device)
        if self._profile_wait:
            try:
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record(compute)
            except Exception:
                self._profile_wait = False
        # This dependency is mandatory, even when diagnostic events are unsupported.
        compute.wait_event(event)
        if self._profile_wait:
            try:
                end.record(compute)
                self._wait_events.append((start, end))
            except Exception:
                self._profile_wait = False
        return self.slots[i % len(self.slots)]

    def wait_stats(self):
        """Drain rank-zero compute-stream wait timings once after a generation, in ms."""
        events, self._wait_events = self._wait_events, []
        if not events:
            return {}
        try:
            # All events were recorded on the compute stream. One fence per job suffices.
            events[-1][1].synchronize()
            times = [start.elapsed_time(end) for start, end in events]
            if not all(math.isfinite(t) and t >= 0 for t in times):
                return {}
            return dict(count=len(times), total_ms=sum(times), max_ms=max(times), median_ms=median(times))
        except Exception:
            return {}

    def release(self, m, head):
        key = id(m), head
        if not self.slots or key in self.resident:
            return
        i = self.positions[key]
        event = torch.npu.Event()
        event.record(torch.npu.current_stream(self.device))
        self.done[i % len(self.slots)] = event
        if i + len(self.slots) < len(self.items):
            self._enqueue(i + len(self.slots))

    def end(self, *, aborted=False):
        if aborted:
            self._wait_events.clear()
        if self.pending or aborted:
            if not self._direct_async:
                from concurrent.futures import wait

                tasks = list(self.pending.values())
                wait(tasks)
                self.pending.clear()
                torch.npu.synchronize(self.device)
                self.done.clear()
                if not aborted:
                    for task in tasks:
                        task.result()
            else:
                self.pending.clear()
                torch.npu.synchronize(self.device)
                self.done.clear()

    def close(self):
        if self.executor:
            self.executor.shutdown(wait=True)
            self.executor = None
        if self.device.type == "npu":
            torch.npu.synchronize(self.device)
        self.slots.clear()
        self._wait_events.clear()
        self._pinned_staging.clear()
        self.resident.clear()
        self._restore_host.clear()
