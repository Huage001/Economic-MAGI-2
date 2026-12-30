"""Drop-in Pure-Rust & Ascend C FP16-NZ Engines for RedRoman W4A16 (magi2-int4.s4-g64-v1).

Both engines execute 100% bit-exact original RedRoman W4A16 precision (max_diff = 0.000000 vs int4pack):
  - RustRedRomanW4A16Pool (1/2/4 cards, requires TASK_QUEUE_ENABLE=0):
      Stream 1 (SDMA H2D):    408 MiB contiguous raw RedRoman Head Slabs from local NUMA pinned RAM
      Stream 2 (AIV Unpack):  Ascend C rr_w4a16_unpack_nz -> FP16 FRACTAL_NZ (~4.33 ms/head, ~470 GB/s)
      Stream 3 (AIC Compute): CANN aclnnGroupedMatmulWeightNz(FP16 NZ) -> aclnnClippedSwiglu -> GMM
  - RedRomanFP16NZPool (8 cards, including Resident SR):
      72/72 HBM-resident raw packed heads + transient 3.00 GiB double-buffered FP16 FRACTAL_NZ slots
      (released before TurboVAED and SR handoff) + full Int4Residency lend/restore integration.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import torch

GIB = 1 << 30
RR_HEAD_SLAB_BYTES = 427_819_008  # 408.0 MiB
RR_NZ_SLOTS_BYTES = 2 * 1_610_612_736  # 2 x 1.50 GiB = 3.00 GiB FP16 FRACTAL_NZ
RR_H2D_SLOTS_BYTES = 2 * RR_HEAD_SLAB_BYTES  # ~0.80 GiB staging when host overflow active


def _libexec_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "libexec"


_RR_UNPACK_LOADED = None


def _load_rr_ascendc_unpack() -> bool:
    global _RR_UNPACK_LOADED
    if _RR_UNPACK_LOADED is not None:
        return _RR_UNPACK_LOADED
    lib = _libexec_dir() / "librr_w4a16_unpack_910b3.so"
    if not lib.is_file():
        _RR_UNPACK_LOADED = False
        return False
    try:
        torch.ops.load_library(str(lib))
        _RR_UNPACK_LOADED = hasattr(torch.ops, "magi2_rr") and hasattr(torch.ops.magi2_rr, "unpack_fp16_nz")
    except Exception:
        _RR_UNPACK_LOADED = False
    return _RR_UNPACK_LOADED


def _has_rust_opcmd_bridge() -> bool:
    return (
        os.getenv("MAGI2_RUST_OPCMD", "1") == "1"
        and _load_rr_ascendc_unpack()
        and hasattr(torch.ops.magi2_rr, "rust_begin_step")
        and hasattr(torch.ops.magi2_rr, "rust_acquire_head")
        and hasattr(torch.ops.magi2_rr, "rust_exec_chunk_f16")
        and hasattr(torch.ops.magi2_rr, "rust_release_head")
    )


class RustRedRomanW4A16Pool:
    """Pure-Rust NUMA-local 3-Stream W4A16->FP16-NZ MoE Engine for RedRoman INT4."""

    is_rust_engine = True
    is_rust_rr_engine = True
    is_rr_pool = True

    @staticmethod
    def for_model(model, device: torch.device):
        if not getattr(model, "_is_rust_rr", False) or torch.device(device).type != "npu":
            return None
        modules = [
            layer.mlp.moe_mlp
            for layer in model.block.layers
            if hasattr(layer.mlp, "moe_mlp")
        ]
        if not modules:
            return None
        lh = modules[0].local_heads
        default_res = "10.5" if lh <= 2 else ("18.0" if lh <= 4 else ("16.0" if lh <= 8 else "20.0"))
        reserve = float(os.getenv("MAGI2_RR_RESERVE_GIB", default_res))
        return RustRedRomanW4A16Pool(modules, model, device, reserve)

    def __init__(self, modules: list, model, device: torch.device, reserve_gib: float = 16.0) -> None:
        self.device = torch.device(device)
        self.dev_id = self.device.index if self.device.index is not None else 0
        self.use_opcmd = False
        if os.getenv("TASK_QUEUE_ENABLE", "1") != "0":
            print(
                "[magi2][RedRoman-Rust] WARNING: TASK_QUEUE_ENABLE is not '0'. "
                "Export TASK_QUEUE_ENABLE=0 before importing torch_npu to avoid async stream races.",
                flush=True,
            )

        default_lib = str(_libexec_dir() / "libmagi2_rust_engine.so")
        lib_path = os.getenv("MAGI2_RUST_ENGINE_SO", default_lib)
        if not os.path.isfile(lib_path):
            raise FileNotFoundError(
                f"Rust engine library not found at {lib_path}. "
                "Build it with: bash opt/native/build_rr_all.sh"
            )
        self._lib = ctypes.CDLL(lib_path)

        self._lib.magi2_rr_engine_create_sharded.argtypes = [
            ctypes.c_char_p, ctypes.c_int32, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ]
        self._lib.magi2_rr_engine_create_sharded.restype = ctypes.c_void_p
        self._lib.magi2_rr_engine_begin_step.argtypes = [ctypes.c_void_p]
        self._lib.magi2_rr_engine_begin_step.restype = ctypes.c_int32
        self._lib.magi2_rr_engine_acquire_head.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self._lib.magi2_rr_engine_acquire_head.restype = ctypes.c_int32
        self._lib.magi2_rr_engine_exec_chunk_f16.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_int64,
        ]
        self._lib.magi2_rr_engine_exec_chunk_f16.restype = ctypes.c_int32
        self._lib.magi2_rr_engine_release_head.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self._lib.magi2_rr_engine_release_head.restype = ctypes.c_int32
        self._lib.magi2_rr_engine_hbm_heads.argtypes = [ctypes.c_void_p]
        self._lib.magi2_rr_engine_hbm_heads.restype = ctypes.c_size_t
        self._lib.magi2_rr_engine_host_heads.argtypes = [ctypes.c_void_p]
        self._lib.magi2_rr_engine_host_heads.restype = ctypes.c_size_t
        self._lib.magi2_rr_engine_numa_node.argtypes = [ctypes.c_void_p]
        self._lib.magi2_rr_engine_numa_node.restype = ctypes.c_int32
        self._lib.magi2_rr_engine_destroy.argtypes = [ctypes.c_void_p]
        self._lib.magi2_rr_engine_destroy.restype = None

        self._fn_begin = int(ctypes.cast(self._lib.magi2_rr_engine_begin_step, ctypes.c_void_p).value)
        self._fn_acquire = int(ctypes.cast(self._lib.magi2_rr_engine_acquire_head, ctypes.c_void_p).value)
        self._fn_exec = int(ctypes.cast(self._lib.magi2_rr_engine_exec_chunk_f16, ctypes.c_void_p).value)
        self._fn_release = int(ctypes.cast(self._lib.magi2_rr_engine_release_head, ctypes.c_void_p).value)

        self.positions: dict[tuple[int, int], int] = {}
        head_start = int(modules[0].head_start)
        local_heads = int(modules[0].local_heads)
        idx = 0
        for m in modules:
            for h in range(m.local_heads):
                if m.head_start + h < m.num_heads:
                    self.positions[(id(m), h)] = idx
                    idx += 1
        self.total_heads = idx

        torch.npu.empty_cache()
        free_b, _ = torch.npu.mem_get_info(self.device)
        budget_b = max(0, int(free_b - reserve_gib * GIB))
        budget_mib = budget_b // (1024 * 1024)
        self.max_chunk_m = int(os.getenv("MAGI2_RUST_MAX_CHUNK_M", "131072"))
        default_thr = str(max(6, min(24, (24 * local_heads) // 16)))
        load_threads = int(os.getenv("MAGI2_RUST_LOAD_THREADS", default_thr))
        ckpt_dir = getattr(model, "_rr_ckpt_dir", "") or os.getenv("MAGI2_RR_DIR", "")
        if not ckpt_dir:
            raise ValueError("Missing RedRoman checkpoint directory; set MAGI2_RR_DIR")

        self._eng = self._lib.magi2_rr_engine_create_sharded(
            ckpt_dir.encode("utf-8"),
            self.dev_id,
            head_start,
            local_heads,
            self.total_heads,
            budget_mib,
            self.max_chunk_m,
            load_threads,
        )
        if not self._eng:
            raise RuntimeError(f"magi2_rr_engine_create_sharded failed for {ckpt_dir}")
        self._eng_addr = int(self._eng)

        self.hbm_count = int(self._lib.magi2_rr_engine_hbm_heads(self._eng))
        self.host_count = int(self._lib.magi2_rr_engine_host_heads(self._eng))
        self.numa_node = int(self._lib.magi2_rr_engine_numa_node(self._eng))
        self.unique_hbm_gib = self.hbm_count * RR_HEAD_SLAB_BYTES / GIB
        if self.use_opcmd:
            print(
                f"[magi2][RedRoman-Rust] dev={self.dev_id} OpCommand TaskQueue bridge active "
                f"(TASK_QUEUE_ENABLE={os.getenv('TASK_QUEUE_ENABLE', '1')})",
                flush=True,
            )

    def begin(self) -> None:
        if self.use_opcmd:
            torch.ops.magi2_rr.rust_begin_step(self.dev_id, self._eng_addr, self._fn_begin)
            return
        rc = self._lib.magi2_rr_engine_begin_step(self._eng)
        if rc != 0:
            raise RuntimeError(f"magi2_rr_engine_begin_step failed rc={rc}")

    def acquire(self, module, h: int, stream_ptr: int = 0) -> int:
        idx = self.positions[(id(module), h)]
        if self.use_opcmd:
            torch.ops.magi2_rr.rust_acquire_head(self.dev_id, self._eng_addr, self._fn_acquire, idx)
            return idx
        rc = self._lib.magi2_rr_engine_acquire_head(self._eng, idx, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"magi2_rr_engine_acquire_head({idx}) failed rc={rc}")
        return idx

    def exec_chunk_f16(
        self,
        idx: int,
        stream_ptr: int,
        x_f16: torch.Tensor,
        group_list: torch.Tensor,
        out_f16: torch.Tensor,
        *,
        group_list_type: int = 1,
    ) -> None:
        if self.use_opcmd:
            torch.ops.magi2_rr.rust_exec_chunk_f16(
                self._eng_addr,
                self._fn_exec,
                idx,
                x_f16,
                group_list,
                out_f16,
                group_list_type,
            )
            return
        rc = self._lib.magi2_rr_engine_exec_chunk_f16(
            self._eng,
            idx,
            stream_ptr,
            x_f16.data_ptr(),
            group_list.data_ptr(),
            out_f16.data_ptr(),
            x_f16.shape[0],
            group_list_type,
        )
        if rc != 0:
            raise RuntimeError(f"magi2_rr_engine_exec_chunk_f16({idx}) failed rc={rc}")

    def release(self, idx: int, stream_ptr: int = 0) -> None:
        if self.use_opcmd:
            torch.ops.magi2_rr.rust_release_head(self.dev_id, self._eng_addr, self._fn_release, idx)
            return
        rc = self._lib.magi2_rr_engine_release_head(self._eng, idx, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"magi2_rr_engine_release_head({idx}) failed rc={rc}")

    def end(self, aborted: bool = False) -> None:
        if aborted and self.device.type == "npu":
            torch.npu.synchronize(self.device)

    def close(self) -> None:
        eng = getattr(self, "_eng", None)
        if not eng:
            return
        self._eng = None
        if self.device.type == "npu":
            try:
                torch.npu.synchronize(self.device)
            except Exception:
                pass
        try:
            self._lib.magi2_rr_engine_destroy(eng)
        except Exception:
            pass

    def __del__(self) -> None:
        if sys is None or sys.is_finalizing():
            return
        self.close()


class RedRomanFP16NZPool:
    """Streamed or fully resident RedRoman W4A16 -> Ascend C direct FP16 FRACTAL_NZ async pool.

    Keeps torch_npu TASK_QUEUE_ENABLE=1 active while unpacking head h+1 -> FP16 FRACTAL_NZ
    (~4.3 ms/head) asynchronously on unpack_stream behind pure FP16xFP16 npu_grouped_matmul
    (~1.52x faster than int4pack, max_diff=0.000000).
    - Transient 3.00 GiB FP16-NZ slots are released via release_workspace() right after denoising
      (before TurboVAED / AudioVAE and before Resident SR lend), avoiding VAE OOM even at 72/72 HBM.
    - Integrates directly with sr/int4_residency.py (Int4Residency) for 8-card Resident LTX / Wan SR.
    """

    is_rust_engine = False
    is_rust_rr_engine = False
    is_rr_pool = True

    @staticmethod
    def for_model(model, device: torch.device):
        if not getattr(model, "_is_rr_fp16_nz", False) or torch.device(device).type != "npu":
            return None
        modules = [
            layer.mlp.moe_mlp
            for layer in model.block.layers
            if hasattr(layer.mlp, "moe_mlp")
        ]
        if not modules:
            return None
        reserve = float(os.getenv("MAGI2_RR_RESERVE_GIB", "8.5"))
        return RedRomanFP16NZPool(modules, model, device, reserve)

    def __init__(self, modules: list, model, device: torch.device, reserve_gib: float = 8.5) -> None:
        from concurrent.futures import ThreadPoolExecutor
        import time
        from . import loader as rr_loader

        if not _load_rr_ascendc_unpack():
            raise RuntimeError(
                "Missing libexec/librr_w4a16_unpack_910b3.so; build with: bash opt/native/build_rr_all.sh"
            )
        self.device = torch.device(device)
        self._model = model
        self.num_slots = 2
        self.h2d_stream = torch.npu.Stream(device=self.device)
        self.unpack_stream = torch.npu.Stream(device=self.device)
        self.slots: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.h2d_slots: list[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]] = []
        self.items: list[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]] = []
        self.positions: dict[tuple[int, int], int] = {}
        self.ready_events: dict[int, object] = {}
        self.done_events: dict[int, object] = {}
        self.h2d_done_events: dict[int, object] = {}
        self.hbm_count = 0
        self.host_count = 0
        self.numa_node = -1
        self.max_chunk_m = 0

        t0 = time.perf_counter()
        root = Path(model._rr_ckpt_dir)
        desc = rr_loader.manifest(root)
        rr_loader._validate_nz_checkpoint(desc)
        self.smooth = desc["smooth"]
        if any(getattr(m, "_rr_smooth", False) != self.smooth for m in modules):
            raise RuntimeError("w4a16_nz module and manifest disagree about smoothing")
        m0 = modules[0]
        e, k, d = m0.num_experts, m0.d_head, m0.d_expert
        gu_n, gu_k = 2 * d, k
        dn_n, dn_k = k, d
        self._dims = (e, gu_k, gu_n, dn_k, dn_n)

        # Build ordered head descriptors across all MoE layers using exact layer indices
        head_specs = []
        for layer_idx, layer in enumerate(model.block.layers):
            m = getattr(getattr(layer, "mlp", None), "moe_mlp", None)
            if m is None:
                continue
            name = f"block.layers.{layer_idx}.mlp.moe_mlp"
            for lh in range(m.local_heads):
                gh = m.head_start + lh
                if gh < m.num_heads:
                    self.positions[(id(m), lh)] = len(head_specs)
                    head_specs.append((name, gh))
        self.total_heads = len(head_specs)

        # Inv bypasses both double buffering and SR lend/restore. Its axis 0 is
        # the permanent index in positions, never the transient unpack slot.
        # Two FP32 arrays cost 2.5 MiB/head or 180 MiB per rank at EP8.
        self.inv = None
        self.inv_bytes = 0
        if self.smooth:
            self.inv = tuple(torch.empty((self.total_heads, e, width), dtype=torch.float32,
                                         device=self.device) for width in (gu_k, dn_k))
            self.inv_bytes = sum(t.nbytes for t in self.inv)

        # Account for the 3.00 GiB transient FP16-NZ slots (and 0.80 GiB H2D staging if overflowing)
        # without allocating them until begin(), so Resident SR preload can lend cleanly first.
        # Measure free HBM after allocating all inverse vectors, including host-backed heads.
        torch.npu.empty_cache()
        free_b, _ = torch.npu.mem_get_info(self.device)
        all_hbm_bytes = self.total_heads * RR_HEAD_SLAB_BYTES
        avail_for_heads = free_b - reserve_gib * GIB - RR_NZ_SLOTS_BYTES
        need_overflow = avail_for_heads < all_hbm_bytes
        if need_overflow:
            avail_for_heads -= RR_H2D_SLOTS_BYTES
        max_hbm = max(0, int(avail_for_heads // RR_HEAD_SLAB_BYTES))
        hbm_target = min(self.total_heads, max_hbm)

        # Bresenham uniform interleaving
        is_hbm = [False] * self.total_heads
        if hbm_target >= self.total_heads:
            is_hbm = [True] * self.total_heads
        elif hbm_target > 0:
            placed = 0
            for i in range(self.total_heads):
                tgt = ((i + 1) * hbm_target) // self.total_heads
                if tgt > placed:
                    is_hbm[i] = True
                    placed += 1

        def _load_one(spec):
            name, gh = spec
            total, first = e * m0.num_heads, e * gh
            gu_b = rr_loader._slice(root, desc, name + ".W_gate_up", (total, gu_n, gu_k), first, e, torch.device("cpu"))
            dn_b = rr_loader._slice(root, desc, name + ".W_down", (total, dn_n, dn_k), first, e, torch.device("cpu"))
            weights = (
                (gu_b.q.contiguous(), gu_b.scale.half().contiguous()),
                (dn_b.q.contiguous(), dn_b.scale.half().contiguous()),
            )
            inv = None
            if self.smooth:
                inv = (gu_b.inv.float().contiguous(), dn_b.inv.float().contiguous())
                for tensor in inv:
                    if not (torch.isfinite(tensor) & (tensor > 0)).all():
                        raise ValueError(f"invalid inverse scale in {name}, head {gh}")
            return weights, inv

        # Load in parallel batches so host peak stays tiny (~3.2 GiB)
        n_workers = min(8, max(1, self.total_heads))
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for base in range(0, self.total_heads, n_workers):
                batch_specs = head_specs[base : base + n_workers]
                loaded = list(ex.map(_load_one, batch_specs))
                for offset, (weights, inv) in enumerate(loaded):
                    idx = base + offset
                    (gu_q, gu_s), (dn_q, dn_s) = weights
                    if self.smooth:
                        self.inv[0][idx].copy_(inv[0])
                        self.inv[1][idx].copy_(inv[1])
                    if is_hbm[idx]:
                        self.items.append((
                            (gu_q.to(self.device), gu_s.to(self.device)),
                            (dn_q.to(self.device), dn_s.to(self.device)),
                        ))
                        self.hbm_count += 1
                    else:
                        self.items.append((
                            (gu_q.pin_memory(), gu_s.pin_memory()),
                            (dn_q.pin_memory(), dn_s.pin_memory()),
                        ))
                        self.host_count += 1

        self.unique_hbm_gib = self.hbm_count * RR_HEAD_SLAB_BYTES / GIB
        model._rr_resident_heads = self.hbm_count
        print(
            f"[RedRoman-NZ] Ready: heads={self.total_heads} (HBM={self.hbm_count}, pinned_host={self.host_count}), "
            f"packed_hbm={self.unique_hbm_gib:.2f} GiB, nz_slots={self.num_slots} (3.00 GiB transient FP16-NZ), "
            f"resident_inv={self.inv_bytes / (1 << 20):g} MiB, "
            f"load={time.perf_counter() - t0:.2f}s, reserve={reserve_gib:g} GiB",
            flush=True,
        )

    def ensure_slots(self) -> None:
        """Lazily allocate transient 3.00 GiB FP16-NZ unpack slots (+ 0.80 GiB H2D staging if streaming)."""
        import torch_npu

        e, gu_k, gu_n, dn_k, dn_n = self._dims
        if not self.slots:
            for _ in range(self.num_slots):
                gu_nz = torch_npu.npu_format_cast(torch.empty((e, gu_k, gu_n), dtype=torch.float16, device=self.device), 29)
                dn_nz = torch_npu.npu_format_cast(torch.empty((e, dn_k, dn_n), dtype=torch.float16, device=self.device), 29)
                self.slots.append((gu_nz, dn_nz))
        if self.host_count > 0 and not self.h2d_slots:
            for _ in range(self.num_slots):
                self.h2d_slots.append((
                    (
                        torch.empty((e, gu_k // 64, gu_n, 32), dtype=torch.uint8, device=self.device),
                        torch.empty((e, gu_k // 64, gu_n), dtype=torch.float16, device=self.device),
                    ),
                    (
                        torch.empty((e, dn_k // 64, dn_n, 32), dtype=torch.uint8, device=self.device),
                        torch.empty((e, dn_k // 64, dn_n), dtype=torch.float16, device=self.device),
                    ),
                ))

    def release_workspace(self) -> None:
        """Free transient FP16-NZ & H2D staging slots (3.00-3.80 GiB) before VAE decode or SR handoff."""
        if not self.slots and not self.h2d_slots:
            return
        if self.device.type == "npu":
            torch.npu.synchronize(self.device)
        self.ready_events.clear()
        self.done_events.clear()
        self.h2d_done_events.clear()
        self.slots.clear()
        self.h2d_slots.clear()
        if self.device.type == "npu":
            torch.npu.empty_cache()

    def _schedule_unpack(self, idx: int) -> None:
        if idx >= len(self.items):
            return
        sid = idx % self.num_slots
        (gu_q, gu_s), (dn_q, dn_s) = self.items[idx]
        dst_gu, dst_dn = self.slots[sid]
        consumed = self.done_events.pop(sid, None)
        need_h2d = gu_q.device.type != "npu"

        if need_h2d and self.h2d_slots:
            (s_gu_q, s_gu_s), (s_dn_q, s_dn_s) = self.h2d_slots[sid]
            h2d_free = self.h2d_done_events.pop(sid, None)
            with torch.npu.stream(self.h2d_stream):
                if h2d_free is not None:
                    self.h2d_stream.wait_event(h2d_free)
                s_gu_q.copy_(gu_q, non_blocking=True)
                s_gu_s.copy_(gu_s, non_blocking=True)
                s_dn_q.copy_(dn_q, non_blocking=True)
                s_dn_s.copy_(dn_s, non_blocking=True)
                ev_h2d = torch.npu.Event()
                ev_h2d.record(self.h2d_stream)
            with torch.npu.stream(self.unpack_stream):
                self.unpack_stream.wait_event(ev_h2d)
                if consumed is not None:
                    self.unpack_stream.wait_event(consumed)
                torch.ops.magi2_rr.unpack_fp16_nz(s_gu_q, s_gu_s, dst_gu)
                torch.ops.magi2_rr.unpack_fp16_nz(s_dn_q, s_dn_s, dst_dn)
                ev_done = torch.npu.Event()
                ev_done.record(self.unpack_stream)
                self.h2d_done_events[sid] = ev_done
                self.ready_events[idx] = ev_done
            return

        with torch.npu.stream(self.unpack_stream):
            if consumed is not None:
                self.unpack_stream.wait_event(consumed)
            torch.ops.magi2_rr.unpack_fp16_nz(gu_q, gu_s, dst_gu)
            torch.ops.magi2_rr.unpack_fp16_nz(dn_q, dn_s, dst_dn)
            ev = torch.npu.Event()
            ev.record(self.unpack_stream)
            self.ready_events[idx] = ev

    def begin(self) -> None:
        # Ensure transient 3.00 GiB FP16-NZ slots exist (allocated once per request, kept across steps).
        # Preserve done_events / h2d_done_events from the final heads of the previous step so
        # unpack_stream / h2d_stream wait on-device before reusing slots[0..1] (no race, no host sync).
        fresh = not self.slots or (self.host_count > 0 and not self.h2d_slots)
        self.ensure_slots()
        if fresh:
            # Format conversion populates the new NZ slots on the request stream.
            # Order the first unpack and first H2D after those writes, even on reuse after SR.
            producer = torch.npu.current_stream(self.device)
            self.unpack_stream.wait_stream(producer)
            if self.host_count > 0:
                self.h2d_stream.wait_stream(producer)
        self.ready_events.clear()
        for i in range(min(self.num_slots, len(self.items))):
            self._schedule_unpack(i)

    def inverse_for(self, m, h: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.smooth or self.inv is None:
            raise RuntimeError("w4a16_nz missing inverse scale buffers")
        idx = self.positions[(id(m), h)]
        return self.inv[0][idx], self.inv[1][idx]

    def take(self, m, h: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self.positions[(id(m), h)]
        ev = self.ready_events.pop(idx, None)
        if ev is None:
            self._schedule_unpack(idx)
            ev = self.ready_events.pop(idx)
        torch.npu.current_stream(self.device).wait_event(ev)
        return self.slots[idx % self.num_slots]

    def release(self, m, h: int) -> None:
        idx = self.positions[(id(m), h)]
        ev = torch.npu.Event()
        ev.record(torch.npu.current_stream(self.device))
        self.done_events[idx % self.num_slots] = ev
        if idx + self.num_slots < len(self.items):
            self._schedule_unpack(idx + self.num_slots)

    def end(self, *, aborted: bool = False) -> None:
        if self.ready_events or aborted:
            torch.npu.synchronize(self.device)
            self.ready_events.clear()
            self.done_events.clear()
            self.h2d_done_events.clear()

    def close(self) -> None:
        self.release_workspace()
        self.items.clear()
        self.inv = None
