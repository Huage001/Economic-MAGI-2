"""Pure-Rust + CANN 9.2.1 ACLNN MXFP4+H32 MoE engine bridge for MAGI-2 on Ascend 950DT.

Loads all rank-local MXFP4 expert heads in parallel via zero-copy Rust mmap + direct aclrtMemcpy,
executes all 4 local heads per layer in ONE zero-GIL C-ABI call (overlapping routing with H32
rotate-quant on a secondary ACL stream), and supports instant HBM head-parking / async restoration
for 4/8-card Integrated Resident SR (UniLatent + LTX-2.5).

IMPORTANT: Export TASK_QUEUE_ENABLE=0 before importing torch_npu when MAGI2_RUST_MXFP4=1 so
PyTorch NPU ops do not race with native ACL stream launches!
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

GIB = 1 << 30
_LIB: ctypes.CDLL | None = None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    root = Path(os.getenv("MAGI2_HOME", str(Path(__file__).resolve().parents[3])))
    so = root / "libexec" / "libmagi2_rust_mxfp4.so"
    if not so.is_file():
        raise FileNotFoundError(f"Missing {so}; rebuild rust/magi2-mxfp4-engine")
    # Preload libmagi2_mxfp4_c.so with RTLD_GLOBAL so symbols resolve cleanly
    c_so = root / "libexec" / "libmagi2_mxfp4_c.so"
    if c_so.is_file():
        ctypes.CDLL(str(c_so), mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(str(so))
    lib.magi2_mxfp4_engine_create.argtypes = [
        ctypes.c_char_p, ctypes.c_int32, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
    ]
    lib.magi2_mxfp4_engine_create.restype = ctypes.c_void_p

    lib.magi2_mxfp4_exec_head.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.magi2_mxfp4_exec_head.restype = ctypes.c_int32

    lib.magi2_mxfp4_exec_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.magi2_mxfp4_exec_layer.restype = ctypes.c_int32

    lib.magi2_mxfp4_park_heads.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    lib.magi2_mxfp4_park_heads.restype = ctypes.c_int32

    lib.magi2_mxfp4_restore_heads.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.magi2_mxfp4_restore_heads.restype = ctypes.c_int32

    lib.magi2_mxfp4_total_heads.argtypes = [ctypes.c_void_p]
    lib.magi2_mxfp4_total_heads.restype = ctypes.c_size_t
    lib.magi2_mxfp4_resident_heads.argtypes = [ctypes.c_void_p]
    lib.magi2_mxfp4_resident_heads.restype = ctypes.c_size_t
    lib.magi2_mxfp4_host_mirror_heads.argtypes = [ctypes.c_void_p]
    lib.magi2_mxfp4_host_mirror_heads.restype = ctypes.c_size_t
    lib.magi2_mxfp4_head_bytes.argtypes = []
    lib.magi2_mxfp4_head_bytes.restype = ctypes.c_size_t
    lib.magi2_mxfp4_load_ms.argtypes = [ctypes.c_void_p]
    lib.magi2_mxfp4_load_ms.restype = ctypes.c_double
    lib.magi2_mxfp4_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.magi2_mxfp4_engine_destroy.restype = None

    _LIB = lib
    return lib


class RustMXFP4Pool:
    """Rank-local Pure-Rust MXFP4+H32 MoE pool owning all 36 MoE layers for this rank."""

    def __init__(
        self,
        ckpt_dir: str,
        device: torch.device,
        head_start: int,
        local_heads: int,
        hbm_budget_mib: int = 0,
        max_chunk_tc: int = 24576,
        load_threads: int = 16,
    ) -> None:
        self.lib = _load_lib()
        self.device = torch.device(device)
        dev_id = self.device.index or 0
        self.head_start = int(head_start)
        self.local_heads = int(local_heads)
        self.head_gib = self.lib.magi2_mxfp4_head_bytes() / GIB
        self._handle = self.lib.magi2_mxfp4_engine_create(
            ckpt_dir.encode("utf-8"),
            dev_id,
            self.head_start,
            self.local_heads,
            int(hbm_budget_mib),
            int(max_chunk_tc),
            int(load_threads),
        )
        if not self._handle:
            raise RuntimeError(f"magi2_mxfp4_engine_create failed for {ckpt_dir} dev={dev_id}")
        self.load_ms = float(self.lib.magi2_mxfp4_load_ms(self._handle))

    def total_heads(self) -> int:
        return int(self.lib.magi2_mxfp4_total_heads(self._handle))

    def resident_heads(self) -> int:
        return int(self.lib.magi2_mxfp4_resident_heads(self._handle))

    def host_mirror_heads(self) -> int:
        return int(self.lib.magi2_mxfp4_host_mirror_heads(self._handle))

    def residency_stats(self) -> dict:
        tot = self.total_heads()
        res = self.resident_heads()
        hm = self.host_mirror_heads()
        return dict(
            engine="rust_mxfp4",
            resident_heads=res,
            streamed_heads=tot - res,
            resident_gib=round(res * self.head_gib, 3),
            host_mirror_gib=round(hm * self.head_gib, 3),
            load_s=round(self.load_ms / 1000.0, 2),
        )

    is_rust_mxfp4_pool = True

    def exec_layer_h(
        self,
        layer_idx: int,
        x_h: torch.Tensor,        # [local_heads, S, 512] contiguous bf16
        probs: torch.Tensor,      # [local_heads, S, k_top] fp32 or bf16
        ids: torch.Tensor,        # [local_heads, S, k_top] int64 or int32
    ) -> torch.Tensor:
        """Execute all local heads from pre-transposed [lh, S, 512] in ONE zero-GIL Rust call. Returns [S, lh, 512]."""
        lh, n_tok, _ = x_h.shape
        k_top = ids.shape[-1]
        if not x_h.is_contiguous():
            x_h = x_h.contiguous()
        probs_c = probs if probs.is_contiguous() else probs.contiguous()
        ids_c = ids if ids.is_contiguous() else ids.contiguous()
        out_h = torch.empty_like(x_h)
        probs_is_f32 = 1 if probs_c.dtype == torch.float32 else 0
        ids_is_i64 = 1 if ids_c.dtype == torch.int64 else 0
        cur_stream = torch.npu.current_stream(self.device)
        if os.getenv("TASK_QUEUE_ENABLE", "1") != "0":
            cur_stream.synchronize()
        rc = self.lib.magi2_mxfp4_exec_layer(
            self._handle,
            int(layer_idx),
            cur_stream.npu_stream,
            x_h.data_ptr(),
            probs_c.data_ptr(),
            ids_c.data_ptr(),
            out_h.data_ptr(),
            int(n_tok),
            int(k_top),
            probs_is_f32,
            ids_is_i64,
        )
        if rc != 0:
            raise RuntimeError(f"magi2_mxfp4_exec_layer(layer={layer_idx}) failed rc={rc}")
        return out_h.transpose(0, 1)

    def exec_layer(
        self,
        layer_idx: int,
        x_heads_s: torch.Tensor,  # [S, local_heads, 512] bf16
        probs: torch.Tensor,      # [local_heads, S, k_top] fp32 or bf16
        ids: torch.Tensor,        # [local_heads, S, k_top] int64 or int32
    ) -> torch.Tensor:
        """Execute all local heads of layer_idx in ONE zero-GIL Rust call. Returns [S, local_heads, 512] bf16."""
        return self.exec_layer_h(layer_idx, x_heads_s.transpose(0, 1).contiguous(), probs, ids)

    def lend(self, target_free_gib: float, release_cache) -> float:
        release_cache()
        out_free = ctypes.c_double(0.0)
        rc = self.lib.magi2_mxfp4_park_heads(self._handle, float(target_free_gib), ctypes.byref(out_free))
        if rc != 0:
            raise RuntimeError(f"magi2_mxfp4_park_heads({target_free_gib}) failed rc={rc}")
        return release_cache()

    def restore(self, floor_gib: float, release_cache) -> int:
        release_cache()
        n = self.lib.magi2_mxfp4_restore_heads(self._handle, float(floor_gib))
        if n < 0:
            raise RuntimeError(f"magi2_mxfp4_restore_heads({floor_gib}) failed rc={n}")
        return int(n)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.magi2_mxfp4_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
