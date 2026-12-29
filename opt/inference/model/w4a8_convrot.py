"""Native W4A8-ConvRot (mesmertech/MAGI-2-W4A8-ConvRot, asym_w4a8_int8) runtime for Ascend 910B.

Supports both:
  1. Python/Ascend C W4A8MoEPool (8-card 100% HBM-resident, 72/72 heads/rank, ~30.53 GiB packed W4A8
     + double-buffered direct-FRACTAL_NZ unpack stream + fused SwiGLU7/FWHT256/DynamicQuant).
  2. Pure-Rust 1/2/4/8-card NUMA-local 3-Stream MoE Engine (RustW4A8MoEPool, MAGI2_RUST_MOE=1):
     bypasses Python/PyTorch for all MoE weight loading, NUMA-pinned host slabs, SDMA H2D ring,
     Ascend C direct-NZ unpack, and CANN aclnn GroupedMatmul + Fused SwiGLU7/ConvRot/Quant.

Mathematical equivalence (verified against MAGI-2-W4A8-ConvRot/smoke.py):
  - Weights in checkpoint are pre-rotated by block-256 normalized Hadamard H (H @ H == I).
  - Activations are rotated online via x_rot = (x.reshape(-1, 256) @ H).reshape(x.shape).
  - Packed 4-bit codebook indices + FP8 E4M3FN group-16 s_rel unpack directly to the exact
    INT8 grid [-127, 127], executed via CANN npu_quant_matmul / 256-expert npu_grouped_matmul.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch

from .w8a8_moe import Weight, quantize_rows

GIB = 1 << 30
_ASCENDC_UNPACK_LOADED = None
_ASCENDC_FUSED_LOADED = None
_DENSE_SCRATCH: dict[torch.device, torch.Tensor] = {}
_DENSE_SCRATCH_NZ: dict[tuple[torch.device, int, int], torch.Tensor] = {}


def _libexec_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "libexec"


def _load_ascendc_unpack() -> bool:
    global _ASCENDC_UNPACK_LOADED
    if _ASCENDC_UNPACK_LOADED is not None:
        return _ASCENDC_UNPACK_LOADED
    if os.getenv("MAGI2_W4A8_ASCENDC", "1") != "1":
        _ASCENDC_UNPACK_LOADED = False
        return False
    lib = _libexec_dir() / "libw4a8_unpack_910b3.so"
    if not lib.is_file():
        _ASCENDC_UNPACK_LOADED = False
        return False
    try:
        torch.ops.load_library(str(lib))
        _ASCENDC_UNPACK_LOADED = hasattr(torch.ops, "magi2_w4a8") and hasattr(torch.ops.magi2_w4a8, "unpack_transpose")
    except Exception:
        _ASCENDC_UNPACK_LOADED = False
    return _ASCENDC_UNPACK_LOADED


def _load_ascendc_fused() -> bool:
    global _ASCENDC_FUSED_LOADED
    if _ASCENDC_FUSED_LOADED is not None:
        return _ASCENDC_FUSED_LOADED
    if os.getenv("MAGI2_W4A8_FUSED", "1") != "1":
        _ASCENDC_FUSED_LOADED = False
        return False
    lib = _libexec_dir() / "libw4a8_fused_910b3.so"
    if not lib.is_file():
        _ASCENDC_FUSED_LOADED = False
        return False
    try:
        torch.ops.load_library(str(lib))
        _ASCENDC_FUSED_LOADED = hasattr(torch.ops, "magi2_w4a8") and hasattr(torch.ops.magi2_w4a8, "swiglu7_convrot_quant")
    except Exception:
        _ASCENDC_FUSED_LOADED = False
    return _ASCENDC_FUSED_LOADED


def fused_swiglu7_convrot_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-kernel Ascend C SwiGLU7 + Radix-4 FWHT256 + DynamicRowQuant (returns None if unavailable)."""
    if (
        x.device.type == "npu"
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.shape[1] % 512 == 0
        and (x.shape[1] // 2) <= 2048
        and _load_ascendc_fused()
    ):
        return torch.ops.magi2_w4a8.swiglu7_convrot_quant(x.contiguous())
    return None


@lru_cache(maxsize=8)
def hadamard_256(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Normalized 256x256 orthogonal symmetric ConvRot Hadamard matrix (H @ H == I)."""
    h4 = torch.ones((4, 4), dtype=torch.float32) - 2.0 * torch.eye(4, dtype=torch.float32).flip(1)
    h = torch.kron(torch.kron(h4, h4), torch.kron(h4, h4)) / 16.0
    return h.to(device=device, dtype=dtype).contiguous()


def rotate_convrot256(x: torch.Tensor) -> torch.Tensor:
    """Apply block-256 ConvRot Hadamard rotation along the last dimension."""
    if x.numel() == 0:
        return x
    h = hadamard_256(x.device, x.dtype)
    return (x.reshape(-1, 256) @ h).reshape(x.shape)


@lru_cache(maxsize=8)
def fp8_e4m3fn_lut(device: torch.device) -> torch.Tensor:
    """256-entry exact FP8 E4M3FN byte -> FP32 lookup table (works on any NPU without native FP8 cast)."""
    u8 = torch.arange(256, dtype=torch.uint8)
    vals = u8.view(torch.float8_e4m3fn).float()
    vals = torch.where(torch.isfinite(vals), vals, torch.zeros_like(vals))
    return vals.to(device).contiguous()


def make_pair_lut(codebook: torch.Tensor) -> torch.Tensor:
    """Precompute [256, 2] FP32 lookup table mapping packed uint8 byte -> (code[lo], code[hi])."""
    cb = codebook.float().contiguous()
    idx = torch.arange(256, device=cb.device, dtype=torch.long)
    return torch.stack((cb[idx & 15], cb[idx >> 4]), dim=-1).contiguous()


class PackedW4A8(NamedTuple):
    q: torch.Tensor          # [..., N, K//2] uint8 (packed 4-bit codebook indices)
    s_rel: torch.Tensor      # [..., N, K//16] uint8 (raw FP8 E4M3FN bytes)
    s_channel: torch.Tensor  # [..., N] bfloat16 (per-row channel scale)
    codebook: torch.Tensor   # [16] float32
    pair_lut: torch.Tensor   # [256, 2] float32


def pack_from_raw(
    q: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: torch.Tensor,
    device: torch.device,
) -> PackedW4A8:
    """Normalize dtypes from safetensors (int8/uint8 q, fp8 s_rel, fp32 s_channel/codebook) onto device."""
    q_u8 = q.view(torch.uint8).contiguous().to(device)
    sr_u8 = s_rel.view(torch.uint8).contiguous().to(device)
    sc_bf = s_channel.to(device=device, dtype=torch.bfloat16).contiguous()
    cb_f32 = codebook.to(device=device, dtype=torch.float32).contiguous()
    pair = make_pair_lut(cb_f32)
    return PackedW4A8(q_u8, sr_u8, sc_bf, cb_f32, pair)


def _use_direct_nz(device: torch.device) -> bool:
    return (
        device.type == "npu"
        and os.getenv("MAGI2_W4A8_NZ", "1") == "1"
        and _load_ascendc_unpack()
        and hasattr(torch.ops.magi2_w4a8, "unpack_transpose_nz")
    )


def _get_dense_scratch(device: torch.device, k: int, n: int, *, nz: bool = False) -> torch.Tensor:
    if nz:
        key = (device, k, n)
        buf = _DENSE_SCRATCH_NZ.get(key)
        if buf is None:
            import torch_npu
            buf = torch_npu.npu_format_cast(torch.empty((k, n), dtype=torch.int8, device=device), 29)
            _DENSE_SCRATCH_NZ[key] = buf
        return buf
    need = k * n
    buf = _DENSE_SCRATCH.get(device)
    if buf is None or buf.numel() < need:
        buf = torch.empty(need, dtype=torch.int8, device=device)
        _DENSE_SCRATCH[device] = buf
    return buf[:need].view(k, n)


def unpack_to_int8_kn(
    q_u8: torch.Tensor,
    s_rel_u8: torch.Tensor,
    codebook: torch.Tensor,
    pair_lut: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    nz: bool = False,
) -> torch.Tensor:
    """Unpack [..., N, K//2] uint8 + [..., N, K//16] fp8_u8 -> [..., K, N] int8 (ND or direct FRACTAL_NZ)."""
    dev = q_u8.device
    fp8 = fp8_e4m3fn_lut(dev)
    if dev.type == "npu" and _load_ascendc_unpack():
        is_2d = q_u8.ndim == 2
        q3 = q_u8.unsqueeze(0) if is_2d else q_u8
        sr3 = s_rel_u8.unsqueeze(0) if is_2d else s_rel_u8
        e, n, half_k = q3.shape
        k = half_k * 2
        if n % 64 == 0 and k % 512 == 0:
            if out is None:
                out3 = torch.empty((e, k, n), dtype=torch.int8, device=dev)
                if nz:
                    import torch_npu
                    out3 = torch_npu.npu_format_cast(out3, 29)
            else:
                out3 = out.unsqueeze(0) if is_2d else out
            if nz and hasattr(torch.ops.magi2_w4a8, "unpack_transpose_nz"):
                mode = os.getenv("MAGI2_W4A8_UNPACK_MODE", "f16").strip().lower()
                op = (
                    torch.ops.magi2_w4a8.unpack_transpose_nz_f16
                    if mode == "f16" and hasattr(torch.ops.magi2_w4a8, "unpack_transpose_nz_f16")
                    else torch.ops.magi2_w4a8.unpack_transpose_nz
                )
            else:
                op = torch.ops.magi2_w4a8.unpack_transpose
            op(q3.contiguous(), sr3.contiguous(), codebook.contiguous(), fp8, out3)
            return out if (out is not None and is_2d) else (out3[0] if is_2d else out3)

    # Portable vectorized LUT unpack (matches smoke.py bit-for-bit!)
    vals = pair_lut.index_select(0, q_u8.reshape(-1).long()).view(*q_u8.shape[:-1], -1, 16)
    sr = fp8.index_select(0, s_rel_u8.reshape(-1).long()).view(*s_rel_u8.shape, 1)
    q_i8 = (vals * sr).round().clamp_(-127.0, 127.0).to(torch.int8).view(*q_u8.shape[:-1], -1)
    wt = q_i8.transpose(-1, -2).contiguous()
    if out is not None:
        out.copy_(wt)
        return out
    return wt


def w4a8_dense_forward(layer, x: torch.Tensor, sizes: list[int] | None) -> torch.Tensor:
    """Forward for a GroupedLinear holding packed W4A8-ConvRot weights in HBM."""
    w: PackedW4A8 = layer.w4a8_weight
    splits = x.split(sizes) if layer.num_modality > 1 else (x,)
    use_nz = _use_direct_nz(x.device)
    outputs = []
    for i, rows in enumerate(splits):
        if not rows.shape[0]:
            continue
        xr = rotate_convrot256(rows)
        qx, sx = quantize_rows(xr)
        n, half_k = w.q[i].shape
        scratch = _get_dense_scratch(rows.device, half_k * 2, n, nz=use_nz) if rows.device.type == "npu" else None
        w_kn = unpack_to_int8_kn(w.q[i], w.s_rel[i], w.codebook, w.pair_lut, out=scratch, nz=use_nz)
        if rows.device.type == "npu":
            import torch_npu

            y = torch_npu.npu_quant_matmul(
                qx, w_kn, w.s_channel[i], pertoken_scale=sx, output_dtype=torch.bfloat16
            )
        else:
            y = (qx.int() @ w_kn.int()).float() * sx[:, None] * w.s_channel[i].float()
        outputs.append(y.to(x.dtype))
    if not outputs:
        return x.new_empty((0, layer.out_features))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


class W4A8MoEPool:
    """100% HBM-resident W4A8-ConvRot MoE pool on 8 cards (with automatic pinned-host overflow on 1/2/4 cards).

    On 8 cards (72 local heads/rank x 0.424 GiB = 30.53 GiB), EVERY MoE expert bank resides
    permanently in HBM with ZERO PCIe traffic. A dedicated NPU unpack stream double-buffers
    head h+1 -> INT8 [256, K, N] FRACTAL_NZ workspace in parallel while head h runs npu_grouped_matmul.
    When MAGI2_RUST_MOE=1, delegates to RustW4A8MoEPool (pure-Rust 1/2/4/8-card NUMA 3-stream engine).
    """

    @staticmethod
    def for_model(model, device: torch.device):
        modules = [
            layer.mlp.moe_mlp
            for layer in model.block.layers
            if hasattr(layer.mlp, "moe_mlp") and getattr(layer.mlp.moe_mlp, "_is_w4a8", False)
        ]
        if not modules:
            return None
        lh = modules[0].local_heads
        default_res = "10.5" if lh <= 2 else ("18.0" if lh <= 4 else ("16.0" if lh <= 8 else "20.0"))
        reserve = float(os.getenv("MAGI2_W4A8_RESERVE_GIB", default_res))
        if os.getenv("MAGI2_RUST_MOE", "0") == "1" and device.type == "npu":
            return RustW4A8MoEPool(modules, model, device, reserve)
        return W4A8MoEPool(modules, device, reserve)

    def __init__(self, modules: list, device: torch.device, reserve_gib: float = 10.5):
        self.device = torch.device(device)
        self.items: list[tuple[tuple[int, int], PackedW4A8, PackedW4A8]] = []
        self.positions: dict[tuple[int, int], int] = {}
        self.hbm_count = 0
        self.host_count = 0
        self.h2d_stream = torch.npu.Stream(device=self.device) if self.device.type == "npu" else None
        self.unpack_stream = torch.npu.Stream(device=self.device) if self.device.type == "npu" else None
        self.slots: list[tuple[Weight, Weight]] = []
        self.h2d_slots: list[tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        self.ready_events: dict[int, object] = {}
        self.done_events: dict[int, object] = {}
        self.h2d_done_events: dict[int, object] = {}
        self.num_slots = 2
        dedup = os.getenv("MAGI2_W4A8_DEDUP", "1") == "1"
        pin_overflow = os.getenv("MAGI2_W4A8_PIN_OVERFLOW", "1") == "1"

        raw_heads = []
        head_packed_bytes = None
        gu_shape = down_shape = None
        for m in modules:
            gu_all: PackedW4A8 = m.W_gate_up_w4a8
            dn_all: PackedW4A8 = m.W_down_w4a8
            e = m.num_experts
            for h in range(min(m.local_heads, max(0, m.num_heads - m.head_start))):
                span = slice(h * e, (h + 1) * e)
                gu_h = PackedW4A8(
                    gu_all.q[span], gu_all.s_rel[span], gu_all.s_channel[span], gu_all.codebook, gu_all.pair_lut
                )
                dn_h = PackedW4A8(
                    dn_all.q[span], dn_all.s_rel[span], dn_all.s_channel[span], dn_all.codebook, dn_all.pair_lut
                )
                nbytes = (
                    gu_h.q.nbytes + gu_h.s_rel.nbytes + gu_h.s_channel.nbytes
                    + dn_h.q.nbytes + dn_h.s_rel.nbytes + dn_h.s_channel.nbytes
                )
                if head_packed_bytes is None:
                    head_packed_bytes = nbytes
                    gu_shape = (e, gu_h.q.shape[2] * 2, gu_h.q.shape[1])    # [E, K, N]
                    down_shape = (e, dn_h.q.shape[2] * 2, dn_h.q.shape[1])  # [E, K, N]
                raw_heads.append(((id(m), h), gu_h, dn_h))

        # Pre-allocate 2 reusable INT8 unpack workspace slots in HBM (~1.50 GiB total, direct FRACTAL_NZ when enabled)
        self.use_nz = _use_direct_nz(self.device)
        if raw_heads and self.device.type == "npu":
            import torch_npu
            for _ in range(self.num_slots):
                gu_q = torch.empty(gu_shape, dtype=torch.int8, device=self.device)
                dn_q = torch.empty(down_shape, dtype=torch.int8, device=self.device)
                if self.use_nz:
                    gu_q = torch_npu.npu_format_cast(gu_q, 29)
                    dn_q = torch_npu.npu_format_cast(dn_q, 29)
                self.slots.append(
                    (
                        Weight(
                            gu_q,
                            torch.empty((gu_shape[0], gu_shape[2]), dtype=torch.bfloat16, device=self.device),
                        ),
                        Weight(
                            dn_q,
                            torch.empty((down_shape[0], down_shape[2]), dtype=torch.bfloat16, device=self.device),
                        ),
                    )
                )

        if self.device.type == "npu":
            free, _ = torch.npu.mem_get_info(self.device)
            max_hbm_heads = max(0, int((free - reserve_gib * GIB) // max(1, head_packed_bytes or 1)))
        else:
            max_hbm_heads = len(raw_heads)

        moved_cache: dict[tuple[int, int], PackedW4A8] = {}
        unique_hbm_bytes = 0

        def place(p: PackedW4A8, on_hbm: bool) -> PackedW4A8:
            nonlocal unique_hbm_bytes
            if on_hbm:
                ck = (p.q.data_ptr(), p.q.nbytes)
                if dedup and ck in moved_cache:
                    return moved_cache[ck]
                res = PackedW4A8(
                    p.q.contiguous().to(self.device).clone() if not dedup and p.q.device == self.device else p.q.contiguous().to(self.device),
                    p.s_rel.contiguous().to(self.device).clone() if not dedup and p.s_rel.device == self.device else p.s_rel.contiguous().to(self.device),
                    p.s_channel.contiguous().to(self.device).clone() if not dedup and p.s_channel.device == self.device else p.s_channel.contiguous().to(self.device),
                    p.codebook.contiguous().to(self.device),
                    p.pair_lut.contiguous().to(self.device),
                )
                unique_hbm_bytes += res.q.nbytes + res.s_rel.nbytes + res.s_channel.nbytes
                if dedup:
                    moved_cache[ck] = res
                return res
            q_cpu = p.q.contiguous()
            sr_cpu = p.s_rel.contiguous()
            sc_cpu = p.s_channel.contiguous()
            if pin_overflow and self.device.type == "npu":
                q_cpu = q_cpu.pin_memory()
                sr_cpu = sr_cpu.pin_memory()
                sc_cpu = sc_cpu.pin_memory()
            return PackedW4A8(
                q_cpu, sr_cpu, sc_cpu,
                p.codebook.contiguous().to(self.device),
                p.pair_lut.contiguous().to(self.device),
            )

        for idx, (key, gu_h, dn_h) in enumerate(raw_heads):
            on_hbm = idx < max_hbm_heads or gu_h.q.device.type == "npu"
            gu_p = place(gu_h, on_hbm)
            dn_p = place(dn_h, on_hbm)
            self.positions[key] = idx
            self.items.append((key, gu_p, dn_p))
            if on_hbm:
                self.hbm_count += 1
            else:
                self.host_count += 1

        # Drop source module CPU references once placed (avoids holding duplicate ~244 GiB RAM on 1-card)
        if self.device.type == "npu":
            for m in modules:
                m.W_gate_up_w4a8 = None
                m.W_down_w4a8 = None
        # Pre-allocate 2 reusable packed-W4 H2D staging slots (~0.85 GiB) when any heads stream over PCIe
        if self.host_count > 0 and raw_heads and self.device.type == "npu":
            _, gu0, dn0 = raw_heads[0]
            for _ in range(self.num_slots):
                self.h2d_slots.append(
                    (
                        (
                            torch.empty(gu0.q.shape, dtype=torch.uint8, device=self.device),
                            torch.empty(gu0.s_rel.shape, dtype=torch.uint8, device=self.device),
                            torch.empty(gu0.s_channel.shape, dtype=torch.bfloat16, device=self.device),
                        ),
                        (
                            torch.empty(dn0.q.shape, dtype=torch.uint8, device=self.device),
                            torch.empty(dn0.s_rel.shape, dtype=torch.uint8, device=self.device),
                            torch.empty(dn0.s_channel.shape, dtype=torch.bfloat16, device=self.device),
                        ),
                    )
                )

        self.unique_hbm_gib = unique_hbm_bytes / GIB
        print(
            f"[magi2][W4A8-ConvRot] MoE heads HBM-resident={self.hbm_count}/{len(raw_heads)} "
            f"(host_overflow={self.host_count}), unique_packed={self.unique_hbm_gib:.2f} GiB, "
            f"unpack_slots={len(self.slots)} (~1.50 GiB, nz={self.use_nz}, mode={os.getenv('MAGI2_W4A8_UNPACK_MODE', 'f16')}), reserve={reserve_gib:g} GiB",
            flush=True,
        )

    def _schedule_unpack(self, idx: int) -> None:
        if idx >= len(self.items) or not self.slots:
            return
        slot_id = idx % self.num_slots
        _, gu_p, dn_p = self.items[idx]
        dst_gu, dst_dn = self.slots[slot_id]
        consumed = self.done_events.pop(slot_id, None)
        need_h2d = gu_p.q.device.type != "npu" or dn_p.q.device.type != "npu"

        if need_h2d and self.h2d_slots:
            # True 3-stage pipeline: SDMA h2d_stream -> pre-allocated staging slot -> AIV unpack_stream -> Cube compute
            stg_gu, stg_dn = self.h2d_slots[slot_id]
            h2d_free = self.h2d_done_events.pop(slot_id, None)
            with torch.npu.stream(self.h2d_stream):
                if h2d_free is not None:
                    self.h2d_stream.wait_event(h2d_free)
                for p, (sq, ssr, ssc) in ((gu_p, stg_gu), (dn_p, stg_dn)):
                    sq.copy_(p.q, non_blocking=True)
                    ssr.copy_(p.s_rel, non_blocking=True)
                    ssc.copy_(p.s_channel, non_blocking=True)
                ev_h2d = torch.npu.Event()
                ev_h2d.record(self.h2d_stream)
            with torch.npu.stream(self.unpack_stream):
                self.unpack_stream.wait_event(ev_h2d)
                if consumed is not None:
                    self.unpack_stream.wait_event(consumed)
                for p, (sq, ssr, ssc), dst in ((gu_p, stg_gu, dst_gu), (dn_p, stg_dn, dst_dn)):
                    unpack_to_int8_kn(sq, ssr, p.codebook, p.pair_lut, out=dst.q, nz=self.use_nz)
                    dst.scale.copy_(ssc, non_blocking=True)
                ev_unp_done = torch.npu.Event()
                ev_unp_done.record(self.unpack_stream)
                self.h2d_done_events[slot_id] = ev_unp_done
                self.ready_events[idx] = ev_unp_done
            return

        with torch.npu.stream(self.unpack_stream):
            if consumed is not None:
                self.unpack_stream.wait_event(consumed)
            for p, dst in ((gu_p, dst_gu), (dn_p, dst_dn)):
                q_dev = p.q if p.q.device.type == "npu" else p.q.to(self.device, non_blocking=True)
                sr_dev = p.s_rel if p.s_rel.device.type == "npu" else p.s_rel.to(self.device, non_blocking=True)
                sc_dev = p.s_channel if p.s_channel.device.type == "npu" else p.s_channel.to(self.device, non_blocking=True)
                unpack_to_int8_kn(q_dev, sr_dev, p.codebook, p.pair_lut, out=dst.q, nz=self.use_nz)
                dst.scale.copy_(sc_dev, non_blocking=True)
            ev = torch.npu.Event()
            ev.record(self.unpack_stream)
            self.ready_events[idx] = ev

    def begin(self) -> None:
        if not self.slots:
            return
        self.ready_events.clear()
        self.done_events.clear()
        self.h2d_done_events.clear()
        for i in range(min(self.num_slots, len(self.items))):
            self._schedule_unpack(i)

    def take(self, m, head: int) -> tuple[Weight, Weight]:
        idx = self.positions[(id(m), head)]
        if not self.slots:
            _, gu_p, dn_p = self.items[idx]
            gu_w = Weight(unpack_to_int8_kn(gu_p.q, gu_p.s_rel, gu_p.codebook, gu_p.pair_lut), gu_p.s_channel)
            dn_w = Weight(unpack_to_int8_kn(dn_p.q, dn_p.s_rel, dn_p.codebook, dn_p.pair_lut), dn_p.s_channel)
            return gu_w, dn_w
        ev = self.ready_events.pop(idx, None)
        if ev is None:
            self._schedule_unpack(idx)
            ev = self.ready_events.pop(idx)
        torch.npu.current_stream(self.device).wait_event(ev)
        return self.slots[idx % self.num_slots]

    def release(self, m, head: int) -> None:
        if not self.slots:
            return
        idx = self.positions[(id(m), head)]
        ev = torch.npu.Event()
        ev.record(torch.npu.current_stream(self.device))
        self.done_events[idx % self.num_slots] = ev
        if idx + self.num_slots < len(self.items):
            self._schedule_unpack(idx + self.num_slots)

    def end(self, *, aborted: bool = False) -> None:
        if self.device.type == "npu" and (self.ready_events or aborted):
            torch.npu.synchronize(self.device)
            self.ready_events.clear()
            self.done_events.clear()
        self.h2d_done_events.clear()

    def close(self) -> None:
        if self.device.type == "npu":
            torch.npu.synchronize(self.device)
        self.slots.clear()
        self.h2d_slots.clear()
        self.items.clear()


class RustW4A8MoEPool:
    """Drop-in pure-Rust 1/2/4/8-card NUMA-local 3-Stream MoE Engine (libmagi2_rust_engine.so).

    Note: TASK_QUEUE_ENABLE=0 MUST be exported in the process environment before importing torch_npu
    so torch_npu's async CPU TaskQueue does not race ahead of raw aclrtStream calls in Rust.
    """

    is_rust_engine = True

    def __init__(self, modules: list, model, device: torch.device, reserve_gib: float = 16.0) -> None:
        import ctypes

        if os.getenv("TASK_QUEUE_ENABLE", "1") != "0":
            print(
                "[magi2][W4A8-Rust] WARNING: TASK_QUEUE_ENABLE is not '0'. "
                "Export TASK_QUEUE_ENABLE=0 before importing torch_npu to avoid async stream races.",
                flush=True,
            )

        self.device = torch.device(device)
        default_lib = str(_libexec_dir() / "libmagi2_rust_engine.so")
        lib_path = os.getenv("MAGI2_RUST_ENGINE_SO", default_lib)
        if not os.path.isfile(lib_path):
            raise FileNotFoundError(
                f"Rust MoE engine library not found at {lib_path}. "
                "Build it with: bash opt/native/build_w4a8_all.sh"
            )
        self._lib = ctypes.CDLL(lib_path)

        self._lib.magi2_rust_engine_create_sharded.argtypes = [
            ctypes.c_char_p, ctypes.c_int32, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_size_t,
        ]
        self._lib.magi2_rust_engine_create_sharded.restype = ctypes.c_void_p
        self._lib.magi2_rust_engine_begin_step.argtypes = [ctypes.c_void_p]
        self._lib.magi2_rust_engine_begin_step.restype = ctypes.c_int32
        self._lib.magi2_rust_engine_acquire_head.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self._lib.magi2_rust_engine_acquire_head.restype = ctypes.c_int32
        self._lib.magi2_rust_engine_exec_chunk_q.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_int64,
        ]
        self._lib.magi2_rust_engine_exec_chunk_q.restype = ctypes.c_int32
        self._lib.magi2_rust_engine_exec_chunk_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_int64,
        ]
        self._lib.magi2_rust_engine_exec_chunk_bf16.restype = ctypes.c_int32
        self._lib.magi2_rust_engine_release_head.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self._lib.magi2_rust_engine_release_head.restype = ctypes.c_int32
        self._lib.magi2_rust_engine_hbm_heads.argtypes = [ctypes.c_void_p]
        self._lib.magi2_rust_engine_hbm_heads.restype = ctypes.c_size_t
        self._lib.magi2_rust_engine_host_heads.argtypes = [ctypes.c_void_p]
        self._lib.magi2_rust_engine_host_heads.restype = ctypes.c_size_t
        self._lib.magi2_rust_engine_numa_node.argtypes = [ctypes.c_void_p]
        self._lib.magi2_rust_engine_numa_node.restype = ctypes.c_int32
        self._lib.magi2_rust_engine_destroy.argtypes = [ctypes.c_void_p]
        self._lib.magi2_rust_engine_destroy.restype = None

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
        mode_str = os.getenv("MAGI2_W4A8_UNPACK_MODE", "f16").lower()
        unpack_mode = 2 if mode_str == "f16" else 1
        self.max_chunk_m = int(os.getenv("MAGI2_RUST_MAX_CHUNK_M", "131072"))
        default_thr = str(max(6, min(24, (24 * local_heads) // 16)))
        load_threads = int(os.getenv("MAGI2_RUST_LOAD_THREADS", default_thr))
        ckpt_dir = getattr(model, "_w4a8_ckpt_dir", "") or os.getenv("MAGI2_W4A8_DIR", "")
        if not ckpt_dir:
            raise ValueError("Missing W4A8 checkpoint directory; set MAGI2_W4A8_DIR")
        dev_id = self.device.index if self.device.index is not None else 0

        self._eng = self._lib.magi2_rust_engine_create_sharded(
            ckpt_dir.encode("utf-8"),
            dev_id,
            head_start,
            local_heads,
            self.total_heads,
            budget_mib,
            unpack_mode,
            self.max_chunk_m,
            load_threads,
        )
        if not self._eng:
            raise RuntimeError(f"magi2_rust_engine_create_sharded failed for {ckpt_dir}")

        self.hbm_count = int(self._lib.magi2_rust_engine_hbm_heads(self._eng))
        self.host_count = int(self._lib.magi2_rust_engine_host_heads(self._eng))
        self.numa_node = int(self._lib.magi2_rust_engine_numa_node(self._eng))
        self.unique_hbm_gib = self.hbm_count * 457_704_448 / GIB

    def begin(self) -> None:
        rc = self._lib.magi2_rust_engine_begin_step(self._eng)
        if rc != 0:
            raise RuntimeError(f"magi2_rust_engine_begin_step failed rc={rc}")

    def acquire(self, module, h: int, stream_ptr: int) -> int:
        idx = self.positions[(id(module), h)]
        rc = self._lib.magi2_rust_engine_acquire_head(self._eng, idx, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"magi2_rust_engine_acquire_head({idx}) failed rc={rc}")
        return idx

    def exec_chunk_q(self, idx: int, stream_ptr: int, q_in: torch.Tensor, sx_in: torch.Tensor, ends: torch.Tensor, out: torch.Tensor) -> None:
        rc = self._lib.magi2_rust_engine_exec_chunk_q(
            self._eng, idx, stream_ptr,
            q_in.data_ptr(), sx_in.data_ptr(), ends.data_ptr(), out.data_ptr(),
            q_in.shape[0], 0,
        )
        if rc != 0:
            raise RuntimeError(f"magi2_rust_engine_exec_chunk_q({idx}) failed rc={rc}")

    def exec_chunk_bf16(self, idx: int, stream_ptr: int, x_in: torch.Tensor, ends: torch.Tensor, out: torch.Tensor) -> None:
        rc = self._lib.magi2_rust_engine_exec_chunk_bf16(
            self._eng, idx, stream_ptr,
            x_in.data_ptr(), ends.data_ptr(), out.data_ptr(),
            x_in.shape[0], 0,
        )
        if rc != 0:
            raise RuntimeError(f"magi2_rust_engine_exec_chunk_bf16({idx}) failed rc={rc}")

    def release(self, idx: int, stream_ptr: int) -> None:
        rc = self._lib.magi2_rust_engine_release_head(self._eng, idx, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"magi2_rust_engine_release_head({idx}) failed rc={rc}")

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
            self._lib.magi2_rust_engine_destroy(eng)
        except Exception:
            pass

    def __del__(self) -> None:
        if sys is None or sys.is_finalizing():
            return
        self.close()
