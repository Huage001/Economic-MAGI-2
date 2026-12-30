"""CUDA W4A16 FFN for RedRoman s4-g64-v1 with a bounded PyTorch fallback."""

from __future__ import annotations

import os
import warnings

import torch

from magi2_int4.quant import unpack


def _tile_plan(m, e, hidden, itemsize, limit_mib):
    """Return (tile rows, schedule capacity, tiles per pass, hidden buffer rows).

    Full batches use dense rows. When memory is capped, each pass gets private
    scratch rows for complete tiles so a split never depends on CUDA row counts.
    """
    if limit_mib < 0:
        raise ValueError("MAGI2_RR_HIDDEN_MIB must be nonnegative")
    bm = 32 if m < 64 * e else 64
    slots = min(m, (m + bm - 1) // bm + e - 1)
    capacity = (limit_mib << 20) // (hidden * itemsize)
    if not limit_mib or capacity >= m:
        return bm, slots, slots, m
    if capacity < bm:
        raise ValueError("MAGI2_RR_HIDDEN_MIB cannot fit one W4A16 hidden tile")
    tiles = capacity // bm
    return bm, slots, tiles, tiles * bm


def _validate_bank(bank, experts, n, k, device, dtype):
    if (
        bank.w.shape != (experts, k // 64, n, 32)
        or bank.w.dtype != torch.uint8
        or bank.scale.shape != (experts, k // 64, n)
        or bank.scale.dtype != dtype
        or bank.w.device != device
        or bank.scale.device != device
        or not bank.w.is_contiguous()
        or not bank.scale.is_contiguous()
    ):
        raise ValueError("Expected packed [E,K/64,N,32] and scales [E,K/64,N] on the input device")
    if bank.inv is not None and (
        bank.inv.shape != (experts, k) or bank.inv.dtype != torch.float32
        or bank.inv.device != device or not bank.inv.is_contiguous()
    ):
        raise ValueError("Expected FP32 inverse scales [E,K] on the input device")


def _weight(bank, expert):
    # Decode only one active expert projection. Round the dequantized operands
    # to the matmul dtype as in the fused kernel, including BF16 mode.
    q = unpack(bank.w[expert])
    w = (q.float() * bank.scale[expert, :, :, None].float()).to(bank.scale.dtype)
    return w.transpose(0, 1).flatten(1)


def _inputs(rows, bank, expert):
    if bank.inv is not None:
        rows = rows.float() * bank.inv[expert]
    return rows.to(bank.scale.dtype)


def _torch_ffn(x, counts, gate, down):
    from inference.model.cuda_fusions import swiglu7_bf16

    sizes = counts.tolist()
    if min(sizes) < 0 or sum(sizes) != len(x):
        raise ValueError("Invalid expert row counts")
    out = torch.empty_like(x, dtype=gate.scale.dtype)
    start = 0
    for expert, size in enumerate(sizes):
        if not size:
            continue
        w_gate = _weight(gate, expert)
        w_down = _weight(down, expert)
        for offset in range(start, start + size, 4096):
            rows = slice(offset, min(offset + 4096, start + size))
            gu = _inputs(x[rows], gate, expert) @ w_gate.T
            # swiglu7_bf16 preserves the input dtype, including FP16.
            hidden = swiglu7_bf16(gu)
            del gu
            out[rows] = _inputs(hidden, down, expert) @ w_down.T
            del hidden
        del w_gate, w_down
        start += size
    return out


def activation_bits():
    bits = os.getenv("MAGI2_RR_ACT_BITS", "16").strip()
    if bits not in ("4", "16"):
        raise ValueError("MAGI2_RR_ACT_BITS must be 4 or 16")
    return int(bits)


_unavailable = set()


def grouped_ffn(x, counts, gate, down):
    """Consume expert-major rows. Keep the weights packed between calls on all backends."""
    dtype = gate.scale.dtype
    if (
        x.ndim != 2 or x.shape[1] % 64 or not x.shape[1] or not x.is_floating_point()
        or counts.ndim != 1 or not counts.numel() or counts.dtype not in (torch.int32, torch.int64)
        or dtype not in (torch.float16, torch.bfloat16)
        or down.w.ndim != 4 or not down.w.size(1)
    ):
        raise ValueError("Invalid W4A16 input, dimensions or counts")
    e, k, d = counts.numel(), x.size(1), down.w.size(1) * 64
    _validate_bank(gate, e, 2 * d, k, x.device, dtype)
    _validate_bank(down, e, k, d, x.device, dtype)
    x = x.contiguous()
    if activation_bits() == 4:
        if x.device.type != "cuda" or os.getenv("MAGI2_CUDA_GMM", "1") != "1":
            raise RuntimeError("G64 W4A4 requires CUDA grouped GEMM")
        if os.getenv("MAGI2_CUDA_TRITON", "auto") == "0":
            raise RuntimeError("G64 W4A4 requires the Triton tile scheduler")
        from ._s4 import fused_s4
        plan = _tile_plan(len(x), e, d, gate.scale.element_size(),
                          int(os.getenv("MAGI2_RR_HIDDEN_MIB", "256")))
        with torch.cuda.device(x.device):
            return fused_s4(x, counts, gate, down, plan)
    mode = os.getenv("MAGI2_CUDA_TRITON", "auto").lower()
    if mode not in ("auto", "0", "1"):
        raise ValueError("MAGI2_CUDA_TRITON must be auto, 0 or 1")
    if (
        x.device.type == "cuda" and x.size(0) and mode != "0"
        and os.getenv("MAGI2_CUDA_GMM", "1") == "1"
        and (mode == "1" or x.device not in _unavailable)
    ):
        plan = _tile_plan(len(x), e, d, gate.scale.element_size(),
                          int(os.getenv("MAGI2_RR_HIDDEN_MIB", "256")))
        try:
            if torch.cuda.get_device_capability(x.device)[0] < 8:
                raise RuntimeError("The RedRoman Triton kernel requires compute capability 8.0 or newer")
            from ._triton import fused_ffn

            with torch.cuda.device(x.device):
                return fused_ffn(x, counts, gate, down, plan)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            if mode == "1" or "CUDA error:" in str(exc):
                raise
            _unavailable.add(x.device)
            warnings.warn(f"RedRoman Triton unavailable, using PyTorch: {exc}", RuntimeWarning, stacklevel=2)
    return _torch_ffn(x, counts, gate, down)
