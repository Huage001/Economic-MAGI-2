"""MAGI-2 CUDA projections. All quantized paths accumulate INT8 products in INT32."""

from __future__ import annotations

import os
import warnings

import torch

# Cache failures per operation so a missing compiler never causes a retry per head.
_disabled = set()


def _accelerate(name, tensor, *args):
    mode = os.getenv("MAGI2_CUDA_TRITON", "auto").lower()
    if tensor.device.type != "cuda" or mode == "0" or (mode == "auto" and name in _disabled):
        return None
    if mode not in ("auto", "1"):
        raise ValueError("MAGI2_CUDA_TRITON must be auto, 0 or 1")
    if torch.cuda.get_device_capability(tensor.device)[0] < 8:
        if mode == "1":
            raise RuntimeError("MAGI-2 Triton kernels require compute capability 8.0 or newer")
        return None
    try:
        from . import _cuda_kernels

        with torch.cuda.device(tensor.device):
            return getattr(_cuda_kernels, name)(tensor, *args)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        if mode == "1" or "CUDA error:" in str(exc):
            raise
        _disabled.add(name)
        warnings.warn(f"MAGI-2 {name} using PyTorch after Triton failed: {exc}", RuntimeWarning, stacklevel=2)
        return None


def _int_accum(a, b):
    if a.device.type != "cuda":
        return a.int() @ b.int()
    m, k = a.shape
    # cuBLASLt's INT8 kernels have alignment and minimum-M requirements.
    if hasattr(torch, "_int_mm") and k % 8 == 0 and b.size(1) % 8 == 0 and "int_mm" not in _disabled:
        padded = max(32, (m + 7) // 8 * 8)
        rows = torch.nn.functional.pad(a, (0, 0, 0, padded - m)) if padded != m else a.contiguous()
        try:
            return torch._int_mm(rows, b.contiguous())[:m]
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, NotImplementedError) as exc:
            if "CUDA error:" in str(exc):
                raise
            _disabled.add("int_mm")
            warnings.warn(f"Using blocked PyTorch INT8 fallback: {exc}", RuntimeWarning, stacklevel=2)

    # No CUDA integer addmm on some builds. INT8 operands and every partial
    # integer sum of at most 1024 products fit exactly in FP32 (<= 2**24).
    with torch.autocast("cuda", enabled=False):
        acc = torch.zeros((m, b.size(1)), dtype=torch.int32, device=a.device)
        for start in range(0, k, 1024):
            part = slice(start, start + 1024)
            acc.add_((a[:, part].float() @ b[part].float()).int())
    return acc


def int8_linear(q, weight, sx, sw, dtype):
    """[M,K] @ [K,N] with one FP32 scale per input row and per weight column."""
    m, n = q.shape[0], weight.shape[1]
    output = torch.empty((m, n), device=q.device, dtype=dtype)
    chunk = max(1, (8 << 20) // max(n, 1))
    for i in range(0, m, chunk):
        rows = slice(i, i + chunk)
        acc = _int_accum(q[rows], weight).float()
        output[rows].copy_(acc.mul_(sx[rows, None]).mul_(sw.float()))
        del acc
    return output


def grouped_linear(x, weight, counts, *, sx=None, sw=None, dtype=None, grouped=True):
    """[M,K] @ [experts,K,N] over expert-major rows. Accept transposed BF16 weights."""
    quantized = x.dtype == torch.int8
    if x.ndim != 2 or weight.ndim != 3 or weight.shape[:2] != (counts.numel(), x.size(1)):
        raise ValueError("Expected x[M,K], weight[E,K,N] and E row counts")
    if weight.device != x.device or counts.ndim != 1:
        raise ValueError("Grouped weights must be on the input device and counts must be a vector")
    if quantized and (
        sx is None or sw is None or weight.dtype != torch.int8
        or sx.shape != (x.size(0),) or sw.shape != (weight.size(0), weight.size(2))
        or sx.device != x.device or sw.device != x.device
    ):
        raise ValueError("Expected INT8 weights with scales sx[M], sw[E,N] on the input device")
    if dtype is None:
        dtype = torch.bfloat16 if quantized else x.dtype
    if (grouped and x.numel() and x.size(1) % 64 == 0
            and x.dtype in (torch.int8, torch.bfloat16, torch.float16) and weight.dtype == x.dtype):
        y = _accelerate("grouped_mm", x, weight, counts, sx, sw, dtype)
        if y is not None:
            return y

    y = torch.empty((x.size(0), weight.size(2)), dtype=dtype, device=x.device)
    start = 0
    for expert, size in enumerate(counts.tolist()):
        if size:
            rows = slice(start, start + size)
            if quantized:
                y[rows] = int8_linear(x[rows], weight[expert], sx[rows], sw[expert], dtype)
            else:
                y[rows] = x[rows] @ weight[expert]
            start += size
    if start != x.size(0):
        raise ValueError(f"Expert counts sum to {start}, expected {x.size(0)}")
    return y


def try_unpack(q, s_rel, codebook, fp8, out):
    if q.is_contiguous() and s_rel.is_contiguous() and out.is_contiguous() and q.numel():
        return _accelerate("unpack", q, s_rel, codebook, fp8, out)
    return None
