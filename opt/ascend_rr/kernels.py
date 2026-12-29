"""Ascend RedRoman W4A16. Adapted for portable CPU packing and the chain loader."""

import ctypes
from functools import cache
import os
from pathlib import Path
import sys

import torch


@cache
def _repack_lib():
    path = Path(__file__).resolve().with_name("librepack_int4.so")
    if not path.is_file():
        return None
    lib = ctypes.CDLL(str(path))
    lib.rr_repack_to_int4pack.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
    ]
    lib.rr_repack_to_int4pack.restype = None
    return lib


def repack_to_int4pack(q_u8: torch.Tensor, threads: int | None = None) -> torch.Tensor:
    """CPU RedRoman [E, G, N, 32] uint8 -> CANN [E, G*64, N//8] int32."""
    if q_u8.device.type != "cpu" or q_u8.dtype != torch.uint8 or q_u8.ndim != 4 or q_u8.shape[-1] != 32:
        raise ValueError(f"Expected CPU uint8 [E, G, N, 32], got {tuple(q_u8.shape)} {q_u8.dtype} on {q_u8.device}")
    e, g, n, _ = q_u8.shape
    if min(e, g, n) < 1 or n % 8 != 0 or sys.byteorder != "little":
        raise ValueError("CANN int4pack requires positive dimensions, N divisible by 8 and little endian")
    lib = _repack_lib()
    q = q_u8.contiguous()
    if lib is not None:
        out = torch.empty((e, g * 64, n // 8), dtype=torch.int32, device="cpu")
        nt = int(os.getenv("MAGI2_RR_REPACK_THREADS", "16")) if threads is None else int(threads)
        if nt < 1:
            raise ValueError("MAGI2_RR_REPACK_THREADS must be positive")
        lib.rr_repack_to_int4pack(q.data_ptr(), out.data_ptr(), e, g, n, nt)
        return out
    # Input packs consecutive K positions. Pair adjacent output columns
    # instead, retaining N/2 bytes per K before reinterpreting them as INT32.
    even, odd = q[:, :, 0::2], q[:, :, 1::2]
    lo = (even & 15) | ((odd & 15) << 4)
    hi = (even >> 4) | (odd & 240)
    packed = torch.stack((lo, hi), dim=-1).permute(0, 1, 3, 4, 2).contiguous()
    return packed.view(e, g * 64, n // 2).view(torch.int32)


def clipped_swiglu_fast(gu):
    import torch_npu

    return torch_npu.npu_clipped_swiglu(
        gu, group_index=None, dim=-1, alpha=1.702, limit=7.0, bias=1.0, interleaved=False,
    )
