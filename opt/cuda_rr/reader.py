"""Optional Linux direct-to-slab reader. Safetensors validates the tensor schema."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import sys
import warnings

import torch


def native_reader():
    mode = os.getenv("MAGI2_RR_READER", "auto")
    if mode not in ("auto", "rust", "safetensors"):
        raise ValueError("MAGI2_RR_READER must be auto, rust or safetensors")
    if mode == "safetensors":
        return None
    path = Path(__file__).resolve().parents[2] / "build" / "librr_reader.so"
    if not path.is_file() or sys.platform != "linux":
        if mode == "rust":
            raise RuntimeError("Build the Linux reader with bash rust/build_reader.sh")
        return None
    try:
        read = ctypes.CDLL(str(path)).rr_pread_v1
    except (OSError, AttributeError) as exc:
        if mode == "rust":
            raise
        warnings.warn(f"Using safetensors reader: {exc}", stacklevel=2)
        return None
    read.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_void_p, ctypes.c_size_t]
    read.restype = ctypes.c_int

    def into(filename, dest, first, total):
        if dest.device.type != "cpu" or dest.dtype != torch.uint8 or not dest.is_contiguous():
            raise ValueError("The Rust reader needs contiguous packed CPU bytes")
        # Cross-check the extent against the already-validated safetensors view.
        # Only raw q bytes are copied. Scale/transform conversions stay in PyTorch.
        with open(filename, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError("Invalid safetensors header length")
            meta = json.loads(f.read(size))["q"]
            lo, hi = meta["data_offsets"]
            row_bytes = dest[0].numel()
            if (meta["dtype"] != "U8" or meta["shape"] != [total, *dest.shape[1:]]
                    or type(lo) is not int or type(hi) is not int or lo < 0
                    or hi-lo != row_bytes*total or first < 0 or first + len(dest) > total
                    or 8 + size + hi > os.fstat(f.fileno()).st_size):
                raise ValueError(f"Invalid q offsets in {filename}")
            rc = read(f.fileno(), 8+size+lo+first*row_bytes, dest.data_ptr(), dest.nbytes)
            if rc:
                raise OSError(rc, os.strerror(rc), str(filename))

    return into
