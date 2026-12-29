"""Optional Ascend 910B3 AscendC kernels for MAGI-2 Spark-H3 and Veda Block-Sparse attention.

Loads prebuilt shared libraries from $MAGI2_HOME/libexec (built against the active
PyTorch + CANN ABI). Set MAGI2_SPARSE_ASCENDC=0 to force the portable PyTorch path.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch

_LOADED: dict[str, bool] = {}

_LIB_FILES = {
    "spark_joint_v4": "libspark_joint_v4.so",
    "veda_spark128": "libveda_spark128.so",
    "spark_preproc": "libspark_preproc.so",
    "spark_partition_fast": "libspark_partition_fast.so",
    "spark_permute": "libspark_permute.so",
    "spark_inverse": "libspark_inverse.so",
    "spark_terminal": "libspark_terminal.so",
    "spark_small_split": "libspark_small_split.so",
    "spark_proxy_onchip": "libspark_proxy_onchip.so",
    "spark_proxy_four": "libspark_proxy_four.so",
}


def enabled(device: torch.device | None = None) -> bool:
    if os.getenv("MAGI2_SPARSE_ASCENDC", "1") != "1":
        return False
    if device is not None and device.type != "npu":
        return False
    return True


def _libexec() -> Path:
    root = os.getenv("MAGI2_HOME")
    if root:
        return Path(root) / "libexec"
    return Path(__file__).resolve().parents[3] / "libexec"


def load(name: str) -> bool:
    """Try loading one AscendC shared library. Return True if ready."""
    if not enabled():
        return False
    if name in _LOADED:
        return _LOADED[name]
    fname = _LIB_FILES.get(name)
    if not fname:
        _LOADED[name] = False
        return False
    path = _libexec() / fname
    if not path.is_file():
        _LOADED[name] = False
        return False
    try:
        # Wan may already have registered this op from another ABI-compatible build.
        if name != "veda_spark128" or not hasattr(torch.ops.veda_spark128_ext, "forward"):
            torch.ops.load_library(str(path))
        _LOADED[name] = True
    except Exception:
        _LOADED[name] = False
    return _LOADED[name]


@lru_cache(maxsize=8)
def upper_bitmask32(device: torch.device) -> torch.Tensor:
    bits = [((0xFFFFFFFF << (i + 1)) & 0xFFFFFFFF) if i < 31 else 0 for i in range(32)]
    signed = [v if v < (1 << 31) else v - (1 << 32) for v in bits]
    return torch.tensor(signed, device=device, dtype=torch.int32)
