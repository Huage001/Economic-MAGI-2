"""MAGI-2 mHC Sinkhorn normalization on Ascend. Resolve libraries once per process."""

import os
from functools import lru_cache
from pathlib import Path

import torch


def library(chip: str = ""):
    env_lib = os.environ.get("MAGI2_MHC_LIB")
    if env_lib:
        return Path(env_lib)
    root = Path(os.environ.get("MAGI2_HOME", Path(__file__).resolve().parents[3]))
    return root / "libexec" / "libmagi2_mhc_950dt.so"


@lru_cache(maxsize=8)
def resolve(device, requested):
    import torch_npu

    chip = torch.npu.get_device_name(device)
    lib_path = library(chip)
    official = callable(getattr(torch_npu, "npu_mhc_sinkhorn", None)) and "950" in chip
    local = "950" in chip and lib_path.is_file()
    if requested == "auto":
        # Custom AscendC Sinkhorn finishes on row-norm directly (3-5x faster than official 950DT + extra row-norm).
        requested = "ascendc" if local else ("official" if official else "graph")
    if requested == "ascendc":
        if not local:
            raise RuntimeError(f"Need a matching {lib_path}. Run bash opt/native/mhc/build.sh")
        torch.ops.load_library(str(lib_path))
    elif requested == "official":
        if not official:
            raise RuntimeError(f"torch_npu.npu_mhc_sinkhorn unavailable for {chip} on this torch_npu")
    elif requested not in {"graph", "eager"}:
        raise ValueError(f"Unsupported MAGI2_MHC={requested}")
    print(f"[magi2] mHC Sinkhorn device={chip}, backend={requested}", flush=True)
    return requested


def selected(device):
    return resolve(device, os.getenv("MAGI2_MHC", "eager"))


def apply(backend, res, iters, eps):
    if backend == "ascendc":
        if res.stride() not in ((24, 4, 1), (16, 4, 1)):
            res = res.clone(memory_format=torch.contiguous_format)
        return torch.ops.magi2_ascend.npu_mhc_sinkhorn(res, eps, iters)
    if backend == "official":
        import torch_npu

        # The 950 API stops on a column normalization. MAGI ends on a row normalization.
        m, _, _ = torch_npu.npu_mhc_sinkhorn(res, eps=eps, num_iters=iters, out_flag=0)
        return m / (m.sum(-1, keepdim=True) + eps)
    raise ValueError(backend)
