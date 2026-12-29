"""MAGI-2 mHC normalization on Ascend. Resolve libraries once per process."""

import os
from functools import lru_cache
from pathlib import Path

import torch


def library():
    root = Path(os.environ.get("MAGI2_HOME", Path(__file__).resolve().parents[3]))
    return Path(os.environ.get("MAGI2_MHC_LIB", root / "libexec" / "libmagi2_mhc_910b3.so"))


@lru_cache(maxsize=8)
def resolve(device, requested):
    import torch_npu

    chip = torch.npu.get_device_name(device)
    official = callable(getattr(torch_npu, "npu_mhc_sinkhorn", None)) and "950" in chip
    local = "910B3" in chip and library().is_file()
    if requested == "auto":
        requested = "official" if official else ("ascendc" if local else "graph")
    if requested == "ascendc":
        if not local:
            raise RuntimeError(f"Need a 910B3 and a matching {library()}. Run bash opt/native/mhc/build.sh")
        torch.ops.load_library(str(library()))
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
        if res.stride() not in ((24,4,1),(16,4,1)):
            res = res.clone(memory_format=torch.contiguous_format)
        return torch.ops.magi2_ascend.npu_mhc_sinkhorn(res, eps, iters)
    if backend == "official":
        import torch_npu

        # The 950 API stops on a column normalization. MAGI ends on a row normalization.
        m, _, _ = torch_npu.npu_mhc_sinkhorn(res, eps=eps, num_iters=iters, out_flag=0)
        return m / (m.sum(-1, keepdim=True) + eps)
    raise ValueError(backend)
