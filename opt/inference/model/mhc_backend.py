"""Select the PyTorch Sinkhorn implementation for MAGI's hyper-connections."""

import os
from functools import lru_cache
from pathlib import Path

import torch


def library():
    """Compatibility diagnostic for launchers that display the PyTorch CUDA library."""
    return Path(torch.__file__).parent / "lib" / "libtorch_cuda.so"


@lru_cache(maxsize=8)
def resolve(device, requested):
    if requested not in ("auto", "eager", "graph"):
        raise ValueError(f"Unsupported MAGI2_MHC={requested}")
    # Legacy kernel selections remain portable on this branch. CUDA graphs
    # are opt-in because recording a graph can synchronize the serving loop.
    if requested == "graph" and torch.device(device).type == "cuda" and hasattr(torch.cuda, "CUDAGraph"):
        return "graph"
    return "eager"


def selected(device):
    return resolve(device, os.getenv("MAGI2_MHC", "eager"))


def apply(backend, res, iters, eps):
    from .cuda_fusions import _graph_call, _sinkhorn_eager

    if resolve(res.device, backend) == "graph":
        out = _graph_call(res, iters, eps)
        if out is not None:
            return out
    return _sinkhorn_eager(res, iters, eps)
