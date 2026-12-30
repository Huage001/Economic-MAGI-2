"""Host bridge to the optional 910B3 inference-only inverse scaling kernel."""
from functools import lru_cache
import os
from pathlib import Path
import torch


@lru_cache(maxsize=1)
def load():
    import torch_npu
    path = os.environ.get("MAGI2_G64_SO") or str(Path(__file__).with_name("libmagi2_g64_inv.so"))
    torch.ops.load_library(path)
    return torch.ops.magi2_g64.scale


def scale_counts(x, inv, gl):
    """Trusted expert-major dispatch rows. gl is the existing int64 GMM counts vector."""
    return load()(x, inv, gl, True)


def scale_ids(x, inv, ids):
    """Trusted, in-range expert IDs, one per row. No ordering assumption."""
    if ids.ndim != 1 or ids.shape[0] != x.shape[0]:
        raise ValueError("need one id per row")
    tail = (-ids.shape[0]) % 8
    if tail:
        ids = torch.nn.functional.pad(ids, (0, tail))
    return load()(x, inv, ids, False)
