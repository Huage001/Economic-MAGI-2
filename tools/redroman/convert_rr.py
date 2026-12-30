"""Drive the upstream converter and audit, optionally accelerating its per-bank packing."""

import ctypes as ct
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open

from magi2_int4 import convert as cv
from magi2_int4.audit import audit
from magi2_int4.quant import quantize_bank, shapes

HERE = Path(__file__).resolve().parent
SRC = Path(os.getenv("MAGI2_BF16_DIR") or Path(os.environ["MAGI2_CKPT_ROOT"]) / "base")
DEST = Path(os.environ.get("MAGI2_RR_DIR", HERE / "base"))
LIB = HERE / "pack64.so"


def optimized():
    pack = ct.CDLL(str(LIB)).pack64
    pack.argtypes = [ct.c_void_p] * 3 + [ct.c_int64] * 3
    pack.restype = ct.c_int

    def pack_bank(weight, rank=0, amax=None, seed=42):
        if (
            rank
            or amax is not None
            or weight.device.type != "cpu"
            or weight.dtype != torch.bfloat16
        ):
            return quantize_bank(weight, rank, amax, seed)
        w = weight.contiguous()
        e, n, k = w.shape
        out = {
            name: torch.empty(shape, dtype=dtype, device="cpu")
            for name, (shape, dtype) in shapes(e, n, k).items()
        }
        if pack(
            w.data_ptr(), out["q"].data_ptr(), out["scale"].data_ptr(), e, n, k // 64
        ):
            raise ValueError("nonfinite input weights")
        return out

    return pack_bank


def check(fn):
    def compare(w, name):
        a, b = fn(w), quantize_bank(w)
        for key in ("q", "scale"):
            if not torch.equal(a[key].view(torch.uint8), b[key].view(torch.uint8)):
                raise RuntimeError(f"reference mismatch {name} {key}")
        print(f"BIT-EXACT q+scale {name} {tuple(w.shape)}", flush=True)

    torch.manual_seed(17)
    w = torch.randn(4, 128, 512, dtype=torch.bfloat16)
    w[0].zero_()
    w[1].mul_(1.0e-30)
    w[2].view(-1, 8).copy_(torch.tensor([-7.0, 7.0, -6.5, 5.5, -3.5, -0.5, 0.5, 2.5]))
    compare(w, "random/zero/tiny/ties")
    idx = json.loads((SRC / cv.INDEX).read_text())["weight_map"]
    for suf in cv.SUFFIXES:
        name = "block.layers.2.mlp" + suf
        with safe_open(str(cv.confined(SRC, idx[name])), framework="pt") as f:
            compare(f.get_slice(name)[:3], name)


if __name__ == "__main__":
    start = time.monotonic()
    calibration = os.getenv("RR_CALIBRATION") or None
    device = os.getenv("RR_DEVICE", "cpu") if calibration else "cpu"
    if device.startswith("npu"):
        import torch_npu  # noqa: F401  # register the device with PyTorch
    if (
        DEST.resolve() == SRC.resolve()
        or SRC.resolve() in DEST.resolve().parents
        or DEST.resolve() in SRC.resolve().parents
    ):
        raise ValueError("use separate, non-nested source and destination directories")
    if (DEST / cv.MANIFEST).exists():
        spec = json.loads((DEST / "conversion.json").read_text())
        if bool(spec.get("mse_fit")) != bool(calibration):
            raise ValueError("another conversion recipe already exists here")
        if spec["source"] != str(SRC.resolve()):
            raise ValueError("another conversion already exists here")
        if calibration:
            path = Path(calibration).resolve()
            stat = path.stat()
            if spec.get("calibration") != [str(path), stat.st_size, stat.st_mtime_ns]:
                raise ValueError("calibration changed, use a new output directory")
    else:
        if not calibration and LIB.exists() and os.getenv("RR_FAST", "1") == "1":
            cv.quantize_bank = optimized()
            check(cv.quantize_bank)
        cv.convert(
            SRC,
            DEST,
            device=device,
            rank=0,
            batch=256 if calibration else 64,
            mse_fit=bool(calibration),
            calibration=calibration,
            resume=True,
        )
    for name in ("LICENSE", "NOTICE", "MODIFICATIONS.md"):
        if name == "MODIFICATIONS.md" or not (DEST / name).exists():
            shutil.copyfile(HERE / name, DEST / name)
    report = audit(DEST)
    print(
        "AUDIT", json.dumps(report), "wall_seconds", round(time.monotonic() - start, 1)
    )
    cv.atomic_json(DEST / "audit.json", report)
