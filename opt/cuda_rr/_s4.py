"""Native grouped SM80 S4 x S4 MoE on top of the cuda_rr G64 loader."""
from __future__ import annotations

import ctypes
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch


@lru_cache(None)
def _library(arch):
    if arch != (8, 0):
        raise RuntimeError(f"Native G64 W4A4 currently targets SM80, got {arch}")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("W4A4 needs nvcc on PATH for the first local build")
    src = Path(__file__).with_name("grouped_s4.cu")
    flags = ["-std=c++17", "-O3", "-arch=sm_80", "-shared", "-Xcompiler=-fPIC"]
    version = subprocess.check_output([nvcc, "--version"])
    key = hashlib.sha256(src.read_bytes() + version + str(flags).encode()).hexdigest()[:20]
    root = Path(os.getenv("TORCH_EXTENSIONS_DIR", Path.home()/".cache"/"torch_extensions"))/"magi_s4"
    root.mkdir(parents=True, exist_ok=True)
    target = root/f"grouped_{key}.so"
    with (root/f"{key}.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if not target.is_file():
            with tempfile.TemporaryDirectory(dir=root) as temp:
                tmp = Path(temp)/"s4.so"
                subprocess.run([nvcc, *flags, str(src), "-o", str(tmp)], check=True)
                tmp.replace(target)
    native = ctypes.CDLL(str(target))
    fn = native.grouped_s4
    fn.argtypes = [ctypes.c_void_p]*13 + [ctypes.c_int]*9
    fn.restype = ctypes.c_int
    return fn


def prepare(device):
    return _library(torch.cuda.get_device_capability(device))


_launched = False


def fused_s4(x, counts, gate, down, plan):
    global _launched
    import triton
    from ._triton import _schedule

    m, k = x.shape
    d = down.w.size(1)*64
    e = counts.numel()
    bm, slots, per_pass, scratch_rows = plan
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("W4A4 staging inputs must be FP16 or BF16")
    if not m:
        return x.new_empty((0,k), dtype=down.scale.dtype)
    if bm not in (32,64) or max(m, k*d*2, e*k, e*d) >= 2**31:
        raise ValueError("W4A4 unsupported shape")
    # CUDA grid.y is limited to 65535. A split requires private tile rows.
    per_pass = min(per_pass, 65535)
    if per_pass < slots:
        scratch_rows = bm*per_pass
    exec_s4 = prepare(x.device)
    if any(t.data_ptr()%a for t,a in (
        (x,16),(gate.w,8),(down.w,8),(gate.scale,4),(down.scale,4))):
        raise ValueError("Misaligned W4A4 inputs")
    tiles = x.new_empty((3,slots), dtype=torch.int32)
    _schedule[(e,)](counts.to(x.device).contiguous(), tiles, slots, e, bm,
                    triton.next_power_of_2(e), 128, num_warps=4)
    hidden = x.new_empty((scratch_rows,d), dtype=gate.scale.dtype)
    out = x.new_empty((m,k), dtype=down.scale.dtype)
    # Packed activations and their float32 representation of BF16 scales
    # are reused for the two projections and across all scratch windows.
    groups = bm * per_pass * (max(k,d)//64)
    qa = x.new_empty((groups,32), dtype=torch.uint8)
    sa = x.new_empty((groups,), dtype=torch.float32)
    tensors = (tiles, qa, sa, x, hidden, out, gate.w, gate.scale, gate.inv,
               down.w, down.scale, down.inv)
    rc = exec_s4(torch.cuda.current_stream(x.device).cuda_stream,
                 *(v.data_ptr() if v is not None else None for v in tensors),
                 slots, per_pass, bm, e, m, k, d, int(x.dtype==torch.bfloat16),
                 int(gate.scale.dtype==torch.bfloat16))
    if rc:
        raise RuntimeError(f"grouped_s4 CUDA launch failed, code={rc}")
    if not _launched:
        print(f"[G64 W4A4] native IMMA.16864.S4.S4 EP rank={os.getenv('RANK','0')} "
              f"M={m} K={k} D={d} experts={e} staging={x.dtype}", flush=True)
        _launched = True
    return out
