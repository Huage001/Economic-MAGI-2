"""CUDA ConvRot-256 and symmetric row quantization. Imported lazily on eligible inputs."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _butterfly(x, BLOCK: tl.constexpr):
    # Comfy's 4x4 base is all ones with a negative anti-diagonal. Move the
    # processed base-4 digit to the front of each 256 group. Four passes
    # apply the Kronecker power and restore the checkpoint's channel order.
    ac, bd = tl.split(tl.reshape(x, (BLOCK // 4, 2, 2)))
    a, c = tl.split(ac)
    b, d = tl.split(bd)
    ab, cd = a + b, c + d
    diff_ab, diff_cd = a - b, c - d
    even = tl.join(ab + diff_cd, cd + diff_ab)
    odd = tl.join(ab - diff_cd, cd - diff_ab)
    groups = tl.reshape(tl.join(even, odd), (BLOCK // 256, 64, 4))
    return tl.reshape(tl.permute(groups, (0, 2, 1)), (BLOCK,))


@triton.jit
def _convrot_row(X, Y, Stat, STRIDE, K: tl.constexpr, BLOCK: tl.constexpr, QUANTIZE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * STRIDE + col, mask=col < K, other=0.0).to(tl.float32)
    for _ in tl.static_range(4):
        x = _butterfly(x, BLOCK)
    # Round once to the projection dtype as in the PyTorch rotation matmul.
    rotated = (x * 0.0625).to(X.dtype.element_ty)
    value = rotated.to(tl.float32)
    peak = tl.max(tl.abs(value), axis=0)
    if QUANTIZE:
        scale = tl.maximum(peak, 1e-20) * (1.0 / 127.0)
        q = libdevice.rint(value / scale)
        tl.store(Stat + row, scale)
        tl.store(Y + row * K + col, tl.maximum(-127.0, tl.minimum(127.0, q)).to(tl.int8), mask=col < K)
    else:
        # TP-reduce needs the global maximum before converting to INT8.
        tl.store(Stat + row, peak)
        tl.store(Y + row * K + col, rotated, mask=col < K)


def convrot256(x, *, quantize):
    m, k = x.shape
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16) or k % 256 or not 0 < k <= 16384:
        raise ValueError("Expected CUDA BF16/FP16 [M, 256*g] with 1 <= g <= 64")
    if x.stride(1) != 1:
        x = x.contiguous()
    out = torch.empty((m, k), dtype=torch.int8 if quantize else x.dtype, device=x.device)
    stats = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    if m:
        block = triton.next_power_of_2(k)
        with torch.cuda.device(x.device):
            _convrot_row[(m,)](x, out, stats, x.stride(0), k, block, quantize,
                               num_warps=8 if block >= 8192 else 4)
    return out, stats
