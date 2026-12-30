"""NVFP4 with linear (unswizzled) E4M3FN scales and one FP32 gain per expert."""

from functools import lru_cache
import math

import torch

FORMAT = "magi2-nvfp4-h32-g16-v1"
MANIFEST = "nvfp4_manifest.json"
BLOCK_SIZE = 16
HADAMARD = 32
EXPERTS_PER_HEAD = 256


@lru_cache(maxsize=16)
def _h32(device, dtype):
    h = torch.ones(1, 1, dtype=torch.float32, device="cpu")
    for _ in range(5):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return (h / math.sqrt(HADAMARD)).to(device=device, dtype=dtype)


def rotate_h32(x):
    """Apply the normalized Sylvester H32 matrix independently along the last axis."""
    if not x.ndim or not x.is_floating_point() or x.size(-1) % HADAMARD:
        raise ValueError("H32 needs floating-point input and a last dimension divisible by 32")
    with torch.autocast(x.device.type, enabled=False):
        return (x.reshape(-1, HADAMARD) @ _h32(x.device, x.dtype)).reshape_as(x)


def _e2m1(x):
    """Round to 0, 1/2, 1, 3/2, 2, 3, 4, 6 with ties to the even code."""
    a = x.abs()
    # At 2 and 4 the adjacent ranges agree. Even offsets preserve tie parity.
    mag = torch.where(a < 2, (a * 2).round(),
                      torch.where(a < 4, a.round() + 2, (a * 0.5).round() + 4))
    return mag.clamp_max_(7).to(torch.uint8) | (x.signbit().to(torch.uint8) << 3)


@torch.no_grad()
def quantize_fp4(x):
    """Quantize finite [E,N,K] weights to packed E2M1, E4M3FN bytes and FP32 [E]."""
    if x.ndim != 3 or not x.is_floating_point() or not x.size(1) or not x.size(2) or x.size(2) % BLOCK_SIZE:
        raise ValueError("NVFP4 requires floating-point [E,N,K] with positive N and K divisible by 16")
    blocks = x.float().unflatten(-1, (x.size(-1) // BLOCK_SIZE, BLOCK_SIZE))
    peak = blocks.abs().amax(-1)
    global_scale = peak.amax((1, 2)) / (448.0 * 6.0)
    gain = global_scale[:, None, None]
    # Round the block scales *before* choosing E2M1 codes, as used by the GEMM.
    raw = peak / 6.0 / torch.where(gain > 0, gain, 1.0)
    fp8 = raw.clamp_max_(448.0).to(torch.float8_e4m3fn)
    divisor = fp8.float() * gain
    normalized = blocks / torch.where(divisor > 0, divisor, 1.0).unsqueeze(-1)
    normalized.masked_fill_((divisor == 0).unsqueeze(-1), 0)
    code = _e2m1(normalized).flatten(-2)
    q = (code[..., ::2] | (code[..., 1::2] << 4)).contiguous()
    return q, fp8.view(torch.uint8).contiguous(), global_scale.contiguous()


@lru_cache(maxsize=8)
def _levels(device):
    positive = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=device)
    return torch.cat((positive, -positive))


def dequantize_fp4(q, scale, global_scale):
    """Reference unpack to FP32 [E,N,K]. Input scales use checkpoint order."""
    if (q.ndim != 3 or q.dtype != torch.uint8 or q.shape[-1] % (BLOCK_SIZE // 2)
            or scale.dtype != torch.uint8 or scale.shape != (*q.shape[:2], q.size(2) // (BLOCK_SIZE // 2))
            or global_scale.dtype != torch.float32 or global_scale.shape != (q.size(0),)
            or not q.device == scale.device == global_scale.device):
        raise ValueError("Invalid NVFP4 packed tensors or scale layout")
    code = torch.stack((q & 15, q >> 4), dim=-1).flatten(-2)
    values = _levels(q.device)[code.int()].view(*scale.shape, BLOCK_SIZE)
    gain = scale.contiguous().view(torch.float8_e4m3fn).float() * global_scale[:, None, None]
    return values.mul_(gain.unsqueeze(-1)).flatten(-2)
