"""Wan 2.1 latent scaling, FlashVSR window padding and output geometry."""
from dataclasses import dataclass

import torch

MEAN = (-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
        0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921)
STD = (2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
       3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160)


@dataclass(frozen=True)
class Clip:
    steps: int
    height: int
    width: int
    frames: int

    @property
    def padded(self):
        return max(6, self.steps + self.steps % 2), (self.height+7)//8*8, (self.width+7)//8*8

    @property
    def shape(self):
        return (1, 3, self.frames, self.height*16, self.width*16)

    def pad(self, z):
        # Concatenation works on CPU, NPU and CUDA and preserves the mapper output.
        for dim, target in zip((2, 3, 4), self.padded):
            extra = target - z.size(dim)
            if extra:
                left = 0 if dim == 2 else extra // 2
                parts = []
                if left:
                    parts.append(z.narrow(dim, 0, 1).repeat_interleave(left, dim))
                parts.extend([z, z.narrow(dim, z.size(dim)-1, 1).repeat_interleave(extra-left, dim)])
                z = torch.cat(parts, dim)
        return z.contiguous()

    def crop(self, y):
        _, hp, wp = self.padded
        top, left = (hp-self.height)//2*16, (wp-self.width)//2*16
        out = y[:, :, :self.frames, top:top+self.height*16, left:left+self.width*16]
        if tuple(out.shape) != self.shape:
            raise RuntimeError(f"Decoded {tuple(out.shape)}, expected {self.shape}")
        return out.contiguous()


def prepare(z, *, convention, layout="bcthw", frames=None):
    """Return the unpadded raw latent on its existing device plus geometry."""
    if not torch.is_tensor(z) or z.ndim not in (4, 5) or not z.is_floating_point():
        raise ValueError("Expected a rank-4 or rank-5 floating-point Wan tensor")
    z = z.detach()
    if z.ndim == 4:
        z = z[None]
    if layout == "btchw":
        z = z.transpose(1, 2)
    elif layout != "bcthw":
        raise ValueError("layout must be bcthw or btchw")
    if z.shape[:2] != (1, 16) or min(z.shape) < 1:
        raise ValueError(f"Expected [1,16,T,H,W] after layout conversion, got {tuple(z.shape)}")
    t, h, w = z.shape[2:]
    total = 4*t - 3
    if frames is None:
        frames = total
    if not isinstance(frames, int) or not 1 <= frames <= total:
        raise ValueError(f"frames must be between 1 and {total} for {t} latent steps")
    clip = Clip(t, h, w, frames)
    if max(clip.padded) > 1024:
        raise ValueError("RoPE supports at most 1024 positions on each padded axis")
    z = z.float()
    if convention == "wan":
        z = z * z.new_tensor(STD).view(1, 16, 1, 1, 1) + z.new_tensor(MEAN).view(1, 16, 1, 1, 1)
    elif convention != "raw":
        raise ValueError("convention must be raw or wan")
    if not torch.isfinite(z).all().item():
        raise FloatingPointError("Mapper produced a NaN or infinity")
    return z.contiguous(), clip
