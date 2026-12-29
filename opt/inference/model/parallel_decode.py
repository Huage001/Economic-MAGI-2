"""Distribute MAGI-2 TurboVAED's existing overlapping windows across ranks.

As in LightX2V's MAGI-2 TurboVAE, ownership is round-robin. Each window keeps
the exact SandAI decoder inputs and boundary flags. Only trimmed uint8 pixels
travel to rank zero, where the final THWC array lives in host memory.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from typing import NamedTuple

import os

import numpy as np
import torch
import torch.distributed as dist


class _Window(NamedTuple):
    source: slice
    crop: slice
    frames: slice


def _windows(t: int, first: int, step: int, ratio: int):
    """Original latent slices including one neighbor on each available side."""
    padded = first + max(0, (t - first + step - 1) // step) * step
    end = 1 + (min(first, t) - 1) * ratio
    windows = [_Window(slice(0, min(first + 1, padded)), slice(0, end), slice(0, end))]
    for i in range(first, padded, step):
        # The decoder expands all frames by ratio except the very first one.
        # Drop the left context, then keep only real output (no right context or padding).
        count = min(step, t - i) * ratio
        source = slice(i - 1, min(i + step + 1, padded))
        windows.append(_Window(source, slice(ratio, ratio + count), slice(end, end + count)))
        end += count
    return windows, padded - t


def _pixels(video: torch.Tensor, out: torch.Tensor) -> None:
    """Apply the pipeline's finite check, scaling and truncation in bounded chunks."""
    if video.ndim != 4 or video.permute(1, 2, 3, 0).shape != out.shape:
        raise ValueError(f"TurboVAED returned incompatible video shape {tuple(video.shape)}")
    for start in range(0, out.shape[0], 8):
        part = slice(start, start + 8)
        x = video[:, part].float()
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite video decoder output")
        y = x.mul(0.5).add_(0.5).clamp_(0, 1).mul_(255)
        out[part].copy_(y.permute(1, 2, 3, 0).to(torch.uint8))


def _prepare(vae, latent: torch.Tensor, padding: int) -> torch.Tensor:
    # Match TurboVAED._sliding_window_decode, including the initial latent
    # cast before applying the FP32 latent statistics.
    param = next(vae.decoder.parameters())
    z = latent[None].to(device=param.device, dtype=param.dtype)
    mean, inv_std = (v.to(z.device).view(1, vae.z_dim, 1, 1, 1) for v in vae.scale)
    z = (z / inv_std + mean).to(param.dtype)
    if padding:
        z = torch.cat((z, z[:, :, -1:].expand(-1, -1, padding, -1, -1)), dim=2)
    return z


@contextmanager
def _check_ranks(world, device):
    """Report decoder failures to all peers before any receive can block."""
    if world == 1:
        yield
        return
    failed = torch.zeros(1, dtype=torch.int32, device=device)
    try:
        yield
    except Exception:
        failed.fill_(1)
        dist.all_reduce(failed)
        raise
    dist.all_reduce(failed)
    if failed.item():
        raise RuntimeError("TurboVAED failed on another rank")


@torch.no_grad()
def decode_turbo_parallel(
    get_vae: Callable[[], torch.nn.Module], latent: torch.Tensor, tail: int = 0
) -> np.ndarray | None:
    """Call on every rank with identical [C,T,H,W] latents and a lazy local VAE getter.

    Ranks without work need no decoder. The communication device is latent.device
    (CPU for Gloo, local NPU for HCCL). Rank 0 returns CPU THWC uint8 including
    copies of the last valid frame. Other ranks return None.
    """
    if latent.ndim != 4 or min(latent.shape) < 1 or type(tail) is not int or tail < 0:
        raise ValueError("expected a non-empty [C,T,H,W] latent and a nonnegative integer tail")
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if world > 1 else 0
    device = latent.device
    _, t, h, w = latent.shape
    layout = torch.empty(4, dtype=torch.int32, device=device)
    with _check_ranks(world, device):
        if rank == 0:
            vae = get_vae()
            values = (
                vae.first_chunk_size,
                vae.step_size,
                vae.temporal_compression_ratio,
                vae.spatial_compression_ratio,
            )
            if min(values) < 1:
                raise ValueError("invalid TurboVAED window sizes or compression ratios")
            layout.copy_(torch.tensor(values, dtype=torch.int32))
    if world > 1:
        dist.broadcast(layout, src=0)
    first, step, ratio, scale = layout.tolist()
    hi_step = int(os.getenv("MAGI2_VAE_720P_STEP", "2"))
    if hi_step > 0 and h * w >= 2800:
        first = min(first, hi_step)
        step = min(step, hi_step)
    windows, padding = _windows(t, first, step, ratio)
    pixel_count = 1 + (t - 1) * ratio
    shape = (h * scale, w * scale, 3)
    parallel = world > 1 and len(windows) > 1
    with _check_ranks(world, device):
        if rank == 0:
            result = torch.empty((pixel_count + tail, *shape), dtype=torch.uint8, device="cpu")
        if not parallel:
            if rank == 0:
                param = next(vae.decoder.parameters())
                video = vae.decode(latent[None].to(param.device, param.dtype))[0]
                _pixels(video, result[:pixel_count])
        elif rank < len(windows):
            if rank != 0:
                vae = get_vae()
            z = _prepare(vae, latent, padding)

    if parallel:
        for start in range(0, len(windows), world):
            batch = windows[start : start + world]
            with _check_ranks(world, device):
                if rank < len(batch):
                    source, crop, frames = batch[rank]
                    y = vae.decoder(z[:, :, source], is_first_chunk=start + rank == 0)
                    if rank == 0:
                        chunk = result[frames]
                    else:
                        chunk = torch.empty(
                            (frames.stop - frames.start, *shape), dtype=torch.uint8, device=device
                        )
                    _pixels(y[0, :, crop], chunk)
                    del y
            if rank == 0:
                for owner, window in enumerate(batch[1:], start=1):
                    dest = result[window.frames]
                    # Gloo can receive directly into the result. HCCL needs just
                    # one window-sized device buffer, never a full-clip gather.
                    buf = dest if device.type == "cpu" else torch.empty_like(dest, device=device)
                    dist.recv(buf, src=owner)
                    if buf is not dest:
                        dest.copy_(buf)
                    del buf
            elif rank < len(batch):
                dist.send(chunk, dst=0)
                del chunk

    if rank != 0:
        return None
    if tail:
        result[pixel_count:] = result[pixel_count - 1]
    return result.numpy()
