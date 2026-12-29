"""Spatially tiled FlashVSR on a normalized Wan 2.1 latent, one device per worker."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import time

import numpy as np
import torch


@dataclass(frozen=True)
class Tile:
    top: int
    bottom: int
    left: int
    right: int

    @property
    def shape(self):
        return self.bottom - self.top, self.right - self.left


def _axis(length):
    """All equal-width cuts on an 8-cell lattice, preferring 16 cells of context."""
    n = (length + 7) // 8
    yield [(0, 8*n)]
    for count in range(2, n+1):
        overlap = 2 if n >= 4*count else 1
        extent = math.ceil((n + overlap*(count-1)) / count)
        if n-extent < count-1:
            continue
        yield [(8*a, 8*(a+extent)) for a in
               (round(i*(n-extent)/(count-1)) for i in range(count))]
    if n > 1:
        yield [(8*i, 8*i+8) for i in range(n)]


def plan(height, width, *, max_area=4096, workers=8):
    """Choose equal-size tiles. Input units are unpadded Wan cells, not pixels."""
    if min(height, width, workers) < 1 or max_area < 64:
        raise ValueError("Expected positive dimensions/workers and max_area >= 64")
    area_limit = min(max_area, 15500)
    choices = []
    xp = list(_axis(width))
    for ys in _axis(height):
        for xs in xp:
            h, w = ys[0][1], xs[0][1]
            if h*w > area_limit or max(h, w) > 1024:
                continue
            count = len(ys)*len(xs)
            # Favor one wave of parallel workers without forcing tiny or
            # non-overlapping crops when a larger tile will fit.
            tiny = sum(max(0, 32-d) for d, axis in ((h, ys), (w, xs)) if len(axis) > 1)
            overhead = max(1, count*h*w / (height*width*1.8))
            waves = math.ceil(count/workers)
            cost = (h*w + 256) * (waves + count/(4*workers)) * (1 + tiny/16) * overhead
            # A single 8-cell window has no room to overlap its neighbor.
            # Only allow such cuts if the area limit rules out all better ones.
            hard_edges = sum(d == 8 and len(axis) > 1 for d, axis in ((h, ys), (w, xs)))
            choices.append(((hard_edges, cost, count, abs(h-w)), ys, xs))
    _, ys, xs = min(choices, key=lambda choice: choice[0])
    return [Tile(a, b, c, d) for a, b in ys for c, d in xs]


def _path(folder, index, latent):
    return Path(folder) / f"{index}.{'latent' if latent else 'rgb'}.npy"


def _grid(tiles):
    return max(t.bottom for t in tiles), max(t.right for t in tiles)


def _noise_chunks(device, dtype, grid, tile, padded_steps, seed):
    """Crop the same seeded field on every worker, independent of tile count."""
    h, w = grid
    rng = torch.Generator(device=device).manual_seed(seed)
    bounds = (slice(2*tile.top, 2*tile.bottom), slice(2*tile.left, 2*tile.right))
    # Preserve the exact original one-draw noise for regular clips. For
    # exceptionally large fields all workers use the same temporal strip order.
    size_bytes = 16 * padded_steps * 4 * h * w * dtype.itemsize
    if size_bytes <= 1 << 30:
        field = torch.randn((1, 16, padded_steps, 2*h, 2*w), device=device, dtype=dtype, generator=rng)
        local = field[..., bounds[0], bounds[1]].contiguous()
        del field
        for start in range(0, padded_steps, 2):
            if start == 0 or start >= 6:
                yield local[:, :, start:start+(6 if not start else 2)]
        return
    # No giant allocation for arbitrary resolution or duration. Generate
    # spatial strips in global coordinates, including strips outside our crop.
    for start in range(0, padded_steps, 2):
        if 0 < start < 6:
            continue
        size = 6 if start == 0 else 2
        th, tw = tile.shape
        chunk = torch.empty((1, 16, size, 2*th, 2*tw), device=device, dtype=dtype)
        rows = max(1, (64 << 20) // (16 * size * 4 * w * dtype.itemsize))
        for i in range(0, h, rows):
            j = min(i+rows, h)
            field = torch.randn((1, 16, size, 2*(j-i), 2*w), device=device, dtype=dtype, generator=rng)
            a, b = max(i, tile.top), min(j, tile.bottom)
            if a < b:
                chunk[..., 2*(a-tile.top):2*(b-tile.top), :].copy_(
                    field[..., 2*(a-i):2*(b-i), bounds[1]])
            del field
        yield chunk


def _denoise_step(net, noise, cond, offset, freqs, kv):
    """FlashVSR's original single-step streaming DiT with explicit cropped noise."""
    _, size, h, w, _ = cond.shape
    ratio = 2.0 * 768 * 1280 / (h*16 * w*16)
    topk = int((2*h*w//128)**2 * ratio) - 1
    x, grid = net.dit.patchify(noise)
    if tuple(grid) != (size, h, w):
        raise RuntimeError(f"Unexpected FlashVSR DiT grid {grid}")
    x = x + cond.flatten(1, 3)
    ft, fh, fw = freqs
    positions = torch.cat([
        ft[offset:offset+size].view(size, 1, 1, -1).expand(size, h, w, -1),
        fh[:h].view(1, h, 1, -1).expand(size, h, w, -1),
        fw[:w].view(1, 1, w, -1).expand(size, h, w, -1),
    ], dim=-1).reshape(size*h*w, 1, -1).to(net.device)
    for i, block in enumerate(net.dit.blocks):
        x, k, v = block(x, None, net.t_mod, positions, size, h, w, size//2, topk,
                        block_id=i, kv_len=3, is_full_block=False, is_stream=True,
                        pre_cache_k=kv[i][0], pre_cache_v=kv[i][1], local_range=11)
        kv[i] = (k, v)
        del k, v
    return noise - net.dit.unpatchify(net.dit.head(x, net.t), grid)


def _project(net, z, state, size, real, latent_only):
    """Stream the frozen projector. DiT uses hidden[i+1], TCDecoder uses hidden[i]."""
    proj = net.projector
    history, carry = state
    _, _, _, h, w = z.shape
    first = history is None
    raw = z if first else z[:, :, 1:]
    x = proj.stem(raw.transpose(1, 2).reshape(-1, 16, h, w))
    new_history = []
    for i, temporal in enumerate(proj.temporal):
        previous = None if first else history[i]
        x, cached = temporal(proj.stages[i](x), 1, previous, keep_cache=True)
        new_history.append(cached)
    hidden = proj.stages[-1](x).view(1, -1, 256, h, w)
    cond = proj.head(hidden[:, -size:].permute(0, 1, 3, 4, 2).contiguous())
    feature = None
    carry_next = None
    if not latent_only:
        if first:
            aligned = hidden[:, :real]
        else:
            aligned = carry if real == 1 else torch.cat((carry, hidden[:, :real-1]), dim=1)
        combined = torch.cat((aligned, z[:, :, :real].transpose(1, 2).to(hidden.dtype)), dim=2)
        feature = net.head(combined).to(net.dtype)
        carry_next = hidden[:, -1:].clone()
    return cond.to(net.dtype), feature, (new_history, carry_next)


def _source_chunk(video, grid, tile, start, size, device, mean, std):
    """Apply global edge replication before cropping. Materialize only this small crop."""
    _, _, t, h, w = video.shape
    y = tile.top - (grid[0]-h)//2
    x = tile.left - (grid[1]-w)//2
    th, tw = tile.shape
    z = video[:, :, start:min(t, start+size+1), max(0,y):min(h,y+th), max(0,x):min(w,x+tw)]
    if z.shape[-3:] != (size+1, th, tw):
        for axis, left, target in ((2, 0, size+1), (3, max(-y, 0), th), (4, max(-x, 0), tw)):
            if z.size(axis) != target:
                indices = (torch.arange(target)-left).clamp_(0, z.size(axis)-1)
                z = z.index_select(axis, indices)
    return z.contiguous().to(device=device, dtype=torch.float32) * std + mean


@torch.inference_mode()
def compute_tile(net, video, tiles, index, folder, *, latent_only=False, seed=0):
    """Write one BCTHW float32 normalized HR tile or THWC uint8 RGB tile atomically."""
    if __package__:
        from .vendor.flash.wan_sr.inputs import MEAN, STD
        from .vendor.flash.wan_sr.adapter import fuse_hr
    else:
        from vendor.flash.wan_sr.inputs import MEAN, STD
        from vendor.flash.wan_sr.adapter import fuse_hr

    begin = time.perf_counter()
    if (video.ndim != 5 or video.shape[:2] != (1, 16) or video.device.type != "cpu"
            or not video.is_floating_point() or min(video.shape) < 1):
        raise ValueError("Expected normalized floating point CPU Wan [1,16,T,h,w]")
    tile = tiles[index]
    grid = _grid(tiles)
    steps, h, w = video.shape[-3:]
    if grid != ((h+7)//8*8, (w+7)//8*8):
        raise ValueError("Tile grid and Wan latent dimensions disagree")
    padded = max(6, steps+steps%2)
    th, tw = tile.shape
    device = torch.device(net.device)
    mean, std = [torch.tensor(v, device=device, dtype=torch.float32).view(1,16,1,1,1) for v in (MEAN, STD)]
    parts = _noise_chunks(device, net.dtype, grid, tile, padded, seed)
    freqs = net.dit.freqs
    if padded > len(freqs[0]):
        if __package__:
            from .vendor.flash.wan_sr.wan_video_dit import precompute_freqs_cis
        else:
            from vendor.flash.wan_sr.wan_video_dit import precompute_freqs_cis
        freqs = (precompute_freqs_cis(2 * freqs[0].shape[-1], padded), *freqs[1:])
    kv = [(None, None)] * len(net.dit.blocks)
    state = (None, None)
    mem = None if latent_only else [None] * len(net.decoder.tail)
    shape = (1, 16, steps, 2*th, 2*tw) if latent_only else (4*steps-3, 16*th, 16*tw, 3)
    dest = _path(folder, index, latent_only)
    tmp = dest.with_suffix(".partial")
    data = np.lib.format.open_memmap(tmp, mode="w+", shape=shape, dtype="float32" if latent_only else "uint8")
    offset = written = 0
    try:
        with torch.autocast(device.type, enabled=False):
            for noise in parts:
                size = noise.shape[2]
                real = min(size, steps-offset)
                z = _source_chunk(video, grid, tile, offset, size, device, mean, std)
                with torch.autocast(device.type, dtype=net.dtype, enabled=net.dtype == torch.bfloat16):
                    cond, feature, state = _project(net, z, state, size, real, latent_only)
                del z
                hr = _denoise_step(net, noise, cond, offset, freqs, kv)[:, :, :real].contiguous()
                del cond, noise
                if not torch.isfinite(hr).all().item():
                    raise FloatingPointError("FlashVSR produced nonfinite latent")
                if latent_only:
                    data[:, :, offset:offset+real] = hr.float().cpu().numpy()
                    written += real
                else:
                    decoder = net.decoder
                    fused = fuse_hr(feature, hr, decoder.hr_kernel, decoder.bias)
                    del feature
                    output, mem = decoder.apply_tail(decoder.tail, fused, parallel=False,
                                                     show_progress_bar=False, mem=mem)
                    del fused
                    rgb = output[0, decoder.trim if not offset else 0:]
                    if not torch.isfinite(rgb).all().item():
                        raise FloatingPointError("FlashVSR produced nonfinite RGB")
                    for batch in rgb.split(4):
                        data[written:written+len(batch)] = (batch.permute(0, 2, 3, 1).float().clamp_(0, 1)
                            .mul_(255).round_().byte().contiguous().cpu().numpy())
                        written += len(batch)
                    del output, rgb, batch
                del hr
                offset += size
        if written != (steps if latent_only else 4*steps-3):
            raise RuntimeError(f"Unexpected FlashVSR output length {written}")
        data.flush()
        del data
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    info = dict(index=index, roi=[tile.top,tile.bottom,tile.left,tile.right], steps=steps,
                frames=4*steps-3, latent_only=latent_only, total_s=round(time.perf_counter()-begin, 3))
    if device.type == "cuda":
        info["peak_gib"] = round(torch.cuda.max_memory_allocated(device)/2**30, 3)
    return info


def _windows(spans, scale):
    """Normalize raised cosine windows, including any triple-overlap from rounding."""
    spans = sorted(set(spans))
    weights = {}
    total = np.zeros(spans[-1][1]*scale, np.float32)
    for i, (a, b) in enumerate(spans):
        w = np.ones((b-a)*scale, np.float32)
        left = (spans[i-1][1]-a)*scale if i else 0
        right = (b-spans[i+1][0])*scale if i+1 < len(spans) else 0
        for n, side in ((left, w), (right, w[::-1])):
            if n > 0:
                side[:n] *= np.sin((np.arange(n)+0.5) * (np.pi/(2*n)))**2
        weights[a,b] = w
        total[a*scale:b*scale] += w
    if not (total > 0).all():
        raise ValueError("Incomplete tile coverage")
    for (a,b), w in weights.items():
        w /= total[a*scale:b*scale]
    return weights


def _parts(tiles, folder, height, width, steps, *, latent):
    scale = 2 if latent else 16
    h, w = _grid(tiles)
    if (h,w) != ((height+7)//8*8, (width+7)//8*8):
        raise ValueError("Input geometry does not match tile grid")
    wy = _windows([(t.top,t.bottom) for t in tiles], scale)
    wx = _windows([(t.left,t.right) for t in tiles], scale)
    if len(set(tiles)) != len(tiles) or len(tiles) != len(wy)*len(wx):
        raise ValueError("Expected each tile exactly once")
    top, left = (h-height)//2, (w-width)//2
    for idx, t in enumerate(tiles):
        array = np.load(_path(folder, idx, latent), mmap_mode="r", allow_pickle=False)
        th, tw = t.shape
        expected = (1,16,steps,2*th,2*tw) if latent else (4*steps-3,16*th,16*tw,3)
        if array.shape != expected or array.dtype != (np.float32 if latent else np.uint8):
            raise ValueError(f"Bad tile {idx}: {array.shape}, {array.dtype}, expected {expected}")
        y0, y1 = max(top,t.top), min(top+height,t.bottom)
        x0, x1 = max(left,t.left), min(left+width,t.right)
        ys, xs = slice((y0-top)*scale,(y1-top)*scale), slice((x0-left)*scale,(x1-left)*scale)
        ty, tx = slice((y0-t.top)*scale,(y1-t.top)*scale), slice((x0-t.left)*scale,(x1-t.left)*scale)
        weight = wy[t.top,t.bottom][ty,None] * wx[t.left,t.right][None,tx]
        crop = array[...,ty,tx] if latent else array[:,ty,tx,:]
        yield ys, xs, weight, crop


def stitch_latent(tiles, folder, height, width, steps):
    """Blend HR Wan21 latent tiles directly into the input for a second spatial pass."""
    output = np.zeros((1,16,steps,2*height,2*width), dtype=np.float32)
    for ys, xs, weight, crop in _parts(tiles, folder, height, width, steps, latent=True):
        for start in range(0, steps, 8):
            src = crop[:, :, start:start+8]
            if not np.isfinite(src).all():
                raise FloatingPointError("Nonfinite HR latent tile")
            output[:, :, start:start+8, ys, xs] += src * weight
    return torch.from_numpy(output)


def iter_rgb(tiles, folder, height, width, steps):
    """Yield one cropped HWC uint8 RGB frame at a time, without stacking the clip."""
    parts = list(_parts(tiles, folder, height, width, steps, latent=False))
    if len(parts) == 1:
        for frame in parts[0][-1]:
            yield np.ascontiguousarray(frame)
        return
    acc = np.empty((16*height, 16*width, 3), dtype=np.float32)
    for i in range(4*steps-3):
        acc.fill(0)
        for ys, xs, weight, crop in parts:
            acc[ys,xs] += crop[i] * weight[...,None]
        np.add(acc, 0.5, out=acc)
        np.clip(acc, 0, 255, out=acc)
        yield acc.astype(np.uint8)
