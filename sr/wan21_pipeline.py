"""Full-clip Wan2.2 -> Wan2.1 -> FlashVSR on one host, with one worker per NPU.

The default group is Gloo for metadata and the normalized CPU latent. Only
point-to-point BF16 activations use the optional HCCL group. No temporal SR.
"""
from datetime import timedelta

import torch
import torch.distributed as dist

from vendor.flash.wan_sr import WanFlashVSR
from vendor.flash.wan_sr.adapter import frozen_inputs
from vendor.flash.wan_sr.inputs import Clip, prepare
from wan21_map import _encode, map_wan21


class Link:

    def __init__(self, device, backend):
        if backend not in ("gloo", "hccl") or dist.get_backend() != "gloo":
            raise ValueError("Expected Gloo control with Gloo or HCCL transport")
        self.device = device
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.data = None
        if backend == 'hccl' and self.world > 1:
            self.data = dist.new_group(backend='hccl', timeout=timedelta(minutes=7))
            x = torch.ones(1, device=device)
            dist.all_reduce(x, group=self.data)
            if x.item() != self.world:
                raise RuntimeError('HCCL initialization failed')
        self.sent = 0

    def send(self, x, dst, *, header=False):
        if x.dtype != torch.bfloat16:
            raise TypeError(f'Expected BF16, got {x.dtype}')
        if header:
            if x.ndim != 5:
                raise ValueError(x.shape)
            dist.send(torch.tensor(list(x.shape), dtype=torch.int64), dst=dst)
        b = x.detach().contiguous().view(torch.uint8)
        if self.data is None:
            b = b.cpu()
        dist.send(b, dst=dst, group=self.data)
        self.sent += b.numel()

    def receive(self, src, shape=None):
        if shape is None:
            dims = torch.empty(5, dtype=torch.int64)
            dist.recv(dims, src=src)
            shape = tuple(dims.tolist())
        out = torch.empty(
            shape, device='cpu' if self.data is None else self.device, dtype=torch.bfloat16)
        dist.recv(out.view(torch.uint8), src=src, group=self.data)
        return out.to(self.device)


def stages(world):
    # Op 0: input convolution and mid block. Each up block contributes
    # three residual ops followed by one resample + shortcut op.
    cuts = {
        1: (0, 9),
        2: (0, 5, 9),
        4: (0, 1, 5, 7, 9),
        8: (0, 1, 3, 4, 5, 6, 7, 8, 9),
    }
    if world not in cuts:
        raise ValueError("Use 1, 2, 4 or 8 workers")
    return tuple(zip(cuts[world], cuts[world][1:]))


def _up(block, h, start, stop, fc, fi, first):
    """Transport a live residual skip alongside activations at interior cuts."""
    if (start, stop) == (0, 4):
        return block(h, feat_cache=fc, feat_idx=fi, first_chunk=first)
    if len(block.resnets) != 3 or block.upsampler is None or block.avg_shortcut is None:
        raise ValueError("Expected a Wan2.2 residual upsampling block")
    if start == 0:
        skip = h.clone()
    else:
        h, skip = h.split([block.out_dim, block.in_dim], dim=1)
        h, skip = h.contiguous(), skip.contiguous()
    for i in range(start, min(3, stop)):
        h = block.resnets[i](h, feat_cache=fc, feat_idx=fi)
    if stop < 4:
        return torch.cat([h, skip], dim=1)
    h = block.upsampler(h, feat_cache=fc, feat_idx=fi)
    return h + block.avg_shortcut(skip, first_chunk=first)


@torch.inference_mode()
def _trunk(mapper, video, link, groups):
    from unilatent.model_fm import _pack_t_to_t2_5d
    endpoint = mapper.src.interface
    if endpoint.src_trunk != 'wan22_4x' or mapper.dtype != torch.bfloat16:
        raise RuntimeError('Expected the Wan2.2 4x causal trunk and BF16')
    r = link.rank
    lo, hi = groups[r]
    wm = mapper.wan
    wm.clear_cache()
    output = []
    try:
        with torch.autocast('npu', dtype=mapper.dtype, cache_enabled=False):
            if r == 0:
                raw = video.contiguous().to(mapper.device, torch.float32) * mapper.std + mapper.mean
                x = wm.post_quant_conv(raw.contiguous().to(dtype=mapper.dtype))
            for i in range(video.shape[2]):
                # Local indices restart each step. The cached tensors stay on
                # the device that owns the convolution for the entire clip.
                fc, fi = wm._feat_map, [0]
                if r == 0:
                    h = x[:, :, i:i+1]
                    cx = h[:, :, -2:].clone()
                    if cx.size(2) < 2 and fc[0] is not None:
                        cx = torch.cat([fc[0][:, :, -1:].to(cx.device), cx], dim=2)
                    h = wm.decoder.conv_in(h, fc[0])
                    fc[0] = cx
                    fi[0] += 1
                    h = wm.decoder.mid_block(h, feat_cache=fc, feat_idx=fi)
                else:
                    h = link.receive(r-1)
                for k, offset in enumerate((1, 5)):
                    start, stop = max(0, lo-offset), min(4, hi-offset)
                    if start < stop:
                        h = _up(wm.decoder.up_blocks[k], h, start, stop, fc, fi, i == 0)
                if r+1 < len(groups):
                    link.send(h, r+1, header=True)
                else:
                    output.append(h)
            if output:
                return _pack_t_to_t2_5d(torch.cat(output, dim=2))
    finally:
        wm.clear_cache()


@torch.no_grad()
def mapped(mapper, video, link):
    """Keep causal caches on their owning ranks, then encode the whole clip once."""
    n, h, w = video.shape[-3:]
    if link.world == 1:
        return map_wan21(mapper, video, max_tokens=n)
    if min(h, w) < 5:
        raise ValueError("Full-context mode requires at least five Wan2.2 cells per axis")
    groups = stages(link.world)
    owner = len(groups) - 1
    endpoint = mapper.src.interface
    try:
        trunk = _trunk(mapper, video, link, groups)
        if link.rank == owner:
            # The graft calls this once. Reuse its original attention and
            # Wan2.1 projection without changing the vendor class.
            if "_run_src_trunk" in vars(endpoint):
                raise RuntimeError("Unexpected trunk override")
            buf = [trunk]
            del trunk
            endpoint._run_src_trunk = lambda z: buf.pop()
            try:
                y = _encode(mapper, video).clone().contiguous()
            finally:
                del endpoint._run_src_trunk
            if buf:
                raise RuntimeError("Mapper did not consume the distributed trunk")
        else:
            y = torch.empty((1, 16, n, 2*h, 2*w), dtype=torch.float32)
        dist.broadcast(y, src=owner)
        return y
    finally:
        mapper._clear_request()


def grids(shape, scale):
    """Derive both passes from the real, unpadded source geometry on every rank."""
    if len(shape) != 5 or tuple(shape[:2]) != (1, 16) or min(shape) < 1 or scale not in (2, 4):
        raise ValueError("Expected [1,16,T,H,W] and scale 2 or 4")
    t, h, w = shape[-3:]
    result = []
    for factor in ([1, 2] if scale == 4 else [1]):
        grid = Clip(t, h*factor, w*factor, 4*t-3).padded
        steps, height, width = grid
        # Each 2x8x8 window is one 128-token block. At most three
        # previous pairs and one incoming pair are visible together.
        if max(grid) > 1024 or min(steps // 2, 4) * height * width // 64 > 4096:
            raise ValueError("Full-frame RoPE/BSA limit exceeded. Use the tiled Wan2.1 backend")
        result.append(grid)
    return result


def schedule(steps, world, depth):
    if steps < 6 or steps % 2 or world < 1 or world > depth:
        raise ValueError((steps, world, depth))
    spans = [(0, 6)] + [(i, 2) for i in range(6, steps, 2)]
    cuts = [round(i * depth / world) for i in range(world + 1)]
    return spans, cuts


class FlashPipeline(WanFlashVSR):
    """Execute consecutive layer stages on different temporal microbatches concurrently.

    Rank 0 keeps the projector, TCDecoder, noise and crop logic from the original
    pipeline. Every other rank receives only the current hidden state. The last
    stage returns the small predicted residual, never an RGB movie.
    """

    def __init__(self, link, weights):
        super().__init__(device=link.device, weights=weights)
        self.link = link

    @torch.no_grad()
    def run(self, video, scale, seed=0):
        """Consume normalized Wan2.1. Only rank zero materializes decoded RGB."""
        passes = grids(video.shape, scale)
        if self.link.rank:
            for steps, h, w in passes:
                self._stage(None, None, steps, h, w)
            return None
        if scale == 4:
            video = self._latent_pass(video, seed)
        return self(video, convention="wan", seed=seed)

    def _latent_pass(self, video, seed):
        # Intermediate x2 stays in normalized latent space. Crop before
        # padding the second pass, including when either margin is odd.
        raw, clip = prepare(video, convention="wan")
        z = clip.pad(raw.to(self.device))
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.dtype == torch.bfloat16):
            hidden, cond = frozen_inputs(self.projector, z, with_dit=True)
        del hidden, raw, z
        hr = self._denoise(cond.to(self.dtype), seed)
        _, h, w = clip.padded
        top, left = (h - clip.height) // 2 * 2, (w - clip.width) // 2 * 2
        return hr[:, :, :clip.steps, top:top+2*clip.height, left:left+2*clip.width].contiguous()

    def _denoise(self, cond, seed):
        if self.link.world == 1:
            return super()._denoise(cond, seed)
        _, steps, h, w, _ = cond.shape
        noise = torch.randn((1, 16, steps, 2*h, 2*w),
                            generator=torch.Generator(self.device).manual_seed(seed),
                            device=self.device, dtype=self.dtype)
        return self._stage(noise, cond, steps, h, w)

    def _stage(self, noise, cond, steps, h, w):
        rank, n = self.link.rank, self.link.world
        spans, cuts = schedule(steps, n, len(self.dit.blocks))
        lo, hi = cuts[rank:rank + 2]
        ratio = 2.0 * 768 * 1280 / (h * 16 * w * 16)
        topk = int((2 * h * w // 128)**2 * ratio) - 1
        cache = {i: (None, None) for i in range(lo, hi)}
        outputs = []
        ft, fh, fw = self.dit.freqs
        for offset, size in spans:
            grid = (size, h, w)
            if rank == 0:
                chunk = noise[:, :, offset:offset + size]
                x, shape = self.dit.patchify(chunk)
                if tuple(shape) != grid:
                    raise RuntimeError((shape, grid))
                x = x + cond[:, offset:offset + size].flatten(1, 3)
            else:
                x = self.link.receive(rank - 1, (1, size * h * w, self.dit.dim))
            freqs = torch.cat(
                [
                    ft[offset:offset + size].view(size, 1, 1, -1).expand(size, h, w, -1), fh[:h].view(
                        1, h, 1, -1).expand(size, h, w, -1), fw[:w].view(1, 1, w, -1).expand(
                            size, h, w, -1)
                ], dim=-1).reshape(size * h * w, 1, -1).to(self.device)
            for i in range(lo, hi):
                k, v = cache[i]
                x, k, v = self.dit.blocks[i](
                    x, None, self.t_mod, freqs, size, h, w, size // 2, topk, block_id=i, kv_len=3,
                    is_full_block=False, is_stream=True, pre_cache_k=k, pre_cache_v=v, local_range=11)
                cache[i] = (k, v)
            if rank + 1 < n:
                self.link.send(x, rank + 1)
            else:
                pred = self.dit.unpatchify(self.dit.head(x, self.t), grid)
                outputs.append(pred)
        # End-of-pass drain. Sending each prediction back immediately would
        # serialize all stages (and could deadlock with blocking sends).
        if rank == n - 1:
            self.link.send(torch.cat(outputs, dim=2), 0)
        if rank == 0:
            pred = self.link.receive(n - 1, noise.shape)
            return noise - pred
