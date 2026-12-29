"""Project raw Wan2.1 latents onto the FlashVSR ×2 condition grid."""

import torch
from torch import nn
from torch.nn import functional as F


class _ChannelRMSNorm(nn.Module):
    """Normalize channels independently at each (frame, y, x)."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x):
        rms_inv = torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + 1e-6)
        return (x * rms_inv).to(x.dtype) * self.weight.to(x.dtype)


class _SpatialBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            _ChannelRMSNorm(channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
            _ChannelRMSNorm(channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.layers(x)


class _TemporalBlock(nn.Module):
    history = 2

    def __init__(self, channels):
        super().__init__()
        self.norm = _ChannelRMSNorm(channels)
        self.conv = nn.Conv3d(channels, channels, (self.history + 1, 1, 1))

    def forward(self, x, batch, past, keep_cache):
        # Fold/unfold only the frame axis. Each layer caches its own conv inputs.
        h = F.silu(self.norm(x)).reshape(batch, -1, *x.shape[1:]).transpose(1, 2)
        if past is None:
            h = F.pad(h, (0, 0, 0, 0, self.history, 0))
        else:
            expected = (batch, x.shape[1], self.history, *x.shape[2:])
            if past.shape != expected or past.dtype != h.dtype or past.device != h.device:
                raise ValueError("Stream batch, grid, dtype or device changed")
            h = torch.cat((past, h), dim=2)
        # Clone a small slice so inference does not hold on to the full chunk.
        # Keeping the autograd edge allows training across chunk boundaries.
        cache = h[:, :, -self.history:].clone() if keep_cache else None
        return x + self.conv(h).transpose(1, 2).reshape_as(x), cache


class LatentProjector(nn.Module):
    """[B,16,S,H,W] raw Wan latent -> [B,S,H,W,D] FlashVSR condition.

    A step at index i reads at most z[i-history:i+1]. The output for step
    zero is discarded, then step i+1 supervises condition i. A repeated final
    latent supplies the last condition. No input is resized here.
    """

    def __init__(self, hidden=256, out_dim=1536, blocks=6):
        super().__init__()
        if hidden < 1 or out_dim < 1 or blocks < 0:
            raise ValueError("Expected positive hidden/out_dim and nonnegative blocks")
        self.stem = nn.Conv2d(16, hidden, 3, padding=1)
        self.stages = nn.ModuleList(
            nn.Sequential(*(_SpatialBlock(hidden) for _ in range(i, blocks, 3)))
            for i in range(3)
        )
        self.temporal = nn.ModuleList(_TemporalBlock(hidden) for _ in range(2))
        self.history = sum(layer.history for layer in self.temporal)
        self.head = nn.Linear(hidden, out_dim)

    def _run(self, z, state, *, aligned, final):
        if z.ndim != 5 or z.shape[1] != 16 or min(z.shape) < 1 or not z.is_floating_point():
            raise ValueError("Expected nonempty floating-point Wan latents [B,16,S,H,W]")
        if state is not None and len(state) != len(self.temporal):
            raise ValueError("Expected one cache per temporal block")
        if aligned and final:
            z = torch.cat((z, z[:, :, -1:]), dim=2)
        b, c, s, h, w = z.shape
        x = self.stem(z.transpose(1, 2).reshape(b * s, c, h, w))
        caches = []
        for i, layer in enumerate(self.temporal):
            past = None if state is None else state[i]
            x, cache = layer(self.stages[i](x), b, past, keep_cache=not final)
            caches.append(cache)
        x = self.stages[-1](x).reshape(b, s, -1, h, w)
        if aligned and state is None:
            x = x[:, 1:]
        y = self.head(x.permute(0, 1, 3, 4, 2).contiguous())
        return y, None if final else tuple(caches)

    def forward_steps(self, z):
        """Raw causal steps for window training. Caller supplies any history and tail."""
        return self._run(z, None, aligned=False, final=True)[0]

    def forward_chunk(self, z, state=None, *, final=False):
        """Feed a nonempty real chunk. Pass the returned state to the next call.

        Start with state=None. The first chunk may emit zero frames. Set final=True
        on the last chunk to append the repeated step and close the stream.
        """
        return self._run(z, state, aligned=True, final=final)

    def forward(self, z, *, aligned=True):
        """Use aligned=False to run forward_steps through a DDP wrapper."""
        if not aligned:
            return self.forward_steps(z)
        return self.forward_chunk(z, final=True)[0]
