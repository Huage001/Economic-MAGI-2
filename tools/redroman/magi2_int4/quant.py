"""Portable definition of the MAGI-2 expert W4A4 format and its numerical oracle.

Each 64-element input group has a BF16 scale. Signed two's complement,
even K in the low nibble. Expert storage is [E, K/64, N, 32] for coalesced
loads across output channels. This is NOT the Nunchaku checkpoint layout.
"""
from __future__ import annotations

import torch
from torch import nn

GROUP = 64
BF = torch.bfloat16
FORMAT = "magi2-int4.s4-g64-v1"


def pack(q: torch.Tensor) -> torch.Tensor:
    """Pack integer values already clipped to [-8,7]."""
    pairs = q.to(torch.int8).view(torch.uint8).unflatten(-1, (-1, 2))
    return (pairs[..., 0] & 15) | (pairs[..., 1] << 4)


def unpack(packed: torch.Tensor) -> torch.Tensor:
    n = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
    return (n.to(torch.int8) ^ 8) - 8


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.shape[-1] or x.shape[-1] % GROUP:
        raise ValueError(f"K must be a positive multiple of {GROUP}")
    x = x.float().unflatten(-1, (-1, GROUP))
    s = (x.abs().amax(dim=-1) / 7.0).clamp_min_(1e-30).to(BF)
    q = (x / s.float().unsqueeze(-1)).round_().clamp_(-7, 7)
    return pack(q), s


def _fit_mse(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Four starting scales, least-squares refit and BF16 scale rounding."""
    x = x.unflatten(-1, (-1, GROUP))
    peak = torch.maximum(x.amax(-1) * (1 / 7), -x.amin(-1) * (1 / 8)).clamp_min_(1e-30)
    best, error = peak, torch.full_like(peak, torch.inf)
    for index in range(4):
        initial = (peak * (0.82 + index * 0.06)).to(BF).float()
        code = (x / initial.unsqueeze(-1)).round_().clamp_(-8, 7)
        fit = ((x * code).sum(-1) / code.square().sum(-1).clamp_min_(1)).clamp_min_(1e-30).to(BF).float()
        code = (x / fit.unsqueeze(-1)).round_().clamp_(-8, 7)
        residual = (x - code * fit.unsqueeze(-1)).square().sum(-1)
        best = torch.where(residual < error, fit, best)
        error = torch.minimum(error, residual)
    # Host nibble packing also works on accelerators without uint8 bitwise kernels.
    code = (x / best.unsqueeze(-1)).round_().clamp_(-8, 7).to(torch.int8).cpu()
    return pack(code), best.to(BF).cpu()


def _low_rank(w: torch.Tensor, rank: int, seed: int):
    """Batched randomized SVD with oversampling and one power iteration."""
    k = w.size(-1)
    width = min(rank + 8, k, w.size(-2))
    rng = torch.Generator(device=w.device).manual_seed(seed)
    omega = torch.randn((k, width), device=w.device, generator=rng)
    q = torch.linalg.qr(w @ omega, mode="reduced").Q
    q = torch.linalg.qr(w @ (w.mT @ q), mode="reduced").Q
    u, sv, vt = torch.linalg.svd(q.mT @ w, full_matrices=False)
    left = (q @ u[..., :rank]) * sv[..., None, :rank]
    return left.to(BF).contiguous(), vt[..., :rank, :].to(BF).contiguous()


def shapes(e, n, k, rank=0, smooth=False):
    if min(e, n, k) <= 0 or n % 64 or k % GROUP:
        raise ValueError(f"expected E>0 and positive N,K multiples of 64, got {e,n,k}")
    if rank < 0 or rank > min(n, k, 32):
        raise ValueError("rank must be between 0 and min(32, N, K)")
    fields = {"q": ((e, k // GROUP, n, GROUP // 2), torch.uint8),
              "scale": ((e, k // GROUP, n), BF)}
    if rank:
        fields.update(left=((e, n, rank), BF), right=((e, rank, k), BF))
    if smooth:
        fields.update(inv=((e, k), BF))
    return fields


@torch.no_grad()
def quantize_bank(weight: torch.Tensor, rank=0, amax=None, seed=42, *, mse_fit=False):
    """Convert a bounded group of experts, not a whole DiT.

    amax[e,k] is the measured absolute maximum on the original input.
    If supplied, fold reciprocal smoothing into the stored right factor,
    so the BF16 correction always consumes the original input.
    """
    e, n, k = weight.shape
    shapes(e, n, k, rank, amax is not None)
    w = weight.float()
    result = {}
    if amax is not None:
        if (amax.shape != (e, k) or not torch.isfinite(amax).all()
                or (amax < 0).any()):
            raise ValueError(f"invalid calibration, expected finite nonnegative [{e}, {k}]")
        peak = amax.to(device=w.device, dtype=torch.float32)
        w_peak = w.abs().amax(dim=1)
        # Unobserved channels keep the identity.
        inv = torch.where((peak > 0) & (w_peak > 0),
                          (w_peak / peak.clamp_min(1e-12)).sqrt().clamp(1/32, 32), 1.0).to(BF)
        result["inv"] = inv
        w = w / inv.float()[:, None, :]
    if rank:
        left, right = _low_rank(w, rank, seed)
        w = w - left.float() @ right.float()
        result.update(left=left, right=right if amax is None else
                      (right.float() * inv.float()[:, None, :]).to(BF))
    if not torch.isfinite(w).all():
        raise ValueError("non-finite weights or residual")
    q, scale = _fit_mse(w) if mse_fit else quantize_rows(w)
    result.update(q=q.transpose(1, 2).contiguous(), scale=scale.transpose(1, 2).contiguous())
    return result


class Bank(nn.Module):
    def __init__(self, e, n, k, rank=0, smooth=False, *, device=None):
        super().__init__()
        self.e, self.n, self.k, self.rank, self.smooth = e, n, k, rank, smooth
        for name, (shape, dtype) in shapes(e, n, k, rank, smooth).items():
            self.register_buffer(name, torch.empty(shape, device=device, dtype=dtype))

    @classmethod
    def from_weight(cls, weight, rank=0, amax=None):
        parts = quantize_bank(weight, rank, amax)
        bank = cls(*weight.shape, rank, amax is not None, device="meta")
        bank.load_state_dict(parts, assign=True)
        return bank

    def reference(self, x, expert: int):
        """FP32 grouped-dot oracle for ONE expert. Never used by the CUDA backend."""
        if x.shape[-1] != self.k:
            raise ValueError("input width mismatch")
        raw = x.float()
        scaled = raw * self.inv[expert].float() if self.smooth else raw
        aq, sa = quantize_rows(scaled)
        ai = unpack(aq).float()
        wi = unpack(self.q[expert]).float()
        acc = torch.zeros(len(x), self.n, dtype=torch.float32, device=x.device)
        for g in range(self.k // GROUP):
            dot = ai[:, g] @ wi[g].T
            acc.add_(dot * (sa[:, g:g+1].float() * self.scale[expert, g].float()))
        if self.rank:
            low = (raw @ self.right[expert].float().T).to(BF)
            acc.add_(low.float() @ self.left[expert].float().T)
        return acc.to(BF)
