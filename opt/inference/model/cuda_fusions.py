"""PyTorch implementations of MAGI-2's normalization, RoPE and mHC operations.

The four-stream Sinkhorn and split SwiGLU7 follow ModelTC/LightX2V ddc71f14d309.
Row batching bounds FP32 scratch space for long videos. The transformer keeps
its existing checkpoint parameter shapes and BF16 activation layout.
"""
from __future__ import annotations

import os
from collections import OrderedDict
from threading import local
from typing import NamedTuple

import torch
import torch.nn.functional as F

from . import mhc_backend


def _active(x):
    flag = os.getenv("MAGI2_CUDA_FUSIONS", "1")
    return x.device.type == "cuda" and flag == "1" and x.numel() > 0


def fp32_mix(s):
    return _active(s) and os.getenv("MAGI2_MHC_MIX_CUDA", "1") == "1"


def _chunks(x):
    # At most 8M FP32 elements (32 MiB) per full-width temporary.
    batch = max(1, (8 << 20) // max(1, x.numel() // max(len(x), 1)))
    for i in range(0, len(x), batch):
        yield slice(i, i + batch)


def rms_norm(x, weight, sizes, eps, out_dtype):
    """Normalize the last dimension, applying the gamma of each sorted modality."""
    dim = x.shape[-1]
    w = weight.float().reshape(-1, dim) if weight is not None else None
    out = torch.empty_like(x, dtype=out_dtype)
    if w is None or len(w) == 1:
        sizes = (len(x),)
    elif len(sizes) != len(w) or sum(sizes) != len(x):
        raise ValueError("RMSNorm modality sizes do not match the weight")
    native = (_active(x) and hasattr(F, "rms_norm")
              and (x.dtype != torch.bfloat16 or os.getenv("MAGI2_BF16_RMSNORM", "1") == "1"))
    for i, (rows, target) in enumerate(zip(x.split(sizes), out.split(sizes))):
        gamma = None if w is None else w[i]
        for sl in _chunks(rows):
            y = rows[sl].float()
            if native:
                y = F.rms_norm(y, (dim,), gamma, eps)
            else:
                y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
                if gamma is not None:
                    y = y * gamma
            target[sl].copy_(y)
    return out


class _Rope(NamedTuple):
    sin: torch.Tensor
    cos: torch.Tensor


class _ComplexPhase(NamedTuple):
    phase: torch.Tensor


def prepare_rope(rope):
    """Prepare [sin | cos] once per sequence for the noninterleaved rotary pairs."""
    backend = os.getenv("MAGI2_ROPE", "native")
    sin, cos = rope.float()[:, None].chunk(2, dim=-1)
    if backend == "complex64":
        return _ComplexPhase(torch.view_as_complex(torch.stack((cos, sin), -1)))
    if backend not in ("native", "lightx2v"):
        raise ValueError("MAGI2_ROPE must be native, lightx2v or complex64")
    return _Rope(sin, cos)


def apply_rope(x, rope):
    if isinstance(rope, torch.Tensor):
        rope = prepare_rope(rope)
    half = rope[0].size(-1)
    # Pair channels i and i+half, leaving any nonrotary suffix untouched.
    out = torch.empty_like(x, dtype=torch.bfloat16)
    for sl in _chunks(x):
        a, b = x[sl, ..., :half].float(), x[sl, ..., half:2*half].float()
        if isinstance(rope, _ComplexPhase):
            z = torch.complex(a, b) * rope.phase[sl]
            re, im = z.real, z.imag
        else:
            sin, cos = rope.sin[sl], rope.cos[sl]
            re, im = a * cos - b * sin, b * cos + a * sin
        out[sl, ..., :half] = re
        out[sl, ..., half:2*half] = im
        out[sl, ..., 2*half:] = x[sl, ..., 2*half:]
    return out


def mhc_projection(s, proj, bias, sizes):
    """Compute only a row chunk of the much wider normalized streams at a time."""
    flat = s.flatten(1)
    if getattr(proj, "weight", None) is None or proj.weight.dtype != torch.float32:
        return proj(rms_norm(flat, None, [], 1e-6, torch.float32), sizes) + bias
    bf16 = _active(s) and s.dtype == torch.bfloat16 and os.getenv("MAGI2_MHC_PROJ_BF16", "1") == "1"
    dtype = torch.bfloat16 if bf16 else torch.float32
    weights = proj.weight.view(proj.num_modality, bias.numel(), flat.size(1)).to(dtype)
    if proj.num_modality == 1:
        sizes = (len(flat),)
    out = bias.new_empty(len(flat), bias.numel())
    for i, (rows, target) in enumerate(zip(flat.split(sizes), out.split(sizes))):
        for sl in _chunks(rows):
            x = rms_norm(rows[sl], None, [], 1e-6, dtype)
            target[sl] = F.linear(x, weights[i]).float() + bias
    return out


def _sinkhorn_eager(res, iters, eps):
    m = torch.softmax(res, dim=-1) + eps
    for _ in range(iters):
        m = m / (m.sum(-2, keepdim=True) + eps)
        m = m / (m.sum(-1, keepdim=True) + eps)
    return m


class _SinkhornGraph:
    """One immutable execution graph with private inputs and outputs.

    Only the local, fixed-size FP32 arithmetic is captured. NCCL collectives,
    expert copies, and request-dependent attention stay outside the graph.
    """

    def __init__(self, res, iters, eps):
        cuda = torch.cuda
        self.src = torch.zeros(res.shape, device=res.device, dtype=res.dtype)
        self.stream = cuda.Stream(device=res.device)
        self.graph = cuda.CUDAGraph()
        self.stream.wait_stream(cuda.current_stream(res.device))
        with cuda.stream(self.stream):
            for _ in range(2):
                _sinkhorn_eager(self.src, iters, eps)
        cuda.current_stream(res.device).wait_stream(self.stream)
        with cuda.graph(self.graph, stream=self.stream, capture_error_mode="thread_local"):
            self.dst = _sinkhorn_eager(self.src, iters, eps)

    def __call__(self, res):
        self.src.copy_(res)
        self.graph.replay()
        # A subsequent layer will overwrite dst before residual mixing is done.
        return self.dst.clone()


_graphs = local()


def _graph_call(res, iters, eps):
    cuda = torch.cuda
    if not hasattr(cuda, "CUDAGraph") or not hasattr(cuda, "graph"):
        raise NotImplementedError("CUDAGraph")
    if cuda.is_current_stream_capturing():
        return None
    key = (res.device, cuda.current_stream(res.device).cuda_stream, tuple(res.shape), res.dtype,
           iters, eps, torch.is_inference_mode_enabled())
    if not hasattr(_graphs, "cache"):
        _graphs.cache = OrderedDict()
    cache = _graphs.cache
    if key not in cache:
        # Bound private graph pools even when serving different clip lengths.
        if len(cache) >= 2:
            old = next(iter(cache))
            cuda.synchronize(old[0])
            del cache[old]
        cache[key] = _SinkhornGraph(res, iters, eps)
    cache.move_to_end(key)
    return cache[key](res)


def sinkhorn(res, iters, eps):
    """MAGI finishes each iteration with row normalization."""
    if _active(res) and not (torch.is_grad_enabled() and res.requires_grad):
        return mhc_backend.apply(mhc_backend.selected(res.device), res, iters, eps)
    return _sinkhorn_eager(res, iters, eps)


def swiglu7(x):
    return swiglu7_pair(*x.chunk(2, dim=-1))


def swiglu7_pair(gate, linear):
    """Clamp out of place to preserve the original split tensors."""
    g = gate.float().clamp(max=7.0)
    up = linear.float().clamp(-7.0, 7.0)
    return g * torch.sigmoid(1.702 * g) * (up + 1.0)


def swiglu7_bf16(x):
    out = x.new_empty(*x.shape[:-1], x.size(-1) // 2)
    for sl in _chunks(x):
        out[sl] = swiglu7(x[sl])
    return out


def mhc_mix_pre(s: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """Mix [rows, streams, channels] into a single attention or FFN input."""
    w = torch.sigmoid(pre).to(s.dtype)
    if _active(s) and s.dtype == torch.bfloat16:
        return torch.bmm(w.unsqueeze(1), s).squeeze(1)
    out = s.new_empty(len(s), s.size(-1))
    for sl in _chunks(s):
        out[sl] = torch.bmm(w[sl, None].float(), s[sl].float()).squeeze(1)
    return out


def mhc_mix_post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
    """Residual mixing plus branch spread, accumulated in FP32."""
    result = torch.empty_like(s)
    for sl in _chunks(s):
        spread = h_post[sl, :, None].float() * out[sl, None, :].float()
        result[sl] = torch.baddbmm(spread, h_res[sl].float(), s[sl].float())
    return result
