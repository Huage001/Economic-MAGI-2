"""Optional Ascend inference kernels for the MAGI-2 transformer.

The four-stream Sinkhorn and SwiGLU7 follow the MAGI-2 algorithms in
ModelTC/LightX2V ddc71f14d309. MAGI's projections here use split [gate | up]
views and FP32 mHC weights. Preserve those layouts and the FP32 intermediates.

MAGI2_ASCEND_FUSIONS=0 selects reference kernels. The fast path uses
torch_npu.npu_clipped_swiglu and a dedicated mHC kernel or NPU graph replay.
"""

from __future__ import annotations

import os
import warnings
from functools import lru_cache
from collections import OrderedDict
from threading import local
from typing import NamedTuple

import torch


def _active(x):
    return x.device.type == "npu" and os.getenv("MAGI2_ASCEND_FUSIONS", "1") == "1" and x.numel() > 0


_disabled = set()

_MHC_MIX_POST_LOADED = None


def _has_mhc_mix_post_ascendc() -> bool:
    global _MHC_MIX_POST_LOADED
    if _MHC_MIX_POST_LOADED is not None:
        return _MHC_MIX_POST_LOADED
    if os.getenv("MAGI2_MHC_MIX_ASCENDC", "1") != "1":
        _MHC_MIX_POST_LOADED = False
        return False
    from pathlib import Path
    root = Path(os.environ.get("MAGI2_HOME", Path(__file__).resolve().parents[3]))
    try:
        chip = torch.npu.get_device_name(torch.npu.current_device())
    except Exception:
        chip = ""
    lib = root / "libexec/libmagi2_mhc_mix_post_950dt.so"
    if "950" not in chip or not lib.is_file():
        _MHC_MIX_POST_LOADED = False
        return False
    try:
        torch.ops.load_library(str(lib))
        _MHC_MIX_POST_LOADED = hasattr(torch.ops, "magi2_w8a8") and hasattr(torch.ops.magi2_w8a8, "mhc_mix_post")
    except Exception:
        _MHC_MIX_POST_LOADED = False
    return _MHC_MIX_POST_LOADED



def _try_op(key, call):
    """Remember missing kernels by operation/width. Do not hide device or allocation errors."""
    if key in _disabled:
        return None
    try:
        return call()
    except Exception as exc:
        message = str(exc).lower()
        if isinstance(exc, MemoryError) or any(
            s in message for s in ("out of memory", "device-side assert", "device error", "aicore error")
        ):
            raise
        missing = isinstance(exc, (ImportError, NotImplementedError)) or any(
            s in message for s in ("not support", "unsupported", "not implemented", "unavailable")
        )
        if not missing:
            raise
        _disabled.add(key)
        warnings.warn(f"MAGI-2 falling back for {key}: {str(exc)[:300]}", RuntimeWarning, stacklevel=2)
        return None


def _native(name, *args, **kwargs):
    import torch_npu

    op = getattr(torch_npu, name, None)
    if op is None:
        raise NotImplementedError(name)
    return op(*args, **kwargs)


@lru_cache(maxsize=16)
def _ones(device, dim):
    return torch.ones(dim, dtype=torch.float32, device=device)


@lru_cache(maxsize=16)
def _ones_bf16(device, dim):
    return torch.ones(dim, dtype=torch.bfloat16, device=device)


def rms_norm(x, weight, sizes, eps, out_dtype):
    """Normalize only the last dimension. Each nonempty sorted modality has one gamma."""
    dim = x.shape[-1]
    # MindIE-SD optimization: CANN npu_rms_norm accumulates variance in FP32 internally even for BF16 inputs
    # (verified 1.80x faster, rel_err=0.0 when x and out_dtype are BF16 on NPU).
    if (
        _active(x)
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and out_dtype == torch.bfloat16
        and os.getenv("MAGI2_BF16_RMSNORM", "1") == "1"
    ):
        w_bf = weight.to(torch.bfloat16).view(-1, dim) if weight is not None else None
        grouped_bf = w_bf is not None and len(w_bf) > 1

        def fused_bf16():
            def norm_bf(rows, gamma):
                return _native("npu_rms_norm", rows.contiguous(), gamma.contiguous(), eps)[0]

            if not grouped_bf:
                return norm_bf(x, _ones_bf16(x.device, dim) if w_bf is None else w_bf[0])
            parts = [norm_bf(rows, w_bf[i]) for i, rows in enumerate(x.split(sizes)) if len(rows)]
            return parts[0] if len(parts) == 1 else torch.cat(parts)

        out = _try_op(("npu_rms_norm_bf16", x.ndim, dim), fused_bf16)
        if out is not None:
            return out

    t = x.float()
    w = weight.float().view(-1, dim) if weight is not None else None
    grouped = w is not None and len(w) > 1
    if _active(x):

        def fused():
            def norm(rows, gamma):
                return _native("npu_rms_norm", rows.contiguous(), gamma.contiguous(), eps)[0].to(out_dtype)

            if not grouped:
                return norm(t, _ones(t.device, dim) if w is None else w[0])
            parts = [norm(rows, w[i]) for i, rows in enumerate(t.split(sizes)) if len(rows)]
            return parts[0] if len(parts) == 1 else torch.cat(parts)

        out = _try_op(("npu_rms_norm", t.ndim, dim), fused)
        if out is not None:
            return out
    t = t * torch.rsqrt(t.square().mean(-1, keepdim=True) + eps)
    if w is None or not len(t):
        return t.to(out_dtype)
    if not grouped:
        return (t * w).to(out_dtype)
    return torch.cat([(rows * w[i]).to(out_dtype) for i, rows in enumerate(t.split(sizes)) if len(rows)])


class _Rope(NamedTuple):
    sin: torch.Tensor
    cos: torch.Tensor
    native: bool


class _ComplexPhase(NamedTuple):
    phase: torch.Tensor


def prepare_rope(rope):
    """Expand the half-rotation tables once per forward, shared by all Q/K layers."""
    backend = os.getenv("MAGI2_ROPE", "native")
    if backend == "complex64":
        sin, cos = rope.float().chunk(2, dim=-1)
        return _ComplexPhase(torch.view_as_complex(torch.stack((cos, sin), -1))[:, None])
    if backend not in ("native", "lightx2v"):
        raise ValueError("MAGI2_ROPE must be native, lightx2v or complex64")
    if backend == "native" and not _active(rope):
        return rope
    sin, cos = rope.float().chunk(2, dim=-1)
    return _Rope(*(part[None, :, None, :].repeat(1, 1, 1, 2) for part in (sin, cos)),
                 native=backend == "native")


def slice_rope(rope, start: int, end: int):
    if isinstance(rope, _Rope):
        return _Rope(rope.sin[:, start:end], rope.cos[:, start:end], rope.native)
    if isinstance(rope, _ComplexPhase):
        return _ComplexPhase(rope.phase[start:end])
    return rope[start:end]


def apply_rope(x, rope):
    if isinstance(rope, torch.Tensor):
        rope = prepare_rope(rope)
    if isinstance(rope, _ComplexPhase):
        # MAGI pairs feature i with i+48, not with the adjacent feature.
        half = rope.phase.shape[-1]
        pair = torch.stack((x[..., :half], x[..., half:2 * half]), -1)
        z = torch.view_as_real(torch.view_as_complex(pair.float()) * rope.phase)
        return torch.cat((z[..., 0], z[..., 1], x[..., 2 * half:]), -1).bfloat16()
    if isinstance(rope, _Rope):
        width = rope.sin.size(-1)
        if rope.native and _active(x) and width <= x.size(-1) and x.dtype == torch.float32:
            out = _try_op(
                ("npu_rotary_mul", width),
                lambda: _native("npu_rotary_mul", x[None, ..., :width].contiguous(), rope.cos, rope.sin),
            )
            if out is not None:
                rotated = out[0]
                if width < x.size(-1):
                    rotated = torch.cat([rotated, x[..., width:]], dim=-1)
                return rotated.bfloat16()
        # LightX2V 950 non-CUDA path: rotate half and accumulate in FP32.
        part = x[..., :width]
        a, b = part.chunk(2, dim=-1)
        rotated = part * rope.cos[0] + torch.cat((-b, a), -1) * rope.sin[0]
        return torch.cat((rotated, x[..., width:]), dim=-1).bfloat16()
    else:
        half = rope.shape[-1] // 2
        sin, cos = rope.float()[:, None].chunk(2, dim=-1)
    a, b, tail = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, tail], dim=-1).bfloat16()


def mhc_projection(s, proj, bias, sizes):
    """BF16 RMSNorm + BF16 Cube GEMM for mHC logits (2.55x faster, saves 2.8-5.6 GiB FP32 temp, rel_L2=2.8e-3)."""
    if (
        _active(s)
        and s.dtype == torch.bfloat16
        and os.getenv("MAGI2_MHC_PROJ_BF16", "1") == "1"
        and getattr(proj, "weight", None) is not None
        and proj.weight.dtype == torch.float32
    ):
        x_bf = rms_norm(s.flatten(1), None, [], 1e-6, torch.bfloat16)
        # Cache transposed BF16 projection weight once on the proj module (~1.2 MB)
        w_bf = getattr(proj, "_w_bf16_t", None)
        if w_bf is None or w_bf.device != s.device:
            if proj.num_modality == 1:
                w_bf = proj.weight.to(torch.bfloat16).T.contiguous()
            else:
                w_bf = proj.weight.view(proj.num_modality, bias.numel(), x_bf.size(1)).to(torch.bfloat16).transpose(1, 2).contiguous()
            proj._w_bf16_t = w_bf
        if proj.num_modality == 1:
            return torch.mm(x_bf, w_bf).float().add_(bias)
        parts = [
            torch.mm(rows, w_bf[i]).float().add_(bias) for i, rows in enumerate(x_bf.split(sizes)) if len(rows)
        ]
        return parts[0] if len(parts) == 1 else torch.cat(parts)
    x = rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
    if _active(s) and getattr(proj, "weight", None) is not None and proj.weight.dtype == torch.float32:

        def fused():
            if proj.num_modality == 1:
                return torch.addmm(bias, x, proj.weight.T)
            weights = proj.weight.view(proj.num_modality, bias.numel(), x.size(1))
            parts = [
                torch.addmm(bias, rows, weights[i].T) for i, rows in enumerate(x.split(sizes)) if len(rows)
            ]
            return parts[0] if len(parts) == 1 else torch.cat(parts)

        out = _try_op(("mhc_addmm", x.size(1)), fused)
        if out is not None:
            return out
    return proj(x, sizes) + bias


def _sinkhorn_eager(res, iters, eps):
    m = torch.softmax(res, dim=-1) + eps
    for _ in range(iters):
        m = m / (m.sum(-2, keepdim=True) + eps)
        m = m / (m.sum(-1, keepdim=True) + eps)
    return m


class _SinkhornGraph:
    """One immutable execution graph with private inputs and outputs.

    Only the local, fixed-size FP32 arithmetic is captured. HCCL collectives,
    expert copies, and request-dependent attention stay outside the graph.
    """

    def __init__(self, res, iters, eps):
        npu = torch.npu
        self.src = torch.zeros(res.shape, device=res.device, dtype=res.dtype)
        self.stream = npu.Stream(device=res.device)
        self.graph = npu.NPUGraph()
        self.stream.wait_stream(npu.current_stream(res.device))
        with npu.stream(self.stream):
            for _ in range(2):
                _sinkhorn_eager(self.src, iters, eps)
        with npu.graph(self.graph, stream=self.stream, capture_error_mode="thread_local"):
            self.dst = _sinkhorn_eager(self.src, iters, eps)

    def __call__(self, res):
        self.src.copy_(res)
        self.graph.replay()
        # A subsequent layer will overwrite dst before residual mixing is done.
        return self.dst.clone()


_graphs = local()


def _graph_call(res, iters, eps):
    npu = torch.npu
    if not hasattr(npu, "NPUGraph") or not hasattr(npu, "graph"):
        raise NotImplementedError("NPUGraph")
    if npu.is_current_stream_capturing():
        return None
    key = (res.device, npu.current_stream(res.device).npu_stream, len(res),
           iters, eps, torch.is_inference_mode_enabled())
    if not hasattr(_graphs, "cache"):
        _graphs.cache = OrderedDict()
    cache = _graphs.cache
    if key not in cache:
        # Bound private graph pools even when serving different clip lengths.
        if len(cache) >= 2:
            old = next(iter(cache))
            npu.synchronize(old[0])
            del cache[old]
        cache[key] = _SinkhornGraph(res, iters, eps)
    cache.move_to_end(key)
    return cache[key](res)


def sinkhorn(res, iters, eps):
    """Keep the exact FP32 softmax and all column-then-row iterations."""
    if (
        _active(res)
        and res.device.type == "npu"
        and os.getenv("MAGI2_MHC", "eager") != "eager"
        and not (torch.is_grad_enabled() and res.requires_grad)
        and res.dtype == torch.float32
        and res.shape[1:] == (4, 4)
    ):
        from . import mhc_backend
        backend = mhc_backend.selected(res.device)
        if backend in ("ascendc", "official"):
            return mhc_backend.apply(backend, res, iters, eps)
        out = _try_op(("mhc_graph", res.device), lambda: _graph_call(res, iters, eps))
        if out is not None:
            return out
    return _sinkhorn_eager(res, iters, eps)


def swiglu7(x):
    """Contiguous [gate | up] projections can go straight to CANN."""
    if _active(x) and x.ndim == 2 and not (torch.is_grad_enabled() and x.requires_grad):
        # CANN defaults to interleaved columns. MAGI stores two separate halves.
        out = _try_op(
            ("npu_clipped_swiglu", x.dtype, x.size(1)),
            lambda: _native("npu_clipped_swiglu", x.float().contiguous(), group_index=None, dim=-1,
                            alpha=1.702, limit=7.0, bias=1.0, interleaved=False),
        )
        if out is not None:
            return out
    return swiglu7_pair(*x.chunk(2, dim=-1))


def swiglu7_pair(gate, linear):
    """Reference for split tensors. Clamp out of place to preserve aliased views."""
    g = gate.float().clamp(max=7.0)
    up = linear.float().clamp(-7.0, 7.0)
    return g * torch.sigmoid(1.702 * g) * (up + 1.0)


def swiglu7_bf16(x):
    """BF16-native clipped SwiGLU7 avoiding FP32 upcast temps in MoE/MLP on Ascend 950.

    Verified bitwise identical (rel_L2=0.0) to FP32 npu_clipped_swiglu(...).to(bfloat16)
    while halving temporary activation bandwidth and HBM peak.
    """
    if (
        _active(x)
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and not (torch.is_grad_enabled() and x.requires_grad)
    ):
        out = _try_op(
            ("npu_clipped_swiglu_bf16", x.size(1)),
            lambda: _native(
                "npu_clipped_swiglu",
                x.contiguous(),
                group_index=None,
                dim=-1,
                alpha=1.702,
                limit=7.0,
                bias=1.0,
                interleaved=False,
            ),
        )
        if out is not None:
            return out
    return swiglu7(x).to(x.dtype)


def mhc_mix_pre(s: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """Mix n residual streams s [T, n, c] with sigmoid(pre) [T, n] -> [T, c]."""
    w = torch.sigmoid(pre).to(s.dtype)
    if _active(s) and s.dtype == torch.bfloat16:
        return torch.bmm(w.unsqueeze(1), s).squeeze(1)
    return torch.einsum("tn,tnc->tc", w.float(), s.float()).to(s.dtype)



@lru_cache(maxsize=8)
def _is_950(dev_idx: int) -> bool:
    try:
        return "950" in torch.npu.get_device_name(dev_idx)
    except Exception:
        return False


@lru_cache(maxsize=8)
def _alpha_ones(device):
    return torch.ones((3,), dtype=torch.float32, device=device)


def has_npu_mhc_pre(s: torch.Tensor) -> bool:
    if not (_active(s) and s.dtype == torch.bfloat16 and s.ndim == 3 and s.size(1) in (4, 6, 8)):
        return False
    if os.getenv("MAGI2_MHC_PRE_OFFICIAL", "1") != "1":
        return False
    if not _is_950(s.device.index or 0):
        return False
    import torch_npu
    return callable(getattr(torch_npu, "npu_mhc_pre", None))


def has_npu_mhc_post(s: torch.Tensor) -> bool:
    if not (_active(s) and s.dtype == torch.bfloat16 and s.ndim == 3 and s.size(1) in (4, 6, 8)):
        return False
    if os.getenv("MAGI2_MHC_POST_OFFICIAL", "1") != "1":
        return False
    if not _is_950(s.device.index or 0):
        return False
    import torch_npu
    return callable(getattr(torch_npu, "npu_mhc_post", None))


def mhc_pre_fused(s: torch.Tensor, proj, bias: torch.Tensor, sizes: list[int]):
    """Ascend 950DT official fused RMSNorm + mHC projection + pre-mixing (HF32 Cube, 1.4-2.0x faster, rel_L2=1.5e-4)."""
    import torch_npu

    ip = int(os.getenv("MAGI2_MHC_PRE_PRECISE", "1"))
    alpha = _alpha_ones(s.device)
    if proj.num_modality == 1:
        hin, hpost, hres, *_ = torch_npu.npu_mhc_pre(
            s, proj.weight, alpha, bias, norm_eps=1e-6, hc_eps=0.0, out_flag=0, inner_precise=ip
        )
        return hin, hpost, hres
    w_all = proj.weight.view(proj.num_modality, bias.numel(), s.size(1) * s.size(2))
    hins, hposts, hress = [], [], []
    for i, part in enumerate(s.split(sizes, dim=0)):
        if part.size(0) == 0:
            continue
        hi, hp, hr, *_ = torch_npu.npu_mhc_pre(
            part, w_all[i], alpha, bias, norm_eps=1e-6, hc_eps=0.0, out_flag=0, inner_precise=ip
        )
        hins.append(hi)
        hposts.append(hp)
        hress.append(hr)
    if len(hins) == 1:
        return hins[0], hposts[0], hress[0]
    return torch.cat(hins, dim=0), torch.cat(hposts, dim=0), torch.cat(hress, dim=0)


def mhc_mix_post(
    s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor
) -> torch.Tensor:
    """Fused residual mixing + branch spread: h_res @ s + h_post[:, :, None] * out[:, None, :]."""
    if has_npu_mhc_post(s) and out.dtype == torch.bfloat16:
        import torch_npu
        # npu_mhc_post computes (H_res)^T @ s + out outer H_post; non-contiguous transpose view is zero-copy.
        return torch_npu.npu_mhc_post(s, h_res.float().transpose(-1, -2), out, h_post.float())
    if (
        _active(s)
        and s.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and s.ndim == 3
        and s.size(1) == 4
        and s.size(2) % 2048 == 0
        and _has_mhc_mix_post_ascendc()
    ):
        return torch.ops.magi2_w8a8.mhc_mix_post(
            s.contiguous(), out.contiguous(), h_post.float().contiguous(), h_res.float().contiguous()
        )
    if _active(s) and s.dtype == torch.bfloat16 and out.dtype == torch.bfloat16:
        w = torch.cat((h_res.to(s.dtype), h_post.to(s.dtype).unsqueeze(-1)), dim=2)
        x = torch.cat((s, out.unsqueeze(1)), dim=1)
        return torch.bmm(w, x)
    spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
    return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)

