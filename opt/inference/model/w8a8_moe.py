"""Dynamic, symmetric W8A8 for MAGI-2's routed FFNs on Ascend 910B.

Follows the INT8 recipe of vLLM Ascend's llm-compressor example. MAGI stores
experts as 3D parameters rather than nn.Linear modules, so we quantize their
output rows explicitly after slicing off the rank's heads. Routing, attention
sinks, clamps, the SwiGLU7 function and the weighted sum stay in floating point.
No llm-compressor, vLLM runtime, or calibration dataset is required.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Callable, NamedTuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from .moe_route import group_slices
from .w8a8_recipe import CACHE_VERSION, quantize_channels


class Weight(NamedTuple):
    # Physical storage order for GMM, [expert, input, output].
    q: torch.Tensor
    scale: torch.Tensor  # [expert, output]


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """2D inputs, dynamic symmetric rowwise INT8 and FP32 dequantization multipliers."""
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError("W8A8 needs a floating point matrix")
    if x.device.type == "npu" and x.numel():
        import torch_npu

        if x.dtype not in (torch.float16, torch.bfloat16):
            x = x.bfloat16()
        q, s = torch_npu.npu_dynamic_quant(x.contiguous(), dst_type=torch.int8)
        return q, s.float().view(-1)
    rows = x.float()
    scale = rows.abs().amax(-1) / 127.0
    scale = torch.where(scale == 0, 1.0, scale)
    return (rows / scale[:, None]).round().clamp_(-127, 127).to(torch.int8), scale


@torch.no_grad()
def _pack(weight: torch.Tensor, device: torch.device) -> Weight:
    """Bound the temporary device workspace by converting at most 16 Mi elements at a time."""
    experts, out_dim, in_dim = weight.shape
    batch = max(1, (16 * 1024**2) // (out_dim * in_dim))
    q = torch.empty((experts, in_dim, out_dim), dtype=torch.int8, device="cpu")
    scales = torch.empty((experts, out_dim), dtype=torch.float32, device="cpu")
    for start in range(0, experts, batch):
        section = slice(start, start + batch)
        w = weight[section].to(device).reshape(-1, in_dim)
        rounded, multiplier = quantize_channels(w)
        q[section].copy_(rounded.view(-1, out_dim, in_dim).transpose(1, 2).contiguous())
        scales[section].copy_(multiplier.view(-1, out_dim))
    return Weight(q, scales)


def _cache_key(path: str, name: str, start: int, shape, dtype: torch.dtype) -> str:
    # Bind to a particular immutable source shard and expert partition. A replaced shard,
    # another partition or quantization layout yields a separate cache entry.
    # The universal CPU cache and both devices store the same q/scale format.
    source = Path(path).resolve()
    st = source.stat()
    fields = (
        CACHE_VERSION,
        str(source),
        st.st_dev,
        st.st_ino,
        st.st_size,
        st.st_mtime_ns,
        st.st_ctime_ns,
        name,
        start,
        tuple(shape),
        str(dtype),
    )
    return hashlib.sha256(repr(fields).encode()).hexdigest()


def _read_cache(file: Path, key: str, shape: torch.Size) -> Weight:
    with safe_open(str(file), framework="pt", device="cpu") as f:
        if (f.metadata() or {}).get("key") != key:
            raise ValueError(f"Wrong W8A8 cache key in {file}")
        q, scales = f.get_tensor("q"), f.get_tensor("scale")
    ne, no, ni = shape
    if (
        q.shape != (ne, ni, no)
        or q.dtype != torch.int8
        or scales.shape != (ne, no)
        or scales.dtype != torch.float32
    ):
        raise ValueError(f"Invalid W8A8 cache layout in {file}")
    return Weight(q, scales)


def pack_experts(
    weight: torch.Tensor,
    device: torch.device,
    *,
    source=None,
    full_bank: tuple[int, int] | None = None,
    cache_dir: str | Path | None = None,
) -> Weight:
    """Quantize only local experts or reuse a full, mmap-backed expert bank.

    source=(shard, tensor name, first global head). full_bank=(number of
    global heads, experts per head) enables the optional, EP-independent
    cache produced by opt/quant/w8a8_int8_dynamic_moe.py.
    """
    device = torch.device(device)
    directory = os.getenv("MAGI2_W8A8_CACHE", "") if cache_dir is None else cache_dir
    if not directory or source is None:
        return _pack(weight, device)
    path, name, start = source
    folder = Path(directory).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    if full_bank is not None:
        heads, experts = full_bank
        first = start * experts
        shape = (heads * experts, *weight.shape[1:])
        end = first + len(weight)
        if min(heads, experts) <= 0 or first < 0 or end > shape[0] or len(weight) % experts:
            raise ValueError(f"Invalid local expert range for {name}")
        shared_key = _cache_key(path, name, 0, shape, weight.dtype)
        shared = folder / f"{shared_key}.safetensors"
        if shared.exists():
            bank = _read_cache(shared, shared_key, shape)
            # Slices of mapped tensors are contiguous and touch only local pages.
            return Weight(bank.q[first:end], bank.scale[first:end])
    key = _cache_key(path, name, start, weight.shape, weight.dtype)
    target = folder / f"{key}.safetensors"
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            q, scale = _pack(weight, device)
            save_file({"q": q, "scale": scale}, str(staged),
                      metadata={"key": key, "recipe": CACHE_VERSION, "tensor": name})
            os.replace(staged, target)
        finally:
            staged.unlink(missing_ok=True)
    return _read_cache(target, key, weight.shape)


@torch.no_grad()
def quantize_module(layer: torch.nn.Module, device: torch.device) -> None:
    """Convenience path for an already-loaded layer, e.g. test_real_layer.py."""
    for module in layer.modules():
        if not all(hasattr(module, attr) for attr in ("W_gate_up", "W_down", "num_experts")):
            continue
        for attr in ("W_gate_up", "W_down"):
            tensor = getattr(module, attr)
            if tensor.dtype == torch.int8:
                continue
            q, scale = pack_experts(tensor, device)
            setattr(module, attr, torch.nn.Parameter(q.transpose(1, 2), requires_grad=False))
            module.register_buffer(attr + "_scale", scale)


def stage_head(module, span: slice, device: torch.device, *, nz: bool = False) -> tuple[Weight, Weight]:
    """Copy one head's packed int8 weights and scales to the compute device (optionally FRACTAL_NZ for resident heads)."""
    use_nz = nz and torch.device(device).type == "npu" and os.getenv("MAGI2_MOE_RESIDENT_NZ", "1") == "1"
    weights = []
    for name in ("W_gate_up", "W_down"):
        q = getattr(module, name)[span].transpose(1, 2)
        if not q.is_contiguous():
            q = q.contiguous()
        q_dev = q.to(device)
        if use_nz:
            import torch_npu
            q_dev = torch_npu.npu_format_cast(q_dev, 29)
        scale = getattr(module, name + "_scale")[span].to(device=device, dtype=torch.bfloat16)
        weights.append(Weight(q_dev, scale))
    return tuple(weights)


def _max_groups() -> int:
    # CANN 9.0.1 natively handles 256 expert groups in a single GMM (eliminating 128-split CPU sync).
    return max(1, int(os.getenv("MAGI2_GMM_MAX_GROUPS", "256")))


def _project_q(
    q: torch.Tensor,
    sx: torch.Tensor,
    w: Weight,
    counts: torch.Tensor,
    ends: torch.Tensor | None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """INT8 x INT8 accumulation from pre-quantized rows and FP32 per-token scales."""
    npu = q.device.type == "npu"
    if npu and ends is not None:
        import torch_npu

        return torch_npu.npu_grouped_matmul(
            [q],
            [w.q],
            scale=[w.scale],
            per_token_scale=[sx],
            group_list=ends,
            group_type=0,
            split_item=3,
            output_dtype=out_dtype,
        )[0]
    out = q.new_empty((q.shape[0], w.q.shape[2]), dtype=out_dtype)
    offset = 0
    for expert, size in enumerate(counts.tolist()):
        if not size:
            continue
        rows = slice(offset, offset + size)
        if npu:
            import torch_npu

            out[rows] = torch_npu.npu_quant_matmul(
                q[rows],
                w.q[expert],
                w.scale[expert],
                pertoken_scale=sx[rows],
                output_dtype=out_dtype,
            )
        else:
            acc = q[rows].int() @ w.q[expert].int()
            out[rows] = (acc.float() * sx[rows, None] * w.scale[expert].float()).to(out_dtype)
        offset += size
    return out


def _project(x: torch.Tensor, w: Weight, counts: torch.Tensor, ends: torch.Tensor | None) -> torch.Tensor:
    """INT8 x INT8 accumulation, with per-token and per-output scales."""
    q, sx = quantize_rows(x)
    return _project_q(q, sx, w, counts, ends, out_dtype=x.dtype)


def w8a8_ffn(
    inputs: torch.Tensor,
    counts: torch.Tensor,
    gate_up: Weight,
    down: Weight,
    swiglu7: Callable,
    *,
    grouped: bool = True,
    pre_down_transform: Callable | None = None,
) -> torch.Tensor:
    """Expert-sorted rows. Quantize twice, including after the clamped SwiGLU7."""
    if inputs.numel() == 0:
        return torch.empty_like(inputs)
    limit = _max_groups()
    if grouped and inputs.device.type == "npu" and counts.numel() > limit:
        out = torch.empty_like(inputs)
        for g, rows in group_slices(counts, inputs.size(0), limit=limit):
            out[rows] = w8a8_ffn(
                inputs[rows],
                counts[g],
                Weight(gate_up.q[g], gate_up.scale[g]),
                Weight(down.q[g], down.scale[g]),
                swiglu7,
                grouped=True,
                pre_down_transform=pre_down_transform,
            )
        return out
    ends = counts.cumsum(0).to(inputs.device) if grouped and inputs.device.type == "npu" else None
    hidden = swiglu7(_project(inputs, gate_up, counts, ends))
    if hidden.dtype != inputs.dtype:
        hidden = hidden.to(inputs.dtype)
    if pre_down_transform is not None:
        hidden = pre_down_transform(hidden)
    return _project(hidden, down, counts, ends)


def w8a8_ffn_quantized(
    q_inputs: torch.Tensor,
    sx_inputs: torch.Tensor,
    counts: torch.Tensor,
    gate_up: Weight,
    down: Weight,
    swiglu7: Callable,
    *,
    grouped: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
    pre_down_transform: Callable | None = None,
) -> torch.Tensor:
    """W8A8 MoE FFN consuming INT8 rows directly from fused dispatch_quant."""
    if q_inputs.numel() == 0:
        return q_inputs.new_empty((0, down.q.shape[2]), dtype=out_dtype)
    limit = _max_groups()
    if grouped and q_inputs.device.type == "npu" and counts.numel() > limit:
        out = q_inputs.new_empty((q_inputs.shape[0], down.q.shape[2]), dtype=out_dtype)
        for g, rows in group_slices(counts, q_inputs.size(0), limit=limit):
            out[rows] = w8a8_ffn_quantized(
                q_inputs[rows],
                sx_inputs[rows],
                counts[g],
                Weight(gate_up.q[g], gate_up.scale[g]),
                Weight(down.q[g], down.scale[g]),
                swiglu7,
                grouped=True,
                out_dtype=out_dtype,
                pre_down_transform=pre_down_transform,
            )
        return out
    ends = counts.cumsum(0).to(q_inputs.device) if grouped and q_inputs.device.type == "npu" else None
    hidden = swiglu7(_project_q(q_inputs, sx_inputs, gate_up, counts, ends, out_dtype=out_dtype))
    if hidden.dtype != out_dtype:
        hidden = hidden.to(out_dtype)
    if pre_down_transform is not None:
        hidden = pre_down_transform(hidden)
    return _project(hidden, down, counts, ends)
