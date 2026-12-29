"""Tensor parallelism for eager LTX-2.5, before checkpoint tensors leave the host.

Each rank keeps the complete sequence and residual stream. Attention heads and
FFN hidden channels are partitioned. Row projections reduce back to the shared
residual width. LTX_TP_NORM=exchange temporarily exchanges Q/K rows to use
the native full-width RMSNorm. The default sums squared norms across ranks.
With LTX_TP_ROW=exchange, LTX_TP_PREFETCH=1 starts gathering each output
projection at entry to its attention or feed-forward module.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


_PREFETCH = {"attention": Counter(), "ffn": Counter()}
_FIELDS = ("launched", "used", "discarded", "fallback", "duplicate", "failed")


def prefetch_stats(reset=False):
    """Return rank-local counters for serial SR jobs. Reset only between jobs."""
    stats = {kind: {key: counts[key] for key in _FIELDS} for kind, counts in _PREFETCH.items()}
    if reset:
        for counts in _PREFETCH.values():
            counts.clear()
    return stats


def _before_step(model, args):
    model._tp_prefetch_previous = prefetch_stats()


def _after_step(model, args, output):
    previous = model._tp_prefetch_previous
    now = prefetch_stats()
    parts = []
    for kind, current in now.items():
        delta = {key: value - previous[kind][key] for key, value in current.items()}
        parts.append(f"{kind}={delta['used']}/{delta['launched']}")
        parts.extend(f"{kind}.{k}={v}" for k, v in delta.items() if v and k not in ("used", "launched"))
    print("[LTX-TP prefetch] used/launched " + " ".join(parts), flush=True)


class _ExchangeRMSNorm(nn.Module):
    """Gather full channels for a disjoint range of rows, then return local heads."""

    def __init__(self, norm, group, size, full_width):
        super().__init__()
        if tuple(norm.normalized_shape) != (full_width,) or norm.weight is None:
            raise ValueError(f"Expected LTX Q/K RMSNorm over {full_width} channels")
        self.group = group
        self.size = size
        self.normalized_shape = norm.normalized_shape
        self.weight = norm.weight
        self.eps = norm.eps

    def forward(self, x):
        if not x.numel():
            return x
        width = x.shape[-1]
        rows = x.numel() // width
        pad = (-rows) % self.size
        flat = x.reshape(rows, width)
        if pad:
            flat = F.pad(flat, (0, 0, 0, pad))
        # Equal splits for NCCL, including short text and audio sequences.
        n = (rows + pad) // self.size
        send = flat.reshape(self.size, n, width).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group)
        full = recv.transpose(0, 1).contiguous().view(1, n, self.size * width)
        del recv, send, flat
        normalized = F.rms_norm(full, self.normalized_shape, self.weight, self.eps)
        del full
        send = normalized.view(n, self.size, width).transpose(0, 1).contiguous()
        del normalized
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group)
        return recv.view(-1, width)[:rows].view_as(x)


class _GlobalRMSNorm(nn.Module):
    """RMS across the original flattened head dimension, with a local affine weight."""

    def __init__(self, norm, group, full_width, start, width):
        super().__init__()
        if tuple(norm.normalized_shape) != (full_width,) or norm.weight is None:
            raise ValueError(f"Expected LTX Q/K RMSNorm over {full_width} channels")
        self.group = group
        self.full_width = full_width
        self.eps = norm.eps
        self.weight = nn.Parameter(norm.weight.detach().narrow(0, start, width), requires_grad=False)

    def forward(self, x):
        # torch RMSNorm accumulates in float and rounds once after the affine
        # multiply. Communicate one scalar per token, not the full head tensor.
        x32 = x.float()
        ss = x32.square().sum(dim=-1, keepdim=True)
        dist.all_reduce(ss, op=dist.ReduceOp.SUM, group=self.group)
        eps = self.eps if self.eps is not None else torch.finfo(x32.dtype).eps
        inv = ss.mul_(1.0 / self.full_width).add_(eps).rsqrt_()
        if x32 is x:
            return (x32 * inv).mul_(self.weight)
        return x32.mul_(inv).mul_(self.weight).to(x.dtype)


@dataclass(frozen=True)
class _LocalHeads:
    """Select the rank's frequencies before running the original Attention.forward."""

    rank: int
    size: int

    def _slice(self, x, dim):
        length, remainder = divmod(x.shape[dim], self.size)
        if remainder:
            raise ValueError(f"Cannot split shape {tuple(x.shape)} along dim {dim} for TP{self.size}")
        return x.narrow(dim, self.rank * length, length)

    def __call__(self, module, args, kwargs):
        # Accept both positional and keyword arguments in the native LTX order.
        # SPLIT uses [B,H,T,D/2]. Legacy interleaved uses [B,T,H*D].
        positional = list(args)
        for index, name in ((2, "mask"), (3, "pe"), (4, "k_pe"), (5, "perturbation_mask")):
            value = positional[index] if index < len(args) else kwargs.get(name)
            if value is None:
                continue
            if name in ("pe", "k_pe"):
                value = tuple(self._slice(x, 1 if x.ndim == 4 else -1) for x in value)
            elif name == "mask" and value.ndim == 4 and value.shape[1] > 1:
                value = self._slice(value, 1)
            elif name == "perturbation_mask" and value.shape[-1] > 1:
                value = self._slice(value, -1)
            else:
                continue
            if index < len(args):
                positional[index] = value
            else:
                kwargs[name] = value
        return tuple(positional), kwargs


def shard_model(model, group, column, row) -> dict[str, tuple[int, int, int]]:
    """Shard a fresh meta LTXModel after INT8 conversion and return CPU narrow specs.

    Keys are mapped model state names, before any device-specific weight packing.
    Unlisted parameters (including row biases and row scales) stay replicated.
    Flatten per-output weight_scale tensors before slicing.
    """
    size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if size == 1:
        return {}
    if getattr(model, "_ltx_tp_size", None) is not None:
        raise RuntimeError("LTX tensor parallelism was already installed")
    slices = {}
    local_heads = _LocalHeads(rank, size)
    exchange = os.getenv("LTX_TP_NORM", "").strip().lower() == "exchange"
    prefetch = (os.getenv("LTX_TP_PREFETCH", "0") == "1"
                and os.getenv("LTX_TP_ROW", "reduce").lower() == "exchange")
    attention_count = ffn_count = 0

    def partition(name, width):
        local, remainder = divmod(width, size)
        if remainder or local == 0:
            raise ValueError(f"{name}: cannot divide width {width} across TP{size}")
        return rank * local, local

    def project(name, *, by_column):
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        original = getattr(parent, leaf)
        dim = 0 if by_column else 1
        start, width = partition(name, original.weight.shape[dim])
        local = (column if by_column else row)(original, group)
        expected = list(original.weight.shape)
        expected[dim] = width
        if tuple(local.weight.shape) != tuple(expected):
            raise ValueError(f"{name}: expected TP weight {expected}, got {tuple(local.weight.shape)}")
        slices[name + ".weight"] = (dim, start, width)
        if by_column:
            for key in ("bias", "weight_scale"):
                if getattr(original, key, None) is not None:
                    if getattr(local, key).numel() != width:
                        raise ValueError(f"{name}.{key} does not match TP output width {width}")
                    slices[name + "." + key] = (0, start, width)
        setattr(parent, leaf, local)
        return local

    for index, block in enumerate(model.transformer_blocks):
        prefix = f"transformer_blocks.{index}."
        for key in ("attn1", "attn2", "audio_attn1", "audio_attn2", "audio_to_video_attn", "video_to_audio_attn"):
            attn = getattr(block, key, None)
            if attn is None:
                continue
            name = prefix + key
            _, heads = partition(name + ".heads", attn.heads)
            full_width = attn.heads * attn.dim_head
            start, width = partition(name, full_width)
            for projection in ("to_q", "to_k", "to_v", "to_gate_logits"):
                if getattr(attn, projection, None) is not None:
                    project(name + "." + projection, by_column=True)
            output = project(name + ".to_out.0", by_column=False)
            for norm_name in ("q_norm", "k_norm"):
                norm = getattr(attn, norm_name)
                if exchange:
                    setattr(attn, norm_name, _ExchangeRMSNorm(norm, group, size, full_width))
                else:
                    setattr(attn, norm_name, _GlobalRMSNorm(norm, group, full_width, start, width))
                    slices[f"{name}.{norm_name}.weight"] = (0, start, width)
            # Leave the attention module itself intact. Veda can still select
            # block.attn1, and LTX retains gating, masking and perturbation logic.
            attn.heads = heads
            attn.register_forward_pre_hook(local_heads, with_kwargs=True)
            if prefetch:
                output.enable_prefetch(attn, _PREFETCH["attention"])
            attention_count += 1

        for key in ("ff", "audio_ff"):
            if getattr(block, key, None) is None:
                continue
            project(prefix + key + ".net.0.proj", by_column=True)
            output = project(prefix + key + ".net.2", by_column=False)
            if prefetch:
                output.enable_prefetch(getattr(block, key), _PREFETCH["ffn"])
            ffn_count += 1

    if not attention_count or not ffn_count:
        raise ValueError("Expected LTX transformer blocks with attention and feed-forward projections")
    model._ltx_tp_size = size
    if rank == 0:
        if prefetch:
            model.register_forward_pre_hook(_before_step)
            model.register_forward_hook(_after_step)
        print(
            f"[LTX-TP{size}] blocks={len(model.transformer_blocks)} attention={attention_count} "
            f"ffn={ffn_count} sharded_tensors={len(slices)} global_qk_rms={'exchange' if exchange else 'fp32'} "
            f"row_prefetch={int(prefetch)}",
            flush=True,
        )
    return slices
