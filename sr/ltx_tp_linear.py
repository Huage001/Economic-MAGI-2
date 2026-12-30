"""Tensor-parallel LTX linear shells. The caller slices checkpoint tensors before loading."""

from __future__ import annotations

import os
from copy import copy

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from ltx_int8 import Int8ConvRotLinear, _rotation


def _finish(y, bias, group):
    """Sum partial products before adding the replicated bias exactly once."""
    dtype = y.dtype
    if os.getenv("LTX_TP_REDUCE_FP32", "0") == "1" and dtype in (torch.float16, torch.bfloat16):
        y = y.float()
    if y.numel():
        dist.all_reduce(y, group=group)
    y = y.to(dtype)
    return y if bias is None else y + bias


class _RowLinear(nn.Linear):
    def forward(self, x):
        return _finish(F.linear(x, self.weight), self.bias, self.tp_group)


def _exchange(layer, x):
    """Exchange K shards for row shards, do a full-width GEMM, then gather rows."""
    group = layer.tp_group
    world = dist.get_world_size(group)
    k, n = layer.in_features, layer.out_features
    if x.shape[-1] != k:
        raise ValueError(f"Expected local input width {k}, got {x.shape[-1]}")
    rows = x.numel() // k
    shape = (*x.shape[:-1], n)
    if not rows:
        return x.new_empty(shape)
    full_weight = layer._take_weight()
    padding = (-rows) % world
    send = x.reshape(rows, k)
    send = F.pad(send, (0, 0, 0, padding)) if padding else send.contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    del send
    count = (rows + padding) // world
    local = recv.view(world, count, k).transpose(0, 1).contiguous().view(count, world * k)
    del recv
    if isinstance(layer, Int8ConvRotLinear):
        # A shallow shell reuses the unsharded ConvRot, chunking, quantization
        # and bias code. Only its private buffer dictionary owns the full weight.
        full = copy(layer)
        full.in_features = world * k
        full._buffers = dict(layer._buffers, weight=full_weight)
        full._weight_kn_packed = True
        full._lazy_w_kn = None
        y = Int8ConvRotLinear.forward(full, local)
        del full
    else:
        y = F.linear(local, full_weight.t().contiguous(), layer.bias)
    del local, full_weight
    result = y.new_empty((rows + padding, n))
    dist.all_gather_into_tensor(result, y.contiguous(), group=group)
    return result[:rows].view(shape)


class _ExchangeRow:
    """At most one outstanding weight gather per row layer, owned by its parent call."""

    _pending = None
    _tp_counts = None

    def enable_prefetch(self, parent, counts):
        if self._tp_counts is not None:
            raise RuntimeError("Row weight prefetch hooks are already registered")
        self._tp_counts = counts
        parent.register_forward_pre_hook(self._start_prefetch)
        parent.register_forward_hook(self._discard_prefetch, always_call=True)

    def _gather(self, async_op):
        local = self._local_kn()
        world = dist.get_world_size(self.tp_group)
        full = local.new_empty((world * self.in_features, self.out_features))
        work = dist.all_gather_into_tensor(full, local, group=self.tp_group, async_op=async_op)
        # Keep both HCCL buffers alive through wait(), including temporary transposes.
        return work, local, full

    def _start_prefetch(self, module, args):
        if self._pending is not None:
            self._tp_counts["duplicate"] += 1
            return
        self._pending = self._gather(async_op=True)
        self._tp_counts["launched"] += 1

    def _wait_prefetch(self, outcome):
        work, local, full = self._pending
        self._pending = None
        try:
            work.wait()
        except Exception:
            self._tp_counts["failed"] += 1
            raise
        self._tp_counts[outcome] += 1
        return full

    def _discard_prefetch(self, module, args, output):
        # Runs even if attention/FFN raises, skips the projection, or has zero rows.
        if self._pending is not None:
            self._wait_prefetch("discarded")

    def _take_weight(self):
        if self._pending is not None:
            return self._wait_prefetch("used")
        if self._tp_counts is not None:
            self._tp_counts["fallback"] += 1
        return self._gather(async_op=False)[2]

    def forward(self, x):
        return _exchange(self, x)


class _ExchangeRowLinear(_ExchangeRow, nn.Linear):
    def _local_kn(self):
        return self.weight.t().contiguous()


class _ExchangeRowInt8(_ExchangeRow, Int8ConvRotLinear):
    """Keep only the local [K/P,N] ND shard between calls for HCCL gather."""

    _can_share_quant = False

    def pack_npu_(self, *, use_nz: bool = True) -> None:
        super().pack_npu_(use_nz=False)

    def _local_kn(self):
        if self.weight.device.type == "npu" and not self._weight_kn_packed:
            self.pack_npu_()
        return self.weight if self._weight_kn_packed else self.weight.t().contiguous()


def _rotate(layer, x):
    size = layer.group_size
    if size:
        h = _rotation(size, x.device, x.dtype)
        return (x.reshape(-1, size) @ h).reshape(-1, layer.in_features)
    return x


def _npu_weights(layer, device, dtype):
    if layer._weight_kn_packed:
        w = layer.weight
    else:
        if layer._lazy_w_kn is None or layer._lazy_w_kn.device != device:
            layer._lazy_w_kn = layer.weight.t().contiguous()
        w = layer._lazy_w_kn
    scale = layer.weight_scale
    if dtype == torch.bfloat16:
        if layer._scale_bf16 is None or layer._scale_bf16.device != device:
            layer._scale_bf16 = scale.to(torch.bfloat16).contiguous()
        scale = layer._scale_bf16
    return w, scale


class _NarrowColumnInt8(Int8ConvRotLinear):
    """For 4/8-wide gate shards, align N internally without changing the checkpoint layout."""

    def _matmul_npu(self, q, scale, out_dtype):
        import torch_npu

        w, w_scale = _npu_weights(self, q.device, out_dtype)
        # The parent only NZ-packs widths divisible by 16. A narrow gate stays ND.
        pad = (-self.out_features) % 16
        w = F.pad(w, (0, pad))
        w_scale = F.pad(w_scale, (0, pad), value=1)
        y = torch_npu.npu_quant_matmul(
            q, w, w_scale, pertoken_scale=scale.reshape(-1), output_dtype=out_dtype,
        )[:, :self.out_features].contiguous()
        return y if self.bias is None else y + self.bias

    def _project(self, x):
        if x.device.type != "npu":
            return super()._project(x)
        q, sx = self._quantize_npu(x)
        return self._matmul_npu(q, sx, x.dtype)


class _RowInt8(Int8ConvRotLinear):
    """Local ConvRot blocks, global per-token quantization and reduced output."""

    _can_share_quant = False

    def _project(self, x):
        x = _rotate(self, x)
        peak = x.abs().amax(dim=-1, keepdim=True).float().contiguous()
        dist.all_reduce(peak, op=dist.ReduceOp.MAX, group=self.tp_group)
        if x.device.type == "npu":
            import torch_npu

            # Symmetric dynamic quant depends only on the row absmax. Include the
            # global maximum in a throwaway aligned tail so CANN uses exactly the
            # same quantizer and rounding as the unsharded layer, even for zeros.
            tail = peak.to(x.dtype).expand(-1, 32)
            padded = torch.cat((x, tail), dim=1)
            q, sx = torch_npu.npu_dynamic_quant(padded, dst_type=torch.int8)
            q = q[:, :self.in_features].contiguous()
            del padded
            w, scale = _npu_weights(self, x.device, x.dtype)
            y = torch_npu.npu_quant_matmul(
                q, w, scale, pertoken_scale=sx.reshape(-1), output_dtype=x.dtype,
            )
            return _finish(y, self.bias, self.tp_group)
        if x.device.type != "cpu":
            raise ValueError(f"Unsupported W8A8 device {x.device}")
        sx = peak.clamp_min_(1e-20).div_(127)
        q = (x.float() / sx).round().clamp_(-127, 127).int()
        w = self.weight if self._weight_kn_packed else self.weight.t()
        accum = q @ w.int()
        dist.all_reduce(accum, group=self.tp_group)
        y = (accum.float() * sx * self.weight_scale).to(x.dtype)
        return y if self.bias is None else y + self.bias


def _shard(linear, group, *, split_input):
    if not isinstance(linear, (nn.Linear, Int8ConvRotLinear)):
        raise TypeError(f"Expected nn.Linear or Int8ConvRotLinear, got {type(linear)}")
    world = dist.get_world_size(group)
    if world == 1:
        return linear
    if not linear.weight.is_meta:
        raise ValueError("Shard LTX linear shells before loading checkpoint tensors")
    k, n = linear.in_features, linear.out_features
    width = k if split_input else n
    if world < 1 or width % world:
        raise ValueError(f"Cannot evenly split linear width {width} over {world} ranks")
    if split_input:
        k //= world
    else:
        n //= world
    quantized = isinstance(linear, Int8ConvRotLinear)
    if quantized and linear.group_size and k % linear.group_size:
        raise ValueError(f"Local K={k} splits ConvRot groups of {linear.group_size}")

    # Keep weight/bias names flat for the stream loader and pack_npu_ pass.
    exchange = split_input and os.getenv("LTX_TP_ROW", "reduce").lower() == "exchange"
    plain = nn.Linear
    if split_input and not quantized:
        plain = _ExchangeRowLinear if exchange else _RowLinear
    dtype = linear.weight.dtype if not quantized else (
        linear.bias.dtype if linear.bias is not None else torch.float32
    )
    local = plain(k, n, bias=linear.bias is not None, device="meta", dtype=dtype)
    if quantized:
        if split_input:
            cls = _ExchangeRowInt8 if exchange else _RowInt8
        else:
            cls = _NarrowColumnInt8 if n % 16 else Int8ConvRotLinear
        local = cls(local, {
            "format": "int8_tensorwise",
            "convrot": bool(linear.group_size),
            "convrot_groupsize": linear.group_size,
        })
    if split_input:
        local.tp_group = group
    for name, param in local.named_parameters():
        param.requires_grad_(linear.get_parameter(name).requires_grad)
    return local.train(linear.training)


def column(linear, group):
    """Shard [N,K] weight, scale and bias on N. Output stays local."""
    return _shard(linear, group, split_input=False)


def row(linear, group):
    """Shard [N,K] weight on K. Scale and bias are replicated. Input must be local."""
    return _shard(linear, group, split_input=True)
