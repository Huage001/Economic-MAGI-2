# Modified for NVIDIA CUDA and NCCL.
# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""The one process group MAGI-2 runs on.

Each rank owns a contiguous sequence slice and a share of MoE heads.
Full attention can keep local queries and gather KV, or use the original
Ulysses head split. Sparse routing uses Ulysses. Dense weights are replicated.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist

from inference.infra.precision import int8_enabled


def init_distributed() -> torch.device:
    """Join the torchrun world (if any) and pick this rank's GPU."""
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
        raise RuntimeError(f"LOCAL_RANK={local_rank} requires a visible NVIDIA GPU")
    torch.cuda.set_device(local_rank)
    if torch.cuda.get_device_capability(local_rank)[0] < 8:
        raise RuntimeError("This BF16 pipeline requires SM80 or newer")
    if world_size() > 1 and dist.get_backend() != "nccl":
        raise RuntimeError("MAGI expects an NCCL process group for CUDA workers")
    if "WORLD_SIZE" in os.environ and not dist.is_initialized():
        if not dist.is_nccl_available():
            raise RuntimeError("Install the Linux CUDA PyTorch build with NCCL support")
        from datetime import timedelta

        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=45))
    return torch.device("cuda", local_rank)


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def is_main() -> bool:
    return rank() == 0


def barrier() -> None:
    if world_size() > 1:
        dist.barrier()


def broadcast_object(obj: Any) -> Any:
    """``obj`` of rank 0 on every rank."""
    if world_size() == 1:
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=0, device=torch.device("cuda", torch.cuda.current_device()))
    return box[0]


# ---------------------------------------------------------------------------
# Sequence rows
# ---------------------------------------------------------------------------


def row_range(num_rows: int) -> tuple[int, int]:
    """[start, end) of this rank's contiguous share of ``num_rows`` rows, which must divide by the world size."""
    ws = world_size()
    if num_rows % ws:
        raise ValueError(f"{num_rows} rows do not split evenly over {ws} ranks")
    share = num_rows // ws
    return rank() * share, (rank() + 1) * share


def gather_rows(x: torch.Tensor) -> torch.Tensor:
    """Every rank's rows (its :func:`row_range` share), in rank order."""
    ws = world_size()
    if ws == 1:
        return x
    out = x.new_empty(ws * x.shape[0], *x.shape[1:])
    dist.all_gather_into_tensor(out, x.contiguous())
    return out


def seq_to_head(x: torch.Tensor) -> torch.Tensor:
    """[s, H, ...] (this rank's rows, every head) -> [ws * s, H / ws, ...] (every row, this rank's heads)."""
    ws = world_size()
    if ws == 1:
        return x
    s, h = x.shape[0], x.shape[1] // ws
    send = x.reshape(s, ws, h, *x.shape[2:]).transpose(0, 1).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    return recv.reshape(ws * s, h, *x.shape[2:])


def head_to_seq(x: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`seq_to_head`: [ws * s, h, ...] -> [s, ws * h, ...]."""
    ws = world_size()
    if ws == 1:
        return x
    s = x.shape[0] // ws
    send = x.reshape(ws, s, *x.shape[1:]).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    return recv.transpose(0, 1).reshape(s, ws * x.shape[1], *x.shape[2:])


def overlap_enabled():
    mode = os.getenv("MAGI2_PARALLEL", "classic")
    if mode not in {"classic", "overlap"}:
        raise ValueError("MAGI2_PARALLEL must be classic or overlap")
    return mode == "overlap"


def attention_sp(stage):
    """Select independently of MoE overlap. Sparse routing requires global queries."""
    mode = os.getenv("MAGI2_ATTN_SP", "kv")
    if mode not in {"ulysses", "kv"}:
        raise ValueError("MAGI2_ATTN_SP must be ulysses or kv")
    return mode if stage == "full" else "ulysses"


def gather_kv(k: torch.Tensor, v: torch.Tensor):
    """One equal-size collective, retaining rank order, GQA width and tail padding.

    The local input is in sequence order after the inverse modality permutation.
    Stack *inside* each row so ranks concatenate along the token dimension.
    The attention backend makes valid K/V contiguous only after cropping.
    """
    if k.ndim != 3 or k.shape != v.shape or k.dtype != v.dtype or k.device != v.device:
        raise ValueError("Expected matching K,V [rows, KV heads, head dim]")
    ws = world_size()
    if ws == 1:
        return k, v
    packed = torch.stack((k, v), dim=1)
    gathered = packed.new_empty(ws * len(k), *packed.shape[1:])
    if k.device.type == "cpu":
        # Also works with Gloo versions without all_gather_into_tensor.
        dist.all_gather(list(gathered.chunk(ws)), packed)
    else:
        dist.all_gather_into_tensor(gathered, packed)
    return gathered.unbind(1)


def gather_kv_async(k: torch.Tensor, v: torch.Tensor):
    """Non-blocking KV All-Gather so NCCL overlaps with Q-Norm, Q-RoPE, and gate projection.

    Returns a zero-argument ``finish()`` callable yielding ``(k_global, v_global)``.
    Default keeps BF16 (exact, zero quantization error, faster on 448x256/896x512).
    Set ``MAGI2_KV_COMM_INT8=1`` to use aligned 2-collective INT8+scale transfer on long clips.
    """
    if k.ndim != 3 or k.shape != v.shape or k.dtype != v.dtype or k.device != v.device:
        raise ValueError("Expected matching K,V [rows, KV heads, head dim]")
    ws = world_size()
    if ws == 1:
        return lambda: (k, v)
    if k.device.type == "cuda" and int8_enabled("MAGI2_KV_COMM_INT8"):
        rows, g, d = k.shape
        packed = torch.stack((k, v), dim=1).contiguous()
        from inference.model.w8a8_moe import quantize_rows
        q_kv, s_kv = quantize_rows(packed.view(-1, d))
        q_kv = q_kv.view(rows, 2, g, d).contiguous()
        s_kv = s_kv.float().view(rows, 2, g).contiguous()
        q_all = q_kv.new_empty(ws * rows, 2, g, d)
        s_all = s_kv.new_empty(ws * rows, 2, g)
        w_q = dist.all_gather_into_tensor(q_all, q_kv, async_op=True)
        w_s = dist.all_gather_into_tensor(s_all, s_kv, async_op=True)

        def finish_int8():
            w_q.wait()
            w_s.wait()
            deq = (q_all.float() * s_all.unsqueeze(-1)).to(k.dtype)
            return deq.unbind(1)

        return finish_int8

    packed = torch.stack((k, v), dim=1)
    gathered = packed.new_empty(ws * len(k), *packed.shape[1:])
    if k.device.type == "cpu":
        dist.all_gather(list(gathered.chunk(ws)), packed)
        return lambda: gathered.unbind(1)
    work = dist.all_gather_into_tensor(gathered, packed, async_op=True)

    def finish():
        # Keep packed and gathered buffers live until the stream has waited for NCCL.
        work.wait()
        return gathered.unbind(1)

    return finish


def qkv_to_head(q, k, v):
    """Pack each destination's Q/K/V heads, including GQA, into one Ulysses exchange."""
    ws = world_size()
    if ws == 1:
        return q, k, v
    parts = (q, k, v)
    s, _, d = q.shape
    if any(t.shape[0] != s or t.shape[2] != d or t.shape[1] % ws or t.dtype != q.dtype for t in parts):
        raise ValueError(f"Incompatible QKV for sequence parallelism: shapes={[tuple(t.shape) for t in parts]} dtypes={[t.dtype for t in parts]} ws={ws}")
    widths = [t.shape[1] // ws for t in parts]
    packed = torch.cat([t.view(s, ws, width, d).transpose(0, 1) for t, width in zip(parts, widths)], dim=2)
    recv = torch.empty_like(packed, memory_format=torch.contiguous_format)
    dist.all_to_all_single(recv, packed.contiguous())
    return tuple(t.contiguous() for t in recv.view(ws * s, sum(widths), d).split(widths, dim=1))


def _exchange(send, unpack):
    recv = torch.empty_like(send)
    work = dist.all_to_all_single(recv, send, async_op=True)

    def finish():
        # Keep both buffers live until the consuming stream has waited for NCCL.
        work.wait()
        return unpack(recv, send)

    return finish


def seq_to_head_async(x):
    ws = world_size()
    if ws == 1:
        return lambda: x
    s, width = x.size(0), x.size(1) // ws
    tail = x.shape[2:]
    send = x.reshape(s, ws, width, *tail).transpose(0, 1).contiguous()
    return _exchange(send, lambda recv, _: recv.view(ws * s, width, *tail))


def head_to_seq_async(x):
    ws = world_size()
    if ws == 1:
        return lambda: x
    s, width = x.size(0) // ws, x.size(1)
    tail = x.shape[2:]
    send = x.reshape(ws, s, width, *tail).contiguous()
    return _exchange(send, lambda recv, _: recv.transpose(0, 1).reshape(s, ws * width, *tail))
