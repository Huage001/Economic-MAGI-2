# Modified for Ascend NPU and HCCL.
# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""The one process group MAGI-2 runs on.

Each rank owns a contiguous sequence slice and a share of MoE heads.
Full attention can keep local queries and gather KV, or use the original
Ulysses head split. Sparse routing uses Ulysses. Dense weights are replicated.
"""

from __future__ import annotations
from functools import lru_cache

import os
from typing import Any

import torch
import torch.distributed as dist


def init_distributed() -> torch.device:
    """Join the torchrun world (if any) and pick this rank's NPU."""
    import torch_npu  # noqa: F401  Register NPU devices and HCCL before use.

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    if "WORLD_SIZE" in os.environ and not dist.is_initialized():
        from datetime import timedelta

        dist.init_process_group(backend="hccl", timeout=timedelta(minutes=45))
    return torch.device("npu", local_rank)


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
    dist.broadcast_object_list(box, src=0, device=torch.device("npu", torch.npu.current_device()))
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
    if _use_ag_via_a2a(x):
        send = x.contiguous().unsqueeze(0).expand(ws, *x.shape).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        return recv.view(ws * x.shape[0], *x.shape[1:])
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



@lru_cache(maxsize=4)
def _is_950_device(dev_idx: int) -> bool:
    try:
        return "950" in torch.npu.get_device_name(dev_idx)
    except Exception:
        return False


def _use_ag_via_a2a(tensor: torch.Tensor) -> bool:
    if tensor.device.type != "npu":
        return False
    mode = os.getenv("MAGI2_KV_AG_VIA_A2A", "auto").strip().lower()
    if mode == "1":
        return True
    if mode == "0":
        return False
    return _is_950_device(tensor.device.index or 0)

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
    elif _use_ag_via_a2a(packed):
        # On Ascend 950DT UB (CANN 9.2.1), all_to_all_single runs at ~165 GB/s with zero large-payload hang.
        send = packed.unsqueeze(0).expand(ws, -1, -1, -1, -1).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        gathered = recv.view(ws * len(k), *packed.shape[1:])
    else:
        dist.all_gather_into_tensor(gathered, packed)
    return gathered.unbind(1)


def gather_kv_async(k: torch.Tensor, v: torch.Tensor):
    """Non-blocking KV All-Gather so HCCL overlaps with Q-Norm, Q-RoPE, and gate projection.

    Returns a zero-argument ``finish()`` callable yielding ``(k_global, v_global)``.
    Default keeps BF16 (exact, zero quantization error, faster on 448x256/896x512).
    Quantized models can opt into INT8+scale transfer with ``MAGI2_KV_COMM_INT8=1``.
    """
    if k.ndim != 3 or k.shape != v.shape or k.dtype != v.dtype or k.device != v.device:
        raise ValueError("Expected matching K,V [rows, KV heads, head dim]")
    ws = world_size()
    if ws == 1:
        return lambda: (k, v)
    if (k.device.type == "npu" and os.getenv("MAGI2_KV_COMM_INT8", "0") == "1"
            and os.getenv("MAGI2_QUANT", "").strip().lower() != "bf16"):
        import torch_npu

        rows, g, d = k.shape
        packed = torch.stack((k, v), dim=1).contiguous()
        q_kv, s_kv = torch_npu.npu_dynamic_quant(packed.view(-1, d), dst_type=torch.int8)
        q_kv = q_kv.view(rows, 2, g, d).contiguous()
        s_kv = s_kv.float().view(rows, 2, g).contiguous()
        if _use_ag_via_a2a(q_kv):
            q_send = q_kv.unsqueeze(0).expand(ws, -1, -1, -1, -1).contiguous()
            s_send = s_kv.unsqueeze(0).expand(ws, -1, -1, -1).contiguous()
            q_recv = torch.empty_like(q_send)
            s_recv = torch.empty_like(s_send)
            w_q = dist.all_to_all_single(q_recv, q_send, async_op=True)
            w_s = dist.all_to_all_single(s_recv, s_send, async_op=True)

            def finish_int8():
                w_q.wait()
                w_s.wait()
                q_all = q_recv.view(ws * rows, 2, g, d)
                s_all = s_recv.view(ws * rows, 2, g)
                deq = (q_all.to(k.dtype) * s_all.to(k.dtype).unsqueeze(-1))
                return deq.unbind(1)
        else:
            q_all = q_kv.new_empty(ws * rows, 2, g, d)
            s_all = s_kv.new_empty(ws * rows, 2, g)
            w_q = dist.all_gather_into_tensor(q_all, q_kv, async_op=True)
            w_s = dist.all_gather_into_tensor(s_all, s_kv, async_op=True)

            def finish_int8():
                w_q.wait()
                w_s.wait()
                deq = (q_all.to(k.dtype) * s_all.to(k.dtype).unsqueeze(-1))
                return deq.unbind(1)

        return finish_int8

    packed = torch.stack((k, v), dim=1)
    if k.device.type == "cpu":
        gathered = packed.new_empty(ws * len(k), *packed.shape[1:])
        dist.all_gather(list(gathered.chunk(ws)), packed)
        return lambda: gathered.unbind(1)
    if _use_ag_via_a2a(packed):
        send = packed.unsqueeze(0).expand(ws, -1, -1, -1, -1).contiguous()
        recv = torch.empty_like(send)
        work = dist.all_to_all_single(recv, send, async_op=True)

        def finish_a2a():
            work.wait()
            return recv.view(ws * len(k), *packed.shape[1:]).unbind(1)

        return finish_a2a
    gathered = packed.new_empty(ws * len(k), *packed.shape[1:])
    work = dist.all_gather_into_tensor(gathered, packed, async_op=True)

    def finish():
        # Keep packed and gathered buffers live until the stream has waited for HCCL.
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


def qkv_to_head_async(q, k, v):
    """Non-blocking Ulysses QKV exchange so linear_g + sigmoid overlap with HCCL."""
    ws = world_size()
    if ws == 1:
        return lambda: (q, k, v)
    parts = (q, k, v)
    s, _, d = q.shape
    widths = [t.shape[1] // ws for t in parts]
    send = torch.cat([t.view(s, ws, width, d).transpose(0, 1) for t, width in zip(parts, widths)], dim=2).contiguous()
    recv = torch.empty_like(send, memory_format=torch.contiguous_format)
    work = dist.all_to_all_single(recv, send, async_op=True)

    def finish():
        work.wait()
        return tuple(t.contiguous() for t in recv.view(ws * s, sum(widths), d).split(widths, dim=1))

    return finish


def _exchange(send, unpack):
    recv = torch.empty_like(send)
    work = dist.all_to_all_single(recv, send, async_op=True)

    def finish():
        # Keep both buffers live until the consuming stream has waited for HCCL.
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
