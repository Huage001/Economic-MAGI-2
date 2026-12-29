"""Veda routing over 128-token video tiles, using MIT Han Lab Block-Sparse-Attention on CUDA."""

from __future__ import annotations

import math
import os
from functools import lru_cache

import torch
import torch.distributed as dist


def _official_bsa(device):
    if device.type != "cuda":
        raise RuntimeError("LTX block-sparse attention requires CUDA")
    try:
        from block_sparse_attn import block_sparse_attn_func
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "LTX sparse attention needs mit-han-lab/Block-Sparse-Attention built "
            "for this CUDA/PyTorch environment. Set LTX_BLOCK_SPARSE=0 for dense attention."
        ) from exc
    return block_sparse_attn_func


def _run_bsa(op, q, k, v, cu_q, cu_k, mask, max_q, max_k):
    # The official wrapper numbers the sparse heads from an all-ones vector.
    # Streaming heads are disabled. Its torch.library op expects Tensor arguments.
    heads = q.size(1)
    kinds = torch.ones(heads, dtype=torch.int32, device=q.device)
    streaming = torch.zeros(heads * 2, dtype=torch.int32, device=q.device)
    return op(q, k, v, cu_q, cu_k, kinds, streaming, mask, max_q, max_k, 0., is_causal=False)


def enabled_from_env() -> bool:
    return os.getenv("LTX_BLOCK_SPARSE", "1") != "0" and keep_from_env() < 1.0


def keep_from_env() -> float:
    keep = float(os.getenv("LTX_BLOCK_KEEP", "0.20"))
    if not (0.0 < keep <= 1.0):
        raise ValueError(f"LTX_BLOCK_KEEP must lie in (0, 1], got {keep}")
    return keep


@lru_cache(maxsize=24)
def tile_layout(grid: tuple[int, int, int]):
    """Return 128-token [t,h,w] 3D tiles (valid entries compacted to tile front), validity mask, and inverse."""
    shapes = [(1 << i, 1 << j, 128 >> (i + j)) for i in range(8) for j in range(8 - i)]

    def blocks(s):
        return tuple((n + a - 1) // a for n, a in zip(grid, s))

    fit = [s for s in shapes if all(n >= a for n, a in zip(grid, s))]
    shape = min(fit or shapes, key=lambda s: (math.prod(blocks(s)), max(s) / min(s), s))
    t, h, w = shape
    bt, bh, bw = blocks(shape)
    table = torch.full((bt * t, bh * h, bw * w), -1, dtype=torch.long)
    table[: grid[0], : grid[1], : grid[2]] = torch.arange(math.prod(grid)).view(grid)
    table = table.view(bt, t, bh, h, bw, w).permute(2, 4, 0, 1, 3, 5).reshape(-1, 128)
    valid = table >= 0
    if not valid.all():
        m = table.shape[0]
        compact = torch.zeros((m, 128), dtype=torch.long)
        cvalid = torch.zeros((m, 128), dtype=torch.bool)
        for b in range(m):
            row = table[b]
            v = row[row >= 0]
            c = v.numel()
            if c:
                compact[b, :c] = v
                cvalid[b, :c] = True
        table, valid = compact, cvalid
    else:
        table = table.clamp_min(0)
    inverse = torch.empty(math.prod(grid), dtype=torch.long)
    inverse[table[valid]] = torch.arange(table.numel()).view_as(table)[valid]
    return table, valid, inverse


@lru_cache(maxsize=24)
def _plan_on_device(grid: tuple[int, int, int], keep: float, device: torch.device) -> dict:
    n = math.prod(grid)
    table, tile_valid_cpu, inv_cpu = tile_layout(grid)
    order = table.reshape(-1).to(device)
    tile_valid = tile_valid_cpu.to(device)
    tile_counts = tile_valid.sum(1).to(torch.int32)
    inv = inv_cpu.to(device)
    all_full = bool(tile_valid_cpu.all())
    m = tile_counts.numel()
    inv_cnt_f = (1.0 / tile_counts.float()).view(1, m, 1)
    log_cnt_t = tile_counts.float().log().view(1, 1, m)
    mask_f = None if all_full else tile_valid.float().view(1, m, 128, 1)
    diag = torch.arange(m, device=device)
    budget = max(1.0, min(float(m), keep * math.ceil(n / 128) ** 2 / m))
    base = math.floor(budget)
    frac = round(budget - base, 12)
    if not frac:
        size, keep_slot = base, None
    else:
        size = base + 1
        edge = (torch.arange(m + 1, dtype=torch.float64) * frac).floor().long()
        row_budget = (base + edge[1:] - edge[:-1]).to(device)
        keep_slot = (torch.arange(size, device=device)[None, :] < row_budget[:, None]).to(torch.int8).unsqueeze(0)
    return {
        "n": n,
        "m": m,
        "order": order,
        "inv": inv,
        "tile_valid": tile_valid,
        "tile_counts": tile_counts,
        "all_full": all_full,
        "inv_cnt_f": inv_cnt_f,
        "log_cnt_t": log_cnt_t,
        "mask_f": mask_f,
        "diag": diag,
        "size": size,
        "keep_slot": keep_slot,
    }


def _strip_restore_indices(q_len: int, world_size: int, padding: int, device: torch.device) -> torch.Tensor:
    """Indices of the real tokens inside a padded SP-gathered query sequence of length q_len."""
    if padding == 1:
        return torch.arange(q_len - 1, device=device, dtype=torch.long)
    shard = q_len // world_size
    full = (world_size - padding) * shard
    idx = [torch.arange(full, device=device, dtype=torch.long)]
    for p in range(padding):
        start = full + p * shard
        idx.append(torch.arange(start, start + shard - 1, device=device, dtype=torch.long))
    return torch.cat(idx, dim=0)


def _partial_tiles(op, q, k, v, ids, slots, tile_valid, workspace):
    """Pack ragged KV selections for the official varlen kernel.

    Invalid cells can occur in the middle of the 3D tile sequence. They
    must not participate in the softmax, even as zero-valued keys. Treat
    each (query tile, head) as a separate sequence with its own cu_k.
    """
    heads, rows, width = ids.shape
    device = q.device
    # The last, partially occupied packed block is masked by cu_k.
    offsets = torch.arange(128, device=device)
    block_starts = torch.arange(width, device=device) * 128
    # Memory bound for K, V, gathered indices, and their temporary copies.
    chunk = max(1, min(1024, workspace // (width * 128 * (2 * 128 * k.element_size() + 64))))
    ids = ids.reshape(heads * rows, width)
    if slots is not None:
        slots = slots.reshape(heads * rows, width)
    queries = q.transpose(0, 1).contiguous().view(heads * rows, 128, 128)
    output = torch.empty_like(queries)
    for first in range(0, len(ids), chunk):
        last = min(len(ids), first + chunk)
        count = last - first
        selected = ids[first:last]
        valid = tile_valid.index_select(0, selected.flatten()).view(count, width, 128)
        if slots is not None:
            valid.logical_and_(slots[first:last, :, None])
        lengths = valid.sum((1, 2), dtype=torch.int32)
        head = torch.arange(first, last, device=device) // rows
        tokens = selected[..., None] * 128 + offsets
        packed = (tokens * heads + head[:, None, None])[valid]
        keys = k.view(-1, 128).index_select(0, packed).unsqueeze(1)
        values = v.view(-1, 128).index_select(0, packed).unsqueeze(1)
        cu_q = torch.arange(count + 1, device=device, dtype=torch.int32) * 128
        cu_k = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
        mask = (block_starts[None] < lengths[:, None]).view(count, 1, 1, width)
        out = _run_bsa(op, queries[first:last].view(-1, 1, 128), keys, values,
                       cu_q, cu_k, mask, 128, width * 128)
        output[first:last] = out.view(count, 128, 128)
        del keys, values, out
    return output.view(heads, rows * 128, 128).transpose(0, 1)


class LtxBlockSparseAttention:
    """Drop-in LTX AttentionCallable applying Veda 3D-tile Block-Sparse Attention to video attn1."""

    def __init__(
        self,
        grid: tuple[int, int, int],
        keep: float = 0.20,
        fallback=None,
        sp_mgr=None,
    ) -> None:
        self.grid = tuple(int(x) for x in grid)
        self.n = math.prod(self.grid)
        self.keep = float(keep)
        self.fallback = fallback
        self.sp_mgr = sp_mgr

    @property
    def label(self) -> str:
        return f"VedaBlockSparse(keep={self.keep:.0%})"

    def _call_fallback(self, q, k, v, heads, mask=None):
        if mask is None:
            return self.fallback(q, k, v, heads)
        return self.fallback(q, k, v, heads, mask)

    def _sparse_one(self, q_n: torch.Tensor, k_n: torch.Tensor, v_n: torch.Tensor, heads: int) -> torch.Tensor:
        # q_n, k_n, v_n: [N, H*128] bf16
        device = q_n.device
        plan = _plan_on_device(self.grid, self.keep, device)
        n, m = plan["n"], plan["m"]
        order, inv = plan["order"], plan["inv"]

        op = _official_bsa(device)
        q_t = q_n.view(n, heads, 128).index_select(0, order)
        k_t = k_n.view(n, heads, 128).index_select(0, order)
        v_t = v_n.view(n, heads, 128).index_select(0, order)
        qa = q_t.view(m, 128, heads, 128).permute(2, 0, 1, 3)
        ka = k_t.view(m, 128, heads, 128).permute(2, 0, 1, 3)

        if plan["all_full"]:
            qm = qa.mean(2, dtype=torch.float32)
            q2 = (qa * qa).mean(2, dtype=torch.float32)
            km = ka.mean(2, dtype=torch.float32)
            k2 = (ka * ka).mean(2, dtype=torch.float32)
            var = (k2 - km.square()).clamp_min_(0.0)
        else:
            mf = plan["mask_f"]
            ic = plan["inv_cnt_f"]
            qf = qa.float() * mf
            qm = qf.sum(2).mul_(ic)
            q2 = qf.square_().sum(2).mul_(ic)
            del qf
            kf = ka.float() * mf
            km = kf.sum(2).mul_(ic)
            var = kf.square_().sum(2).mul_(ic).sub_(km.square()).clamp_min_(0.0)
            del kf

        # Bound routing scores and the official wrapper's sort temporaries.
        workspace = max(1, int(os.getenv("LTX_SPARSE_WORKSPACE_MIB", "256"))) * 2**20
        block_rows = max(1, min(m, workspace // (heads * m * 32)))
        ks = plan["keep_slot"]
        y = torch.empty_like(q_t)
        cu_k = torch.tensor([0, n], dtype=torch.int32, device=device)
        for start in range(0, m, block_rows):
            end = min(start + block_rows, m)
            rows = end - start
            scores = torch.bmm(qm[:, start:end], km.transpose(1, 2)).mul_(128**-0.5)
            scores.add_(plan["log_cnt_t"]).add_(
                torch.bmm(q2[:, start:end], var.transpose(1, 2)), alpha=0.5 / 128
            )
            scores[:, plan["diag"][:rows], plan["diag"][start:end]] = float("inf")
            ids = scores.topk(plan["size"], dim=2, sorted=(ks is not None)).indices
            del scores
            slots = None if ks is None else ks[:, start:end].bool().expand_as(ids)
            qs = q_t[start * 128:end * 128]
            if plan["all_full"]:
                mask = torch.zeros((heads, rows, m), device=device, dtype=torch.bool)
                mask.scatter_(2, ids, True if slots is None else slots)
                cu_q = torch.tensor([0, rows * 128], device=device, dtype=torch.int32)
                result = _run_bsa(op, qs, k_t, v_t, cu_q, cu_k, mask[None], rows * 128, n)
            else:
                result = _partial_tiles(op, qs, k_t, v_t, ids, slots, plan["tile_valid"], workspace)
            y[start * 128:end * 128] = result
            del result
        return y.index_select(0, inv).view(n, heads*128)

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, q_len, d = q.shape
        dtype = v.dtype
        if mask is not None or self.keep >= 1.0:
            return self._call_fallback(q, k, v, heads, mask)

        if k.shape != v.shape or k.shape != (b, self.n, d):
            raise ValueError(f"Expected LTX video KV of shape {(b, self.n, d)} for grid {self.grid}, got {k.shape}, {v.shape}")
        if d != heads * 128 or dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("LTX block sparse requires head_dim=128 and BF16 or FP16")

        q_in = q if q.dtype == dtype else q.to(dtype)
        k_in = k if k.dtype == dtype else k.to(dtype)

        pad_idx = None
        if q_len != self.n:
            pad = getattr(self.sp_mgr, "key_padding", 0) if self.sp_mgr is not None else 0
            ws = getattr(self.sp_mgr, "world_size", 1) if self.sp_mgr is not None else 1
            if pad > 0 and q_len - pad == self.n:
                pad_idx = _strip_restore_indices(q_len, ws, pad, q_in.device)
                q_in = q_in.index_select(1, pad_idx)
            else:
                raise ValueError(f"Expected {self.n} LTX queries plus {pad} SP padding, got {q_len}")

        if b == 1:
            y = self._sparse_one(q_in[0], k_in[0], v[0], heads).unsqueeze(0)
        else:
            y = torch.stack([self._sparse_one(q_in[i], k_in[i], v[i], heads) for i in range(b)], dim=0)

        if pad_idx is not None:
            full_y = torch.zeros((b, q_len, d), dtype=y.dtype, device=y.device)
            full_y.index_copy_(1, pad_idx, y)
            return full_y
        return y


def create_block_sparse_video_attn_op(grid: tuple[int, int, int], keep: float | None = None, sp_mgr=None):
    """Create a ModuleOps patching ONLY video self-attention (`block.attn1`) with Veda Block-Sparse."""
    from ltx_core.loader.module_ops import ModuleOps
    from ltx_core.model.transformer.attention import Attention
    from ltx_core.model.transformer.model import LTXModel
    from ltx_core.model.transformer.transformer import BasicAVTransformerBlock

    keep_ratio = keep_from_env() if keep is None else float(keep)

    def mutator(module: torch.nn.Module) -> torch.nn.Module:
        patched = 0
        for block in module.transformer_blocks:
            if not isinstance(block, BasicAVTransformerBlock):
                continue
            attn1 = getattr(block, "attn1", None)
            if isinstance(attn1, Attention):
                attn1.attention_function = LtxBlockSparseAttention(
                    grid=grid,
                    keep=keep_ratio,
                    fallback=attn1.attention_function,
                    sp_mgr=sp_mgr,
                )
                patched += 1
        if not patched:
            raise RuntimeError("LTX block sparse requested but no video self-attention module matched")
        rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
        if rank == 0:
            print(
                f"[LTX] video attn1 Veda block-sparse active: {patched} blocks, "
                f"grid={tuple(grid)} (N={math.prod(grid)}), keep={keep_ratio:.0%}, backend=mit-han-lab/Block-Sparse-Attention",
                flush=True,
            )
        return module

    return ModuleOps(
        name="video_self_attention_veda_block_sparse",
        matcher=lambda module: isinstance(module, LTXModel),
        mutator=mutator,
    )
