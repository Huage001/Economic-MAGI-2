"""3D-tile 128x128 Block-Sparse Attention for LTX-2.5 video self-attention.

Use torch_npu on Ascend 950 with a 20% default keep rate. A custom Veda
extension must be built for the target and explicitly enabled.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist

_VEDA_LOADED: bool | None = None


def enabled_from_env() -> bool:
    return os.getenv("LTX_BLOCK_SPARSE", "1") != "0" and keep_from_env() < 1.0


def keep_from_env() -> float:
    keep = float(os.getenv("LTX_BLOCK_KEEP", "0.20"))
    if not (0.0 < keep <= 1.0):
        raise ValueError(f"LTX_BLOCK_KEEP must lie in (0, 1], got {keep}")
    return keep


@lru_cache(maxsize=8)
def _npu_bsa(device: torch.device):
    if device.type != "npu" or os.getenv("LTX_BLOCK_SPARSE_A5", "1") != "1":
        return None
    import torch_npu
    if "950" in torch.npu.get_device_name(device.index or 0):
        return getattr(torch_npu, "npu_block_sparse_attention", None)
    return None


def _load_veda(device: torch.device) -> bool:
    global _VEDA_LOADED
    if device.type != "npu" or os.getenv("LTX_BLOCK_SPARSE_ASCENDC", "0") == "0":
        return False
    if _VEDA_LOADED is not None:
        return _VEDA_LOADED
    root = Path(os.getenv("MAGI2_HOME", str(Path(__file__).resolve().parents[1])))
    lib = root / "libexec" / "libveda_spark128.so"
    if not lib.is_file():
        _VEDA_LOADED = False
        return False
    try:
        if not hasattr(torch.ops.veda_spark128_ext, "forward"):
            torch.ops.load_library(str(lib))
        _VEDA_LOADED = True
    except Exception:
        _VEDA_LOADED = False
    return _VEDA_LOADED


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

    def _by_head(self, q, k, v, heads):
        # The complete time/space grid participates in every head's top-k.
        # QK RMSNorm and RoPE have already run at the original model width.
        limit = int(os.getenv("LTX_BLOCK_HEAD_CHUNK", "8" if self.n > 65536 else "0"))
        if not 0 < limit < heads:
            return self._sparse_one(q, k, v, heads)
        result = torch.empty_like(v)
        for start in range(0, heads, limit):
            count = min(limit, heads - start)
            columns = slice(start * 128, (start + count) * 128)
            result[:, columns] = self._sparse_one(
                q[:, columns].contiguous(), k[:, columns].contiguous(), v[:, columns].contiguous(), count,
            )
        return result

    def _sparse_one(self, q_n: torch.Tensor, k_n: torch.Tensor, v_n: torch.Tensor, heads: int) -> torch.Tensor:
        # q_n, k_n, v_n: [N, H*128] bf16
        device = q_n.device
        plan = _plan_on_device(self.grid, self.keep, device)
        n, m = plan["n"], plan["m"]
        order, inv = plan["order"], plan["inv"]

        q_t = q_n.view(n, heads, 128).index_select(0, order).transpose(0, 1).contiguous()
        k_t = k_n.view(n, heads, 128).index_select(0, order).transpose(0, 1).contiguous()
        v_t = v_n.view(n, heads, 128).index_select(0, order).transpose(0, 1).contiguous()
        qa = q_t.view(heads, m, 128, 128)
        ka = k_t.view(heads, m, 128, 128)

        if plan["all_full"]:
            qm = qa.mean(2, dtype=torch.float32)
            q2 = (qa * qa).mean(2, dtype=torch.float32)
            km = ka.mean(2, dtype=torch.float32)
            k2 = (ka * ka).mean(2, dtype=torch.float32)
            var = (k2 - km.square()).clamp_min_(0.0)
        else:
            mf = plan["mask_f"]
            ic = plan["inv_cnt_f"]
            qf = qa.float().mul_(mf)
            qm = qf.sum(2).mul_(ic)
            q2 = qf.square_().sum(2).mul_(ic)
            # At 720p a full FP32 projection on one worker is ~2 GiB.
            # Reuse that allocation for K, then release it before the kernel.
            del qf
            kf = ka.float().mul_(mf)
            km = kf.sum(2).mul_(ic)
            var = kf.square_().sum(2).mul_(ic).sub_(km.square()).clamp_min_(0.0)
            del kf

        scores = torch.bmm(qm, km.transpose(1, 2)).mul_(128**-0.5)
        scores.add_(plan["log_cnt_t"]).add_(torch.bmm(q2, var.transpose(1, 2)), alpha=0.5 / 128)
        diag = plan["diag"]
        scores[:, diag, diag] = float("inf")

        ks = plan["keep_slot"]
        ids = scores.topk(plan["size"], dim=2, sorted=(ks is not None)).indices
        route = torch.zeros((1, heads, m, m), dtype=torch.int8, device=device)
        if ks is None:
            route[0].scatter_(2, ids, 1)
        else:
            route[0].scatter_(2, ids, ks.expand(heads, -1, -1))
        del ids, scores, qm, km, q2, var

        native = _npu_bsa(device)
        if native is not None:
            all_full = plan["all_full"]
            if not all_full:
                mask_bf = plan["tile_valid"].to(k_t.dtype).view(1, m, 128, 1)
                k_in_b = (k_t.view(heads, m, 128, 128) * mask_bf).view(1, heads, m * 128, 128).contiguous()
                v_in_b = (v_t.view(heads, m, 128, 128) * mask_bf).view(1, heads, m * 128, 128).contiguous()
            else:
                k_in_b = k_t.unsqueeze(0)
                v_in_b = v_t.unsqueeze(0)
            vo, vlse = native(
                q_t.unsqueeze(0),
                k_in_b,
                v_in_b,
                route,
                [128, 128],
                q_input_layout="BNSD",
                kv_input_layout="BNSD",
                num_key_value_heads=heads,
                scale_value=128**-0.5,
                inner_precise=4,
                softmax_lse_flag=int(not all_full),
            )
            if not all_full:
                pad_vec = (128 - plan["tile_counts"]).float()
                pad_per_tile = torch.matmul(route[0].float(), pad_vec.unsqueeze(-1)).squeeze(-1)
                pad_per_tok = pad_per_tile.repeat_interleave(128, dim=-1)
                real_frac = (1.0 - pad_per_tok * torch.exp(-vlse[0, :, :, 0])).clamp_min_(1e-6)
                vo_out = (vo[0].float().div_(real_frac.unsqueeze(-1))).to(q_n.dtype)
            else:
                vo_out = vo[0]
            return vo_out.index_select(1, inv).transpose(0, 1).contiguous().view(n, heads * 128)
        if _load_veda(device) and m <= 4096:
            vo, _, _ = torch.ops.veda_spark128_ext.forward(
                q_t.unsqueeze(0),
                k_t.unsqueeze(0),
                v_t.unsqueeze(0),
                route,
                plan["tile_counts"],
                [128, 128],
                None,
                None,
                "BNSD",
                heads,
                128**-0.5,
                0,
                True,
                128,
                4,
            )
            return vo[0].index_select(1, inv).transpose(0, 1).contiguous().view(n, heads * 128)

        # Portable exact reference fallback (CPU / non-AscendC)
        q_f = qa.float().reshape(heads, m * 128, 128)
        tv = plan["tile_valid"]
        out_f = torch.empty_like(q_f)
        for bi in range(m):
            q_blk = q_f[:, bi * 128 : (bi + 1) * 128]
            for hi in range(heads):
                kept = torch.nonzero(route[0, hi, bi], as_tuple=False).squeeze(-1)
                k_sel = ka[hi].index_select(0, kept).float().reshape(-1, 128)
                v_sel = v_t[hi].view(m, 128, 128).index_select(0, kept).float().reshape(-1, 128)
                vm = tv.index_select(0, kept).reshape(-1)
                att = torch.matmul(q_blk[hi], k_sel.T) * (128**-0.5)
                att.masked_fill_(~vm[None, :], float("-inf"))
                out_f[hi, bi * 128 : (bi + 1) * 128] = torch.matmul(att.softmax(-1), v_sel)
        return out_f.index_select(1, inv).transpose(0, 1).contiguous().to(q_n.dtype).view(n, heads * 128)

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, q_len, d = q.shape
        k_len = k.shape[1]
        dim_head = d // heads
        dtype = v.dtype
        if (
            mask is not None
            or self.keep >= 1.0
            or k_len != self.n
            or dim_head != 128
            or self.n <= 128
            or dtype != torch.bfloat16
        ):
            return self._call_fallback(q, k, v, heads, mask)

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
                return self._call_fallback(q, k, v, heads, mask)

        if b == 1:
            y = self._by_head(q_in[0], k_in[0], v[0], heads).unsqueeze(0)
        else:
            y = torch.stack([self._by_head(q_in[i], k_in[i], v[i], heads) for i in range(b)], dim=0)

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
        rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
        if rank == 0:
            dev = next(module.parameters()).device if any(True for _ in module.parameters()) else torch.device("cpu")
            if dev.type == "meta":
                backend = "selected on first forward"
            elif _npu_bsa(dev) is not None:
                backend = "npu_block_sparse_attention"
            else:
                backend = "AscendC" if _load_veda(dev) else "reference"
            print(
                f"[LTX] video attn1 Veda block-sparse active: {patched} blocks, "
                f"grid={tuple(grid)} (N={math.prod(grid)}), keep={keep_ratio:.0%}, backend={backend}",
                flush=True,
            )
        return module

    return ModuleOps(
        name="video_self_attention_veda_block_sparse",
        matcher=lambda module: isinstance(module, LTXModel),
        mutator=mutator,
    )
