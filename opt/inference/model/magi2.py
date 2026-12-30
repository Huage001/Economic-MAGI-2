# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modified for hybrid attention, TeaCache and dynamic W8A8.
# Modified for Ascend: host-backed experts, bounded grouped GEMMs and Ascend attention.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""The MAGI-2 diffusion transformer.

One sequence of tokens (video, audio, text, references) runs through ``num_layers`` layers. Every layer keeps
``num_stream`` residual streams (manifold-constrained hyper-connections, mHC) and has

* attention: dense grouped-query attention over every valid token, with a sigmoid output gate and attention sinks;
* an MLP: a dense SwiGLU MLP in the first and last layers, a multi-head MoE in the others.

Layers listed in ``mm_layers`` keep one weight per modality (video, audio, text) for their norms and projections.

Every rank holds an even share of the rows. Full attention can gather only KV.
Ulysses and MoE instead gather every row for each rank's respective heads.
Parameter names follow the released checkpoints.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
import torch.nn.functional as F
from inference.ascend_attention import flash_attn_func, flash_attn_with_sink
from torch import nn

from inference.common.magi2_config import ModelConfig, MoEConfig
from inference.infra import parallel
from inference.model.hybrid_attention import AttentionPlan, sparse_attention
from inference.model.teacache import TeaCache
from inference.model.w8a8_dense import dense_forward, dense_forward_q, quantize_rows
from inference.model.mxfp4_moe import mxfp4_run_chunk
from inference.model.moe_route import dispatch, dispatch_quant, combine, group_slices
from inference.model.w8a8_moe import stage_head, w8a8_ffn, w8a8_ffn_quantized
from inference.model.expert_pool import ExpertPool
from inference.model import ascend_fusions as af

_DEFAULT_FLASH_ATTN = flash_attn_func
VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class ForwardContext:
    """This rank's rows of one forward. Inside the layers the rows are sorted by modality (video, audio, text), so a
    per-modality weight applies to a contiguous slice; ``sizes`` are the slice lengths. The first ``valid`` rows of
    the whole sequence are tokens, the rest padding."""

    def __init__(self, modality: torch.Tensor, valid: int, *, grid=None, step=0, plan=None) -> None:
        self.plan = plan or AttentionPlan()
        self.grid = grid
        vtok = math.prod(grid) if grid is not None else None
        self.stage = self.plan.stage(step, vtok)
        if self.stage != "full" and grid is None:
            raise ValueError("Hybrid attention requires the target video grid")
        # Small integer metadata. Avoid device-side stable sort and dynamic bincount.
        tags = modality.cpu().long()
        perm = torch.argsort(tags, stable=True)
        self.is_identity = bool(torch.equal(perm, torch.arange(len(tags), dtype=perm.dtype)))
        self.perm = perm.to(modality.device)
        self.inv_perm = torch.argsort(perm).to(modality.device)
        self.sizes = torch.bincount(tags, minlength=NUM_MODALITY).tolist()
        self.valid = valid


def rms_norm(
    x: torch.Tensor, weight: Optional[torch.Tensor], sizes: list[int], eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """RMSNorm over the last dim, unscaled if ``weight`` is None; a weight of several modalities [E * dim] applies to
    the modality-sorted rows of ``x`` by ``sizes``."""
    return af.rms_norm(x, weight, sizes, eps, out_dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, num_modality: int = 1, out_dtype: Optional[torch.dtype] = None, eps: float = 1e-6):
        super().__init__()
        self.num_modality, self.out_dtype, self.eps = num_modality, out_dtype, eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        return rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


class GroupedLinear(nn.Module):
    """A bias-free linear with one weight per modality ([E * out, in]) over modality-sorted rows."""

    def __init__(self, in_features: int, out_features: int, num_modality: int = 1, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.in_features, self.out_features, self.num_modality = in_features, out_features, num_modality
        self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features, dtype=dtype))

    def forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        if hasattr(self, "output_scale"):
            return dense_forward(self, x, sizes)
        if self.num_modality == 1:
            return F.linear(x, self.weight)
        weight = self.weight.view(self.num_modality, self.out_features, self.in_features)
        out = x.new_empty(x.shape[0], self.out_features)
        for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
            if rows.shape[0]:
                torch.mm(rows, weight[i].t(), out=out_rows)
        return out


def swiglu7_pair(gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU, in fp32."""
    return af.swiglu7_pair(gate, linear)


def swiglu7(x: torch.Tensor) -> torch.Tensor:
    """:func:`swiglu7_pair` of [gate | linear] features."""
    return af.swiglu7(x)


def apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``rope.shape[-1]`` features of ``x`` [rows, heads, head_dim] by each row's [sin | cos]."""
    return af.apply_rope(x, rope)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def attention_with_sinks(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int, *, q_start: int = 0
) -> torch.Tensor:
    """Local queries starting at global row q_start attend to all valid global keys.
    q [S, H, D], k / v [N, G, D]
    bf16 (G divides H: grouped-query attention), sinks [H] fp32 logits that join every row's softmax but carry no
    value. Padding rows output zeros.

    A sink only rescales a row's output: by softmax mass ``exp(lse) / (exp(lse) + exp(sink))``, i.e.
    ``sigmoid(lse - sink)``, from the log-sum-exp FlashAttention returns."""
    S, H, D = q.shape
    q_valid = min(S, max(0, valid - q_start))
    if not q_valid:
        return torch.zeros_like(q)
    if (
        q.device.type == "npu"
        and flash_attn_func is _DEFAULT_FLASH_ATTN
        and os.getenv("MAGI2_NATIVE_SINK", "1") == "1"
    ):
        out = flash_attn_with_sink(
            q[None, :q_valid], k[None, :valid], v[None, :valid], sinks, softmax_scale=D**-0.5
        )[0]
        if q_valid == S:
            return out
        return torch.cat([out, out.new_zeros(S - q_valid, H, D, dtype=q.dtype)])
    out, lse, _ = flash_attn_func(
        q[None, :q_valid], k[None, :valid], v[None, :valid], softmax_scale=D**-0.5, return_attn_probs=True
    )
    weight = torch.sigmoid(lse[0].T - sinks.float())
    out = out[0].float() * weight[..., None]
    if q_valid == S:
        return out.to(q.dtype)
    return torch.cat([out.to(q.dtype), out.new_zeros(S - q_valid, H, D, dtype=q.dtype)])


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, num_modality: int) -> None:
        super().__init__()
        hidden, D = config.hidden_size, config.head_dim
        self.num_heads_q, self.num_heads_kv, self.head_dim = config.num_heads_q, config.num_heads_kv, D
        self.q_size, self.kv_size = self.num_heads_q * D, self.num_heads_kv * D
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = GroupedLinear(hidden, self.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, self.q_size + 2 * self.kv_size, num_modality)
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_modality)
        self.sinks = nn.Parameter(torch.empty(self.num_heads_q, dtype=torch.float32))
        self.q_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)

    def _q_norm_rope(self, q_flat: torch.Tensor, rope, ctx: ForwardContext) -> torch.Tensor:
        rows, H, D = q_flat.shape[0], self.num_heads_q, self.head_dim
        q3 = q_flat.reshape(rows, H, D)
        if ctx.is_identity and q3.device.type == "npu" and rows > 16384:
            # Chunk FP32 Q-Norm + RoPE into <=16384-row tiles: bit-exact FP32, avoids 8x npu_rms_norm tiling cliff and saves 1.4 GiB peak HBM at 720p.
            q_out = torch.empty((rows, H, D), device=q3.device, dtype=q3.dtype)
            chunk = 16384
            # Precompute modality slice lengths per chunk
            cum = [0]
            for sz in ctx.sizes:
                cum.append(cum[-1] + sz)
            for s0 in range(0, rows, chunk):
                s1 = min(rows, s0 + chunk)
                sub_sizes = [max(0, min(s1, cum[i + 1]) - max(s0, cum[i])) for i in range(len(ctx.sizes))]
                qn = self.q_norm(q3[s0:s1], sub_sizes)
                q_out[s0:s1] = apply_rope(qn, af.slice_rope(rope, s0, s1))
            return q_out
        qn = self.q_norm(q3, ctx.sizes)
        if not ctx.is_identity:
            qn = qn[ctx.inv_perm]
        return apply_rope(qn, rope)

    def _gate_proj(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        if x.device.type == "npu" and x.dtype == torch.bfloat16 and os.getenv("MAGI2_FAST_ATTN_GATE", "1") == "1":
            w_bf = getattr(self, "_linear_g_bf16", None)
            if w_bf is None or w_bf.device != x.device:
                w_bf = self.linear_g.weight.to(torch.bfloat16).contiguous()
                self._linear_g_bf16 = w_bf
            if self.linear_g.num_modality == 1:
                return F.linear(x, w_bf).float()
            weight = w_bf.view(self.linear_g.num_modality, self.linear_g.out_features, self.linear_g.in_features)
            out = x.new_empty(x.shape[0], self.linear_g.out_features)
            for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
                if rows.shape[0]:
                    torch.mm(rows, weight[i].t(), out=out_rows)
            return out.float()
        return self.linear_g(x.float(), sizes)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        rows, H, G, D = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        x = self.pre_norm(x, ctx.sizes)
        q, k, v = self.linear_qkv(x, ctx.sizes).split([self.q_size, self.kv_size, self.kv_size], dim=1)
        # LightX2V's Ascend path normalizes FP32 Q/K before the half rotation.
        # Undo modality grouping first so rotation tables always follow sequence order.
        kn = self.k_norm(k.reshape(rows, G, D), ctx.sizes)
        k = apply_rope(kn if ctx.is_identity else kn[ctx.inv_perm], rope)
        v = v.reshape(rows, G, D) if ctx.is_identity else v.reshape(rows, G, D)[ctx.inv_perm]
        if parallel.attention_sp(ctx.stage) == "kv":
            # Launch KV All-Gather early and hide it behind Q-Norm, Q-RoPE, and output-gate projection.
            use_async = (
                k.device.type == "npu"
                and parallel.overlap_enabled()
                and parallel.world_size() > 1
            )
            if use_async:
                finish_kv = parallel.gather_kv_async(k, v)
                g = self._gate_proj(x, ctx.sizes)
                q = self._q_norm_rope(q, rope, ctx)
                k, v = finish_kv()
            else:
                g = self._gate_proj(x, ctx.sizes)
                q = self._q_norm_rope(q, rope, ctx)
                k, v = parallel.gather_kv(k, v)
            out = attention_with_sinks(q, k, v, self.sinks, ctx.valid, q_start=parallel.rank() * rows)
        else:
            q = self._q_norm_rope(q, rope, ctx)
            if parallel.overlap_enabled() and parallel.world_size() > 1 and q.device.type == "npu":
                finish_qkv = parallel.qkv_to_head_async(q, k, v)
                g = self._gate_proj(x, ctx.sizes)
                q, k, v = finish_qkv()
            elif parallel.overlap_enabled():
                g = self._gate_proj(x, ctx.sizes)
                q, k, v = parallel.qkv_to_head(q, k, v)
            else:
                g = self._gate_proj(x, ctx.sizes)
                q, k, v = parallel.seq_to_head(q), parallel.seq_to_head(k), parallel.seq_to_head(v)
            sinks = self.sinks.chunk(parallel.world_size(), dim=-1)[parallel.rank()]
            if ctx.stage == "full":
                out = attention_with_sinks(q, k, v, sinks, ctx.valid)
            else:
                out = sparse_attention(q, k, v, sinks, ctx.valid, ctx.grid, ctx.stage, ctx.plan)
            out = parallel.head_to_seq(out)

        gate = torch.sigmoid(g).view(rows, H)
        out_p = out if ctx.is_identity else out[ctx.perm]
        if out_p.device.type == "npu" and out_p.dtype == torch.bfloat16 and os.getenv("MAGI2_FAST_ATTN_GATE", "1") == "1":
            out = (out_p * gate.to(torch.bfloat16)[..., None]).flatten(1)
        else:
            out = (out_p.float() * gate.float()[..., None]).flatten(1).bfloat16()
        return self.linear_proj(out, ctx.sizes)


# ---------------------------------------------------------------------------
# MLPs
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.gate_up_proj = GroupedLinear(hidden, 2 * intermediate, num_modality)
        self.down_proj = GroupedLinear(intermediate, hidden, num_modality)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        x = self.pre_norm(x, ctx.sizes)
        return self.down_proj(af.swiglu7_bf16(self.gate_up_proj(x, ctx.sizes)), ctx.sizes)


def _grouped_bf16_ffn(inputs, counts, gate_up, down):
    import torch_npu

    limit = max(1, int(os.getenv("MAGI2_GMM_MAX_GROUPS", "256")))
    if counts.numel() > limit:
        outputs = torch.empty_like(inputs)
        for experts, rows in group_slices(counts, inputs.size(0), limit=limit):
            outputs[rows] = _grouped_bf16_ffn(inputs[rows], counts[experts], gate_up[experts], down[experts])
        return outputs

    # Cumulative ends retain a slot for each empty expert.
    ends = counts.cumsum(0).to(inputs.device)

    def project(rows, weights):
        return torch_npu.npu_grouped_matmul(
            [rows], [weights.transpose(1, 2)], group_list=ends, split_item=3, group_type=0
        )[0]

    hidden = af.swiglu7_bf16(project(inputs, gate_up))
    return project(hidden, down)


def _bf16_ffn(inputs, counts, gate_up, down, *, grouped):
    """Run the unquantized expert projections on expert-sorted rows."""
    if grouped and inputs.device.type == "npu" and inputs.numel():
        return _grouped_bf16_ffn(inputs, counts, gate_up, down)
    outputs = torch.empty_like(inputs)
    start = 0
    for expert, size in enumerate(counts.tolist()):
        if size:
            rows = slice(start, start + size)
            hidden = af.swiglu7_bf16(F.linear(inputs[rows], gate_up[expert]))
            outputs[rows] = F.linear(hidden, down[expert])
            start += size
    return outputs


class MultiHeadMoE(nn.Module):
    """Routed experts: the input [rows, hidden] is split into ``num_heads`` heads of ``d_head`` features; each head
    picks ``top_k`` of its own ``num_experts`` experts by a sigmoid router (an expert bias steers the choice, not the
    weights) and sums their SwiGLU outputs.

    Expert parallel: the heads, padded with zero heads to a multiple of the world size, are split over the ranks; the
    router holds every head, the expert weights only this rank's heads."""

    def __init__(self, hidden: int, config: MoEConfig) -> None:
        super().__init__()
        ws, r = parallel.world_size(), parallel.rank()
        if hidden % config.num_heads:
            raise ValueError(f"MoE hidden {hidden} does not split into {config.num_heads} heads")
        self.num_heads, self.num_experts, self.top_k = config.num_heads, config.num_experts, config.top_k
        self.route_scale = config.route_scale
        self.d_head, self.d_expert = hidden // config.num_heads, config.expert_intermediate_size
        self.padded_heads = math.ceil(self.num_heads / ws) * ws
        self.local_heads = self.padded_heads // ws
        self.head_start = r * self.local_heads

        E, lE, d, f = self.num_experts, self.local_heads * self.num_experts, self.d_head, self.d_expert
        self.router = nn.Module()
        self.router.weight = nn.Parameter(torch.empty(self.padded_heads * E, d, dtype=torch.float32))
        self.router.register_buffer("expert_bias", torch.zeros(self.padded_heads * E, dtype=torch.float32))
        # Per expert: gate rows, then up rows.
        self.W_gate_up = nn.Parameter(torch.empty(lE, 2 * f, d, dtype=torch.bfloat16))
        self.W_down = nn.Parameter(torch.empty(lE, d, f, dtype=torch.bfloat16))
        self._chunk_env = os.getenv("MAGI2_MOE_CHUNK", "auto").strip().lower()
        self.chunk = 0 if self._chunk_env == "auto" else max(1, int(self._chunk_env))

    def _route(self, x: torch.Tensor, x_h: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """x [S, lH, d] -> per local head the top-k (probs, expert ids), each [lH, S, top_k]."""
        lH, E = self.local_heads, self.num_experts
        rows = slice(self.head_start * E, (self.head_start + lH) * E)
        gate_t = getattr(self, "_router_gate_t", None)
        if gate_t is None or gate_t.device != x.device:
            gate_t = self.router.weight[rows].view(lH, E, self.d_head).float().transpose(1, 2).contiguous()
            self._router_gate_t = gate_t
        # Original-weight inference keeps the router projection and scores in FP32.
        if (x.device.type == "npu" and x.dtype == torch.bfloat16
                and os.getenv("MAGI2_QUANT", "").strip().lower() != "bf16"
                and os.getenv("MAGI2_FAST_ROUTE", "1") == "1"):
            gate_bf = getattr(self, "_router_gate_bf16_t", None)
            if gate_bf is None or gate_bf.device != x.device:
                gate_bf = gate_t.to(torch.bfloat16).contiguous()
                self._router_gate_bf16_t = gate_bf
            xb = x_h if x_h is not None else x.transpose(0, 1).contiguous()
            scores = torch.sigmoid(torch.bmm(xb, gate_bf).float())
        else:
            # Make [lH, S, d] contiguous in BF16 BEFORE casting to FP32 (6.3x faster, bit-exact FP32!).
            xf = (x_h if x_h is not None else x.transpose(0, 1).contiguous()).float()
            scores = torch.sigmoid(torch.bmm(xf, gate_t))
        biased = scores + self.router.expert_bias[rows].view(lH, 1, E)
        ids = biased.topk(self.top_k, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    def _run_head(self, x, probs, ids, h):
        # A parked head stays on the host. Stage it once for all token chunks.
        bank = (*self._mx_gu[h], *self._mx_dn[h])
        if bank[0].device != x.device:
            bank = tuple(t.to(x.device, non_blocking=True) if t is not None else None for t in bank)
        gu_qw, gu_sw, gu_inv, dn_qw, dn_sw, _ = bank
        out = torch.empty_like(x)
        n_tok = x.shape[0]
        step_chunk = self.chunk or n_tok
        if not self.chunk and n_tok > 60000:
            n_chunks = math.ceil(n_tok / 40960)
            step_chunk = math.ceil(n_tok / n_chunks)
        for start in range(0, n_tok, max(1, step_chunk)):
            part = slice(start, start + step_chunk)
            out[part] = mxfp4_run_chunk(
                x[part], probs[part], ids[part], self.num_experts,
                gu_qw, gu_sw, gu_inv, dn_qw, dn_sw,
            )
        return out

    def _run_base_head(self, x, probs, ids, h, pool):
        span = slice(h * self.num_experts, (h + 1) * self.num_experts)
        quantized = self.W_gate_up.dtype == torch.int8
        if quantized:
            gate_up, down = pool.take(self, h) if pool else stage_head(self, span, x.device)
        else:
            # Stage one BF16 head once for all token chunks. No INT8 scales or prefetch.
            gate_up = self.W_gate_up[span].to(x.device)
            down = self.W_down[span].to(x.device)
        out = torch.empty_like(x)
        fused = (
            quantized
            and x.device.type == "npu"
            and os.getenv("MAGI2_MOE_FUSED_QUANT", "1") == "1"
            and os.getenv("MAGI2_MOE_ROUTE", "auto") in ("auto", "init")
        )
        grouped = os.getenv("MAGI2_ASCEND_GMM", "1") == "1"
        n_tok = x.shape[0]
        chunk = self.chunk or n_tok
        if not self.chunk:
            if not quantized:
                chunk = min(n_tok, 24576)
            elif n_tok > 60000:
                chunk = math.ceil(n_tok / math.ceil(n_tok / 40960))
        for start in range(0, n_tok, max(1, chunk)):
            part = slice(start, start + chunk)
            if fused:
                q, scales, counts, inverse = dispatch_quant(x[part], ids[part], self.num_experts)
                routed = w8a8_ffn_quantized(
                    q, scales, counts, gate_up, down, af.swiglu7_bf16, grouped=grouped, out_dtype=x.dtype,
                )
            else:
                inputs, counts, inverse = dispatch(x[part], ids[part], self.num_experts)
                if quantized:
                    routed = w8a8_ffn(inputs, counts, gate_up, down, af.swiglu7_bf16, grouped=grouped)
                else:
                    routed = _bf16_ffn(inputs, counts, gate_up, down, grouped=grouped)
            out[part] = combine(routed, probs[part], inverse)
        if quantized and pool:
            pool.release(self, h)
        return out

    def _experts(self, heads: torch.Tensor, pool=None) -> torch.Tensor:
        rust_pool = getattr(self, "_rust_mxfp4_pool", None)
        if rust_pool is not None:
            heads_h = heads.transpose(0, 1).contiguous()
            probs, ids = self._route(heads, x_h=heads_h)
            return rust_pool.exec_layer_h(self._layer_idx, heads_h, probs, ids)
        probs, ids = self._route(heads)
        if not getattr(self, "_is_mxfp4", False):
            # Keep streamed heads in prefetch queue order while resident heads compute first.
            order = list(range(self.local_heads))
            if pool:
                order.sort(key=lambda h: not pool.is_resident(self, h))
            if heads.device.type == "npu" and os.getenv("MAGI2_MOE_ROUTE") == "cpu":
                ids = ids.cpu().long()
            result = [None] * self.local_heads
            for h in order:
                result[h] = self._run_base_head(heads[:, h].contiguous(), probs[h], ids[h], h, pool)
            return torch.stack(result, dim=1)
        return torch.stack([
            self._run_head(heads[:, h].contiguous(), probs[h], ids[h], h)
            for h in range(self.local_heads)
        ], dim=1)

    def _split_heads(self, x):
        s = x.shape[0]
        heads = x.view(s, self.num_heads, self.d_head)
        if self.padded_heads > self.num_heads:
            heads = torch.cat([heads, heads.new_zeros(s, self.padded_heads - self.num_heads, self.d_head)], dim=1)
        return heads

    def forward(self, x: torch.Tensor, pool=None) -> torch.Tensor:
        heads = parallel.seq_to_head(self._split_heads(x))
        out = self._experts(heads, pool)
        return parallel.head_to_seq(out)[:, : self.num_heads].reshape(x.size(0), -1)


class MoELayer(nn.Module):
    """Routed experts (between ``split_linear`` and ``merge_linear``) plus a shared expert and a per-modality shared
    expert."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden, moe = config.hidden_size, config.moe_config
        mid = moe.split_merge_intermediate_size or hidden
        self.pre_norm = RMSNorm(hidden, NUM_MODALITY)
        self.split_linear = GroupedLinear(hidden, mid)
        self.merge_linear = GroupedLinear(mid, hidden)
        self.moe_mlp = MultiHeadMoE(mid, moe)
        shared, specific = moe.shared_expert_intermediate_size, moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, NUM_MODALITY)
        self.modality_down_proj = GroupedLinear(specific, hidden, NUM_MODALITY)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        x = self.pre_norm(x, ctx.sizes)
        moe, pool = self.moe_mlp, getattr(ctx, "expert_pool", None)
        # Share one bit-exact dynamic INT8 quantization of x across split, shared_gate_up, and modality_gate_up.
        shared_q = (
            hasattr(self.split_linear, "output_scale")
            and hasattr(self.shared_gate_up_proj, "output_scale")
            and hasattr(self.modality_gate_up_proj, "output_scale")
        )
        if shared_q:
            qx, sx = quantize_rows(x)
            split = dense_forward_q(self.split_linear, qx, sx, None, out_dtype=x.dtype)
        else:
            split = self.split_linear(x)
        if parallel.overlap_enabled() and parallel.world_size() > 1:
            # Overlap the two EP exchanges with independent shared FFNs.
            receive_heads = parallel.seq_to_head_async(moe._split_heads(split))
            sh_gu = dense_forward_q(self.shared_gate_up_proj, qx, sx, None, out_dtype=x.dtype) if shared_q else self.shared_gate_up_proj(x)
            shared = self.shared_down_proj(af.swiglu7_bf16(sh_gu))
            heads = receive_heads()
            routed = moe._experts(heads, pool)
            receive_rows = parallel.head_to_seq_async(routed)
            sp_gu = dense_forward_q(self.modality_gate_up_proj, qx, sx, ctx.sizes, out_dtype=x.dtype) if shared_q else self.modality_gate_up_proj(x, ctx.sizes)
            specific = af.swiglu7_bf16(sp_gu)
            specific = self.modality_down_proj(specific, ctx.sizes)
            routed = self.merge_linear(receive_rows()[:, :moe.num_heads].reshape(x.size(0), -1))
        else:
            routed = self.merge_linear(moe(split, pool=pool))
            sh_gu = dense_forward_q(self.shared_gate_up_proj, qx, sx, None, out_dtype=x.dtype) if shared_q else self.shared_gate_up_proj(x)
            shared = self.shared_down_proj(af.swiglu7_bf16(sh_gu))
            sp_gu = dense_forward_q(self.modality_gate_up_proj, qx, sx, ctx.sizes, out_dtype=x.dtype) if shared_q else self.modality_gate_up_proj(x, ctx.sizes)
            specific = af.swiglu7_bf16(sp_gu)
            specific = self.modality_down_proj(specific, ctx.sizes)
        return routed + (shared + specific)


# ---------------------------------------------------------------------------
# Layer
# ---------------------------------------------------------------------------


class HyperConnection(nn.Module):
    """mHC around one branch: the ``n`` residual streams are mixed into the branch input (pre), and the branch output
    is spread back over them while the streams mix (post, res). One fp32 linear of the RMS-normalized streams gives
    the pre [n], post [n] and res [n * n] logits; res becomes a doubly stochastic mixing matrix by Sinkhorn."""

    SINKHORN_ITERS = 20
    EPS = 1e-12

    def __init__(self, n: int, c: int, num_modality: int) -> None:
        super().__init__()
        self.n = n
        self.proj = GroupedLinear(n * c, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(2 * n + n * n, dtype=torch.float32))

    def pre(self, s: torch.Tensor, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Streams s [T, n, c] -> (h_post [T, n], h_res [T, n, n], branch input [T, c]), all in s's dtype."""
        if af.has_npu_mhc_pre(s):
            mixed, h_post, h_res_raw = af.mhc_pre_fused(s, self.proj, self.bias, ctx.sizes)
            m = af.sinkhorn(h_res_raw, self.SINKHORN_ITERS, self.EPS)
            if af.has_npu_mhc_post(s) or af._has_mhc_mix_post_ascendc():
                return h_post, m, mixed
            return h_post.to(s.dtype), m.to(s.dtype), mixed
        n = self.n
        h = af.mhc_projection(s, self.proj, self.bias, ctx.sizes)
        pre, post, res = h.split([n, n, n * n], dim=-1)
        m = af.sinkhorn(res.view(-1, n, n), self.SINKHORN_ITERS, self.EPS)
        mixed = af.mhc_mix_pre(s, pre)
        if af._active(s) and (af.has_npu_mhc_post(s) or af._has_mhc_mix_post_ascendc()):
            return 2 * torch.sigmoid(post), m, mixed
        return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed

    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        return af.mhc_mix_post(s, out, h_post, h_res)


class TransformerLayer(nn.Module):
    """Attention and MLP, each wrapped by a :class:`HyperConnection`."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        num_modality = NUM_MODALITY if layer_idx in config.mm_layers else 1
        n, c = config.mhc_config.num_stream, config.hidden_size
        self.n = n
        self.attention = Attention(config, num_modality)
        if layer_idx in config.moe_config.moe_layers:
            self.mlp = MoELayer(config)
        else:
            self.mlp = MLP(c, config.intermediate_size, num_modality)
        self.mhc_attn = HyperConnection(n, c, num_modality)
        self.mhc_mlp = HyperConnection(n, c, num_modality)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        s = x.view(x.shape[0], self.n, -1)
        h_post, h_res, inp = self.mhc_attn.pre(s, ctx)
        s = HyperConnection.post(s, self.attention(inp, rope, ctx), h_post, h_res)
        h_post, h_res, inp = self.mhc_mlp.pre(s, ctx)
        s = HyperConnection.post(s, self.mlp(inp, ctx), h_post, h_res)
        return s.reshape(x.shape[0], -1)


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


def _freq_bands(num_bands: int) -> torch.Tensor:
    exponent = torch.arange(num_bands, dtype=torch.float32) / num_bands
    return 1.0 / (10000.0**exponent)


class FourierRope(nn.Module):
    """[sin | cos] RoPE features of every row's coordinates.

    3-axis coords [L, 9]: (t, h, w, T, H, W, ref_T, ref_H, ref_W); 4-axis (multimodal) coords [L, 10] put a text-order
    position first. h and w are centred on the grid and every axis is rescaled from the grid size (T, H, W) to the
    reference size; the text position is used raw."""

    def __init__(self, head_dim: int, multimodal: bool) -> None:
        super().__init__()
        self.head_dim, self.multimodal = head_dim, multimodal
        self.register_buffer("bands", _freq_bands(head_dim // 8), persistent=False)

    def reset_buffers(self) -> None:
        self.bands = _freq_bands(self.head_dim // 8).to(self.bands.device)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        first = 1 if self.multimodal else 0
        thw, sizes, refs = coords[:, first : first + 3], coords[:, first + 3 : first + 6], coords[:, first + 6 : first + 9]
        scales = (refs - 1) / (sizes - 1)
        scales = torch.where((refs == 1) & (sizes == 1), 1.0, scales)
        centers = (sizes - 1) / 2
        centers = torch.cat((torch.zeros_like(centers[:, :1]), centers[:, 1:]), dim=1)
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = torch.cat([coords[:, :1], pos], dim=-1)
        proj = pos.unsqueeze(-1) * self.bands
        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


class PreAdapter(nn.Module):
    """Embeds every row by its modality into the ``num_stream * hidden`` wide residual (fp32 projections)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.width = config.hidden_size * config.mhc_config.num_stream
        self.text_in_channels = config.text_in_channels
        self.video_embedder = nn.Linear(config.video_in_channels, self.width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.width, dtype=torch.float32)
        self.rope = FourierRope(config.hidden_size // config.num_heads_q, config.use_multimodal_rope)

    def forward(self, x: torch.Tensor, text: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        """x [L, C] latent rows, text [n, text_in_channels] the features of the n TEXT rows in row order."""
        out = torch.zeros(x.shape[0], self.width, dtype=torch.bfloat16, device=x.device)
        if text.shape[0]:
            out[modality == TEXT] = self.text_embedder(text.float()).to(out.dtype)
        for m, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
            rows = (modality == m).nonzero().flatten()
            if rows.numel():
                out[rows] = linear(x[rows, : linear.in_features].float()).to(out.dtype)
        return out


class PostAdapter(nn.Module):
    """RMS-normalized video and audio rows through their final linears; other rows output zeros."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.hidden_size * config.mhc_config.num_stream
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
        for m, linear in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
            rows = (modality == m).nonzero().flatten()
            if not rows.numel():
                continue
            y = F.linear(rms_norm(x[rows], None, [], 1e-6, torch.float32), linear.weight.float())
            out[rows, : linear.out_features] = y
        return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class _Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(config, i) for i in range(config.num_layers)])


class Magi2Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.num_heads_kv % parallel.world_size():
            raise ValueError(
                f"attention splits its {config.num_heads_kv} key / value heads over the ranks: run on a number of "
                f"GPUs that divides {config.num_heads_kv}, not {parallel.world_size()}"
            )
        self.config = config
        self.pre_adapter = PreAdapter(config)
        self.post_adapter = PostAdapter(config)
        self.block = _Block(config)
        self._expert_pool = None

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
        *,
        grid: tuple[int, int, int] | None = None,
        step: int = 0,
        plan: AttentionPlan | None = None,
        tea: TeaCache | None = None,
    ) -> torch.Tensor:
        """One denoising forward on the whole sequence (the same on every rank): x [L, 64] fp32 video / audio latent
        rows (zeros elsewhere), text [n, text_in_channels] the features of the n TEXT rows in row order (zeros for
        padding), coords [L, 9 or 10], modality [L], time_features [L, time_channel_dim] written over the first
        channels of the embedding; the first ``valid`` rows are tokens, the rest padding. Returns [L, 64] fp32 (video
        rows use the first ``video_in_channels``)."""
        start, end = parallel.row_range(x.shape[0])
        is_text = modality == TEXT
        text = text[int(is_text[:start].sum()) : int(is_text[:end].sum())]
        x, coords, modality, time_features = (t[start:end] for t in (x, coords, modality, time_features))
        rope = af.prepare_rope(self.pre_adapter.rope(coords))
        hidden = self.pre_adapter(x, text, modality)
        hidden[:, : time_features.shape[-1]] = time_features.to(hidden.dtype)

        ctx = ForwardContext(modality, valid, grid=grid, step=step, plan=plan)

        def run_blocks(rows):
            if not ctx.is_identity:
                rows = rows[ctx.perm]
            ctx.expert_pool = pool = self.init_expert_pool(rows.device)
            try:
                if pool:
                    pool.begin()
                for layer in self.block.layers:
                    rows = layer(rows, rope, ctx)
            except BaseException:
                if pool:
                    pool.end(aborted=True)
                raise
            if pool:
                pool.end()
            return rows if ctx.is_identity else rows[ctx.inv_perm]

        if tea is not None and tea.enabled:
            hidden = tea.apply(hidden, step=step, row_start=start, stage=ctx.stage, compute=run_blocks)
        else:
            hidden = run_blocks(hidden)
        return parallel.gather_rows(self.post_adapter(hidden, modality))

    def init_expert_pool(self, device):
        if self._expert_pool is None and device.type == "npu":
            self._expert_pool = ExpertPool.for_model(self, device)
        return self._expert_pool

    def reset_buffers(self) -> None:
        """Recompute the non-persistent buffers (after building on the meta device)."""
        self.pre_adapter.rope.reset_buffers()
