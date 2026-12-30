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
from inference.model.teacache import TeaCache, _offload_cache
from inference.model.w8a8_dense import dense_forward
from inference.model.w8a8_moe import Weight, stage_head, w8a8_ffn, w8a8_ffn_quantized
from inference.model.w4a8_convrot import W4A8MoEPool, rotate_convrot256, unpack_to_int8_kn, w4a8_dense_forward
from inference.model.moe_route import dispatch, dispatch_quant, combine, group_slices

_DEFAULT_FLASH_ATTN = flash_attn_func
from inference.model.expert_pool import ExpertPool
from inference.model import ascend_fusions as af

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
        self.perm = perm.to(modality.device)
        self.inv_perm = torch.argsort(perm).to(modality.device)
        self.sizes = torch.bincount(tags, minlength=NUM_MODALITY).tolist()
        self.valid = valid
        self.token_chunk = af.token_chunk(len(modality))
        # Ordinary text-to-video inputs are already [video, audio, text].
        # Use cheap contiguous slices for them, retaining the full permutation
        # for references interleaved with the target modalities.
        self.identity_perm = bool(self.token_chunk) and torch.equal(perm, torch.arange(len(tags), device="cpu"))
        self.reuse_streams = False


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
        if hasattr(self, "w4a8_weight"):
            return w4a8_dense_forward(self, x, sizes)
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

    def _project_chunks(self, x, rope, ctx):
        # Normalize and rotate in FP32 inside each chunk. Only BF16 Q/K/V
        # survive into attention. Restore original positions before communication.
        rows, H, G, D = len(x), self.num_heads_q, self.num_heads_kv, self.head_dim
        q = x.new_empty((rows, H, D), dtype=torch.bfloat16)
        k = x.new_empty((rows, G, D), dtype=torch.bfloat16)
        v = torch.empty_like(k)
        g = x.new_empty((rows, H), dtype=torch.float32)
        for part, sizes in af.token_slices(ctx.sizes, ctx.token_chunk):
            y = self.pre_norm(x[part], sizes)
            g[part] = self.linear_g(y.float(), sizes)
            a, b, c = self.linear_qkv(y, sizes).split([self.q_size, self.kv_size, self.kv_size], dim=1)
            pos = part if ctx.identity_perm else ctx.perm[part]
            phase = af.rope_rows(rope, pos)
            q[pos] = apply_rope(self.q_norm(a.reshape(-1, H, D), sizes), phase)
            k[pos] = apply_rope(self.k_norm(b.reshape(-1, G, D), sizes), phase)
            v[pos] = c.reshape(-1, G, D)
        return q, k, v, g

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        rows, H, G, D = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        chunk = getattr(ctx, "token_chunk", 0)
        if chunk:
            q, k, v, g = self._project_chunks(x, rope, ctx)
        else:
            x = self.pre_norm(x, ctx.sizes)
            q, k, v = self.linear_qkv(x, ctx.sizes).split([self.q_size, self.kv_size, self.kv_size], dim=1)
        # LightX2V's Ascend path normalizes FP32 Q/K before the half rotation.
        # Undo modality grouping first so rotation tables always follow sequence order.
        if parallel.attention_sp(ctx.stage) == "kv":
            # Launch KV All-Gather early and hide it behind Q-Norm, Q-RoPE, and output-gate projection.
            if not chunk:
                k = apply_rope(self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm], rope)
                v = v.reshape(rows, G, D)[ctx.inv_perm]
            use_async = (
                k.device.type == "npu"
                and parallel.overlap_enabled()
                and parallel.world_size() > 1
            )
            if chunk:
                k, v = parallel.gather_kv_async(k, v)() if use_async else parallel.gather_kv(k, v)
            elif use_async:
                finish_kv = parallel.gather_kv_async(k, v)
                g = self.linear_g(x.float(), ctx.sizes)
                q = apply_rope(self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
                k, v = finish_kv()
            else:
                g = self.linear_g(x.float(), ctx.sizes)
                q = apply_rope(self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
                k, v = parallel.gather_kv(k, v)
            out = attention_with_sinks(q, k, v, self.sinks, ctx.valid, q_start=parallel.rank() * rows)
        else:
            if not chunk:
                g = self.linear_g(x.float(), ctx.sizes)
                q = apply_rope(self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
                k = apply_rope(self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm], rope)
                v = v.reshape(rows, G, D)[ctx.inv_perm]
            if parallel.overlap_enabled():
                q, k, v = parallel.qkv_to_head(q, k, v)
            else:
                q, k, v = parallel.seq_to_head(q), parallel.seq_to_head(k), parallel.seq_to_head(v)
            sinks = self.sinks.chunk(parallel.world_size(), dim=-1)[parallel.rank()]
            if ctx.stage == "full":
                out = attention_with_sinks(q, k, v, sinks, ctx.valid)
            else:
                out = sparse_attention(q, k, v, sinks, ctx.valid, ctx.grid, ctx.stage, ctx.plan)
            out = parallel.head_to_seq(out)

        del q, k, v
        gate = torch.sigmoid(g).view(rows, H)
        if chunk:
            projected = torch.empty_like(x)
            for part, sizes in af.token_slices(ctx.sizes, chunk):
                pos = part if ctx.identity_perm else ctx.perm[part]
                gated = out[pos].float().mul_(gate[part, :, None]).flatten(1).bfloat16()
                projected[part] = self.linear_proj(gated, sizes)
            return projected
        out = (out[ctx.perm].float() * gate.float()[..., None]).flatten(1).bfloat16()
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
        if getattr(ctx, "token_chunk", 0):
            result = torch.empty_like(x)
            for part, sizes in af.token_slices(ctx.sizes, ctx.token_chunk):
                rows = self.pre_norm(x[part], sizes)
                result[part] = self.down_proj(af.swiglu7_bf16(self.gate_up_proj(rows, sizes)), sizes)
            return result
        x = self.pre_norm(x, ctx.sizes)
        return self.down_proj(af.swiglu7_bf16(self.gate_up_proj(x, ctx.sizes)), ctx.sizes)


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
        self.grouped = os.getenv("MAGI2_ASCEND_GMM", "1") == "1"

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [S, lH, d] -> per local head the top-k (probs, expert ids), each [lH, S, top_k]."""
        chunk = af.token_chunk(len(x) // parallel.world_size())
        if chunk:
            parts = [self._route_rows(rows) for rows in x.split(chunk)]
            return torch.cat([p for p, _ in parts], 1), torch.cat([i for _, i in parts], 1)
        return self._route_rows(x)

    def _route_rows(self, x):
        lH, E = self.local_heads, self.num_experts
        rows = slice(self.head_start * E, (self.head_start + lH) * E)
        gate = self.router.weight[rows].view(lH, E, self.d_head).float()
        scores = torch.sigmoid(torch.bmm(x.transpose(0, 1).float(), gate.transpose(1, 2)))
        biased = scores + self.router.expert_bias[rows].view(lH, 1, E)
        ids = biased.topk(self.top_k, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    def _grouped_ffn(self, inputs, counts, gate_up, down):
        if self.grouped and inputs.device.type == "npu":
            import torch_npu

            limit = max(1, int(os.getenv("MAGI2_GMM_MAX_GROUPS", "256")))
            if counts.numel() > limit:
                outputs = torch.empty_like(inputs)
                for group, rows in group_slices(counts, inputs.size(0), limit=limit):
                    outputs[rows] = self._grouped_ffn(inputs[rows], counts[group], gate_up[group], down[group])
                return outputs

            # One contiguous set of rows per expert. Zero-sized groups keep their slot.
            ends = counts.cumsum(0).to(inputs.device)

            def gmm(rows, weight):
                return torch_npu.npu_grouped_matmul(
                    [rows], [weight.transpose(1, 2)], group_list=ends, split_item=3, group_type=0
                )[0]

            hidden = af.swiglu7_bf16(gmm(inputs, gate_up))
            return gmm(hidden, down)

        # Portable fallback, also useful for checking the fused path.
        outputs = torch.empty_like(inputs)
        start = 0
        for e, n in enumerate(counts.tolist()):
            if n:
                rows = inputs[start : start + n]
                hidden = swiglu7(F.linear(rows, gate_up[e])).to(inputs.dtype)
                outputs[start : start + n] = F.linear(hidden, down[e])
                start += n
        return outputs

    def _run_head(self, x, probs, ids, h, pool=None):
        # One head at a time (1.5 GiB BF16 / 0.75 GiB W8A8 / 0.424 GiB packed W4A8).
        span = slice(h * self.num_experts, (h + 1) * self.num_experts)
        is_w4a8 = getattr(self, "_is_w4a8", False)
        quantized = is_w4a8 or (hasattr(self, "W_gate_up") and self.W_gate_up.dtype == torch.int8)
        if is_w4a8:
            if pool is not None:
                gate_up, down = pool.take(self, h)
            else:
                gu_all, dn_all = self.W_gate_up_w4a8, self.W_down_w4a8
                gate_up = Weight(
                    unpack_to_int8_kn(
                        gu_all.q[span].to(x.device), gu_all.s_rel[span].to(x.device),
                        gu_all.codebook.to(x.device), gu_all.pair_lut.to(x.device),
                    ),
                    gu_all.s_channel[span].to(x.device),
                )
                down = Weight(
                    unpack_to_int8_kn(
                        dn_all.q[span].to(x.device), dn_all.s_rel[span].to(x.device),
                        dn_all.codebook.to(x.device), dn_all.pair_lut.to(x.device),
                    ),
                    dn_all.s_channel[span].to(x.device),
                )
        elif quantized:
            gate_up, down = stage_head(self, span, x.device) if pool is None else pool.take(self, h)
        else:
            gate_up = self.W_gate_up[span].to(x.device)
            down = self.W_down[span].to(x.device)
        out = torch.empty_like(x)
        observe = getattr(self, "_calibrate_w8a8", None)
        fused_quant = (
            quantized
            and observe is None
            and x.device.type == "npu"
            and os.getenv("MAGI2_MOE_FUSED_QUANT", "1") == "1"
            and os.getenv("MAGI2_MOE_ROUTE", "auto") in ("auto", "init")
        )
        pre_down = rotate_convrot256 if is_w4a8 else None
        if self.chunk > 0:
            step_chunk = self.chunk
        else:
            n_tok = x.shape[0]
            n_chunks = max(1, (n_tok + 24575) // 24576)
            step_chunk = (n_tok + n_chunks - 1) // n_chunks
        for start in range(0, x.shape[0], max(1, step_chunk)):
            part = slice(start, start + step_chunk)
            x_part = rotate_convrot256(x[part]) if is_w4a8 else x[part]
            if fused_quant:
                q_inputs, sx_inputs, counts, inverse = dispatch_quant(x_part, ids[part], self.num_experts)
                results = w8a8_ffn_quantized(
                    q_inputs,
                    sx_inputs,
                    counts,
                    gate_up,
                    down,
                    af.swiglu7_bf16,
                    grouped=self.grouped,
                    out_dtype=x.dtype,
                    pre_down_transform=pre_down,
                )
            else:
                inputs, counts, inverse = dispatch(x_part, ids[part], self.num_experts)
                if quantized:
                    if observe is not None:
                        if is_w4a8:
                            raise ValueError("W8A8 calibration requires the original MAGI weights")
                        pre_down = observe(self, h, start, inputs, counts, inverse)
                    results = w8a8_ffn(
                        inputs, counts, gate_up, down, af.swiglu7_bf16,
                        grouped=self.grouped, pre_down_transform=pre_down,
                    )
                else:
                    results = self._grouped_ffn(inputs, counts, gate_up, down)
            out[part] = combine(results, probs[part], inverse)
        if pool is not None and quantized:
            pool.release(self, h)
        return out

    def _experts(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor, pool=None) -> torch.Tensor:
        if x.device.type == "npu" and os.getenv("MAGI2_MOE_ROUTE", "auto") == "cpu":
            ids = ids.cpu().long()
        heads = []
        for h in range(self.local_heads):
            if self.head_start + h >= self.num_heads:
                heads.append(torch.zeros_like(x[:, h]))
            else:
                heads.append(self._run_head(x[:, h].contiguous(), probs[h], ids[h], h, pool))
        return torch.stack(heads, dim=1)

    def _split_heads(self, x):
        s = x.shape[0]
        heads = x.view(s, self.num_heads, self.d_head)
        if self.padded_heads > self.num_heads:
            heads = torch.cat([heads, heads.new_zeros(s, self.padded_heads - self.num_heads, self.d_head)], dim=1)
        return heads

    def forward(self, x: torch.Tensor, pool=None) -> torch.Tensor:
        heads = parallel.seq_to_head(self._split_heads(x))
        out = self._experts(heads, *self._route(heads), pool=pool)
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
        # The INT4 expert path keeps the dense projections in W8A8. All three
        # projections consume the same normalized rows, including during EP overlap.
        use_shared_q = (
            os.environ.get("MAGI2_QUANT") == "int4"
            and x.shape[0] > 0
            and hasattr(self.split_linear, "output_scale")
            and hasattr(self.shared_gate_up_proj, "output_scale")
            and hasattr(self.modality_gate_up_proj, "output_scale")
        )
        if use_shared_q:
            from .w8a8_dense import dense_forward_quantized
            from .w8a8_moe import quantize_rows

            qx, sx = quantize_rows(x)

        def project(layer, sizes=None):
            if use_shared_q:
                return dense_forward_quantized(layer, qx, sx, sizes, out_dtype=x.dtype)
            return layer(x) if sizes is None else layer(x, sizes)

        split = project(self.split_linear)
        if parallel.overlap_enabled() and parallel.world_size() > 1:
            # Overlap the two EP exchanges with independent shared FFNs.
            receive_heads = parallel.seq_to_head_async(moe._split_heads(split))
            del split
            shared = self.shared_down_proj(af.swiglu7_bf16(project(self.shared_gate_up_proj)))
            heads = receive_heads()
            del receive_heads
            routed = moe._experts(heads, *moe._route(heads), pool=pool)
            del heads
            receive_rows = parallel.head_to_seq_async(routed)
            del routed
            specific = af.swiglu7_bf16(project(self.modality_gate_up_proj, ctx.sizes))
            specific = self.modality_down_proj(specific, ctx.sizes)
            routed = self.merge_linear(receive_rows()[:, :moe.num_heads].reshape(x.size(0), -1))
            del receive_rows
        else:
            routed = self.merge_linear(moe(split, pool=pool))
            del split
            shared = self.shared_down_proj(af.swiglu7_bf16(project(self.shared_gate_up_proj)))
            specific = af.swiglu7_bf16(project(self.modality_gate_up_proj, ctx.sizes))
            specific = self.modality_down_proj(specific, ctx.sizes)
        if getattr(ctx, "token_chunk", 0) and not torch.is_grad_enabled():
            return routed.add_(shared.add_(specific))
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
        n = self.n
        chunk = getattr(ctx, "token_chunk", 0)
        if chunk:
            h = torch.cat([af.mhc_projection(s[p], self.proj, self.bias, sizes)
                           for p, sizes in af.token_slices(ctx.sizes, chunk)])
        else:
            h = af.mhc_projection(s, self.proj, self.bias, ctx.sizes)
        pre, post, res = h.split([n, n, n * n], dim=-1)
        m = af.sinkhorn(res.view(-1, n, n), self.SINKHORN_ITERS, self.EPS)
        if chunk:
            mixed = s.new_empty((len(s), s.shape[-1]))
            for p, _ in af.token_slices(ctx.sizes, chunk):
                mixed[p] = af.mhc_mix_pre(s[p], pre[p])
        else:
            mixed = af.mhc_mix_pre(s, pre)
        if af._active(s) and af._has_mhc_mix_post_ascendc():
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
        if getattr(ctx, "token_chunk", 0):
            # Only the stack's private, sorted copy is eligible for reuse.
            # The original embedding remains intact for TeaCache.
            if not getattr(ctx, "reuse_streams", False):
                s = s.clone()
            for connection, branch in ((self.mhc_attn, self.attention), (self.mhc_mlp, self.mlp)):
                h_post, h_res, inp = connection.pre(s, ctx)
                out = branch(inp, rope, ctx) if branch is self.attention else branch(inp, ctx)
                del inp
                for p, _ in af.token_slices(ctx.sizes, ctx.token_chunk):
                    s[p].copy_(HyperConnection.post(s[p], out[p], h_post[p], h_res[p]))
                del h_post, h_res, out
            return s.reshape(x.shape[0], -1)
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
                for part in rows.split(af.token_chunk(len(x)) or len(rows)):
                    out[part] = linear(x[part, : linear.in_features].float()).to(out.dtype)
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
            for part in rows.split(af.token_chunk(len(x)) or len(rows)):
                y = F.linear(rms_norm(x[part], None, [], 1e-6, torch.float32), linear.weight.float())
                out[part, : linear.out_features] = y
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
        # SP1 at 720p has a 5.29 GiB [115657,24576] embedding. For host
        # TeaCache the sorted stream can reuse it throughout the block stack.
        quant = os.getenv("MAGI2_QUANT") or getattr(self, "_loaded_layer_info", {}).get("quant_mode")
        long_stream = (
            quant in ("bf16", "w8a8") and len(hidden) > 65536
            and hidden.device.type == "npu" and parallel.world_size() == 1
        )
        consume = long_stream and ctx.identity_perm and _offload_cache(hidden)

        def reorder(rows, indices):
            if not ctx.token_chunk:
                return rows[indices]
            # 115k rows x 24,576 channels exceeds 2^31 elements. Keep
            # intermediates and the output of each gather below that size.
            result = torch.empty_like(rows)
            for dst, pos in zip(result.split(ctx.token_chunk), indices.split(ctx.token_chunk)):
                dst.copy_(rows[pos])
            return result

        def run_blocks(rows):
            if ctx.identity_perm:
                # Keep a device copy only when TeaCache has no host snapshot.
                if tea is not None and tea.enabled and not consume:
                    rows = rows.clone()
            else:
                rows = reorder(rows, ctx.perm)
            ctx.reuse_streams = True
            if self._expert_pool is None and rows.device.type == "npu":
                rr_pool = None
                if getattr(self, "_is_rust_rr", False) or getattr(self, "_is_rr_fp16_nz", False):
                    from ascend_rr.rust_pool import RedRomanFP16NZPool, RustRedRomanW4A16Pool
                    rr_pool = RustRedRomanW4A16Pool.for_model(self, rows.device) or RedRomanFP16NZPool.for_model(self, rows.device)
                self._expert_pool = (
                    rr_pool
                    or W4A8MoEPool.for_model(self, rows.device)
                    or ExpertPool.for_model(self, rows.device)
                )
            ctx.expert_pool = pool = self._expert_pool or None
            try:
                if pool:
                    pool.begin()
                # Bound outstanding block-sparse workspaces on long clips.
                pace = (
                    (os.environ.get("MAGI2_QUANT") == "int4" or long_stream)
                    and rows.device.type == "npu"
                    and valid > 65536
                    and ctx.stage == "block"
                    and not getattr(pool, "is_rust_engine", False)
                    and os.getenv("MAGI2_NO_PACE", "0") != "1"
                )
                for layer in self.block.layers:
                    rows = layer(rows, rope, ctx)
                    if pace:
                        torch.npu.synchronize()
            except BaseException:
                if pool:
                    pool.end(aborted=True)
                raise
            if pool:
                pool.end()
            return rows if ctx.identity_perm else reorder(rows, ctx.inv_perm)

        if tea is not None and tea.enabled:
            hidden = tea.apply(hidden, step=step, row_start=start, stage=ctx.stage, compute=run_blocks,
                               consume_input=consume)
        else:
            hidden = run_blocks(hidden)
        return parallel.gather_rows(self.post_adapter(hidden, modality))

    def reset_buffers(self) -> None:
        """Recompute the non-persistent buffers (after building on the meta device)."""
        self.pre_adapter.rope.reset_buffers()
