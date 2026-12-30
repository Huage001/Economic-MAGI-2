"""Ascend 950DT (A5) 16-bit (BF16) Spark-H3 (R=0, no reuse) and Block-Sparse Attention (Veda-like).

Ascend 950DT implementation:
  - Spark-H3 (steps 1..4): R=0 (zero cross-step route/reblock reuse; fresh 64-token Mahalanobis
    reblocking every call), exact branch via native CANN 9.2.1 `torch_npu.npu_block_sparse_attention`
    ([64, 64], BF16, native GQA, softmax_lse_flag=1, actual_seq_lengths_kv) + BF16 streaming proxy
    compensation (`fair/merge.py` Triton `_bias` + `_stream`, generalized to arbitrary video tile counts,
    GQA, and returning exact unified LSE for MAGI-2 attention sinks).
  - Block-Sparse Attention (steps 5..16, Veda-like): 3D spatial-temporal 128-token tiles + Gaussian
    moment route scoring + Bresenham fractional row budget + native CANN 9.2.1 16-bit
    `torch_npu.npu_block_sparse_attention` ([128, 128], BF16, native GQA, softmax_lse_flag=1),
    with exact `veda/a5_bsa.py` padding-mass cancellation fused with MAGI-2 attention sinks.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from . import ascend_sparse as _as


@triton.jit
def _spark_proxy_bias(
    LM,
    ROUTE,
    BIAS,
    T: tl.constexpr,
    MP: tl.constexpr,
    GROUP: tl.constexpr,
):
    h = tl.program_id(1)
    kh = h // GROUP
    row = tl.program_id(0) * 8 + tl.arange(0, 8)
    row_ok = row < T
    for start in range(0, MP, 1024):
        col = start + tl.arange(0, 1024)
        col_ok = col < T
        lm = tl.load(LM + kh * T + col, col_ok, 0.0) * 1.4426950408889634
        ok = row_ok[:, None] & col_ok[None, :]
        r = tl.load(ROUTE + (h * T + row[:, None]) * T + col[None, :], ok, 1)
        b = tl.where((r == 0) & ok, lm[None, :], -float("inf"))
        tl.store(BIAS + (h * T + row[:, None]) * MP + col[None, :], b, row_ok[:, None] & (col[None, :] < MP))


@triton.jit
def _spark_proxy_stream_lse(
    Q,
    AK,
    AV,
    BIAS,
    X,
    LSE,
    OUT_LSE,
    STR: tl.constexpr,
    T: tl.constexpr,
    MP: tl.constexpr,
    GROUP: tl.constexpr,
    B: tl.constexpr,
    J: tl.constexpr,
):
    """Online BF16 proxy merge seeded by exact BSA output/LSE; writes unified output and natural LSE."""
    h = tl.program_id(1)
    kh = h // GROUP
    r0 = tl.program_id(0) * B
    rows = r0 + tl.arange(0, B)
    qp = tl.make_block_ptr(Q + h * STR * 128, (STR, 128), (128, 1), (r0, 0), (B, 128), (1, 0))
    yp = tl.make_block_ptr(X + h * STR * 128, (STR, 128), (128, 1), (r0, 0), (B, 128), (1, 0))
    q_blk = tl.load(qp)
    mx = tl.load(LSE + h * STR + rows).to(tl.float32) * 1.4426950408889634
    acc = tl.load(yp).to(tl.float32)
    mass = tl.full((B,), 1.0, tl.float32)
    tile = r0 // 64
    for start in range(0, MP, J):
        kp = tl.make_block_ptr(AK + kh * MP * 128, (128, MP), (MP, 1), (0, start), (128, J), (1, 0))
        vp = tl.make_block_ptr(AV + kh * MP * 128, (MP, 128), (128, 1), (start, 0), (J, 128), (1, 0))
        k_blk = tl.load(kp)
        v_blk = tl.load(vp)
        bias = tl.load(BIAS + (h * T + tile) * MP + start + tl.arange(0, J))
        z = tl.dot(q_blk, k_blk) * (0.08838834764831845 * 1.4426950408889634) + bias[None, :]
        mx2 = tl.maximum(mx, tl.max(z, 1))
        shift = tl.where(mx2 == -float("inf"), 0.0, mx2)
        a = tl.exp2(mx - shift)
        w = tl.exp2(z - shift[:, None])
        acc = acc * a[:, None] + tl.dot(w.to(tl.bfloat16), v_blk)
        mass = mass * a + tl.sum(w, 1)
        mx = mx2
    out = acc / mass[:, None]
    tl.store(yp, out.to(tl.bfloat16))
    unified_lse = (mx + tl.log2(mass)) * 0.6931471805599453
    tl.store(OUT_LSE + h * STR + rows, unified_lse)


def _merge_spark_proxy_16bit(q_act_3d, vo_3d, vlse_2d, sk, sv, lm, route, eff_group):
    """Merge omitted Spark-H3 video block proxies into (vo_3d, vlse_2d) in-place on vo_3d; returns unified LSE."""
    h_q, active, _ = q_act_3d.shape
    m = route.shape[1]
    block_b = 64
    block_j = 128
    mp = triton.cdiv(m, block_j) * block_j
    ak_t = F.pad(sk.transpose(1, 2), (0, mp - m)).contiguous()
    av_p = F.pad(sv, (0, 0, 0, mp - m)).contiguous()
    bias = torch.empty((h_q, m, mp), dtype=torch.float32, device=q_act_3d.device)
    _spark_proxy_bias[(triton.cdiv(m, 8), h_q)](lm.contiguous(), route.contiguous(), bias, m, mp, eff_group)
    out_lse = torch.empty_like(vlse_2d)
    _spark_proxy_stream_lse[(active // block_b, h_q)](
        q_act_3d,
        ak_t,
        av_p,
        bias,
        vo_3d,
        vlse_2d,
        out_lse,
        active,
        m,
        mp,
        eff_group,
        block_b,
        block_j,
    )
    return out_lse


def spark_a5_16bit(q, k, v, sinks, valid_len, grid, plan):
    h_q, h_kv = q.size(1), k.size(1)
    max_hq = int(os.getenv("MAGI2_SPARSE_MAX_HQ_CHUNK", "16"))
    if h_q > max_hq and h_kv >= 2 and h_q % h_kv == 0:
        group = h_q // h_kv
        kv_step = max(1, max_hq // group)
        if kv_step < h_kv:
            out = torch.empty_like(q)
            for kv0 in range(0, h_kv, kv_step):
                kv1 = min(h_kv, kv0 + kv_step)
                q0, q1 = kv0 * group, kv1 * group
                out[:, q0:q1] = _spark_a5_16bit_impl(
                    q[:, q0:q1].contiguous(), k[:, kv0:kv1].contiguous(), v[:, kv0:kv1].contiguous(),
                    sinks[q0:q1] if sinks is not None else None, valid_len, grid, plan,
                )
            return out
    return _spark_a5_16bit_impl(q, k, v, sinks, valid_len, grid, plan)


def _spark_a5_16bit_impl(q, k, v, sinks, valid_len, grid, plan):
    """Ascend 950DT 16-bit Spark-H3 (R=0, zero reuse, 64-token blocks, npu_block_sparse_attention + BF16 proxy)."""
    import torch_npu
    from .hybrid_attention import _dense_bsnd_sink, _inverse, _reorder, _sink
    from .spark_reblock import spark_permutations_gqa

    h_q, h_kv, d = q.size(1), k.size(1), q.size(2)
    group = h_q // h_kv
    end = math.prod(grid)
    first = grid[1] * grid[2] if plan.protect_first_frame else 0
    n = end - first
    out = torch.zeros_like(q)
    if plan.spark_keep == 1.0 or n <= 64:
        out[:valid_len] = _dense_bsnd_sink(q[:valid_len], k[:valid_len], v[:valid_len], sinks)
        return out

    sub_grid = (grid[0] - 1, *grid[1:]) if first else grid
    m = n // 64
    active = m * 64
    extra_vid = n - active
    suffix_len = valid_len - end
    dense_tail_len = extra_vid + first + suffix_len
    k_keep = max(1, round(m * plan.spark_keep))
    has_proxy = k_keep < m

    shared_kv = os.getenv("MAGI2_SPARK_GQA_SHARED_KV", "1") == "1" and extra_vid == 0
    qv = q[first:end].transpose(0, 1).contiguous()
    kv_uniq = k[first:end].transpose(0, 1).contiguous()
    vv_uniq = v[first:end].transpose(0, 1).contiguous()

    # R=0 strictly enforced: fresh content-dependent 64-token Spark permutations on every call (no reuse).
    qi, ki = spark_permutations_gqa(qv, kv_uniq, sub_grid, shared_kv=shared_kv, stop_leaves=1)
    k_heads_eff = h_kv if shared_kv else h_q
    eff_group = h_q // k_heads_eff

    qr = _reorder(qv, qi)
    if not shared_kv and group > 1:
        kv_src = kv_uniq.repeat_interleave(group, dim=0)
        vv_src = vv_uniq.repeat_interleave(group, dim=0)
    else:
        kv_src, vv_src = kv_uniq, vv_uniq

    if _as.load("spark_permute") and extra_vid == 0:
        kr_p, vr_p = torch.ops.spark_permute.permute(
            kv_src.transpose(0, 1).unsqueeze(0).contiguous(),
            vv_src.transpose(0, 1).unsqueeze(0).contiguous(),
            ki.contiguous(),
            0,
            64,
        )
        kr, vr = kr_p[:, :n], vr_p[:, :n]
    else:
        kr = _reorder(kv_src, ki)
        vr = _reorder(vv_src, ki)

    qa = qr[:, :active].view(h_q, m, 64, d)
    ka = kr[:, :active].view(k_heads_eff, m, 64, d)
    va = vr[:, :active].view(k_heads_eff, m, 64, d)

    qm = qa.mean(2, dtype=torch.float32)
    km = ka.mean(2, dtype=torch.float32)
    km_e = km.repeat_interleave(eff_group, dim=0) if eff_group > 1 else km
    scores = torch.bmm(qm, km_e.transpose(1, 2)) * (d**-0.5)
    if has_proxy:
        if _as.load("spark_preproc"):
            route = torch.ops.spark_preproc_v4.route(scores.contiguous(), k_keep)[..., :m].contiguous()
        else:
            ids = scores.topk(k_keep, dim=2, sorted=False).indices
            route = torch.zeros((h_q, m, m), dtype=torch.int8, device=q.device).scatter_(2, ids, 1)
    else:
        route = torch.ones((h_q, m, m), dtype=torch.int8, device=q.device)

    kv_real_len = active + dense_tail_len
    nt_kv = (kv_real_len + 63) // 64
    if dense_tail_len > 0:
        k_pack = torch.empty((1, k_heads_eff, kv_real_len, d), dtype=k.dtype, device=k.device)
        v_pack = torch.empty((1, k_heads_eff, kv_real_len, d), dtype=v.dtype, device=v.device)
        k_pack[0, :, :active] = kr[:, :active]
        v_pack[0, :, :active] = vr[:, :active]
        off = active
        if extra_vid:
            k_pack[0, :, off : off + extra_vid] = kr[:, active:]
            v_pack[0, :, off : off + extra_vid] = vr[:, active:]
            off += extra_vid
        if first:
            kf = k[:first].transpose(0, 1)
            vf = v[:first].transpose(0, 1)
            if k_heads_eff != h_kv:
                kf = kf.repeat_interleave(group, dim=0)
                vf = vf.repeat_interleave(group, dim=0)
            k_pack[0, :, off : off + first] = kf
            v_pack[0, :, off : off + first] = vf
            off += first
        if suffix_len:
            ks = k[end:valid_len].transpose(0, 1)
            vs = v[end:valid_len].transpose(0, 1)
            if k_heads_eff != h_kv:
                ks = ks.repeat_interleave(group, dim=0)
                vs = vs.repeat_interleave(group, dim=0)
            k_pack[0, :, off : off + suffix_len] = ks
            v_pack[0, :, off : off + suffix_len] = vs
        mask = torch.ones((1, h_q, m, nt_kv), dtype=torch.int8, device=q.device)
        mask[0, :, :, :m] = route
    else:
        k_pack = kr[:, :active].unsqueeze(0).contiguous()
        v_pack = vr[:, :active].unsqueeze(0).contiguous()
        mask = route.unsqueeze(0).contiguous()

    q_act = qr[:, :active].unsqueeze(0).contiguous()
    vo, vlse = torch_npu.npu_block_sparse_attention(
        q_act,
        k_pack,
        v_pack,
        mask,
        [64, 64],
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
        num_key_value_heads=k_heads_eff,
        scale_value=d**-0.5,
        inner_precise=4,
        actual_seq_lengths=[active],
        actual_seq_lengths_kv=[kv_real_len],
        softmax_lse_flag=1,
    )
    vlse_2d = vlse[0, :, :, 0].contiguous()

    if has_proxy:
        if k_heads_eff == h_q:
            anchor = qm.mean(1)[:, None, None, :]
        else:
            anchor = qm.mean(1).view(h_kv, group, d).mean(1)[:, None, None, :]
        logits = (anchor * ka.float()).sum(-1) * (d**-0.5)
        p = logits.softmax(-1)[..., None]
        sk_f = (p * ka.float()).sum(2)
        sv_f = (p * va.float()).sum(2)
        lm = logits.logsumexp(-1) - (anchor.squeeze(2) * sk_f).sum(-1) * (d**-0.5)
        vlse_2d = _merge_spark_proxy_16bit(q_act[0], vo[0], vlse_2d, sk_f.to(q.dtype), sv_f.to(q.dtype), lm, route, eff_group)

    vid_active = _sink((vo[0], vlse_2d), sinks, q.dtype)

    if extra_vid:
        qt_extra = qr[:, active:].transpose(0, 1)
        parts_q = [qt_extra]
        if first:
            parts_q.append(q[:first])
        if suffix_len:
            parts_q.append(q[end:valid_len])
        so = _dense_bsnd_sink(torch.cat(parts_q, dim=0), k[:valid_len], v[:valid_len], sinks)
        vid_full = torch.cat((vid_active, so[:extra_vid].transpose(0, 1)), dim=1)
        pos = extra_vid
        if first:
            out[:first] = so[pos : pos + first]
            pos += first
        if suffix_len:
            out[end:valid_len] = so[pos:]
    else:
        vid_full = vid_active
        if first or suffix_len:
            qt_dense = (
                torch.cat((q[:first], q[end:valid_len]), dim=0)
                if first and suffix_len
                else (q[:first] if first else q[end:valid_len])
            )
            so = _dense_bsnd_sink(qt_dense, k[:valid_len], v[:valid_len], sinks)
            if first:
                out[:first] = so[:first]
            if suffix_len:
                out[end:valid_len] = so[first:]

    if _as.load("spark_inverse"):
        out[first:end] = torch.ops.spark_inverse.inverse(vid_full.contiguous(), qi.contiguous(), 0, 128)[0]
    else:
        out[first:end] = _reorder(vid_full, _inverse(qi)).transpose(0, 1)
    return out


def block_a5_16bit(q, k, v, sinks, valid_len, grid, plan):
    h_q, h_kv = q.size(1), k.size(1)
    max_hq = int(os.getenv("MAGI2_SPARSE_MAX_HQ_CHUNK", "16"))
    if h_q > max_hq and h_kv >= 2 and h_q % h_kv == 0:
        group = h_q // h_kv
        kv_step = max(1, max_hq // group)
        if kv_step < h_kv:
            out = torch.empty_like(q)
            for kv0 in range(0, h_kv, kv_step):
                kv1 = min(h_kv, kv0 + kv_step)
                q0, q1 = kv0 * group, kv1 * group
                out[:, q0:q1] = _block_a5_16bit_impl(
                    q[:, q0:q1].contiguous(), k[:, kv0:kv1].contiguous(), v[:, kv0:kv1].contiguous(),
                    sinks[q0:q1] if sinks is not None else None, valid_len, grid, plan,
                )
            return out
    return _block_a5_16bit_impl(q, k, v, sinks, valid_len, grid, plan)


def _block_a5_16bit_impl(q, k, v, sinks, valid_len, grid, plan):
    """Ascend 950DT 16-bit Block-Sparse Attention (Veda-like, [128, 128] npu_block_sparse_attention + exact pad/sink)."""
    import torch_npu
    from .hybrid_attention import _dense_bsnd_sink, _sink, _tile_layout_dev

    h_q, h_kv, d = q.size(1), k.size(1), q.size(2)
    group = h_q // h_kv
    end = math.prod(grid)
    first = grid[1] * grid[2] if plan.protect_first_frame else 0
    n = end - first
    out = torch.zeros_like(q)
    if plan.block_keep == 1.0 or n <= 128:
        out[:valid_len] = _dense_bsnd_sink(q[:valid_len], k[:valid_len], v[:valid_len], sinks)
        return out

    sub_grid = (grid[0] - 1, *grid[1:]) if first else grid
    order, tile_valid, tile_counts, inv, all_full = _tile_layout_dev(sub_grid, q.device)
    m = tile_counts.numel()
    suffix_len = valid_len - end
    tail_len = first + suffix_len
    nt_tail = math.ceil(tail_len / 128) if tail_len > 0 else 0
    nt = m + nt_tail

    qv = q[first:end]
    kv_u = k[first:end]
    vv_u = v[first:end]
    qa = qv.index_select(0, order).transpose(0, 1).contiguous().view(h_q, m, 128, d)
    ka = kv_u.index_select(0, order).transpose(0, 1).contiguous().view(h_kv, m, 128, d)
    va = vv_u.index_select(0, order).transpose(0, 1).contiguous().view(h_kv, m, 128, d)

    if all_full:
        qm = qa.mean(2, dtype=torch.float32)
        q2 = (qa * qa).mean(2, dtype=torch.float32)
        km = ka.mean(2, dtype=torch.float32)
        k2 = (ka * ka).mean(2, dtype=torch.float32)
        var = (k2 - km.square()).clamp_min_(0.0)
        log_cnt = math.log(128.0)
    else:
        inv_cnt_f = (1.0 / tile_counts.float()).view(1, m, 1)
        mask_bf = tile_valid.to(k.dtype).view(1, m, 128, 1)
        # Zero invalid slots in BF16 (avoids 730 MB FP32 full-tensor copy and guarantees exact a5_bsa pad cancellation!)
        ka.mul_(mask_bf)
        va.mul_(mask_bf)
        qa_m = qa * mask_bf
        qm = qa_m.sum(2, dtype=torch.float32).mul_(inv_cnt_f)
        q2 = qa_m.mul_(qa_m).sum(2, dtype=torch.float32).mul_(inv_cnt_f)
        del qa_m
        km = ka.sum(2, dtype=torch.float32).mul_(inv_cnt_f)
        var = (ka * ka).sum(2, dtype=torch.float32).mul_(inv_cnt_f).sub_(km.square()).clamp_min_(0.0)
        log_cnt = tile_counts.float().log().view(1, 1, m)

    km_e = km.repeat_interleave(group, dim=0) if group > 1 else km
    var_e = var.repeat_interleave(group, dim=0) if group > 1 else var
    scores = torch.bmm(qm, km_e.transpose(1, 2)) * (d**-0.5) + log_cnt + (0.5 / d) * torch.bmm(q2, var_e.transpose(1, 2))
    diag = torch.arange(m, device=q.device)
    scores[:, diag, diag] = float("inf")

    budget = max(1.0, min(float(m), plan.block_keep * math.ceil(n / 128) ** 2 / m))
    base = math.floor(budget)
    frac = round(budget - base, 12)
    route = torch.zeros((h_q, m, m), dtype=torch.int8, device=q.device)
    if not frac:
        ids = scores.topk(base, dim=2, sorted=False).indices
        route.scatter_(2, ids, 1)
    else:
        size = base + 1
        edge = (torch.arange(m + 1, dtype=torch.float64) * frac).floor().long()
        row_budget = (base + edge[1:] - edge[:-1]).to(q.device)
        keep_slot = (torch.arange(size, device=q.device)[None, :] < row_budget[:, None]).to(torch.int8)
        ids = scores.topk(size, dim=2, sorted=True).indices
        route.scatter_(2, ids, keep_slot[None].expand(h_q, -1, -1))

    q_vid = qa.view(1, h_q, m * 128, d).contiguous()
    if all_full:
        # Fast path: zero interior padding! Pass exact actual_seq_lengths_kv so tail needs zero padding correction!
        kv_real_len = m * 128 + tail_len
        if tail_len:
            k_pack = torch.empty((1, h_kv, kv_real_len, d), dtype=k.dtype, device=k.device)
            v_pack = torch.empty((1, h_kv, kv_real_len, d), dtype=v.dtype, device=v.device)
            k_pack[0, :, : m * 128] = ka.view(h_kv, m * 128, d)
            v_pack[0, :, : m * 128] = va.view(h_kv, m * 128, d)
            off = m * 128
            if first:
                k_pack[0, :, off : off + first] = k[:first].transpose(0, 1)
                v_pack[0, :, off : off + first] = v[:first].transpose(0, 1)
                off += first
            if suffix_len:
                k_pack[0, :, off : off + suffix_len] = k[end:valid_len].transpose(0, 1)
                v_pack[0, :, off : off + suffix_len] = v[end:valid_len].transpose(0, 1)
            block_mask = torch.ones((1, h_q, m, nt), dtype=torch.int8, device=q.device)
            block_mask[0, :, :, :m] = route
        else:
            k_pack = ka.view(1, h_kv, m * 128, d).contiguous()
            v_pack = va.view(1, h_kv, m * 128, d).contiguous()
            block_mask = route.unsqueeze(0).contiguous()

        vo, vlse = torch_npu.npu_block_sparse_attention(
            q_vid,
            k_pack,
            v_pack,
            block_mask,
            [128, 128],
            q_input_layout="BNSD",
            kv_input_layout="BNSD",
            num_key_value_heads=h_kv,
            scale_value=d**-0.5,
            inner_precise=4,
            actual_seq_lengths=[m * 128],
            actual_seq_lengths_kv=[kv_real_len],
            softmax_lse_flag=1,
        )
        vo_s = _sink((vo[0], vlse[0, :, :, 0]), sinks, q.dtype)
    else:
        # Interior tile padding present (e.g. 720p H=45): zero-pad to nt*128 + exact a5_bsa pad cancellation + sink!
        if nt_tail:
            k_pad = torch.zeros((1, h_kv, nt * 128, d), dtype=k.dtype, device=k.device)
            v_pad = torch.zeros((1, h_kv, nt * 128, d), dtype=v.dtype, device=v.device)
            k_pad[0, :, : m * 128] = ka.view(h_kv, m * 128, d)
            v_pad[0, :, : m * 128] = va.view(h_kv, m * 128, d)
            off = m * 128
            if first:
                k_pad[0, :, off : off + first] = k[:first].transpose(0, 1)
                v_pad[0, :, off : off + first] = v[:first].transpose(0, 1)
                off += first
            if suffix_len:
                k_pad[0, :, off : off + suffix_len] = k[end:valid_len].transpose(0, 1)
                v_pad[0, :, off : off + suffix_len] = v[end:valid_len].transpose(0, 1)
            tail_sizes = torch.full((nt_tail,), 128, dtype=torch.int32, device=q.device)
            if tail_len % 128:
                tail_sizes[-1] = tail_len % 128
            sizes = torch.cat((tile_counts, tail_sizes))
            block_mask = torch.ones((1, h_q, m, nt), dtype=torch.int8, device=q.device)
            block_mask[0, :, :, :m] = route
        else:
            k_pad = ka.view(1, h_kv, m * 128, d).contiguous()
            v_pad = va.view(1, h_kv, m * 128, d).contiguous()
            sizes = tile_counts
            block_mask = route.unsqueeze(0).contiguous()

        vo, vlse = torch_npu.npu_block_sparse_attention(
            q_vid,
            k_pad,
            v_pad,
            block_mask,
            [128, 128],
            q_input_layout="BNSD",
            kv_input_layout="BNSD",
            num_key_value_heads=h_kv,
            scale_value=d**-0.5,
            inner_precise=4,
            softmax_lse_flag=1,
        )
        lse = vlse[0, :, :, 0]
        pad_vec = (128 - sizes).float()
        pad_per_tile = torch.matmul(block_mask[0].float(), pad_vec.unsqueeze(-1)).squeeze(-1)
        pad_per_tok = pad_per_tile.repeat_interleave(128, dim=-1)
        # Fused exact a5_bsa padding cancellation + MAGI-2 attention sink:
        # out = exact / (1 - P * exp(-lse) + exp(sinks - lse))
        denom = (1.0 - pad_per_tok * torch.exp(-lse) + torch.exp(sinks.float()[:, None] - lse)).clamp_min_(1e-6)
        vo_s = (vo[0].float().div_(denom.unsqueeze(-1))).to(q.dtype)

    out[first:end] = vo_s.index_select(1, inv).transpose(0, 1)

    if tail_len:
        qt_dense = (
            torch.cat((q[:first], q[end:valid_len]), dim=0)
            if first and suffix_len
            else (q[:first] if first else q[end:valid_len])
        )
        so = _dense_bsnd_sink(qt_dense, k[:valid_len], v[:valid_len], sinks)
        if first:
            out[:first] = so[:first]
        if suffix_len:
            out[end:valid_len] = so[first:]
    return out
