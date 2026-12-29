// Fused Ascend 910B3 AIV kernels for MAGI-2 W8A8:
//   1. magi2_swiglu7_quant: fuses SwiGLU7(limit=7, alpha=1.702, bias=1) + per-token symmetric INT8 quant
//      completely in on-chip UB (eliminating the 3.71 GB BF16 intermediate HBM roundtrip in MoE FFN!).
//   2. magi2_mhc_mix_post: fuses 4-stream mHC residual mixing + branch spread directly on [T, 4, C] + [T, C]
//      in FP32 registers (eliminating the 870 MB-1.74 GB torch.cat + bmm!).
#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void syncv() { PipeBarrier<PIPE_V>(); }

// ---------------------------------------------------------------------------
// Kernel 1: Fused Clamped SwiGLU7 + Per-Token Dynamic INT8 Quantization
// x: [M, 2*D] bf16 -> q: [M, D] int8, scale: [M] fp32 (D in {2048, 4096}, M % 8 == 0)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void magi2_swiglu7_quant(
    GM_ADDR x_gm, GM_ADDR q_gm, GM_ADDR s_gm, uint32_t M, uint32_t D) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // Process 8 rows per outer block so scale output (8 floats = 32B) is 32B aligned!
    constexpr uint32_t BR = 8;
    constexpr uint32_t MAX_D = 4096;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQ;      // 2 * (2*MAX_D * 2B) = 32 KB (1 row at a time, contiguous 8KB/16KB burst)
    TQue<QuePosition::VECOUT, 2> outQ_q;  // 2 * (BR * MAX_D * 1B) = 64 KB (8 rows batched -> 16KB/32KB burst!)
    TQue<QuePosition::VECOUT, 2> outQ_s;  // 2 * 32B = 64 B
    TBuf<TPosition::VECCALC> workBuf;     // 4 * (MAX_D * 4B) + 256B = 64.25 KB -> total ~160 KB <= 192 KB

    pipe.InitBuffer(inQ, 2, 2 * D * sizeof(bfloat16_t));
    pipe.InitBuffer(outQ_q, 2, BR * D * sizeof(int8_t));
    pipe.InitBuffer(outQ_s, 2, BR * sizeof(float));
    pipe.InitBuffer(workBuf, 4 * D * sizeof(float) + 256);

    auto wbase = workBuf.Get<uint8_t>();
    auto g_f32 = wbase[0].ReinterpretCast<float>();
    auto u_f32 = wbase[D * 4].ReinterpretCast<float>();
    auto tmp_f32 = wbase[2 * D * 4].ReinterpretCast<float>();
    auto aux_buf = wbase[3 * D * 4];
    auto r_i32 = aux_buf.ReinterpretCast<int32_t>();
    auto h_f16 = aux_buf.ReinterpretCast<half>();
    auto red_f32 = wbase[4 * D * 4].ReinterpretCast<float>();

    GlobalTensor<bfloat16_t> g_x;
    GlobalTensor<int8_t> g_q;
    GlobalTensor<float> g_s;
    g_x.SetGlobalBuffer((__gm__ bfloat16_t *)x_gm);
    g_q.SetGlobalBuffer((__gm__ int8_t *)q_gm);
    g_s.SetGlobalBuffer((__gm__ float *)s_gm);

    const uint32_t total_groups = M / BR;
    const uint32_t core_id = GetBlockIdx();
    const uint32_t core_num = GetBlockNum();
    const uint64_t twoD = static_cast<uint64_t>(D) * 2;

    for (uint32_t gid = core_id; gid < total_groups; gid += core_num) {
        const uint64_t row0 = static_cast<uint64_t>(gid) * BR;
        auto q_blk = outQ_q.AllocTensor<int8_t>();
        auto s_blk = outQ_s.AllocTensor<float>();

        for (uint32_t r = 0; r < BR; ++r) {
            const uint64_t row = row0 + r;
            auto x_row = inQ.AllocTensor<bfloat16_t>();
            DataCopy(x_row, g_x[row * twoD], 2 * D);
            inQ.EnQue(x_row);

            x_row = inQ.DeQue<bfloat16_t>();
            // Cast gate [0..D-1] and up [D..2D-1] to FP32
            Cast(g_f32, x_row, RoundMode::CAST_NONE, D);
            Cast(u_f32, x_row[D], RoundMode::CAST_NONE, D);
            inQ.FreeTensor(x_row);
            syncv();

            // Clamped SwiGLU7: clamp(g, max=7) * sigmoid(1.702 * g) * (clamp(u, -7, 7) + 1)
            Mins(g_f32, g_f32, 7.0f, D);
            Mins(u_f32, u_f32, 7.0f, D);
            syncv();
            Maxs(u_f32, u_f32, -7.0f, D);
            Muls(tmp_f32, g_f32, -1.702f, D);
            syncv();
            Adds(u_f32, u_f32, 1.0f, D);
            Exp(tmp_f32, tmp_f32, D);
            syncv();
            Adds(tmp_f32, tmp_f32, 1.0f, D);
            syncv();
            Div(g_f32, g_f32, tmp_f32, D);
            syncv();
            Mul(g_f32, g_f32, u_f32, D);
            syncv();

            // Per-token dynamic symmetric INT8 quant in UB (zero HBM roundtrip!)
            Abs(u_f32, g_f32, D);
            syncv();
            ReduceMax(red_f32, u_f32, tmp_f32, D, false);
            PipeBarrier<PIPE_ALL>();
            float amax = red_f32.GetValue(0);
            float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float inv_scale = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            s_blk.SetValue(r, scale);

            Muls(g_f32, g_f32, inv_scale, D);
            syncv();
            Mins(g_f32, g_f32, 127.0f, D);
            syncv();
            Maxs(g_f32, g_f32, -127.0f, D);
            syncv();
            Cast(r_i32, g_f32, RoundMode::CAST_RINT, D);
            syncv();
            Cast(g_f32, r_i32, RoundMode::CAST_NONE, D);
            syncv();
            Cast(h_f16, g_f32, RoundMode::CAST_NONE, D);
            syncv();
            Cast(q_blk[r * D], h_f16, RoundMode::CAST_TRUNC, D);
            syncv();
        }

        outQ_q.EnQue(q_blk);
        outQ_s.EnQue(s_blk);

        q_blk = outQ_q.DeQue<int8_t>();
        s_blk = outQ_s.DeQue<float>();
        DataCopy(g_q[row0 * D], q_blk, BR * D);
        DataCopy(g_s[row0], s_blk, BR);
        outQ_q.FreeTensor(q_blk);
        outQ_s.FreeTensor(s_blk);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused 4-Stream mHC Residual Mixing + Branch Spread
// s: [T, 4, C] bf16, out_b: [T, C] bf16, h_post: [T, 4] fp32, h_res: [T, 4, 4] fp32 -> y: [T, 4, C] bf16
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void magi2_mhc_mix_post(
    GM_ADDR s_gm, GM_ADDR o_gm, GM_ADDR hp_gm, GM_ADDR hr_gm, GM_ADDR y_gm,
    uint32_t T, uint32_t C) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    constexpr uint32_t BC = 2048; // 4 KB bf16 / 8 KB fp32 per stream chunk (C = 6144 -> 3 tiles/token)

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQ_s;    // 2 * (4 * 2048 * 2B) = 32 KB
    TQue<QuePosition::VECIN, 2> inQ_o;    // 2 * (2048 * 2B)     =  8 KB
    TQue<QuePosition::VECOUT, 2> outQ_y;  // 2 * (4 * 2048 * 2B) = 32 KB
    TBuf<TPosition::VECCALC> workBuf;     // 6 * (2048 * 4B) + 256B = 48.25 KB -> total ~120 KB <= 192 KB

    pipe.InitBuffer(inQ_s, 2, 4 * BC * sizeof(bfloat16_t));
    pipe.InitBuffer(inQ_o, 2, BC * sizeof(bfloat16_t));
    pipe.InitBuffer(outQ_y, 2, 4 * BC * sizeof(bfloat16_t));
    pipe.InitBuffer(workBuf, 6 * BC * sizeof(float) + 256);

    auto wbase = workBuf.Get<uint8_t>();
    auto s0_f = wbase[0 * BC * 4].ReinterpretCast<float>();
    auto s1_f = wbase[1 * BC * 4].ReinterpretCast<float>();
    auto s2_f = wbase[2 * BC * 4].ReinterpretCast<float>();
    auto s3_f = wbase[3 * BC * 4].ReinterpretCast<float>();
    auto o_f  = wbase[4 * BC * 4].ReinterpretCast<float>();
    auto acc  = wbase[5 * BC * 4].ReinterpretCast<float>();
    auto hp_ub = wbase[6 * BC * 4].ReinterpretCast<float>();       // 32B (8 floats)
    auto hr_ub = wbase[6 * BC * 4 + 64].ReinterpretCast<float>();  // 64B (16 floats)

    GlobalTensor<bfloat16_t> g_s, g_o, g_y;
    GlobalTensor<float> g_hp, g_hr;
    g_s.SetGlobalBuffer((__gm__ bfloat16_t *)s_gm);
    g_o.SetGlobalBuffer((__gm__ bfloat16_t *)o_gm);
    g_y.SetGlobalBuffer((__gm__ bfloat16_t *)y_gm);
    g_hp.SetGlobalBuffer((__gm__ float *)hp_gm);
    g_hr.SetGlobalBuffer((__gm__ float *)hr_gm);

    const uint32_t c_tiles = C / BC;
    const uint16_t s_stride = static_cast<uint16_t>((C - BC) * 2 / 32); // gap between stream j and j+1 in 32B blocks
    DataCopyParams cp_s_in{4, static_cast<uint16_t>(BC * 2 / 32), s_stride, 0};
    DataCopyParams cp_y_out{4, static_cast<uint16_t>(BC * 2 / 32), 0, s_stride};

    const uint32_t core_id = GetBlockIdx();
    const uint32_t core_num = GetBlockNum();

    for (uint32_t t = core_id; t < T; t += core_num) {
        // Load h_res[t] (16 floats = 64B, 32B aligned!) and h_post[t] (4 floats; read aligned 32B window or direct)
        // Note: t*4 floats might be 16B-aligned when t is odd, so read 8 floats from (t & ~1)*4 (32B aligned!).
        const uint32_t t_even = t & ~1u;
        const uint32_t hp_lane = (t & 1u) * 4u;
        DataCopy(hp_ub, g_hp[static_cast<uint64_t>(t_even) * 4], 8);
        DataCopy(hr_ub, g_hr[static_cast<uint64_t>(t) * 16], 16);
        PipeBarrier<PIPE_ALL>();

        float p[4];
        float r[4][4];
        for (int i = 0; i < 4; ++i) {
            p[i] = hp_ub.GetValue(hp_lane + i);
            for (int j = 0; j < 4; ++j) {
                r[i][j] = hr_ub.GetValue(i * 4 + j);
            }
        }

        const uint64_t s_tok_base = static_cast<uint64_t>(t) * 4 * C;
        const uint64_t o_tok_base = static_cast<uint64_t>(t) * C;

        for (uint32_t ct = 0; ct < c_tiles; ++ct) {
            const uint64_t c0 = static_cast<uint64_t>(ct) * BC;

            auto s_tile = inQ_s.AllocTensor<bfloat16_t>();
            auto o_tile = inQ_o.AllocTensor<bfloat16_t>();
            DataCopy(s_tile, g_s[s_tok_base + c0], cp_s_in);
            DataCopy(o_tile, g_o[o_tok_base + c0], BC);
            inQ_s.EnQue(s_tile);
            inQ_o.EnQue(o_tile);

            s_tile = inQ_s.DeQue<bfloat16_t>();
            o_tile = inQ_o.DeQue<bfloat16_t>();
            auto y_tile = outQ_y.AllocTensor<bfloat16_t>();

            Cast(s0_f, s_tile[0 * BC], RoundMode::CAST_NONE, BC);
            Cast(s1_f, s_tile[1 * BC], RoundMode::CAST_NONE, BC);
            Cast(s2_f, s_tile[2 * BC], RoundMode::CAST_NONE, BC);
            Cast(s3_f, s_tile[3 * BC], RoundMode::CAST_NONE, BC);
            Cast(o_f,  o_tile,         RoundMode::CAST_NONE, BC);
            inQ_s.FreeTensor(s_tile);
            inQ_o.FreeTensor(o_tile);
            syncv();

            for (int i = 0; i < 4; ++i) {
                Muls(acc, s0_f, r[i][0], BC);
                syncv();
                Axpy(acc, s1_f, r[i][1], BC);
                syncv();
                Axpy(acc, s2_f, r[i][2], BC);
                syncv();
                Axpy(acc, s3_f, r[i][3], BC);
                syncv();
                Axpy(acc, o_f,  p[i],    BC);
                syncv();
                Cast(y_tile[i * BC], acc, RoundMode::CAST_RINT, BC);
                syncv();
            }

            outQ_y.EnQue(y_tile);
            y_tile = outQ_y.DeQue<bfloat16_t>();
            DataCopy(g_y[s_tok_base + c0], y_tile, cp_y_out);
            outQ_y.FreeTensor(y_tile);
        }
    }
}
