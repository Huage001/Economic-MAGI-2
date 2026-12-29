// High-throughput fused SwiGLU7 + per-token symmetric INT8 quant for Ascend 910B3 AIV.
// Batches 8 rows into contiguous 64KB DMA reads/writes, uses Vector->Scalar event sync
// (no PIPE_ALL stall!), Reciprocal instead of Div, and 2-step fp32->fp16->int8(RINT) cast.
#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void syncv() { PipeBarrier<PIPE_V>(); }

extern "C" __global__ __aicore__ void magi2_swiglu7_quant(
    GM_ADDR x_gm, GM_ADDR q_gm, GM_ADDR s_gm, uint32_t M, uint32_t D) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t BR = 8;

    TPipe pipe;
    // Double-buffered contiguous 8-row reads & writes (for D=2048: 2*64KB inQ? Too big for 192KB;
    // use 2-row contiguous reads (16KB x 2 = 32KB) + 8-row writes (16KB x 2 = 32KB) + 4*D*4B (32KB) = 96KB!)
    constexpr uint32_t RCHUNK = 2; // 2 contiguous rows per MTE2 burst (16KB for D=2048, 32KB for D=4096)
    TQue<QuePosition::VECIN, 2> inQ;
    TQue<QuePosition::VECOUT, 2> outQ_q;
    TQue<QuePosition::VECOUT, 2> outQ_s;
    TBuf<TPosition::VECCALC> workBuf;

    pipe.InitBuffer(inQ, 2, RCHUNK * 2 * D * sizeof(bfloat16_t));
    pipe.InitBuffer(outQ_q, 2, BR * D * sizeof(int8_t));
    pipe.InitBuffer(outQ_s, 2, BR * sizeof(float));
    pipe.InitBuffer(workBuf, 3 * D * sizeof(float) + D * sizeof(half) + 256);

    auto wbase = workBuf.Get<uint8_t>();
    auto g_f32 = wbase[0].ReinterpretCast<float>();
    auto u_f32 = wbase[D * 4].ReinterpretCast<float>();
    auto tmp_f32 = wbase[2 * D * 4].ReinterpretCast<float>();
    auto h_f16 = wbase[3 * D * 4].ReinterpretCast<half>();
    auto red_f32 = wbase[3 * D * 4 + D * 2].ReinterpretCast<float>();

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
    const uint32_t half_d = D;

    for (uint32_t gid = core_id; gid < total_groups; gid += core_num) {
        const uint64_t row0 = static_cast<uint64_t>(gid) * BR;
        auto q_blk = outQ_q.AllocTensor<int8_t>();
        auto s_blk = outQ_s.AllocTensor<float>();

        for (uint32_t rc = 0; rc < BR; rc += RCHUNK) {
            auto x_chunk = inQ.AllocTensor<bfloat16_t>();
            DataCopy(x_chunk, g_x[(row0 + rc) * twoD], RCHUNK * 2 * D);
            inQ.EnQue(x_chunk);

            x_chunk = inQ.DeQue<bfloat16_t>();
            for (uint32_t k = 0; k < RCHUNK; ++k) {
                const uint32_t r = rc + k;
                auto row_in = x_chunk[k * 2 * D];
                Cast(g_f32, row_in, RoundMode::CAST_NONE, D);
                Cast(u_f32, row_in[D], RoundMode::CAST_NONE, D);
                syncv();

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
                Reciprocal(tmp_f32, tmp_f32, D);
                Mul(g_f32, g_f32, u_f32, D);
                syncv();
                Mul(g_f32, g_f32, tmp_f32, D);
                syncv();

                Abs(u_f32, g_f32, D);
                syncv();
                ReduceMax(red_f32, u_f32, tmp_f32, D, false);
                // Vector -> Scalar sync ONLY (no PIPE_ALL flush!)
                event_t ev_vs = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
                SetFlag<HardEvent::V_S>(ev_vs);
                WaitFlag<HardEvent::V_S>(ev_vs);

                float amax = red_f32.GetValue(0);
                float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
                float inv_scale = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                s_blk.SetValue(r, scale);

                // Scalar -> Vector sync before using inv_scale
                event_t ev_sv = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
                SetFlag<HardEvent::S_V>(ev_sv);
                WaitFlag<HardEvent::S_V>(ev_sv);

                Muls(g_f32, g_f32, inv_scale, D);
                syncv();
                Mins(g_f32, g_f32, 127.0f, D);
                syncv();
                Maxs(g_f32, g_f32, -127.0f, D);
                syncv();
                // Direct 2-step cast: fp32 -> fp16 -> int8 (CAST_RINT)!
                Cast(h_f16, g_f32, RoundMode::CAST_NONE, D);
                syncv();
                Cast(q_blk[r * D], h_f16, RoundMode::CAST_RINT, D);
                syncv();
            }
            inQ.FreeTensor(x_chunk);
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
