#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void syncv() { PipeBarrier<PIPE_V>(); }

extern "C" __global__ __aicore__ void magi2_mhc_mix_post(
    GM_ADDR s_gm, GM_ADDR o_gm, GM_ADDR hp_gm, GM_ADDR hr_gm, GM_ADDR y_gm,
    uint32_t T, uint32_t C) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t BC = 2048;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQ_s;
    TQue<QuePosition::VECIN, 2> inQ_o;
    TQue<QuePosition::VECOUT, 2> outQ_y;
    TBuf<TPosition::VECCALC> workBuf;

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
    auto hp_ub = wbase[6 * BC * 4].ReinterpretCast<float>();
    auto hr_ub = wbase[6 * BC * 4 + 64].ReinterpretCast<float>();

    GlobalTensor<bfloat16_t> g_s, g_o, g_y;
    GlobalTensor<float> g_hp, g_hr;
    g_s.SetGlobalBuffer((__gm__ bfloat16_t *)s_gm);
    g_o.SetGlobalBuffer((__gm__ bfloat16_t *)o_gm);
    g_y.SetGlobalBuffer((__gm__ bfloat16_t *)y_gm);
    g_hp.SetGlobalBuffer((__gm__ float *)hp_gm);
    g_hr.SetGlobalBuffer((__gm__ float *)hr_gm);

    const uint32_t c_tiles = C / BC;
    const uint16_t s_stride = static_cast<uint16_t>((C - BC) * 2 / 32);
    DataCopyParams cp_s_in{4, static_cast<uint16_t>(BC * 2 / 32), s_stride, 0};
    DataCopyParams cp_y_out{4, static_cast<uint16_t>(BC * 2 / 32), 0, s_stride};

    const uint32_t core_id = GetBlockIdx();
    const uint32_t core_num = GetBlockNum();

    for (uint32_t t = core_id; t < T; t += core_num) {
        const uint32_t t_even = t & ~1u;
        const uint32_t hp_lane = (t & 1u) * 4u;
        DataCopy(hp_ub, g_hp[static_cast<uint64_t>(t_even) * 4], 8);
        DataCopy(hr_ub, g_hr[static_cast<uint64_t>(t) * 16], 16);
        PipeBarrier<PIPE_ALL>();

        float p[4], r[4][4];
        for (int i = 0; i < 4; ++i) {
            p[i] = hp_ub.GetValue(hp_lane + i);
            for (int j = 0; j < 4; ++j) r[i][j] = hr_ub.GetValue(i * 4 + j);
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
                Muls(acc, s0_f, r[i][0], BC); syncv();
                Axpy(acc, s1_f, r[i][1], BC); syncv();
                Axpy(acc, s2_f, r[i][2], BC); syncv();
                Axpy(acc, s3_f, r[i][3], BC); syncv();
                Axpy(acc, o_f,  p[i],    BC); syncv();
                Cast(y_tile[i * BC], acc, RoundMode::CAST_RINT, BC); syncv();
            }

            outQ_y.EnQue(y_tile);
            y_tile = outQ_y.DeQue<bfloat16_t>();
            DataCopy(g_y[s_tok_base + c0], y_tile, cp_y_out);
            outQ_y.FreeTensor(y_tile);
        }
    }
}
