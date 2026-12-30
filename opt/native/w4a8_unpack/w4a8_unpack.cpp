// High-bandwidth W4A8-ConvRot (asym_w4a8_int8, group_size=16) HBM unpack + transpose kernel for Ascend 910B AIV.
// Uses 128-byte aligned MTE2/MTE3 bursts (TN=128, TK_H=256) with double-buffered pipelines and fused vector ops.
#include "kernel_operator.h"
using namespace AscendC;

constexpr int TN      = 128;
constexpr int TN_SUB  = 32;
constexpr int TK      = 512;
constexpr int TK_H    = 256;      // processed in 2 halves of 256 cols -> 128B bursts for both q and out!
constexpr int TK_H_B  = TK_H / 2; // 128 bytes per row of q_half
constexpr int TK_GRP  = TK / 16;  // 32 bytes per row of s_rel (loaded once per 512 cols)
constexpr int SUB_K   = 128;      // 2 sub-blocks per half
constexpr int SUB_Q   = TN_SUB * (SUB_K / 2); // 32 * 64 = 2048 bytes of q
constexpr int SUB_W   = TN_SUB * SUB_K;       // 4096 weights

__aicore__ inline void syncv() { PipeBarrier<PIPE_V>(); }

extern "C" __global__ __aicore__ void magi2_w4a8_unpack_kn(
    GM_ADDR q_gm, GM_ADDR sr_gm, GM_ADDR cb_gm, GM_ADDR fp8_gm, GM_ADDR out_gm,
    uint32_t E, uint32_t N, uint32_t K) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQ_q;    // 2 * 16KB = 32 KB (128x128 u8, 128B bursts)
    TQue<QuePosition::VECIN, 2> inQ_sr;   // 2 * 4KB  =  8 KB (128x32 u8)
    TQue<QuePosition::VECOUT, 2> outQ;    // 2 * 32KB = 64 KB (256x128 i8, 128B bursts!)
    TBuf<TPosition::VECCALC> constBuf;    // 27.25 KB
    TBuf<TPosition::VECCALC> workBuf;     // 50 KB -> total ~181 KB <= 192 KB UB

    pipe.InitBuffer(inQ_q, 2, TN * TK_H_B);
    pipe.InitBuffer(inQ_sr, 2, TN * TK_GRP);
    pipe.InitBuffer(outQ, 2, TK_H * TN);

    constexpr uint32_t OFF_CB    = 0;
    constexpr uint32_t OFF_LO    = 256;
    constexpr uint32_t OFF_HI    = OFF_LO + 1024;
    constexpr uint32_t OFF_FP8   = OFF_HI + 1024;
    constexpr uint32_t OFF_BCAST = OFF_FP8 + 1024;
    constexpr uint32_t OFF_TRANS = OFF_BCAST + SUB_Q * 4;
    constexpr uint32_t CONST_SZ  = OFF_TRANS + SUB_W * 4;
    pipe.InitBuffer(constBuf, CONST_SZ);

    constexpr uint32_t W_QSUB   = 0;                         // 2 KB
    constexpr uint32_t W_SRALL  = W_QSUB + SUB_Q;            // 4 KB (32 x 32 float)
    constexpr uint32_t W_AB     = W_SRALL + TN_SUB * TK_GRP * 4; // 16 KB (buf_a 8KB + buf_b 8KB contiguous!)
    constexpr uint32_t W_C      = W_AB + SUB_W * 4;          // 8 KB
    constexpr uint32_t W_F16B   = W_C + SUB_Q * 4;           // 8 KB
    constexpr uint32_t W_F16T   = W_F16B + SUB_W * 2;        // 8 KB
    constexpr uint32_t W_OUTSUB = W_F16T + SUB_W * 2;        // 4 KB (128 x 32 int8)
    constexpr uint32_t WORK_SZ  = W_OUTSUB + SUB_W;          // 50 KB
    pipe.InitBuffer(workBuf, WORK_SZ);

    auto cbase = constBuf.Get<uint8_t>();
    auto cb_ub = cbase[OFF_CB].ReinterpretCast<float>();
    auto lo_lut = cbase[OFF_LO].ReinterpretCast<float>();
    auto hi_lut = cbase[OFF_HI].ReinterpretCast<float>();
    auto fp8_ub = cbase[OFF_FP8].ReinterpretCast<float>();
    auto bcast8_off = cbase[OFF_BCAST].ReinterpretCast<uint32_t>();
    auto trans_off = cbase[OFF_TRANS].ReinterpretCast<uint32_t>();

    GlobalTensor<float> g_cb, g_fp8;
    g_cb.SetGlobalBuffer((__gm__ float *)cb_gm);
    g_fp8.SetGlobalBuffer((__gm__ float *)fp8_gm);

    DataCopy(cb_ub, g_cb, 16);
    DataCopy(fp8_ub, g_fp8, 256);
    PipeBarrier<PIPE_ALL>();

    for (int b = 0; b < 256; ++b) {
        lo_lut.SetValue(b, cb_ub.GetValue(b & 15));
        hi_lut.SetValue(b, cb_ub.GetValue(b >> 4));
    }
    for (uint32_t r = 0; r < TN_SUB; ++r) {
        for (uint32_t c = 0; c < 64; ++c) {
            bcast8_off.SetValue(r * 64 + c, ((r << 5) + (c >> 3)) << 2);
        }
    }
    for (uint32_t k = 0; k < SUB_K; ++k) {
        uint32_t c = k >> 1;
        uint32_t hi_off = (k & 1) << 11;
        for (uint32_t r = 0; r < TN_SUB; ++r) {
            trans_off.SetValue((k << 5) + r, (hi_off + (r << 6) + c) << 1);
        }
    }
    PipeBarrier<PIPE_ALL>();

    auto wbase = workBuf.Get<uint8_t>();
    auto q_sub_u8 = wbase[W_QSUB];
    auto sr_all_f32 = wbase[W_SRALL].ReinterpretCast<float>();
    auto buf_ab = wbase[W_AB].ReinterpretCast<float>();
    auto buf_a = buf_ab;
    auto buf_b = buf_ab[SUB_Q];
    auto buf_c = wbase[W_C].ReinterpretCast<float>();
    auto f16_both = wbase[W_F16B].ReinterpretCast<half>();
    auto f16_lo = f16_both;
    auto f16_hi = f16_both[SUB_Q];
    auto f16_T = wbase[W_F16T].ReinterpretCast<half>();
    auto out_sub = wbase[W_OUTSUB].ReinterpretCast<int8_t>();

    GlobalTensor<uint8_t> g_q, g_sr;
    GlobalTensor<int8_t> g_out;
    g_q.SetGlobalBuffer((__gm__ uint8_t *)q_gm);
    g_sr.SetGlobalBuffer((__gm__ uint8_t *)sr_gm);
    g_out.SetGlobalBuffer((__gm__ int8_t *)out_gm);

    const uint32_t tiles_n = N / TN;
    const uint32_t tiles_k = K / TK;
    const uint32_t tiles_per_e = tiles_n * tiles_k;
    const uint32_t total_tiles = E * tiles_per_e;

    const uint16_t q_src_stride = static_cast<uint16_t>((K / 2 - TK_H_B) / 32);
    const uint16_t sr_src_stride = static_cast<uint16_t>((K / 16 - TK_GRP) / 32);
    const uint16_t out_dst_stride = static_cast<uint16_t>((N - TN) / 32);

    DataCopyParams cp_q{static_cast<uint16_t>(TN), static_cast<uint16_t>(TK_H_B / 32), q_src_stride, 0};     // 128B bursts!
    DataCopyParams cp_sr{static_cast<uint16_t>(TN), static_cast<uint16_t>(TK_GRP / 32), sr_src_stride, 0};
    DataCopyParams cp_out{static_cast<uint16_t>(TK_H), static_cast<uint16_t>(TN / 32), 0, out_dst_stride};    // 128B bursts!
    DataCopyParams cp_qsub{static_cast<uint16_t>(TN_SUB), 2, 2, 0};      // 32 rows x 64B out of 128B row stride
    DataCopyParams cp_outsub{static_cast<uint16_t>(SUB_K), 1, 0, 3};     // 128 rows x 32B into 128B row stride

    const uint32_t core_id = GetBlockIdx();
    const uint32_t core_num = GetBlockNum();

    for (uint32_t tid = core_id; tid < total_tiles; tid += core_num) {
        const uint32_t e = tid / tiles_per_e;
        const uint32_t rem = tid - e * tiles_per_e;
        const uint32_t tn = rem / tiles_k;
        const uint32_t tk = rem - tn * tiles_k;
        const uint64_t n0 = static_cast<uint64_t>(tn) * TN;
        const uint64_t k0 = static_cast<uint64_t>(tk) * TK;

        const uint64_t sr_off_gm = ((static_cast<uint64_t>(e) * N + n0) * (K / 16)) + (k0 / 16);
        auto sr_tile = inQ_sr.AllocTensor<uint8_t>();
        DataCopy(sr_tile, g_sr[sr_off_gm], cp_sr);
        inQ_sr.EnQue(sr_tile);
        sr_tile = inQ_sr.DeQue<uint8_t>();

        for (uint32_t kh = 0; kh < 2; ++kh) {
            const uint64_t k_base = k0 + kh * TK_H;
            const uint64_t q_off_gm = ((static_cast<uint64_t>(e) * N + n0) * (K / 2)) + (k_base / 2);
            const uint64_t out_off_gm = ((static_cast<uint64_t>(e) * K + k_base) * N) + n0;

            auto q_tile = inQ_q.AllocTensor<uint8_t>();
            DataCopy(q_tile, g_q[q_off_gm], cp_q);
            inQ_q.EnQue(q_tile);

            q_tile = inQ_q.DeQue<uint8_t>();
            auto out_tile = outQ.AllocTensor<int8_t>();

            for (uint32_t rb = 0; rb < 4; ++rb) {
                // Decode 32x32=1024 FP8 s_rel bytes for row-strip rb
                Cast(f16_lo, sr_tile[rb * TN_SUB * TK_GRP], RoundMode::CAST_NONE, TN_SUB * TK_GRP);
                syncv();
                auto sr_i32 = buf_c.ReinterpretCast<int32_t>();
                Cast(sr_i32, f16_lo, RoundMode::CAST_TRUNC, TN_SUB * TK_GRP);
                syncv();
                ShiftLeft(sr_i32, sr_i32, int32_t(2), TN_SUB * TK_GRP);
                syncv();
                Gather(sr_all_f32, fp8_ub, sr_i32.ReinterpretCast<uint32_t>(), uint32_t(0), TN_SUB * TK_GRP);
                syncv();

                auto q_strip = q_tile[rb * TN_SUB * TK_H_B];
                for (uint32_t s = 0; s < 2; ++s) {
                    const uint32_t sr_base = (kh * 2 + s) * 32;
                    DataCopy(q_sub_u8, q_strip[s * 64], cp_qsub);
                    syncv();

                    Cast(f16_lo, q_sub_u8, RoundMode::CAST_NONE, SUB_Q);
                    syncv();
                    auto q_i32 = buf_c.ReinterpretCast<int32_t>();
                    Cast(q_i32, f16_lo, RoundMode::CAST_TRUNC, SUB_Q);
                    syncv();
                    ShiftLeft(q_i32, q_i32, int32_t(2), SUB_Q);
                    syncv();

                    Gather(buf_a, lo_lut, q_i32.ReinterpretCast<uint32_t>(), uint32_t(0), SUB_Q);
                    Gather(buf_b, hi_lut, q_i32.ReinterpretCast<uint32_t>(), uint32_t(0), SUB_Q);
                    syncv();

                    Gather(buf_c, sr_all_f32, bcast8_off, sr_base, SUB_Q);
                    syncv();

                    Mul(buf_a, buf_a, buf_c, SUB_Q);
                    Mul(buf_b, buf_b, buf_c, SUB_Q);
                    syncv();

                    // Contiguous 4096-wide clamp!
                    Mins(buf_ab, buf_ab, 127.0f, SUB_W);
                    syncv();
                    Maxs(buf_ab, buf_ab, -127.0f, SUB_W);
                    syncv();

                    // Round-to-nearest-even (reuse f16_both+f16_T = 16KB for 4096 int32s -> 1 pass!)
                    auto r_i32 = f16_both.ReinterpretCast<int32_t>();
                    Cast(r_i32, buf_ab, RoundMode::CAST_RINT, SUB_W);
                    syncv();
                    Cast(buf_ab, r_i32, RoundMode::CAST_NONE, SUB_W);
                    syncv();
                    Cast(f16_both, buf_ab, RoundMode::CAST_NONE, SUB_W);
                    syncv();

                    Gather(f16_T, f16_both, trans_off, uint32_t(0), SUB_W);
                    syncv();

                    Cast(out_sub, f16_T, RoundMode::CAST_TRUNC, SUB_W);
                    syncv();

                    // Copy 128 x 32 int8 into out_tile[s*128 : (s+1)*128, rb*32 : (rb+1)*32]
                    DataCopy(out_tile[s * SUB_K * TN + rb * TN_SUB], out_sub, cp_outsub);
                    syncv();
                }
            }

            inQ_q.FreeTensor(q_tile);
            outQ.EnQue(out_tile);

            out_tile = outQ.DeQue<int8_t>();
            DataCopy(g_out[out_off_gm], out_tile, cp_out);
            outQ.FreeTensor(out_tile);
        }

        inQ_sr.FreeTensor(sr_tile);
    }
}
