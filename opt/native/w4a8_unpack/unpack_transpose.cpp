// High-throughput Ascend 910B3 AIV kernels for W4A8-ConvRot (asym_w4a8_int8):
//   1. w4a8_unpack_transpose:        bit-exact FP32 -> ND [E, K, N] int8
//   2. w4a8_unpack_transpose_nz:     bit-exact FP32 -> direct FRACTAL_NZ [E, N/32, K, 32] int8
//   3. w4a8_unpack_transpose_nz_f16: single-Gather FP16 -> direct FRACTAL_NZ [E, N/32, K, 32] int8
// Requires N % 64 == 0 and K % 512 == 0.
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t TN = 64;
constexpr uint32_t TK = 512;
constexpr uint32_t HALF_TK = TK / 2;   // 256 bytes/row
constexpr uint32_t GRP_TK = TK / 16;   // 32 bytes/row
constexpr uint32_t Q_TILE_BYTES = TN * HALF_TK;   // 16384 B
constexpr uint32_t SR_TILE_BYTES = TN * GRP_TK;   // 2048 B
constexpr uint32_t IN_TILE_BYTES = Q_TILE_BYTES + SR_TILE_BYTES; // 18432 B
constexpr uint32_t OUT_TILE_BYTES = TK * TN;      // 32768 B
constexpr uint32_t NZ_HALF_BYTES = TK * 32;       // 16384 B
constexpr uint32_t SUB_N = 16;
constexpr uint32_t SUB_Q = SUB_N * HALF_TK;       // 4096
constexpr uint32_t SUB_K = SUB_N * TK;            // 8192
constexpr uint32_t SUB_SR = SUB_N * GRP_TK;       // 512

template <bool OUT_NZ>
class W4A8UnpackFP32 {
public:
    __aicore__ inline W4A8UnpackFP32() {}

    __aicore__ inline void Init(
        GM_ADDR q_addr, GM_ADDR sr_addr, GM_ADDR cb_addr, GM_ADDR fp8_addr, GM_ADDR out_addr,
        uint32_t E, uint32_t N, uint32_t K
    ) {
        this->E = E;
        this->N = N;
        this->K = K;
        this->halfK = K >> 1;
        this->grpK = K >> 4;
        this->nBlks = N >> 5;
        this->nTiles = N / TN;
        this->kTiles = K / TK;
        this->nkTiles = this->nTiles * this->kTiles;
        this->totalTiles = (uint64_t)E * this->nkTiles;

        qGm.SetGlobalBuffer((__gm__ uint8_t*)q_addr);
        srGm.SetGlobalBuffer((__gm__ uint8_t*)sr_addr);
        cbGm.SetGlobalBuffer((__gm__ float*)cb_addr, 16);
        fp8Gm.SetGlobalBuffer((__gm__ float*)fp8_addr, 256);
        outGm.SetGlobalBuffer((__gm__ int8_t*)out_addr);

        pipe.InitBuffer(inQueue, 2, IN_TILE_BYTES);
        pipe.InitBuffer(outQueue, 2, OUT_TILE_BYTES);

        pipe.InitBuffer(cbLoBuf, 256 * sizeof(float));
        pipe.InitBuffer(cbHiBuf, 256 * sizeof(float));
        pipe.InitBuffer(fp8Buf, 256 * sizeof(float));

        pipe.InitBuffer(offBuf, SUB_Q * sizeof(int32_t));
        pipe.InitBuffer(valBuf, SUB_Q * sizeof(float));
        pipe.InitBuffer(srBcastBuf, SUB_Q * sizeof(float));
        pipe.InitBuffer(tmpF16Buf, SUB_Q * sizeof(half));
        pipe.InitBuffer(tmpI16Buf, SUB_Q * sizeof(int16_t));
        pipe.InitBuffer(i8Buf, SUB_Q * sizeof(int8_t));
        pipe.InitBuffer(srF32Buf, SUB_SR * sizeof(float));

        fp8Ub = fp8Buf.Get<float>();
        cbLoUb = cbLoBuf.Get<float>();
        cbHiUb = cbHiBuf.Get<float>();
        auto cbRaw = srF32Buf.Get<float>();

        DataCopy(fp8Ub, fp8Gm, 256);
        DataCopy(cbRaw, cbGm, 16);
        PipeBarrier<PIPE_ALL>();

        float cbLocal[16];
        for (uint32_t i = 0; i < 16; ++i) cbLocal[i] = cbRaw.GetValue(i);
        for (uint32_t b = 0; b < 256; ++b) {
            cbLoUb.SetValue(b, cbLocal[b & 15u]);
            cbHiUb.SetValue(b, cbLocal[b >> 4]);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        const uint32_t bid = GetBlockIdx();
        const uint32_t bnum = GetBlockNum();
        for (uint64_t tid = bid; tid < totalTiles; tid += bnum) {
            const uint32_t e = (uint32_t)(tid / nkTiles);
            const uint32_t rem = (uint32_t)(tid - (uint64_t)e * nkTiles);
            const uint32_t nt = rem / kTiles;
            const uint32_t kt = rem - nt * kTiles;
            CopyIn(e, nt, kt);
            Compute();
            CopyOut(e, nt, kt);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t e, uint32_t nt, uint32_t kt) {
        LocalTensor<uint8_t> inLoc = inQueue.AllocTensor<uint8_t>();
        const uint64_t rowBase = (uint64_t)e * N + (uint64_t)nt * TN;
        const uint64_t qOff = rowBase * halfK + (uint64_t)kt * HALF_TK;
        const uint64_t srOff = rowBase * grpK + (uint64_t)kt * GRP_TK;

        DataCopyParams qParams((uint16_t)TN, (uint16_t)(HALF_TK >> 5), (uint16_t)((halfK - HALF_TK) >> 5), 0);
        DataCopyParams srParams((uint16_t)TN, (uint16_t)(GRP_TK >> 5), (uint16_t)((grpK - GRP_TK) >> 5), 0);
        DataCopy(inLoc, qGm[qOff], qParams);
        DataCopy(inLoc[Q_TILE_BYTES], srGm[srOff], srParams);
        inQueue.EnQue(inLoc);
    }

    __aicore__ inline void Compute() {
        LocalTensor<uint8_t> inLoc = inQueue.DeQue<uint8_t>();
        LocalTensor<int8_t> outLoc = outQueue.AllocTensor<int8_t>();

        LocalTensor<int32_t> offI32 = offBuf.Get<int32_t>();
        LocalTensor<uint32_t> offU32 = offI32.ReinterpretCast<uint32_t>();
        LocalTensor<float> valF32 = valBuf.Get<float>();
        LocalTensor<float> srBcast = srBcastBuf.Get<float>();
        LocalTensor<half> tmpF16 = tmpF16Buf.Get<half>();
        LocalTensor<int16_t> tmpI16 = tmpI16Buf.Get<int16_t>();
        LocalTensor<int8_t> i8Loc = i8Buf.Get<int8_t>();
        LocalTensor<float> srF32 = srF32Buf.Get<float>();

        uint64_t srcList[16];
        for (uint32_t r = 0; r < 16; ++r) {
            srcList[r] = (uint64_t)i8Loc[r * HALF_TK].GetPhyAddr();
        }

        for (uint32_t nq = 0; nq < 4; ++nq) {
            LocalTensor<uint8_t> qSub = inLoc[nq * SUB_Q];
            LocalTensor<uint8_t> srSub = inLoc[Q_TILE_BYTES + nq * SUB_SR];

            Cast(tmpF16, srSub, RoundMode::CAST_NONE, SUB_SR);
            PipeBarrier<PIPE_V>();
            Cast(offI32, tmpF16, RoundMode::CAST_RINT, SUB_SR);
            PipeBarrier<PIPE_V>();
            Muls(offI32, offI32, (int32_t)4, SUB_SR);
            PipeBarrier<PIPE_V>();
            Gather(srF32, fp8Ub, offU32, (uint32_t)0, (uint64_t)64, (uint8_t)8, (uint16_t)8);
            PipeBarrier<PIPE_V>();
            Brcb(srBcast, srF32, (uint8_t)64, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();

            Cast(tmpF16, qSub, RoundMode::CAST_NONE, SUB_Q);
            PipeBarrier<PIPE_V>();
            Cast(offI32, tmpF16, RoundMode::CAST_RINT, SUB_Q);
            PipeBarrier<PIPE_V>();
            Muls(offI32, offI32, (int32_t)4, SUB_Q);
            PipeBarrier<PIPE_V>();

            const bool dstHi = (nq & 1u) != 0;
            const uint32_t nzHalfBase = (nq >= 2) ? NZ_HALF_BYTES : 0u;
            const uint32_t ndColOff = (nq >= 2) ? 32u : 0u;
            constexpr uint32_t rowStride = OUT_NZ ? 32u : TN;
            constexpr uint16_t dstRepStride = OUT_NZ ? 64u : 128u;

            for (uint32_t isHi = 0; isHi < 2; ++isHi) {
                Gather(valF32, isHi ? cbHiUb : cbLoUb, offU32, (uint32_t)0, (uint64_t)64, (uint8_t)64, (uint16_t)8);
                PipeBarrier<PIPE_V>();
                Mul(valF32, valF32, srBcast, SUB_Q);
                PipeBarrier<PIPE_V>();
                Mins(valF32, valF32, 127.0f, SUB_Q);
                PipeBarrier<PIPE_V>();
                Maxs(valF32, valF32, -127.0f, SUB_Q);
                PipeBarrier<PIPE_V>();
                Cast(tmpI16, valF32, RoundMode::CAST_RINT, SUB_Q);
                PipeBarrier<PIPE_V>();
                Cast(tmpF16, tmpI16, RoundMode::CAST_NONE, SUB_Q);
                PipeBarrier<PIPE_V>();
                Cast(i8Loc, tmpF16, RoundMode::CAST_RINT, SUB_Q);
                PipeBarrier<PIPE_V>();

                uint64_t dstList0[16];
                uint64_t dstList1[16];
                const uint32_t baseOff = OUT_NZ ? nzHalfBase : ndColOff;
                for (uint32_t c = 0; c < 16; ++c) {
                    dstList0[c] = (uint64_t)outLoc[baseOff + (2u * c + isHi) * rowStride].GetPhyAddr();
                    dstList1[c] = (uint64_t)outLoc[baseOff + (32u + 2u * c + isHi) * rowStride].GetPhyAddr();
                }
                TransDataTo5HD<int8_t>(dstList0, srcList, TransDataTo5HDParams(dstHi, false, 8, dstRepStride, 1));
                TransDataTo5HD<int8_t>(dstList1, srcList, TransDataTo5HDParams(dstHi, true, 8, dstRepStride, 1));
                PipeBarrier<PIPE_V>();
            }
        }

        outQueue.EnQue(outLoc);
        inQueue.FreeTensor(inLoc);
    }

    __aicore__ inline void CopyOut(uint32_t e, uint32_t nt, uint32_t kt) {
        LocalTensor<int8_t> outLoc = outQueue.DeQue<int8_t>();
        if constexpr (OUT_NZ) {
            const uint64_t blk0 = (uint64_t)e * nBlks + (uint64_t)nt * 2u;
            const uint64_t off0 = (blk0 * K + (uint64_t)kt * TK) * 32u;
            const uint64_t off1 = ((blk0 + 1u) * K + (uint64_t)kt * TK) * 32u;
            DataCopy(outGm[off0], outLoc[0], NZ_HALF_BYTES);
            DataCopy(outGm[off1], outLoc[NZ_HALF_BYTES], NZ_HALF_BYTES);
        } else {
            const uint64_t outOff = ((uint64_t)e * K + (uint64_t)kt * TK) * N + (uint64_t)nt * TN;
            DataCopyParams outParams((uint16_t)TK, (uint16_t)(TN >> 5), 0, (uint16_t)((N - TN) >> 5));
            DataCopy(outGm[outOff], outLoc, outParams);
        }
        outQueue.FreeTensor(outLoc);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inQueue;
    TQue<TPosition::VECOUT, 2> outQueue;
    TBuf<TPosition::VECCALC> cbLoBuf, cbHiBuf, fp8Buf;
    TBuf<TPosition::VECCALC> offBuf, valBuf, srBcastBuf, tmpF16Buf, tmpI16Buf, i8Buf, srF32Buf;
    LocalTensor<float> cbLoUb, cbHiUb, fp8Ub;
    GlobalTensor<uint8_t> qGm, srGm;
    GlobalTensor<float> cbGm, fp8Gm;
    GlobalTensor<int8_t> outGm;
    uint32_t E = 0, N = 0, K = 0, halfK = 0, grpK = 0, nBlks = 0, nTiles = 0, kTiles = 0, nkTiles = 0;
    uint64_t totalTiles = 0;
};

// Ultra-fast single-Gather FP16 unpack directly into FRACTAL_NZ [E, N/32, K, 32] int8!
class W4A8UnpackNZFP16 {
public:
    __aicore__ inline W4A8UnpackNZFP16() {}

    __aicore__ inline void Init(
        GM_ADDR q_addr, GM_ADDR sr_addr, GM_ADDR cb_addr, GM_ADDR fp8_addr, GM_ADDR out_addr,
        uint32_t E, uint32_t N, uint32_t K
    ) {
        this->E = E;
        this->N = N;
        this->K = K;
        this->halfK = K >> 1;
        this->grpK = K >> 4;
        this->nBlks = N >> 5;
        this->nTiles = N / TN;
        this->kTiles = K / TK;
        this->nkTiles = this->nTiles * this->kTiles;
        this->totalTiles = (uint64_t)E * this->nkTiles;

        qGm.SetGlobalBuffer((__gm__ uint8_t*)q_addr);
        srGm.SetGlobalBuffer((__gm__ uint8_t*)sr_addr);
        cbGm.SetGlobalBuffer((__gm__ float*)cb_addr, 16);
        fp8Gm.SetGlobalBuffer((__gm__ float*)fp8_addr, 256);
        outGm.SetGlobalBuffer((__gm__ int8_t*)out_addr);

        pipe.InitBuffer(inQueue, 2, IN_TILE_BYTES);       // 36 KB
        pipe.InitBuffer(outQueue, 2, OUT_TILE_BYTES);     // 64 KB
        pipe.InitBuffer(pairLutBuf, 256 * sizeof(uint32_t)); // 1 KB
        pipe.InitBuffer(fp8F16Buf, 256 * sizeof(half));   // 0.5 KB

        pipe.InitBuffer(offBuf, SUB_Q * sizeof(int32_t));      // 16 KB
        pipe.InitBuffer(valF16Buf, SUB_K * sizeof(half));      // 16 KB
        pipe.InitBuffer(srBcastBuf, SUB_K * sizeof(half));     // 16 KB
        pipe.InitBuffer(tmpF16Buf, SUB_Q * sizeof(half));      // 8 KB
        pipe.InitBuffer(i8Buf, SUB_K * sizeof(int8_t));        // 8 KB
        pipe.InitBuffer(srF16Buf, SUB_SR * sizeof(half));      // 1 KB
        // Total UB = 166.5 KB < 192 KB

        pairLutUb = pairLutBuf.Get<uint32_t>();
        fp8F16Ub = fp8F16Buf.Get<half>();

        // Load fp8 (256 f32) and codebook (16 f32) into temporary valF16Buf (16KB), convert to half
        auto tmpF32 = valF16Buf.Get<float>();
        DataCopy(tmpF32, fp8Gm, 256);
        DataCopy(tmpF32[256], cbGm, 16);
        PipeBarrier<PIPE_ALL>();

        auto cbF16 = srF16Buf.Get<half>();
        Cast(fp8F16Ub, tmpF32, RoundMode::CAST_NONE, 256);
        Cast(cbF16, tmpF32[256], RoundMode::CAST_NONE, 16);
        PipeBarrier<PIPE_ALL>();

        auto cbU16 = cbF16.ReinterpretCast<uint16_t>();
        uint16_t cbBits[16];
        for (uint32_t i = 0; i < 16; ++i) cbBits[i] = cbU16.GetValue(i);
        for (uint32_t b = 0; b < 256; ++b) {
            uint32_t packed = (uint32_t)cbBits[b & 15u] | ((uint32_t)cbBits[b >> 4] << 16);
            pairLutUb.SetValue(b, packed);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        const uint32_t bid = GetBlockIdx();
        const uint32_t bnum = GetBlockNum();
        for (uint64_t tid = bid; tid < totalTiles; tid += bnum) {
            const uint32_t e = (uint32_t)(tid / nkTiles);
            const uint32_t rem = (uint32_t)(tid - (uint64_t)e * nkTiles);
            const uint32_t nt = rem / kTiles;
            const uint32_t kt = rem - nt * kTiles;
            CopyIn(e, nt, kt);
            Compute();
            CopyOut(e, nt, kt);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t e, uint32_t nt, uint32_t kt) {
        LocalTensor<uint8_t> inLoc = inQueue.AllocTensor<uint8_t>();
        const uint64_t rowBase = (uint64_t)e * N + (uint64_t)nt * TN;
        const uint64_t qOff = rowBase * halfK + (uint64_t)kt * HALF_TK;
        const uint64_t srOff = rowBase * grpK + (uint64_t)kt * GRP_TK;

        DataCopyParams qParams((uint16_t)TN, (uint16_t)(HALF_TK >> 5), (uint16_t)((halfK - HALF_TK) >> 5), 0);
        DataCopyParams srParams((uint16_t)TN, (uint16_t)(GRP_TK >> 5), (uint16_t)((grpK - GRP_TK) >> 5), 0);
        DataCopy(inLoc, qGm[qOff], qParams);
        DataCopy(inLoc[Q_TILE_BYTES], srGm[srOff], srParams);
        inQueue.EnQue(inLoc);
    }

    __aicore__ inline void Compute() {
        LocalTensor<uint8_t> inLoc = inQueue.DeQue<uint8_t>();
        LocalTensor<int8_t> outLoc = outQueue.AllocTensor<int8_t>();

        LocalTensor<int32_t> offI32 = offBuf.Get<int32_t>();
        LocalTensor<uint32_t> offU32 = offI32.ReinterpretCast<uint32_t>();
        LocalTensor<half> valF16 = valF16Buf.Get<half>();
        LocalTensor<uint32_t> valU32 = valF16.ReinterpretCast<uint32_t>();
        LocalTensor<half> srBcast = srBcastBuf.Get<half>();
        LocalTensor<half> tmpF16 = tmpF16Buf.Get<half>();
        LocalTensor<int8_t> i8Loc = i8Buf.Get<int8_t>();
        LocalTensor<half> srF16 = srF16Buf.Get<half>();

        uint64_t srcList[16];
        for (uint32_t r = 0; r < 16; ++r) {
            srcList[r] = (uint64_t)i8Loc[r * TK].GetPhyAddr();
        }

        const half pos127 = (half)127.0f;
        const half neg127 = (half)-127.0f;

        for (uint32_t nq = 0; nq < 4; ++nq) {
            LocalTensor<uint8_t> qSub = inLoc[nq * SUB_Q];
            LocalTensor<uint8_t> srSub = inLoc[Q_TILE_BYTES + nq * SUB_SR];

            // 1) Decode 512 FP8 scales -> half -> Brcb each to 16 halfs (8192 total)
            Cast(tmpF16, srSub, RoundMode::CAST_NONE, SUB_SR);
            PipeBarrier<PIPE_V>();
            Cast(offI32, tmpF16, RoundMode::CAST_RINT, SUB_SR);
            PipeBarrier<PIPE_V>();
            Muls(offI32, offI32, (int32_t)2, SUB_SR);
            PipeBarrier<PIPE_V>();
            Gather(srF16, fp8F16Ub, offU32, (uint32_t)0, (uint64_t)128, (uint8_t)4, (uint16_t)8);
            PipeBarrier<PIPE_V>();
            Brcb(srBcast, srF16, (uint8_t)64, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();

            // 2) Single Gather<uint32_t> unpacks 4096 bytes -> 8192 interleaved halfs!
            Cast(tmpF16, qSub, RoundMode::CAST_NONE, SUB_Q);
            PipeBarrier<PIPE_V>();
            Cast(offI32, tmpF16, RoundMode::CAST_RINT, SUB_Q);
            PipeBarrier<PIPE_V>();
            Muls(offI32, offI32, (int32_t)4, SUB_Q);
            PipeBarrier<PIPE_V>();
            Gather(valU32, pairLutUb, offU32, (uint32_t)0, (uint64_t)64, (uint8_t)64, (uint16_t)8);
            PipeBarrier<PIPE_V>();

            // 3) Scale, clamp, round to int8 in FP16 SIMD (128 elems/repeat!)
            Mul(valF16, valF16, srBcast, SUB_K);
            PipeBarrier<PIPE_V>();
            Mins(valF16, valF16, pos127, SUB_K);
            PipeBarrier<PIPE_V>();
            Maxs(valF16, valF16, neg127, SUB_K);
            PipeBarrier<PIPE_V>();
            Cast(i8Loc, valF16, RoundMode::CAST_RINT, SUB_K);
            PipeBarrier<PIPE_V>();

            // 4) Transpose i8Loc[16, 512] -> outLoc[nzHalf, 512, 32] in just 2 TransData calls!
            const bool dstHi = (nq & 1u) != 0;
            const uint32_t baseOff = (nq >= 2) ? NZ_HALF_BYTES : 0u;
            uint64_t dstList0[16];
            uint64_t dstList1[16];
            for (uint32_t c = 0; c < 16; ++c) {
                dstList0[c] = (uint64_t)outLoc[baseOff + c * 32u].GetPhyAddr();
                dstList1[c] = (uint64_t)outLoc[baseOff + (16u + c) * 32u].GetPhyAddr();
            }
            TransDataTo5HD<int8_t>(dstList0, srcList, TransDataTo5HDParams(dstHi, false, 16, 32, 1));
            TransDataTo5HD<int8_t>(dstList1, srcList, TransDataTo5HDParams(dstHi, true, 16, 32, 1));
            PipeBarrier<PIPE_V>();
        }

        outQueue.EnQue(outLoc);
        inQueue.FreeTensor(inLoc);
    }

    __aicore__ inline void CopyOut(uint32_t e, uint32_t nt, uint32_t kt) {
        LocalTensor<int8_t> outLoc = outQueue.DeQue<int8_t>();
        const uint64_t blk0 = (uint64_t)e * nBlks + (uint64_t)nt * 2u;
        const uint64_t off0 = (blk0 * K + (uint64_t)kt * TK) * 32u;
        const uint64_t off1 = ((blk0 + 1u) * K + (uint64_t)kt * TK) * 32u;
        DataCopy(outGm[off0], outLoc[0], NZ_HALF_BYTES);
        DataCopy(outGm[off1], outLoc[NZ_HALF_BYTES], NZ_HALF_BYTES);
        outQueue.FreeTensor(outLoc);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inQueue;
    TQue<TPosition::VECOUT, 2> outQueue;
    TBuf<TPosition::VECCALC> pairLutBuf, fp8F16Buf;
    TBuf<TPosition::VECCALC> offBuf, valF16Buf, srBcastBuf, tmpF16Buf, i8Buf, srF16Buf;
    LocalTensor<uint32_t> pairLutUb;
    LocalTensor<half> fp8F16Ub;
    GlobalTensor<uint8_t> qGm, srGm;
    GlobalTensor<float> cbGm, fp8Gm;
    GlobalTensor<int8_t> outGm;
    uint32_t E = 0, N = 0, K = 0, halfK = 0, grpK = 0, nBlks = 0, nTiles = 0, kTiles = 0, nkTiles = 0;
    uint64_t totalTiles = 0;
};
} // namespace

extern "C" __global__ __aicore__ void w4a8_unpack_transpose(
    GM_ADDR q, GM_ADDR s_rel, GM_ADDR codebook, GM_ADDR fp8_lut, GM_ADDR out,
    uint32_t E, uint32_t N, uint32_t K, uint32_t mode
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (mode == 2u) {
        W4A8UnpackNZFP16 op;
        op.Init(q, s_rel, codebook, fp8_lut, out, E, N, K);
        op.Process();
    } else if (mode == 1u) {
        W4A8UnpackFP32<true> op;
        op.Init(q, s_rel, codebook, fp8_lut, out, E, N, K);
        op.Process();
    } else {
        W4A8UnpackFP32<false> op;
        op.Init(q, s_rel, codebook, fp8_lut, out, E, N, K);
        op.Process();
    }
}
