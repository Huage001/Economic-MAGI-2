// Fused Ascend 910B3 MIX (AIC Cube + AIV Vector, 1:2) Kernel for LTX-2.5 W8A8 ConvRot-256:
//   x[M, K] (bf16 or fp16, K % 256 == 0, 256 <= K <= 16384)
//     -> AIC Cube:  [M*K/256, 256] @ H_256[256, 256] (FP32 accumulation, H_256 pinned in L1)
//                   -> Fixpipe exact FP32 into L2-resident double-buffered ring (5 MiB << 192 MiB L2)
//     -> AIV Vec:   Exact FP32 Abs -> WholeReduceMax -> symmetric INT8 dynamic quantization
//                   -> (q_out[M, K] int8, s_out[M] fp32)
//
// Why MIX (AIC + AIV) crushes both PyTorch and Pure-AIV FWHT on 910B3:
//   - HBM traffic cut >2x vs PyTorch (only reads x once + writes int8 q once; zero intermediate HBM!)
//   - Uses 20 AIC Cube cores (300 TFLOP/s) for rotation instead of AIV FWHT + transposes
//   - Exact FP32 intermediate from L0C Fixpipe -> AIV Quant: higher accuracy than PyTorch BF16 matmul
//     AND 100% immune to FP16 overflow/underflow across full BF16 range (1e-37 .. 3e38)!
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t SUB_BLOCKS = 64u;                  // 64 x 256 = 16384 elems per AIV sub-tile
constexpr uint32_t SUB_ELEMS = SUB_BLOCKS * 256u;     // 16384 elems
constexpr uint32_t AIC_ELEMS = SUB_ELEMS * 2u;        // 32768 elems per AIC tile (2 AIV sub-tiles)
constexpr uint32_t MAX_ROWS_PER_AIV = 64u;            // K=256 -> 64 rows/AIV, 128 rows/AIC
constexpr uint32_t OUT_S_BYTES = MAX_ROWS_PER_AIV * sizeof(float); // 256 B
constexpr uint32_t OUT_TOTAL_BYTES = SUB_ELEMS + OUT_S_BYTES;      // 16640 B
constexpr uint32_t WORKSPACE_STAGES = 2u;
constexpr uint32_t K_STEP = 64u;                      // 4 K-steps of 64 to cover 256
constexpr uint32_t K_FRACS = K_STEP / 16u;            // 4
constexpr uint32_t N_FRACS = 256u / 16u;              // 16

constexpr uint16_t FLAG_AIC_TO_AIV[WORKSPACE_STAGES] = {0u, 1u};
constexpr uint16_t FLAG_AIV_TO_AIC[WORKSPACE_STAGES] = {2u, 3u};

__aicore__ inline uint32_t GcdU32(uint32_t a, uint32_t b) {
    while (b != 0u) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

template <typename ElemT>
class LtxConvRot256QuantMix {
public:
    __aicore__ inline LtxConvRot256QuantMix() {}

    __aicore__ inline void Run(
        GM_ADDR x_addr, GM_ADDR h_addr, GM_ADDR ws_addr,
        GM_ADDR q_addr, GM_ADDR s_addr,
        uint32_t M, uint32_t K
    ) {
        uint32_t rpa = SUB_ELEMS / K;
        if (rpa > MAX_ROWS_PER_AIV) rpa = MAX_ROWS_PER_AIV;
        if (rpa == 0u) rpa = 1u;
        const uint32_t rowsPerAiv = rpa;
        const uint32_t rowsPerAic = rpa * 2u;
        const uint32_t totalTiles = (M + rowsPerAic - 1u) / rowsPerAic;
        const uint32_t tileGroup = 8u / GcdU32(8u, rowsPerAic);
        const uint32_t totalGroups = (totalTiles + tileGroup - 1u) / tileGroup;

        if ASCEND_IS_AIC {
            RunAic(x_addr, h_addr, ws_addr, M, K, rowsPerAiv, rowsPerAic, totalTiles, tileGroup, totalGroups);
        }
        if ASCEND_IS_AIV {
            RunAiv(ws_addr, q_addr, s_addr, M, K, rowsPerAiv, rowsPerAic, totalTiles, tileGroup, totalGroups);
        }
    }

private:
    __aicore__ inline void ComputeSubTileAic(
        TPipe& pipe,
        TQue<TPosition::A1, 2>& aL1Queue,
        TQue<TPosition::A2, 2>& aL0AQueue,
        TQue<TPosition::B2, 2>& bL0BQueue,
        TQue<TPosition::CO1, 2>& cL0CQueue,
        LocalTensor<ElemT>& bL1,
        GlobalTensor<ElemT>& xGm,
        GlobalTensor<float>& wsDst,
        uint32_t rowStart, uint32_t mCnt, uint32_t K
    ) {
        const uint32_t mBlocks = (mCnt * K) >> 8; // <= 64
        const uint32_t mAligned = (mBlocks + 15u) & ~15u;
        const uint32_t mFrac = mAligned >> 4; // 1..4

        // 1) GM -> L1 (ND -> zN)
        LocalTensor<ElemT> aL1 = aL1Queue.AllocTensor<ElemT>();
        Nd2NzParams nd2nz;
        nd2nz.ndNum = 1u;
        nd2nz.nValue = static_cast<uint16_t>(mBlocks);
        nd2nz.dValue = 256u;
        nd2nz.srcNdMatrixStride = 0u;
        nd2nz.srcDValue = 256u;
        nd2nz.dstNzC0Stride = static_cast<uint16_t>(mAligned);
        nd2nz.dstNzNStride = 1u;
        nd2nz.dstNzMatrixStride = 0u;
        DataCopy(aL1, xGm[(uint64_t)rowStart * K], nd2nz);
        aL1Queue.EnQue(aL1);
        aL1 = aL1Queue.DeQue<ElemT>();

        // 2) K-loop (256 = 4 x 64) accumulating FP32 into L0C
        LocalTensor<float> cL0C = cL0CQueue.AllocTensor<float>();
        for (uint32_t kb = 0u; kb < 16u; kb += K_FRACS) {
            LocalTensor<ElemT> aL0A = aL0AQueue.AllocTensor<ElemT>();
            LocalTensor<ElemT> bL0B = bL0BQueue.AllocTensor<ElemT>();

            LoadData2DParams loadA;
            loadA.startIndex = 0u;
            loadA.repeatTimes = static_cast<uint8_t>(K_FRACS);
            loadA.srcStride = static_cast<uint16_t>(mFrac);
            loadA.sid = 0u;
            loadA.dstGap = 0u;
            loadA.ifTranspose = false;
            loadA.addrMode = 0u;
            for (uint32_t mb = 0u; mb < mFrac; ++mb) {
                LoadData(aL0A[mb * K_FRACS * 256u], aL1[(kb * mFrac + mb) * 256u], loadA);
            }

            LoadData2DParams loadB;
            loadB.startIndex = 0u;
            loadB.repeatTimes = static_cast<uint8_t>(K_FRACS * N_FRACS); // 64
            loadB.srcStride = 1u;
            loadB.sid = 0u;
            loadB.dstGap = 0u;
            loadB.ifTranspose = false;
            loadB.addrMode = 0u;
            LoadData(bL0B, bL1[kb * N_FRACS * 256u], loadB);

            aL0AQueue.EnQue(aL0A);
            bL0BQueue.EnQue(bL0B);
            aL0A = aL0AQueue.DeQue<ElemT>();
            bL0B = bL0BQueue.DeQue<ElemT>();

            MmadParams mmadParams;
            mmadParams.m = static_cast<uint16_t>(mAligned);
            mmadParams.n = 256u;
            mmadParams.k = static_cast<uint16_t>(K_STEP);
            mmadParams.cmatrixInitVal = (kb == 0u);
            mmadParams.unitFlag = 0u;
            Mmad(cL0C, aL0A, bL0B, mmadParams);

            aL0AQueue.FreeTensor(aL0A);
            bL0BQueue.FreeTensor(bL0B);
        }
        aL1Queue.FreeTensor(aL1);
        cL0CQueue.EnQue(cL0C);

        // 3) Fixpipe L0C -> L2 workspace (exact FP32 RowMajor [mBlocks, 256])
        cL0C = cL0CQueue.DeQue<float>();
        FixpipeParamsV220 fixParams;
        fixParams.nSize = 256u;
        fixParams.mSize = static_cast<uint16_t>(mBlocks);
        fixParams.srcStride = static_cast<uint16_t>(mAligned);
        fixParams.dstStride = 256u;
        fixParams.quantPre = QuantMode_t::NoQuant;
        fixParams.reluEn = false;
        fixParams.unitFlag = 0u;
        Fixpipe<float, float, CFG_ROW_MAJOR>(wsDst, cL0C, fixParams);
        cL0CQueue.FreeTensor(cL0C);
    }

    __aicore__ inline void RunAic(
        GM_ADDR x_addr, GM_ADDR h_addr, GM_ADDR ws_addr,
        uint32_t M, uint32_t K,
        uint32_t rowsPerAiv, uint32_t rowsPerAic,
        uint32_t totalTiles, uint32_t tileGroup, uint32_t totalGroups
    ) {
        const uint32_t coreIdx = GetBlockIdx();
        const uint32_t coreNum = GetBlockNum();
        const uint32_t baseG = totalGroups / coreNum;
        const uint32_t remG = totalGroups % coreNum;
        const uint32_t gStart = coreIdx * baseG + (coreIdx < remG ? coreIdx : remG);
        const uint32_t gCount = baseG + (coreIdx < remG ? 1u : 0u);
        if (gCount == 0u) return;

        const uint32_t tidStart = gStart * tileGroup;
        uint32_t tidEnd = (gStart + gCount) * tileGroup;
        if (tidEnd > totalTiles) tidEnd = totalTiles;

        TPipe pipe;
        TQue<TPosition::B1, 1> bL1Queue;
        TQue<TPosition::A1, 2> aL1Queue;
        TQue<TPosition::A2, 2> aL0AQueue;
        TQue<TPosition::B2, 2> bL0BQueue;
        TQue<TPosition::CO1, 2> cL0CQueue;

        // L1: 128 KiB (B) + 64 KiB (A db) = 192 KiB <= 512 KiB
        // L0A: 16 KiB <= 64 KiB; L0B: 64 KiB == 64 KiB; L0C: 128 KiB == 128 KiB
        pipe.InitBuffer(bL1Queue, 1, 256u * 256u * sizeof(ElemT));
        pipe.InitBuffer(aL1Queue, 2, SUB_ELEMS * sizeof(ElemT));
        pipe.InitBuffer(aL0AQueue, 2, SUB_BLOCKS * K_STEP * sizeof(ElemT));
        pipe.InitBuffer(bL0BQueue, 2, K_STEP * 256u * sizeof(ElemT));
        pipe.InitBuffer(cL0CQueue, 2, SUB_ELEMS * sizeof(float));

        GlobalTensor<ElemT> xGm, hGm;
        GlobalTensor<float> wsGm;
        xGm.SetGlobalBuffer((__gm__ ElemT*)x_addr);
        hGm.SetGlobalBuffer((__gm__ ElemT*)h_addr);
        wsGm.SetGlobalBuffer((__gm__ float*)ws_addr);

        // Load H_256 (already in nZ layout) into L1 ONCE for the entire kernel!
        LocalTensor<ElemT> bL1 = bL1Queue.AllocTensor<ElemT>();
        DataCopy(bL1, hGm, 256u * 256u);
        bL1Queue.EnQue(bL1);
        bL1 = bL1Queue.DeQue<ElemT>();

        uint32_t stageId = 0u;
        uint32_t stageUsed = 0u;

        for (uint32_t tid = tidStart; tid < tidEnd; ++tid) {
            if (stageUsed == WORKSPACE_STAGES) {
                CrossCoreWaitFlag(FLAG_AIV_TO_AIC[stageId]);
            } else {
                ++stageUsed;
            }

            const uint32_t rowStart = tid * rowsPerAic;
            const uint32_t mCnt = (M - rowStart < rowsPerAic) ? (M - rowStart) : rowsPerAic;
            const uint32_t m0 = (mCnt < rowsPerAiv) ? mCnt : rowsPerAiv;
            const uint32_t m1 = (mCnt > rowsPerAiv) ? (mCnt - rowsPerAiv) : 0u;
            const uint64_t wsOff = ((uint64_t)(stageId * coreNum + coreIdx)) * AIC_ELEMS;

            GlobalTensor<float> wsSub0 = wsGm[wsOff];
            ComputeSubTileAic(pipe, aL1Queue, aL0AQueue, bL0BQueue, cL0CQueue, bL1, xGm, wsSub0, rowStart, m0, K);
            if (m1 > 0u) {
                GlobalTensor<float> wsSub1 = wsGm[wsOff + SUB_ELEMS];
                ComputeSubTileAic(pipe, aL1Queue, aL0AQueue, bL0BQueue, cL0CQueue, bL1, xGm, wsSub1, rowStart + rowsPerAiv, m1, K);
            }

            CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_AIC_TO_AIV[stageId]);
            stageId = (stageId + 1u < WORKSPACE_STAGES) ? (stageId + 1u) : 0u;
        }

        while (stageUsed > 0u) {
            const uint32_t waitStage = (stageId >= stageUsed)
                ? (stageId - stageUsed)
                : (stageId + WORKSPACE_STAGES - stageUsed);
            CrossCoreWaitFlag(FLAG_AIV_TO_AIC[waitStage]);
            --stageUsed;
        }

        bL1Queue.FreeTensor(bL1);
    }

    __aicore__ inline void RunAiv(
        GM_ADDR ws_addr, GM_ADDR q_addr, GM_ADDR s_addr,
        uint32_t M, uint32_t K,
        uint32_t rowsPerAiv, uint32_t rowsPerAic,
        uint32_t totalTiles, uint32_t tileGroup, uint32_t totalGroups
    ) {
        const uint32_t subIdx = static_cast<uint32_t>(GetSubBlockIdx());
        const uint32_t coreIdx = GetBlockIdx() / GetSubBlockNum();
        const uint32_t coreNum = GetBlockNum();
        const uint32_t baseG = totalGroups / coreNum;
        const uint32_t remG = totalGroups % coreNum;
        const uint32_t gStart = coreIdx * baseG + (coreIdx < remG ? coreIdx : remG);
        const uint32_t gCount = baseG + (coreIdx < remG ? 1u : 0u);
        if (gCount == 0u) return;

        const uint32_t tidStart = gStart * tileGroup;
        uint32_t tidEnd = (gStart + gCount) * tileGroup;
        if (tidEnd > totalTiles) tidEnd = totalTiles;

        TPipe pipe;
        TQue<TPosition::VECIN, 2> inQueue;
        TQue<TPosition::VECOUT, 2> outQueue;
        TBuf<TPosition::VECCALC> tmpBuf, workBuf, redBuf;

        // Total AIV UB: 128 + 32.5 + 16 + 2 + 0.5 = 179.0 KiB < 192 KiB
        pipe.InitBuffer(inQueue, 2, SUB_ELEMS * sizeof(float));
        pipe.InitBuffer(outQueue, 2, OUT_TOTAL_BYTES);
        pipe.InitBuffer(tmpBuf, 4096u * sizeof(float));   // 16 KiB (4096 f32 or 8192 f16)
        pipe.InitBuffer(workBuf, 512u * sizeof(float));   // 2 KiB
        pipe.InitBuffer(redBuf, 128u * sizeof(float));    // 0.5 KiB

        GlobalTensor<float> wsGm, sGm;
        GlobalTensor<int8_t> qGm;
        wsGm.SetGlobalBuffer((__gm__ float*)ws_addr);
        qGm.SetGlobalBuffer((__gm__ int8_t*)q_addr);
        sGm.SetGlobalBuffer((__gm__ float*)s_addr);

        LocalTensor<float> tmpF32 = tmpBuf.Get<float>();
        LocalTensor<half> tmpH = tmpBuf.Get<half>();
        LocalTensor<float> workF32 = workBuf.Get<float>();
        LocalTensor<float> redF32 = redBuf.Get<float>();

        const uint32_t slicesPerRow = K >> 6; // >= 4
        const uint32_t modeRed = (slicesPerRow <= 64u && (slicesPerRow & 7u) == 0u)
            ? 0u
            : ((slicesPerRow > 64u && (slicesPerRow & 63u) == 0u) ? 1u : 2u);

        uint32_t stageId = 0u;

        for (uint32_t tid = tidStart; tid < tidEnd; ++tid) {
            const uint32_t tileRowStart = tid * rowsPerAic;
            const uint32_t tileMCnt = (M - tileRowStart < rowsPerAic) ? (M - tileRowStart) : rowsPerAic;
            const uint32_t myRowStart = tileRowStart + (subIdx == 0u ? 0u : rowsPerAiv);
            const uint32_t myMCnt = (subIdx == 0u)
                ? ((tileMCnt < rowsPerAiv) ? tileMCnt : rowsPerAiv)
                : ((tileMCnt > rowsPerAiv) ? (tileMCnt - rowsPerAiv) : 0u);

            CrossCoreWaitFlag(FLAG_AIC_TO_AIV[stageId]);

            if (myMCnt == 0u) {
                CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_AIV_TO_AIC[stageId]);
                stageId = (stageId + 1u < WORKSPACE_STAGES) ? (stageId + 1u) : 0u;
                continue;
            }

            const uint32_t nElems = myMCnt * K;
            const uint64_t wsOff = ((uint64_t)(stageId * coreNum + coreIdx)) * AIC_ELEMS
                                 + (subIdx == 0u ? 0u : SUB_ELEMS);

            // 1) Read exact FP32 rotated tile from L2 cache -> UB, then immediately release AIC stage!
            LocalTensor<float> inF32 = inQueue.AllocTensor<float>();
            DataCopy(inF32, wsGm[wsOff], nElems);
            CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_AIV_TO_AIC[stageId]);
            inQueue.EnQue(inF32);
            inF32 = inQueue.DeQue<float>();

            // 2) Exact FP32 per-row AbsMax via 2-level WholeReduceMax<float>
            for (uint32_t off = 0u; off < nElems; off += 4096u) {
                const uint32_t ch = (nElems - off < 4096u) ? (nElems - off) : 4096u;
                Abs(tmpF32, inF32[off], ch);
                PipeBarrier<PIPE_V>();
                WholeReduceMax<float>(
                    workF32[off >> 6], tmpF32, 64, static_cast<int32_t>(ch >> 6),
                    1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE
                );
                PipeBarrier<PIPE_V>();
            }

            if (modeRed == 0u) {
                WholeReduceMax<float>(
                    redF32, workF32, static_cast<int32_t>(slicesPerRow), static_cast<int32_t>(myMCnt),
                    1, 1, static_cast<int32_t>(slicesPerRow >> 3), ReduceOrder::ORDER_ONLY_VALUE
                );
                PipeBarrier<PIPE_V>();
            } else if (modeRed == 1u) {
                const uint32_t sub = slicesPerRow >> 6;
                WholeReduceMax<float>(
                    redF32, workF32, 64, static_cast<int32_t>(myMCnt * sub),
                    1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE
                );
                PipeBarrier<PIPE_V>();
            }

            LocalTensor<int8_t> outLoc = outQueue.AllocTensor<int8_t>();
            LocalTensor<float> outScales = outLoc[SUB_ELEMS].ReinterpretCast<float>();

            event_t evVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);

            for (uint32_t r = 0u; r < myMCnt; ++r) {
                float absmax = 0.0f;
                if (modeRed == 0u) {
                    absmax = redF32.GetValue(r);
                } else if (modeRed == 1u) {
                    const uint32_t sub = slicesPerRow >> 6;
                    const uint32_t base = r * sub;
                    for (uint32_t j = 0u; j < sub; ++j) {
                        const float v = redF32.GetValue(base + j);
                        if (v > absmax) absmax = v;
                    }
                } else {
                    const uint32_t base = r * slicesPerRow;
                    for (uint32_t j = 0u; j < slicesPerRow; ++j) {
                        const float v = workF32.GetValue(base + j);
                        if (v > absmax) absmax = v;
                    }
                }
                if (absmax > 0.0f) {
                    outScales.SetValue(r, absmax / 127.0f);
                    Muls(inF32[r * K], inF32[r * K], 127.0f / absmax, K);
                } else {
                    outScales.SetValue(r, 0.0f);
                    Duplicate(inF32[r * K], 0.0f, K);
                }
            }
            event_t evSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(evSV);
            WaitFlag<HardEvent::S_V>(evSV);
            PipeBarrier<PIPE_V>();

            // 3) Clamp [-127, 127] and Cast FP32 -> FP16 -> INT8 (integers in [-127, 127] are exact in FP16)
            Mins(inF32, inF32, 127.0f, nElems);
            PipeBarrier<PIPE_V>();
            Maxs(inF32, inF32, -127.0f, nElems);
            PipeBarrier<PIPE_V>();

            for (uint32_t off = 0u; off < nElems; off += 8192u) {
                const uint32_t ch = (nElems - off < 8192u) ? (nElems - off) : 8192u;
                Cast(tmpH, inF32[off], RoundMode::CAST_RINT, ch);
                PipeBarrier<PIPE_V>();
                Cast(outLoc[off], tmpH, RoundMode::CAST_RINT, ch);
                PipeBarrier<PIPE_V>();
            }

            inQueue.FreeTensor(inF32);
            outQueue.EnQue(outLoc);

            // 4) Write (q, scale) to HBM
            outLoc = outQueue.DeQue<int8_t>();
            outScales = outLoc[SUB_ELEMS].ReinterpretCast<float>();
            DataCopy(qGm[(uint64_t)myRowStart * K], outLoc, nElems);
            if (((myRowStart & 7u) == 0u) && ((myMCnt & 7u) == 0u)) {
                DataCopy(sGm[myRowStart], outScales, myMCnt);
            } else {
                DataCopyExtParams sParams{1, static_cast<uint32_t>(myMCnt * sizeof(float)), 0, 0, 0};
                DataCopyPad(sGm[myRowStart], outScales, sParams);
            }
            outQueue.FreeTensor(outLoc);

            stageId = (stageId + 1u < WORKSPACE_STAGES) ? (stageId + 1u) : 0u;
        }
    }
};
} // namespace

extern "C" __global__ __aicore__ void ltx_convrot256_quant(
    GM_ADDR x, GM_ADDR h_nz, GM_ADDR ws, GM_ADDR q_out, GM_ADDR s_out,
    uint32_t M, uint32_t K, uint32_t is_fp16
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (is_fp16 == 0u) {
        LtxConvRot256QuantMix<bfloat16_t> op;
        op.Run(x, h_nz, ws, q_out, s_out, M, K);
    } else {
        LtxConvRot256QuantMix<half> op;
        op.Run(x, h_nz, ws, q_out, s_out, M, K);
    }
}
