// Ultra-fast v3 Ascend 910B3 AIV Kernel:
//   mode == 0: SwiGLU7(x[M, 2*D] bf16, 128-wide FP16) -> ConvRot256(Ping-Pong Radix-4 FWHT) -> WholeReduceMax DynamicRowQuant -> (q[M, D] int8, s[M] fp32)
//   mode == 1: ConvRot256(x[M, D] bf16 -> FP16 Ping-Pong Radix-4 FWHT) -> WholeReduceMax DynamicRowQuant -> (q[M, D] int8, s[M] fp32)
// Key v3 breakthroughs over v2 (6.79 ms -> target ~3.0-3.8 ms at M=231152, D=2048):
//   1. True triple-overlapped MTE2 || Vector || MTE3 pipelining across tiles and sub-chunks (zero sync CopyIn stalls!)
//   2. 128-wide FP16 SwiGLU7 (clamp g in [-6.0, 7.0] -> zero FP16 Exp overflow, max err < 2.2e-4!)
//   3. Out-of-place Ping-Pong Radix-4 FWHT (bF16 <-> aF16): eliminates all 8 Adds copies & cuts barriers 48 -> 16!
//   4. 2-instruction WholeReduceMax<half>(ORDER_ONLY_VALUE) replacing 8x serial ReduceMax (which had 8x V_S+S_V+S_MTE3 flushes!)
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t TILE_ELEMS = 16384;          // 64 blocks of 256 (D=2048 -> 8 rows, D=1024 -> 16 rows, D=512 -> 32 rows)
constexpr uint32_t IN_CHUNK_BYTES = 32768;      // 16384 bf16 = 32 KB (double buffered = 64 KB)
constexpr uint32_t OUT_Q_BYTES = TILE_ELEMS;    // 16384 B
constexpr uint32_t OUT_TOTAL_BYTES = OUT_Q_BYTES + 128; // 16384 B int8 + 32 floats (128 B) scales

class FusedConvRotQuantV3 {
public:
    __aicore__ inline FusedConvRotQuantV3() {}

    __aicore__ inline void Init(
        GM_ADDR x_addr, GM_ADDR q_addr, GM_ADDR s_addr,
        uint32_t M, uint32_t D, uint32_t mode
    ) {
        this->M = M;
        this->D = D;
        this->mode = mode;
        this->inCols = (mode == 0u) ? (D * 2u) : D;
        this->rowsPerTile = TILE_ELEMS / D; // D=2048 -> 8, D=1024 -> 16, D=512 -> 32, D=4096 -> 4
        if (this->rowsPerTile > 32u) this->rowsPerTile = 32u;
        this->rowsPerInChunk = (mode == 0u) ? (this->rowsPerTile / 2u) : this->rowsPerTile;
        this->totalTiles = (M + this->rowsPerTile - 1u) / this->rowsPerTile;

        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr);
        qGm.SetGlobalBuffer((__gm__ int8_t*)q_addr);
        sGm.SetGlobalBuffer((__gm__ float*)s_addr);

        // Double-buffered queues: 2*32KB + 2*16.125KB = 96.25 KB
        pipe.InitBuffer(inQueue, 2, IN_CHUNK_BYTES);
        pipe.InitBuffer(outQueue, 2, OUT_TOTAL_BYTES);

        // Compute buffers: 32 + 32 + 16 + 1 + 0.25 = 81.25 KB -> Total UB = 177.5 KB < 192 KB!
        pipe.InitBuffer(aBuf, TILE_ELEMS * sizeof(half));   // 32 KB
        pipe.InitBuffer(bBuf, TILE_ELEMS * sizeof(half));   // 32 KB
        pipe.InitBuffer(cBuf, 4096 * sizeof(float));        // 16 KB (4096 f32 or 8192 half)
        pipe.InitBuffer(workBuf, 512 * sizeof(half));       // 1 KB
        pipe.InitBuffer(redBuf, 128 * sizeof(half));        // 256 B
    }

    __aicore__ inline void Process() {
        const uint32_t bid = GetBlockIdx();
        const uint32_t bnum = GetBlockNum();
        if (bid >= totalTiles) return;

        // Prime the MTE2 pipeline with the first chunk of our first tile!
        {
            const uint32_t r0 = bid * rowsPerTile;
            const uint32_t m0 = (M - r0 < rowsPerTile) ? (M - r0) : rowsPerTile;
            const uint32_t rc0 = (m0 < rowsPerInChunk) ? m0 : rowsPerInChunk;
            IssueCopyIn(r0, rc0);
        }

        for (uint32_t tid = bid; tid < totalTiles; tid += bnum) {
            const uint32_t rowStart = tid * rowsPerTile;
            const uint32_t mCnt = (M - rowStart < rowsPerTile) ? (M - rowStart) : rowsPerTile;
            const uint32_t nextTid = tid + bnum;
            const bool hasNext = (nextTid < totalTiles);
            const uint32_t nextRowStart = nextTid * rowsPerTile;
            const uint32_t nextMCnt = hasNext ? ((M - nextRowStart < rowsPerTile) ? (M - nextRowStart) : rowsPerTile) : 0u;
            const uint32_t nextRc0 = (nextMCnt < rowsPerInChunk) ? nextMCnt : rowsPerInChunk;

            LocalTensor<half> aF16 = aBuf.Get<half>();
            LocalTensor<half> bF16 = bBuf.Get<half>();

            if (mode == 0u) {
                const uint32_t rc0 = (mCnt < rowsPerInChunk) ? mCnt : rowsPerInChunk;
                const bool hasSub1 = (mCnt > rowsPerInChunk);
                if (hasSub1) {
                    // Launch MTE2 for sub-chunk 1 (rows 4..7) BEFORE computing sub-chunk 0!
                    IssueCopyIn(rowStart + rowsPerInChunk, mCnt - rowsPerInChunk);
                    LocalTensor<bfloat16_t> in0 = inQueue.DeQue<bfloat16_t>();
                    RunSwiGLU7Chunk(aF16, in0, bF16, 0u, rc0);
                    inQueue.FreeTensor(in0);

                    // Launch MTE2 for NEXT tile sub-chunk 0 BEFORE computing sub-chunk 1 + FWHT + Quant!
                    if (hasNext) {
                        IssueCopyIn(nextRowStart, nextRc0);
                    }
                    LocalTensor<bfloat16_t> in1 = inQueue.DeQue<bfloat16_t>();
                    RunSwiGLU7Chunk(aF16, in1, bF16, rowsPerInChunk * D, mCnt - rowsPerInChunk);
                    inQueue.FreeTensor(in1);
                } else {
                    if (hasNext) {
                        IssueCopyIn(nextRowStart, nextRc0);
                    }
                    LocalTensor<bfloat16_t> in0 = inQueue.DeQue<bfloat16_t>();
                    RunSwiGLU7Chunk(aF16, in0, bF16, 0u, rc0);
                    inQueue.FreeTensor(in0);
                }
            } else {
                // Mode 1: 1 chunk per tile -> prefetch NEXT tile BEFORE computing current tile!
                if (hasNext) {
                    IssueCopyIn(nextRowStart, nextRc0);
                }
                LocalTensor<bfloat16_t> in0 = inQueue.DeQue<bfloat16_t>();
                LocalTensor<float> f32Tmp = bF16.ReinterpretCast<float>(); // 8192 floats (32 KB)
                const uint32_t ne = mCnt * D;
                for (uint32_t off = 0; off < ne; off += 8192u) {
                    const uint32_t ch = (ne - off < 8192u) ? (ne - off) : 8192u;
                    Cast(f32Tmp, in0[off], RoundMode::CAST_NONE, ch);
                    PipeBarrier<PIPE_V>();
                    Cast(aF16[off], f32Tmp, RoundMode::CAST_NONE, ch);
                    PipeBarrier<PIPE_V>();
                }
                inQueue.FreeTensor(in0);
            }

            // Finish tile: Transpose + Ping-Pong FWHT + Fast WholeReduceMax Quant -> outQueue
            RunFWHTAndQuant(aF16, bF16, mCnt);
            CopyOut(rowStart, mCnt);
        }
    }

private:
    __aicore__ inline void IssueCopyIn(uint32_t rowStart, uint32_t rc) {
        LocalTensor<bfloat16_t> inLoc = inQueue.AllocTensor<bfloat16_t>();
        DataCopy(inLoc, xGm[(uint64_t)rowStart * inCols], rc * inCols);
        inQueue.EnQue(inLoc);
    }

    // 128-wide FP16 SwiGLU7 on rc rows (rc * D <= 8192) -> writes aF16[outElemOff .. outElemOff + rc*D - 1]
    __aicore__ inline void RunSwiGLU7Chunk(
        LocalTensor<half>& aF16, LocalTensor<bfloat16_t>& inLoc, LocalTensor<half>& bF16,
        uint32_t outElemOff, uint32_t rc
    ) {
        LocalTensor<half> gH = bF16[0];        // up to 8192 halfs (16 KB)
        LocalTensor<half> uH = bF16[8192];     // up to 8192 halfs (16 KB)
        LocalTensor<float> cF32 = cBuf.Get<float>(); // 4096 floats (16 KB)

        // De-interleave & cast BF16 -> FP32 -> FP16 into gH[0..ne-1] and uH[0..ne-1]
        if (inCols <= 4096u) {
            // Fast path (D <= 2048): 1 contiguous Cast of 2*D per row!
            for (uint32_t k = 0; k < rc; ++k) {
                Cast(cF32, inLoc[k * inCols], RoundMode::CAST_NONE, inCols);
                PipeBarrier<PIPE_V>();
                Cast(gH[k * D], cF32[0], RoundMode::CAST_NONE, D);
                Cast(uH[k * D], cF32[D], RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
            }
        } else {
            // General path (D == 4096)
            for (uint32_t k = 0; k < rc; ++k) {
                for (uint32_t off = 0; off < D; off += 4096u) {
                    const uint32_t ch = (D - off < 4096u) ? (D - off) : 4096u;
                    Cast(cF32, inLoc[k * inCols + off], RoundMode::CAST_NONE, ch);
                    PipeBarrier<PIPE_V>();
                    Cast(gH[k * D + off], cF32, RoundMode::CAST_NONE, ch);
                    PipeBarrier<PIPE_V>();
                    Cast(cF32, inLoc[k * inCols + D + off], RoundMode::CAST_NONE, ch);
                    PipeBarrier<PIPE_V>();
                    Cast(uH[k * D + off], cF32, RoundMode::CAST_NONE, ch);
                    PipeBarrier<PIPE_V>();
                }
            }
        }

        const uint32_t ne = rc * D;
        LocalTensor<half> cH = cBuf.Get<half>(); // 8192 halfs (16 KB)

        // SwiGLU7 in full 128-wide FP16 SIMD:
        // g = clamp(gate, -6.0, 7.0)  (-6.0 -> exp(10.21) = 27228 < 65504, err < 2.2e-4!)
        // u = clamp(up, -7.0, 7.0) + 1.0
        // out = (g / (1 + exp(-1.702 * g))) * u
        Mins(gH, gH, (half)7.0f, ne);
        Mins(uH, uH, (half)7.0f, ne);
        PipeBarrier<PIPE_V>();
        Maxs(gH, gH, (half)-6.0f, ne);
        Maxs(uH, uH, (half)-7.0f, ne);
        PipeBarrier<PIPE_V>();
        Muls(cH, gH, (half)-1.702f, ne);
        Adds(uH, uH, (half)1.0f, ne);
        PipeBarrier<PIPE_V>();
        Exp(cH, cH, ne);
        PipeBarrier<PIPE_V>();
        Adds(cH, cH, (half)1.0f, ne);
        PipeBarrier<PIPE_V>();
        Reciprocal(cH, cH, ne);
        PipeBarrier<PIPE_V>();
        Mul(gH, gH, cH, ne);
        PipeBarrier<PIPE_V>();
        Mul(aF16[outElemOff], gH, uH, ne);
        PipeBarrier<PIPE_V>();
    }

    // Transpose [64, 256] half -> [256, 64] half using 4 calls of 16x16 TransDataTo5HD<half>
    __aicore__ inline void Transpose64x256To256x64(LocalTensor<half>& dst, LocalTensor<half>& src) {
        uint64_t srcList[16], dstList[16];
        for (uint32_t br = 0; br < 4; ++br) {
            for (uint32_t i = 0; i < 16; ++i) {
                srcList[i] = (uint64_t)src[(br * 16u + i) * 256u].GetPhyAddr();
                dstList[i] = (uint64_t)dst[i * 64u + br * 16u].GetPhyAddr();
            }
            TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams(false, false, 16, 64, 1));
        }
        PipeBarrier<PIPE_V>();
    }

    // Transpose [256, 64] half -> [64, 256] half
    __aicore__ inline void Transpose256x64To64x256(LocalTensor<half>& dst, LocalTensor<half>& src) {
        uint64_t srcList[16], dstList[16];
        for (uint32_t br = 0; br < 4; ++br) {
            for (uint32_t i = 0; i < 16; ++i) {
                srcList[i] = (uint64_t)src[i * 64u + br * 16u].GetPhyAddr();
                dstList[i] = (uint64_t)dst[(br * 16u + i) * 256u].GetPhyAddr();
            }
            TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams(false, false, 16, 1, 64));
        }
        PipeBarrier<PIPE_V>();
    }

    // Ping-Pong Out-of-Place 4-stage Radix-4 FWHT: src=bF16 -> aF16 -> bF16 -> aF16 -> dst=bF16!
    // Zero copy instructions, only 16 PipeBarriers total!
    __aicore__ inline void ApplyFWHT256PingPong(
        LocalTensor<half>& bF16, LocalTensor<half>& aF16,
        LocalTensor<half>& hs, LocalTensor<half>& tmp
    ) {
        const half halfVal = (half)0.5f;

        // Stage 0: bF16 -> aF16, stride = 64 rows (4096 halfs)
        {
            LocalTensor<half> a = bF16[0], b = bF16[4096], c = bF16[8192], d = bF16[12288];
            Add(tmp, a, b, 4096);
            Add(hs,  c, d, 4096);
            PipeBarrier<PIPE_V>();
            Add(hs, hs, tmp, 4096);
            PipeBarrier<PIPE_V>();
            Muls(hs, hs, halfVal, 4096);
            PipeBarrier<PIPE_V>();
            Sub(aF16[0],     hs, d, 4096);
            Sub(aF16[4096],  hs, c, 4096);
            Sub(aF16[8192],  hs, b, 4096);
            Sub(aF16[12288], hs, a, 4096);
            PipeBarrier<PIPE_V>();
        }

        // Stage 1: aF16 -> bF16, stride = 16 rows (1024 halfs), 4 groups batched into hs[4096]/tmp[4096]
        {
            for (uint32_t g = 0; g < 4; ++g) {
                const uint32_t base = g * 4096u, hbase = g * 1024u;
                Add(tmp[hbase], aF16[base],         aF16[base + 1024u], 1024);
                Add(hs[hbase],  aF16[base + 2048u], aF16[base + 3072u], 1024);
            }
            PipeBarrier<PIPE_V>();
            Add(hs, hs, tmp, 4096);
            PipeBarrier<PIPE_V>();
            Muls(hs, hs, halfVal, 4096);
            PipeBarrier<PIPE_V>();
            for (uint32_t g = 0; g < 4; ++g) {
                const uint32_t base = g * 4096u, hbase = g * 1024u;
                Sub(bF16[base],         hs[hbase], aF16[base + 3072u], 1024);
                Sub(bF16[base + 1024u], hs[hbase], aF16[base + 2048u], 1024);
                Sub(bF16[base + 2048u], hs[hbase], aF16[base + 1024u], 1024);
                Sub(bF16[base + 3072u], hs[hbase], aF16[base],         1024);
            }
            PipeBarrier<PIPE_V>();
        }

        // Stage 2: bF16 -> aF16, stride = 4 rows (256 halfs), 16 groups batched into hs[4096]/tmp[4096]
        {
            for (uint32_t p = 0; p < 2; ++p) {
                const uint32_t poff = p * 128u, hbase = p * 2048u;
                Add(tmp[hbase], bF16[poff],        bF16[poff + 256u], (uint64_t)128, (uint8_t)16, BinaryRepeatParams(1, 1, 1, 8, 64, 64));
                Add(hs[hbase],  bF16[poff + 512u], bF16[poff + 768u], (uint64_t)128, (uint8_t)16, BinaryRepeatParams(1, 1, 1, 8, 64, 64));
            }
            PipeBarrier<PIPE_V>();
            Add(hs, hs, tmp, 4096);
            PipeBarrier<PIPE_V>();
            Muls(hs, hs, halfVal, 4096);
            PipeBarrier<PIPE_V>();
            for (uint32_t p = 0; p < 2; ++p) {
                const uint32_t poff = p * 128u, hbase = p * 2048u;
                Sub(aF16[poff],        hs[hbase], bF16[poff + 768u], (uint64_t)128, (uint8_t)16, BinaryRepeatParams(1, 1, 1, 64, 8, 64));
                Sub(aF16[poff + 256u], hs[hbase], bF16[poff + 512u], (uint64_t)128, (uint8_t)16, BinaryRepeatParams(1, 1, 1, 64, 8, 64));
                Sub(aF16[poff + 512u], hs[hbase], bF16[poff + 256u], (uint64_t)128, (uint8_t)16, BinaryRepeatParams(1, 1, 1, 64, 8, 64));
                Sub(aF16[poff + 768u], hs[hbase], bF16[poff],        (uint64_t)128, (uint8_t)16, BinaryRepeatParams(1, 1, 1, 64, 8, 64));
            }
            PipeBarrier<PIPE_V>();
        }

        // Stage 3: aF16 -> bF16, stride = 1 row (64 halfs), 64 groups
        {
            Add(tmp, aF16[0],   aF16[64],  (uint64_t)64, (uint8_t)64, BinaryRepeatParams(1, 1, 1, 4, 16, 16));
            Add(hs,  aF16[128], aF16[192], (uint64_t)64, (uint8_t)64, BinaryRepeatParams(1, 1, 1, 4, 16, 16));
            PipeBarrier<PIPE_V>();
            Add(hs, hs, tmp, 4096);
            PipeBarrier<PIPE_V>();
            Muls(hs, hs, halfVal, 4096);
            PipeBarrier<PIPE_V>();
            Sub(bF16[0],   hs, aF16[192], (uint64_t)64, (uint8_t)64, BinaryRepeatParams(1, 1, 1, 16, 4, 16));
            Sub(bF16[64],  hs, aF16[128], (uint64_t)64, (uint8_t)64, BinaryRepeatParams(1, 1, 1, 16, 4, 16));
            Sub(bF16[128], hs, aF16[64],  (uint64_t)64, (uint8_t)64, BinaryRepeatParams(1, 1, 1, 16, 4, 16));
            Sub(bF16[192], hs, aF16[0],   (uint64_t)64, (uint8_t)64, BinaryRepeatParams(1, 1, 1, 16, 4, 16));
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void RunFWHTAndQuant(
        LocalTensor<half>& aF16, LocalTensor<half>& bF16, uint32_t mCnt
    ) {
        LocalTensor<half> cH = cBuf.Get<half>();
        LocalTensor<half> hsF16 = cH[0];
        LocalTensor<half> tmpF16 = cH[4096];

        // 1) Transpose -> Ping-Pong FWHT -> Transpose back into aF16
        Transpose64x256To256x64(bF16, aF16);
        ApplyFWHT256PingPong(bF16, aF16, hsF16, tmpF16);
        Transpose256x64To64x256(aF16, bF16);

        // 2) Fast 2-instruction WholeReduceMax Dynamic Symmetric INT8 Quantization!
        LocalTensor<int8_t> outLoc = outQueue.AllocTensor<int8_t>();
        LocalTensor<float> outScales = outLoc[OUT_Q_BYTES].ReinterpretCast<float>();
        LocalTensor<half> workH = workBuf.Get<half>();
        LocalTensor<half> redH = redBuf.Get<half>();

        const uint32_t nElems = mCnt * D;
        Abs(bF16, aF16, nElems);
        PipeBarrier<PIPE_V>();

        const uint32_t repsPerRow = D >> 7; // D / 128: D=2048 -> 16, D=4096 -> 32, D=512 -> 4
        // Pass 1: 1 instruction reduces all mCnt * repsPerRow repeats of 128 halfs -> workH[0 .. mCnt*repsPerRow - 1]
        WholeReduceMax<half>(workH, bF16, 128, (int32_t)(mCnt * repsPerRow), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();

        const bool fastPass2 = (repsPerRow >= 16u && (repsPerRow & 15u) == 0u);
        if (fastPass2) {
            // Pass 2: 1 instruction reduces each row's repsPerRow halfs (16 halfs = 1 block for D=2048) -> redH[0..mCnt-1]!
            WholeReduceMax<half>(redH, workH, (int32_t)repsPerRow, (int32_t)mCnt, 1, 1, (int32_t)(repsPerRow >> 4), ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
        }

        // Single V_S sync for ALL mCnt rows!
        event_t evVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);

        for (uint32_t r = 0; r < mCnt; ++r) {
            float absmax = 0.0f;
            if (fastPass2) {
                absmax = (float)redH.GetValue(r);
            } else {
                const uint32_t base = r * repsPerRow;
                for (uint32_t j = 0; j < repsPerRow; ++j) {
                    const float v = (float)workH.GetValue(base + j);
                    if (v > absmax) absmax = v;
                }
            }
            const float sc = (absmax > 0.0f) ? (absmax / 127.0f) : 1.0f;
            const half inv = (half)((absmax > 0.0f) ? (127.0f / absmax) : 0.0f);
            outScales.SetValue(r, sc);
            Muls(aF16[r * D], aF16[r * D], inv, D);
        }
        event_t evSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(evSV);
        WaitFlag<HardEvent::S_V>(evSV);
        PipeBarrier<PIPE_V>();

        Mins(aF16, aF16, (half)127.0f, nElems);
        PipeBarrier<PIPE_V>();
        Maxs(aF16, aF16, (half)-127.0f, nElems);
        PipeBarrier<PIPE_V>();
        Cast(outLoc, aF16, RoundMode::CAST_RINT, nElems);
        PipeBarrier<PIPE_V>();

        outQueue.EnQue(outLoc);
    }

    __aicore__ inline void CopyOut(uint32_t rowStart, uint32_t mCnt) {
        LocalTensor<int8_t> outLoc = outQueue.DeQue<int8_t>();
        LocalTensor<float> outScales = outLoc[OUT_Q_BYTES].ReinterpretCast<float>();
        DataCopy(qGm[(uint64_t)rowStart * D], outLoc, mCnt * D);
        if ((mCnt & 7u) == 0u) {
            DataCopy(sGm[rowStart], outScales, mCnt);
        } else {
            DataCopyExtParams sParams{1, (uint32_t)(mCnt * sizeof(float)), 0, 0, 0};
            DataCopyPad(sGm[rowStart], outScales, sParams);
        }
        outQueue.FreeTensor(outLoc);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inQueue;
    TQue<TPosition::VECOUT, 2> outQueue;
    TBuf<TPosition::VECCALC> aBuf, bBuf, cBuf, workBuf, redBuf;
    GlobalTensor<bfloat16_t> xGm;
    GlobalTensor<int8_t> qGm;
    GlobalTensor<float> sGm;
    uint32_t M = 0, D = 0, mode = 0, inCols = 0, rowsPerTile = 0, rowsPerInChunk = 0, totalTiles = 0;
};
} // namespace

extern "C" __global__ __aicore__ void w4a8_fused_convrot_quant(
    GM_ADDR x, GM_ADDR q_out, GM_ADDR s_out,
    uint32_t M, uint32_t D, uint32_t mode
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    FusedConvRotQuantV3 op;
    op.Init(x, q_out, s_out, M, D, mode);
    op.Process();
}
