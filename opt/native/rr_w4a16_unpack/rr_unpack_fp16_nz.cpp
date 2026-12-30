// High-throughput Ascend 910B3 AIV kernel for RedRoman W4A16 (magi2-int4.s4-g64-v1):
// Unpacks RAW native checkpoint weights directly into FP16 FRACTAL_NZ without CPU repacking!
//   Input  q     : [E, G, N, 32] uint8  (signed 4-bit two's complement, low=even K, high=odd K)
//   Input  scale : [E, G, N]     fp16   (per-64-K group scale)
//   Output out   : [E, N/16, K/16, 16(k), 16(n)] fp16 (exact CANN ACL_FORMAT_FRACTAL_NZ!)
// Bit-for-bit exact to (q4_signed * scale[g]) in FP16. Requires N % 16 == 0, K % 512 == 0 (G % 8 == 0).
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t NB = 16;          // 1 FP16 FRACTAL_NZ N-block = 16 cols
constexpr uint32_t BG = 8;           // 8 groups of 64 K = 512 K rows per tile
constexpr uint32_t TK = BG * 64;     // 512
constexpr uint32_t Q_TILE_B = BG * NB * 32;  // 4096 bytes
constexpr uint32_t S_TILE_H = BG * NB;       // 128 halfs (256 bytes)
constexpr uint32_t IN_TILE_B = Q_TILE_B + S_TILE_H * 2; // 4352 bytes
constexpr uint32_t OUT_TILE_H = TK * NB;     // 8192 halfs (16384 bytes)

class RedRomanUnpackFP16NZ {
public:
    __aicore__ inline RedRomanUnpackFP16NZ() {}

    __aicore__ inline void Init(
        GM_ADDR q_addr, GM_ADDR s_addr, GM_ADDR out_addr,
        uint32_t E, uint32_t N, uint32_t K
    ) {
        this->E = E;
        this->N = N;
        this->K = K;
        this->G = K >> 6;
        this->nBlks = N >> 4;
        this->gTiles = this->G / BG;
        this->ngTiles = this->nBlks * this->gTiles;
        this->totalTiles = (uint64_t)E * this->ngTiles;

        qGm.SetGlobalBuffer((__gm__ uint8_t*)q_addr);
        sGm.SetGlobalBuffer((__gm__ half*)s_addr);
        outGm.SetGlobalBuffer((__gm__ half*)out_addr);

        pipe.InitBuffer(inQueue, 2, IN_TILE_B);           // 8.7 KB
        pipe.InitBuffer(outQueue, 2, OUT_TILE_H * 2);     // 32 KB
        pipe.InitBuffer(pairLutBuf, 256 * sizeof(uint32_t)); // 1 KB
        pipe.InitBuffer(tmpF16Buf, Q_TILE_B * sizeof(half)); // 8 KB
        pipe.InitBuffer(offBuf, Q_TILE_B * sizeof(int32_t)); // 16 KB
        pipe.InitBuffer(valF16Buf, OUT_TILE_H * sizeof(half)); // 16 KB
        pipe.InitBuffer(sRowBuf, 128 * sizeof(half));     // 256 B
        // Total UB ~82 KB << 192 KB

        pairLutUb = pairLutBuf.Get<uint32_t>();
        // Precompute 256-entry packed (lo_half | (hi_half << 16)) LUT for signed 4-bit [-8, 7].
        // Exact IEEE 754 binary16 bit patterns for integers -8..+7:
        constexpr uint16_t kS4HalfBits[16] = {
            0x0000u, //  0
            0x3c00u, // +1
            0x4000u, // +2
            0x4200u, // +3
            0x4400u, // +4
            0x4500u, // +5
            0x4600u, // +6
            0x4700u, // +7
            0xc800u, // -8
            0xc700u, // -7
            0xc600u, // -6
            0xc500u, // -5
            0xc400u, // -4
            0xc200u, // -3
            0xc000u, // -2
            0xbc00u, // -1
        };
        for (uint32_t b = 0; b < 256; ++b) {
            uint32_t packed = (uint32_t)kS4HalfBits[b & 15u] | ((uint32_t)kS4HalfBits[b >> 4] << 16);
            pairLutUb.SetValue(b, packed);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        const uint32_t bid = GetBlockIdx();
        const uint32_t bnum = GetBlockNum();
        for (uint64_t tid = bid; tid < totalTiles; tid += bnum) {
            const uint32_t e = (uint32_t)(tid / ngTiles);
            const uint32_t rem = (uint32_t)(tid - (uint64_t)e * ngTiles);
            const uint32_t nb = rem / gTiles;
            const uint32_t gt = rem - nb * gTiles;
            CopyIn(e, nb, gt);
            Compute();
            CopyOut(e, nb, gt);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t e, uint32_t nb, uint32_t gt) {
        LocalTensor<uint8_t> inLoc = inQueue.AllocTensor<uint8_t>();
        const uint64_t g0 = (uint64_t)e * G + (uint64_t)gt * BG;
        // q layout: [E, G, N, 32] uint8 -> for each group g, 16 N cols * 32B = 512B (16 blocks) contiguous
        const uint64_t qOff = (g0 * N + (uint64_t)nb * NB) * 32u;
        DataCopyParams qParams(
            (uint16_t)BG,
            (uint16_t)16u,          // 512 bytes / 32
            (uint16_t)(N - NB),     // (N*32 - 512) / 32
            (uint16_t)0u
        );
        DataCopy(inLoc, qGm[qOff], qParams);

        // scale layout: [E, G, N] half -> for each group g, 16 halfs = 32B (1 block) contiguous
        const uint64_t sOff = g0 * N + (uint64_t)nb * NB;
        LocalTensor<half> sLoc = inLoc[Q_TILE_B].ReinterpretCast<half>();
        DataCopyParams sParams(
            (uint16_t)BG,
            (uint16_t)1u,           // 32 bytes / 32
            (uint16_t)(nBlks - 1u), // (N*2 - 32) / 32
            (uint16_t)0u
        );
        DataCopy(sLoc, sGm[sOff], sParams);
        inQueue.EnQue(inLoc);
    }

    __aicore__ inline void Compute() {
        LocalTensor<uint8_t> inLoc = inQueue.DeQue<uint8_t>();
        LocalTensor<half> outLoc = outQueue.AllocTensor<half>();
        LocalTensor<half> sLoc = inLoc[Q_TILE_B].ReinterpretCast<half>();

        LocalTensor<half> tmpF16 = tmpF16Buf.Get<half>();
        LocalTensor<int32_t> offI32 = offBuf.Get<int32_t>();
        LocalTensor<uint32_t> offU32 = offI32.ReinterpretCast<uint32_t>();
        LocalTensor<half> valF16 = valF16Buf.Get<half>();
        LocalTensor<uint32_t> valU32 = valF16.ReinterpretCast<uint32_t>();
        LocalTensor<half> sRow = sRowBuf.Get<half>();

        // 1) Unpack all 4096 bytes -> 8192 signed FP16 values [8 groups, 16 N, 64 K] in ONE Gather!
        Cast(tmpF16, inLoc, RoundMode::CAST_NONE, Q_TILE_B);
        PipeBarrier<PIPE_V>();
        Cast(offI32, tmpF16, RoundMode::CAST_RINT, Q_TILE_B);
        PipeBarrier<PIPE_V>();
        Muls(offI32, offI32, (int32_t)4, Q_TILE_B);
        PipeBarrier<PIPE_V>();
        Gather(valU32, pairLutUb, offU32, (uint32_t)0, (uint64_t)64, (uint8_t)64, (uint16_t)8);
        PipeBarrier<PIPE_V>();

        // 2) For each group g in 0..8:
        //    (a) Hardware 16x16 FP16 transpose [16 N, 64 K] -> [64 K, 16 N] directly into outLoc!
        //    (b) Replicate 16-col scale to 8 rows (128 halfs) and vector-Mul all 64x16 = 1024 halfs!
        const half zero = (half)0.0f;
        for (uint32_t g = 0; g < BG; ++g) {
            const uint32_t base = g * 1024u; // 16 * 64 = 1024 halfs
            uint64_t srcList[16];
            uint64_t dstList[16];
            for (uint32_t r = 0; r < 16; ++r) {
                srcList[r] = (uint64_t)valF16[base + r * 64u].GetPhyAddr();
                dstList[r] = (uint64_t)outLoc[base + r * 16u].GetPhyAddr();
            }
            // repeatTimes=4 (64/16), dstRepStride=16 (16 rows * 16 halfs = 512B = 16 blocks), srcRepStride=1 (32B = 1 block)
            TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams(false, false, 4, 16, 1));
            // Replicate sLoc[g*16 .. +16] -> sRow[0..128] (8 copies of 16 halfs = 1 block each)
            Adds(sRow, sLoc[g * NB], zero, (uint64_t)16, (uint8_t)8, UnaryRepeatParams(1, 1, 1, 0));
            PipeBarrier<PIPE_V>();
            // Multiply all 64 rows x 16 cols = 8 repeats of 128 halfs by sRow[0..128]!
            Mul(outLoc[base], outLoc[base], sRow, (uint64_t)128, (uint8_t)8, BinaryRepeatParams(1, 1, 1, 8, 8, 0));
            PipeBarrier<PIPE_V>();
        }

        outQueue.EnQue(outLoc);
        inQueue.FreeTensor(inLoc);
    }

    __aicore__ inline void CopyOut(uint32_t e, uint32_t nb, uint32_t gt) {
        LocalTensor<half> outLoc = outQueue.DeQue<half>();
        // FP16 FRACTAL_NZ: [E, N/16, K/16, 16(k), 16(n)] -> linear [E, N/16, K, 16]
        const uint64_t blk = (uint64_t)e * nBlks + nb;
        const uint64_t outOff = (blk * K + (uint64_t)gt * TK) * NB;
        DataCopy(outGm[outOff], outLoc, OUT_TILE_H);
        outQueue.FreeTensor(outLoc);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inQueue;
    TQue<TPosition::VECOUT, 2> outQueue;
    TBuf<TPosition::VECCALC> pairLutBuf, tmpF16Buf, offBuf, valF16Buf, sRowBuf;
    LocalTensor<uint32_t> pairLutUb;
    GlobalTensor<uint8_t> qGm;
    GlobalTensor<half> sGm, outGm;
    uint32_t E = 0, N = 0, K = 0, G = 0, nBlks = 0, gTiles = 0, ngTiles = 0;
    uint64_t totalTiles = 0;
};
} // namespace

extern "C" __global__ __aicore__ void rr_w4a16_unpack_nz(
    GM_ADDR q, GM_ADDR scale, GM_ADDR out,
    uint32_t E, uint32_t N, uint32_t K
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RedRomanUnpackFP16NZ op;
    op.Init(q, scale, out, E, N, K);
    op.Process();
}
