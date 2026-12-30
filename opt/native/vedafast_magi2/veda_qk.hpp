/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @brief matmul implementation for single q&k^t base tile
 * This implementation is designed for the following senario:
 * A full q base tile is loaded to L1 from GM at the very beginning,
 * and it remains persistent until each k base tile is dealt
 * A full q*k^t base tile is loaded to UB from l0C, no workspace transit
 */
#ifndef GEMM_BLOCK_QK_ARCH35_ABF16_C2UB_HPP
#define GEMM_BLOCK_QK_ARCH35_ABF16_C2UB_HPP

#include "native/attn_infra/bsa_base_defs.hpp"
#include "native/attn_infra/arch/bsa_resource.hpp"
#include "native/attn_infra/arch/bsa_cross_core_sync.hpp"
#include "native/attn_infra/bsa_coord.hpp"
#include "native/attn_infra/gemm/bsa_gemm_dispatch_policy.hpp"
#include "native/attn_infra/gemm/bsa_helper.hpp"
#include "native/attn_infra/bsa_gemm_coord.hpp"
#include "native/attn_infra/gemm/block/block_mmad_arch35_utils.hpp"
#include "native/attn_infra/gemm/tile_common/bsa_gemm_tile_copy.hpp"
#include "native/attn_infra/gemm/tile_common/bsa_tile_mmad.hpp"
#include "native/tla/layout_bsa.hpp"
#include "native/tla/tensor_bsa.hpp"

////////////////////////////////////////////////////////////////////

namespace NpuArch::Gemm::Block {
////////////////////////////////////////////////////////////////////

template <class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_, class ElementC_, class ElementBias_,
          class TileCopy_, class TileMmad_, bool zNOnlineSoftmax_>
struct BlockMmadTla<MmadAtlasA5BsaQK<false, zNOnlineSoftmax_>, L1TileShape_, L0TileShape_, ElementA_, ElementB_,
                    ElementC_, ElementBias_, TileCopy_, TileMmad_> {
public:
    using DispatchPolicy = MmadAtlasA5BsaQK<false, zNOnlineSoftmax_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using TileCopy = TileCopy_;
    using ElementQ = ElementA_;
    using ElementK = ElementB_;
    using ElementS = ElementC_;

    using TileMmad = TileMmad_;

    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;

    using ElementAccumulator = typename TileCopy::ElementAccumulator;

    using LayoutTagL1A = typename TileCopy::LayoutTagL1A;
    using LayoutTagL1B = typename TileCopy::LayoutTagL1B;
    using LayoutTagL0A = typename TileCopy::LayoutTagL0A;
    using LayoutTagL0B = typename TileCopy::LayoutTagL0B;

    static constexpr Gemm::Tile::CopyL0CToUBMode mm1L0C2UBMode = TileCopy::CopyMode;
    static constexpr uint32_t L0_STAGES = DispatchPolicy::L0_STAGES;
    static constexpr uint32_t L0_TILE_M = tla::get<0>(L0TileShape_{});
    static constexpr uint32_t L0_TILE_N = tla::get<1>(L0TileShape_{});
    static constexpr uint32_t L0_TILE_K = tla::get<2>(L0TileShape_{});
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE = ArchTag::L0A_SIZE / L0_STAGES;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE = ArchTag::L0B_SIZE / L0_STAGES;
    static constexpr uint32_t L0C_HALF_BUF_SIZE = ArchTag::L0C_SIZE / 2;
    static constexpr uint32_t L0C_PINGPONG_BUF_SIZE = L0C_HALF_BUF_SIZE / L0_STAGES;

    static constexpr bool FULL_QUANT_FP8 = AscendC::IsSameType<ElementQ, fp8_e4m3fn_t>::value || AscendC::IsSameType<ElementQ, int8_t>::value;

    __aicore__ inline BlockMmadTla(Arch::Resource<ArchTag> &resource, Mm1L1TileHelper &mm1L1TileHelper)
    {
        l1QBufNum = mm1L1TileHelper.qL1BufNum;
        l1KBufNum = mm1L1TileHelper.kL1BufNum;
        l1ATileM = mm1L1TileHelper.mm1L1TileM;
        l1BTileN = mm1L1TileHelper.mm1L1TileN;
        l1ATileK = mm1L1TileHelper.mm1L1TileKLeft;
        l1BTileK = mm1L1TileHelper.mm1L1TileKRight;
        for (uint32_t i = 0; i < l1QBufNum; i++) {
            l1QTensor[i] =
                resource.l1Buf.template GetBufferByByte<ElementQ>(l1ATileM * l1ATileK * sizeof(ElementQ) * i);
        }
        for (uint32_t i = 0; i < l1KBufNum; i++) {
            l1KTensor[i] = resource.l1Buf.template GetBufferByByte<ElementK>(
                l1ATileM * l1ATileK * sizeof(ElementQ) * l1QBufNum + l1BTileK * l1BTileN * sizeof(ElementK) * i);
        }
        for (uint32_t i = 0; i < L0_STAGES; i++) {
            l0ATensor[i] = resource.l0ABuf.template GetBufferByByte<ElementQ>(L0A_PINGPONG_BUF_SIZE * i);
            l0BTensor[i] = resource.l0BBuf.template GetBufferByByte<ElementK>(L0B_PINGPONG_BUF_SIZE * i);
            l0CTensor[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0C_PINGPONG_BUF_SIZE * i);
        }
    }

    /// Destructor
    __aicore__ inline ~BlockMmadTla() {}

    template <class TensorQ>
    __aicore__ inline void loadQGM(TensorQ &gQTensor, GemmCoord actualOriShape, uint32_t qBufId = 0)
    {
        uint32_t qSTile = actualOriShape[0];
        uint32_t embed = actualOriShape[1];
        using CopyGmToL1A = typename TileCopy_::template CopyGmToL1A<TensorQ>;
        CopyGmToL1A copyGmToL1A;
        auto l1QLayoutTla = tla::MakeLayout<ElementQ, LayoutTagL1A>(qSTile, embed);
        auto l1QTensorTla = tla::MakeTensor(l1QTensor[qBufId], l1QLayoutTla, Arch::PositionL1{});
        auto l1QTensorTlaTile = GetTile(l1QTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(qSTile, embed));
        auto gQTensorTlaTile = GetTile(gQTensor, tla::MakeCoord(0, 0), tla::MakeShape(qSTile, embed));
        event_t qEv = (qBufId == 0) ? EVENT_ID0 : EVENT_ID5;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(qEv);
        copyGmToL1A(l1QTensorTlaTile, gQTensorTlaTile);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(qEv);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(qEv);
    }

    template <class TensorK, class TensorL1K>
    __aicore__ inline void SparseKL1TileNLoad(TensorK &gKTensor, TensorL1K &l1KTensorTla,
                                              AscendC::GlobalTensor<int32_t> gSparseBlockIdx,
                                              uint32_t gatheredKvSTileIdx, uint32_t kvSeqlen, uint32_t kvSBaseTile,
                                              uint32_t blockShapeY, uint32_t yBlockNumAval, uint32_t yBlockNumRsvd,
                                              uint32_t l1KTileNAct, uint32_t embed, uint32_t kvSBaseTileInnerOffset)
    {
        using CopyGmToL1B = typename TileCopy_::template CopyGmToL1B<TensorK>;
        CopyGmToL1B copyGmToL1B;
        uint32_t baseTileStartOffset = gatheredKvSTileIdx * kvSBaseTile + kvSBaseTileInnerOffset;
        if (yBlockNumRsvd == yBlockNumAval) {
            uint32_t actLen = min(l1KTileNAct, kvSeqlen - baseTileStartOffset);
            auto l1Tile = GetTile(l1KTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(embed, actLen));
            auto gTile = GetTile(gKTensor, tla::MakeCoord(0, baseTileStartOffset), tla::MakeShape(embed, actLen));
            copyGmToL1B(l1Tile, gTile);
            return;
        }
        // Coalesced VEDA sparse gather for blockShapeY == 128 (coalesces ascending adjacent tiles up to l1KTileNAct)
        uint32_t b = baseTileStartOffset >> 7;
        uint32_t dealt = 0;
        uint32_t o0 = static_cast<uint32_t>(gSparseBlockIdx.GetValue(b));
        while (dealt < l1KTileNAct && b < yBlockNumRsvd && o0 < yBlockNumAval) {
            uint32_t startOff = o0 << 7;
            uint32_t runLen = min(128u, l1KTileNAct - dealt);
            if (runLen == 0) break;
            ++b;
            uint32_t nextO = 0;
            bool hasNext = false;
            while (dealt + runLen < l1KTileNAct && b < yBlockNumRsvd) {
                nextO = static_cast<uint32_t>(gSparseBlockIdx.GetValue(b));
                if (nextO != o0 + 1u || nextO >= yBlockNumAval) { hasNext = true; break; }
                o0 = nextO;
                runLen += min(128u, l1KTileNAct - (dealt + runLen));
                ++b;
            }
            auto l1Tile = GetTile(l1KTensorTla, tla::MakeCoord(0, dealt), tla::MakeShape(embed, runLen));
            auto gTile = GetTile(gKTensor, tla::MakeCoord(0, startOff), tla::MakeShape(embed, runLen));
            copyGmToL1B(l1Tile, gTile);
            dealt += runLen;
            if (dealt < l1KTileNAct && b < yBlockNumRsvd) {
                o0 = hasNext ? nextO : static_cast<uint32_t>(gSparseBlockIdx.GetValue(b));
            }
        }
    }

    template <class TensorK, class TensorS>
    __aicore__ inline void operator()(TensorK &gKTensor, TensorS &ubCTensor,
                                      AscendC::GlobalTensor<int32_t> gSparseBlockIdx, GemmCoord actualOriShape,
                                      uint32_t gatheredKvSTileIdx, uint32_t kvSeqlen, uint32_t kvSBaseTile,
                                      uint32_t blockShapeY, uint32_t yBlockNumAval, uint32_t yBlockNumRsvd,
                                      uint64_t prefixSumL0AStages, uint64_t prefixSumL0BStages,
                                      Arch::CrossCoreFlag mm1ToSmFlag, uint64_t deqScalar = 0, uint32_t qBufId = 0, int32_t nL1BaseOverride = -1)
    {
        using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorS>;
        CopyL0CToDst copyL0CToDstSub0;
        CopyL0CToDst copyL0CToDstSub1;

        uint32_t qSTile = actualOriShape[0];
        uint32_t embed = actualOriShape[2];
        uint32_t kSTile = actualOriShape[1];

        auto l1QLayoutTla = tla::MakeLayout<ElementQ, LayoutTagL1A>(qSTile, embed);
        auto l1QTensorTla = tla::MakeTensor(l1QTensor[qBufId], l1QLayoutTla, Arch::PositionL1{});

        // P full base tile already on L1
        uint32_t nL1LoopNum = CeilDiv(kSTile, l1BTileN);
        uint32_t mL0LoopNum = CeilDiv(qSTile, L0_TILE_M);
        uint32_t kL0LoopNum = CeilDiv(embed, L0_TILE_K);

        // while splitting the base tile S to 2 AIVs,
        // the order of the elements in each column is expected to be preserved,
        // which means a column in l0C cannot be chunked and processed by dualMode FixPipe seperately.
        // therefore, FixPipe won't launch until each portion(chunked only by columns, based on nbuffer strategy)
        // of the base tile is ready on l0C
        for (uint32_t nL1Itr = 0; nL1Itr < nL1LoopNum; nL1Itr++) {
            uint32_t l1TileNAct = (nL1Itr == nL1LoopNum - 1) ? (kSTile - nL1Itr * l1BTileN) : l1BTileN;
            uint32_t nLoopCounterL1 = (nL1BaseOverride >= 0) ? (static_cast<uint32_t>(nL1BaseOverride) + nL1Itr) : GetCurLoopCounter(gatheredKvSTileIdx, nL1LoopNum, nL1Itr);
            uint32_t l1KBufId = nLoopCounterL1 % l1KBufNum;
            uint32_t l1BEventId = l1KBufId + 1;
            auto l1KLayoutTla = tla::MakeLayout<ElementK, LayoutTagL1B>(embed, l1TileNAct);
            auto l1KTensorTla = tla::MakeTensor(l1KTensor[l1KBufId], l1KLayoutTla, Arch::PositionL1{});
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventId);
            SparseKL1TileNLoad(gKTensor, l1KTensorTla, gSparseBlockIdx, gatheredKvSTileIdx, kvSeqlen, kvSBaseTile,
                               blockShapeY, yBlockNumAval, yBlockNumRsvd, l1TileNAct, embed, nL1Itr * l1BTileN);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventId);
            uint32_t nL0LoopNum = CeilDiv(l1TileNAct, L0_TILE_N);
            for (uint32_t nL0Itr = 0; nL0Itr < nL0LoopNum; nL0Itr++) {
                uint32_t l0TileNAct = (nL0Itr == nL0LoopNum - 1) ? (l1TileNAct - nL0Itr * L0_TILE_N) : L0_TILE_N;
                uint32_t nLoopCounterL0 = GetCurLoopCounter(nL1Itr, nL0LoopNum, nL0Itr);
                // l0C nbuffer chunked only in n loop
                uint32_t l0CLoopCounter = GetCurLoopCounter(nLoopCounterL1, nL0LoopNum, nL0Itr);
                uint32_t l0CBufId = l0CLoopCounter % L0_STAGES;
                uint32_t l0CEventId = l0CBufId;
                auto l0CLayoutTla = tla::MakeLayoutL0C(qSTile, l0TileNAct);
                auto l0CTensorTla = tla::MakeTensor(l0CTensor[l0CBufId], l0CLayoutTla, Arch::PositionL0C{});
                for (uint32_t mL0Itr = 0; mL0Itr < mL0LoopNum; mL0Itr++) {
                    uint32_t l0TileMAct = (mL0Itr == mL0LoopNum - 1) ? (qSTile - mL0Itr * L0_TILE_M) : L0_TILE_M;
                    // different m chunks will be concated in the same piece of l0C buffer
                    auto l0CTensorTlaTile = GetTile(l0CTensorTla, tla::MakeCoord(mL0Itr * L0_TILE_M, 0),
                                                    tla::MakeShape(l0TileMAct, l0TileNAct));
                    for (uint32_t kL0Itr = 0; kL0Itr < kL0LoopNum; kL0Itr++) {
                        uint32_t l0ALoopCounter = prefixSumL0AStages + GetCurLoopCounter(mL0Itr, kL0LoopNum, kL0Itr);
                        uint32_t l0BLoopCounter =
                            prefixSumL0BStages + GetCurLoopCounter(nLoopCounterL0, kL0LoopNum, kL0Itr);
                        uint32_t l0TileKAct = (kL0Itr == kL0LoopNum - 1) ? (embed - kL0Itr * L0_TILE_K) : L0_TILE_K;
                        uint32_t l0ABufId = l0ALoopCounter % L0_STAGES;
                        uint32_t l0BBufId = l0BLoopCounter % L0_STAGES;
                        uint32_t l0AEventId = l0ABufId;
                        uint32_t l0BEventId = l0BBufId + 2;

                        auto l1KTensorTlaTile =
                            GetTile(l1KTensorTla, tla::MakeCoord(kL0Itr * L0_TILE_K, nL0Itr * L0_TILE_N),
                                    tla::MakeShape(l0TileKAct, l0TileNAct));
                        auto l0BLayoutTla = tla::MakeLayout<ElementK, LayoutTagL0B>(l0TileKAct, l0TileNAct);
                        auto l0BTensorTla = tla::MakeTensor(l0BTensor[l0BBufId], l0BLayoutTla, Arch::PositionL0B{});

                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventId);
                        copyL1ToL0B(l0BTensorTla, l1KTensorTlaTile);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0BEventId);
                        if ((nL0Itr == nL0LoopNum - 1) && (mL0Itr == mL0LoopNum - 1) && (kL0Itr == kL0LoopNum - 1)) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventId);
                        }

                        auto l1QTensorTlaTile =
                            GetTile(l1QTensorTla, tla::MakeCoord(mL0Itr * L0_TILE_M, kL0Itr * L0_TILE_K),
                                    tla::MakeShape(l0TileMAct, l0TileKAct));
                        auto l0ALayoutTla = tla::MakeLayout<ElementQ, LayoutTagL0A>(l0TileMAct, l0TileKAct);
                        auto l0ATensorTla = tla::MakeTensor(l0ATensor[l0ABufId], l0ALayoutTla, Arch::PositionL0A{});
                        bool l1ToL0ANoRepeatFlag = (mL0LoopNum == 1) && (kL0LoopNum <= L0_STAGES);

                        // when L0A buffers wouldn't be reused across the k loop
                        // redundant L0A load caused by m loop can be avoided
                        if (l1ToL0ANoRepeatFlag && (nL1Itr == 0) && (nL0Itr == 0)) {
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventId);
                            copyL1ToL0A(l0ATensorTla, l1QTensorTlaTile);
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0AEventId);
                        }

                        bool initMmad = (kL0Itr == 0);
                        uint32_t l0TileMAligned = RoundUp(l0TileMAct, 16);
                        if (l1ToL0ANoRepeatFlag && (nL1Itr == 0) && (nL0Itr == 0)) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0AEventId);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0BEventId);
                        if (mL0Itr == 0 && kL0Itr == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
                        }
                        tileMmad(l0CTensorTlaTile, l0ATensorTla, l0BTensorTla, l0TileMAligned, l0TileNAct, l0TileKAct,
                                 initMmad);
                        if (l1ToL0ANoRepeatFlag && (nL1Itr == nL1LoopNum - 1) && (nL0Itr == nL0LoopNum - 1)) {
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventId);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventId);
                    }
                }
                // fixpipe
                if ((nL1Itr == 0) && (nL0Itr == 0)) {
                    // reverse crossCoreSync, do fixPipe only after ubCTensor is fully released
                    WaitCrossCoreSync<4, PIPE_FIX>(mm1ToSmFlag);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CEventId);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CEventId);
                // 需要kernel传输ubCTensor的时候确保其shape的m，n是满足32B（8个32位元素）对齐的
                // rounded up by 8 and splited in half to each AIV
                // valid rows in AIV0: [0, mFixPAligned8 / 2 - 1]
                // valid rows in AIV1: [mFixPAligned8 / 2, qSTile - 1]
                uint32_t mFixPAligned8 = RoundUp(qSTile, 8);
                uint32_t mPerSubCore = mFixPAligned8 / 2;
                uint32_t nFixPAligned16 = RoundUp(l0TileNAct, 16);
                auto ubCTensorTlaTile = GetTile(ubCTensor, tla::MakeCoord(0, nL1Itr * l1BTileN + nL0Itr * L0_TILE_N),
                                                tla::MakeShape(mPerSubCore, nFixPAligned16));
                auto l0CTensorTlaTileSub0 =
                    GetTile(l0CTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(mPerSubCore, l0TileNAct));
                auto l0CTensorTlaTileSub1 =
                    GetTile(l0CTensorTla, tla::MakeCoord(mPerSubCore, 0), tla::MakeShape(mPerSubCore, l0TileNAct));
                if constexpr (FULL_QUANT_FP8) {
                    copyL0CToDstSub0(ubCTensorTlaTile, l0CTensorTlaTileSub0, deqScalar, false);
                    copyL0CToDstSub1(ubCTensorTlaTile, l0CTensorTlaTileSub1, deqScalar, true);
                } else {
                    copyL0CToDstSub0(ubCTensorTlaTile, l0CTensorTlaTileSub0, false);
                    copyL0CToDstSub1(ubCTensorTlaTile, l0CTensorTlaTileSub1, true);
                }
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
            }
        }
        // crossCoreSync after all fixPipe move
        SetCrossCoreSync<4, PIPE_FIX>(mm1ToSmFlag);
    }

protected:
    /// Data members
    AscendC::LocalTensor<ElementQ> l1QTensor[MAX_L1_STAGES];
    AscendC::LocalTensor<ElementK> l1KTensor[MAX_L1_STAGES];
    AscendC::LocalTensor<ElementQ> l0ATensor[L0_STAGES];
    AscendC::LocalTensor<ElementK> l0BTensor[L0_STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensor[L0_STAGES];

    TileMmad tileMmad;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;

    uint32_t l1ATileM;
    uint32_t l1BTileN;
    uint32_t l1ATileK;
    uint32_t l1BTileK;
    uint32_t l1QBufNum;
    uint32_t l1KBufNum;

    uint32_t l1PPingPongFlag = 0;
    uint32_t l0CPingPongFlag = 0;
    uint32_t l0ABPingPongFlag = 0;
};
////////////////////////////////////////////////////////////////////

} // namespace NpuArch::Gemm::Block
#endif
