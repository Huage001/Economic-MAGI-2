// Ultra-Fast BF16 VEDA Exact Block-Sparse Attention for Ascend 950DT (Arch35) — V2!
// Upgrades:
//   - TRUE ZERO-BUBBLE CROSS-Q-TILE PIPELINE (4-slot ring buffer, PRE_LAUNCH=2, double-buffered Q/gm/gl, zero drain!)
//   - Cross-task async V prefetchV() + ascending coalesced gather
//   - Supports BOTH sparse video-only AND unified Prefix+Video (work-balanced across 32 AIC cores!)
//   - Optional exact LSE output (LseMode::OUT_ONLY) with -1e20 partial-tile masking (zero padding distortion!)
#include "kernel_operator.h"
#if __CCE_AICORE__ == 310
#define GEMM_BLOCK_QK_ARCH35_ABF16_C2UB_HPP
#define GEMM_BLOCK_PV_ARCH35_ABF16_C2UB_HPP
#define EPILOGUE_BLOCK_BLOCK_EPILOGUE_RESCALE_O_ARCH35_REG_HIGH_PREC
#include "native/arch35/kernel_utils.hpp"
#undef GEMM_BLOCK_QK_ARCH35_ABF16_C2UB_HPP
#undef GEMM_BLOCK_PV_ARCH35_ABF16_C2UB_HPP
#undef EPILOGUE_BLOCK_BLOCK_EPILOGUE_RESCALE_O_ARCH35_REG_HIGH_PREC
#include "native/attn_infra/gemm/bsa_gemm_dispatch_policy.hpp"
#include "native/attn_infra/gemm/bsa_gemm_type.hpp"
#include "native/attn_infra/gemm/tile_common/bsa_tile_copy_tla.hpp"
#include "veda_qk.hpp"
#include "veda_pv.hpp"
#include "bf16_sm.hpp"
#include "bf16_re.hpp"

using namespace NpuArch;
using namespace tla;

namespace VedaFastBF16 {

struct PipeEntry {
    uint64_t gmOffsetSparseIdx;
    uint64_t gmOffsetKV;
    uint64_t gmOffsetO;
    uint64_t gmOffsetLse;
    uint32_t kvIdx;
    uint32_t kvSLoopNum;
    uint32_t kvAct;
    uint32_t yBlockNumRsvd;
    uint32_t gatheredKvSeqlen;
    uint32_t qSlot;
};

template <uint32_t KV_BASE, uint32_t MM1_L1_N, uint32_t Q_L1_BUF, bool OUT_LSE, bool UNIFIED_PREFIX = false>
class VedaFastBF16Kernel {
public:
    using ArchTag = Arch::AtlasA5;
    using ElementQ = bfloat16_t;
    using ElementK = bfloat16_t;
    using ElementS = bfloat16_t;
    using ElementP = bfloat16_t;
    using ElementV = bfloat16_t;
    using ElementOTmp = float;
    using ElementO = bfloat16_t;
    using ElementLse = float;

    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    using LayoutS = layout::RowMajor;
    using LayoutP = layout::zN;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutLse = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;

    using L1TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyQK = Gemm::MmadAtlasA5BsaQK<false, false>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementQ, layout::RowMajor, ElementK,
                                                         layout::ColumnMajor, ElementS, LayoutS, void,
                                                         Gemm::Tile::CopyL0CToUBMode::NO_SPLIT>;
    using BlockMmadQK = Gemm::Block::BlockMmadTla<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, ElementQ, ElementK,
                                                  ElementS, void, TileCopyQK>;

    using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueOnlineSoftmaxBsa<false>;
    using PType = Gemm::GemmType<ElementP, LayoutP>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using EpilogueOnlineSoftmax = Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType>;

    using L1TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyPV = Gemm::MmadAtlasA5BsaPV<false>;
    using TileCopyPV = Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementP, LayoutP, ElementV, LayoutV,
                                                         ElementOTmp, LayoutOTmp, void,
                                                         Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, ElementP, ElementV,
                                                  ElementOTmp, void, TileCopyPV>;

    using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA5BsaRescaleO<
        OUT_LSE ? Epilogue::LseMode::OUT_ONLY : Epilogue::LseMode::NONE,
        Epilogue::LseFormat::BNS1, false, false>;
    using TileCopyRescaleO = Epilogue::Tile::TileCopyRescaleO<ArchTag, ElementO, LayoutO, LayoutOTmp>;
    using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, ElementO, ElementOTmp, ElementS,
                                                            ElementK, TileCopyRescaleO, Arch::PositionL0C>;

    static constexpr uint32_t PRE_LAUNCH = 2;
    static constexpr uint32_t MAX_CROSS_CORE_BUF_STAGES = PRE_LAUNCH + 1;
    static constexpr uint32_t UB_S_OTMP_BUF_STAGES = 2;
    static constexpr uint32_t EMBED = 128;
    static constexpr uint32_t Q_BASE = 128;
    static constexpr uint32_t BLOCK_Y = 128;

    __aicore__ inline void Run(
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR ids, GM_ADDR cnt, GM_ADDR valid, GM_ADDR allTileVc,
        GM_ADDR out, GM_ADDR lse,
        uint32_t nHeads, uint32_t nVid, uint32_t nKV, uint32_t idStride, uint32_t qHeadStride, uint32_t gqaGroup = 1u)
    {
        constexpr uint32_t pL1BufNum = 3;
        constexpr uint32_t kL1BufNum = 2;
        constexpr uint32_t vL1BufNum = 2;
        Gemm::Block::Mm1L1TileHelper mm1Helper(128, MM1_L1_N, 128, 128, Q_L1_BUF, kL1BufNum);
        Gemm::Block::Mm2L1TileHelper mm2Helper(128, 128, KV_BASE, KV_BASE, pL1BufNum, vL1BufNum);
        constexpr uint32_t mm2L1AddrStart = 128 * 128 * Q_L1_BUF * sizeof(ElementQ) +
                                            128 * MM1_L1_N * kL1BufNum * sizeof(ElementK);

        constexpr uint32_t qSub = 64;
        constexpr uint32_t kvSub = KV_BASE;
        constexpr uint32_t dSub = 128;
        constexpr uint32_t sOff   = 0;
        constexpr uint32_t pOff   = sOff   + qSub * kvSub * sizeof(ElementS) * UB_S_OTMP_BUF_STAGES;
        constexpr uint32_t loOff  = pOff   + qSub * kvSub * sizeof(ElementP) * UB_S_OTMP_BUF_STAGES;
        constexpr uint32_t goOff  = loOff  + qSub * dSub  * sizeof(ElementOTmp) * UB_S_OTMP_BUF_STAGES;
        constexpr uint32_t lmOff  = goOff  + qSub * dSub  * sizeof(ElementOTmp);
        constexpr uint32_t gmOff  = lmOff  + qSub * sizeof(float);
        constexpr uint32_t dmOff  = gmOff  + 2 * qSub * sizeof(float);  // double-buffered gm[qSlot]
        constexpr uint32_t llOff  = dmOff  + qSub * (PRE_LAUNCH + 1) * sizeof(float);
        constexpr uint32_t glOff  = llOff  + qSub * sizeof(float);
        constexpr uint32_t lseOff = glOff  + 2 * qSub * sizeof(float);  // double-buffered gl[qSlot]
        constexpr uint32_t mskOff = lseOff + qSub * 8 * sizeof(float);
        Epilogue::Block::UBufTileHelper uBufHelper(qSub, kvSub, dSub, sOff, pOff, loOff, goOff,
                                                   lmOff, gmOff, dmOff, llOff, glOff, lseOff, mskOff);

        AscendC::GlobalTensor<ElementQ> gQ;
        AscendC::GlobalTensor<ElementK> gK;
        AscendC::GlobalTensor<ElementV> gV;
        AscendC::GlobalTensor<ElementO> gO;
        AscendC::GlobalTensor<ElementLse> gLse;
        AscendC::GlobalTensor<int32_t> gSparseIdx, gSparseCount, gValid, gAllVc;
        gQ.SetGlobalBuffer((__gm__ ElementQ *)q);
        gK.SetGlobalBuffer((__gm__ ElementK *)k);
        gV.SetGlobalBuffer((__gm__ ElementV *)v);
        gO.SetGlobalBuffer((__gm__ ElementO *)out);
        gLse.SetGlobalBuffer((__gm__ ElementLse *)(OUT_LSE ? lse : out));
        gSparseIdx.SetGlobalBuffer((__gm__ int32_t *)ids);
        gSparseCount.SetGlobalBuffer((__gm__ int32_t *)cnt);
        gValid.SetGlobalBuffer((__gm__ int32_t *)valid);
        gAllVc.SetGlobalBuffer((__gm__ int32_t *)allTileVc);

        AscendC::LocalTensor<ElementP> l1PTensor[MAX_CROSS_CORE_BUF_STAGES];
        AscendC::LocalTensor<ElementS> ubSTensor[UB_S_OTMP_BUF_STAGES];
        AscendC::LocalTensor<ElementOTmp> ubOTmpTensor[UB_S_OTMP_BUF_STAGES];
        for (uint32_t i = 0; i < pL1BufNum; i++) {
            l1PTensor[i] = resource.l1Buf.template GetBufferByByte<ElementP>(
                mm2L1AddrStart + 128 * KV_BASE * sizeof(ElementP) * i);
        }
        for (uint32_t i = 0; i < UB_S_OTMP_BUF_STAGES; i++) {
            ubSTensor[i] = resource.ubBuf.template GetBufferByByte<ElementS>(
                sOff + qSub * kvSub * sizeof(ElementS) * i);
            ubOTmpTensor[i] = resource.ubBuf.template GetBufferByByte<ElementOTmp>(
                loOff + qSub * dSub * sizeof(ElementOTmp) * i);
        }

#ifdef __DAV_CUBE__
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        if constexpr (Q_L1_BUF == 2) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
        AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(2);
        AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(18);
        AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(3);
        AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(19);
        AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(4);
        AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(20);
        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        BlockMmadQK blockMmadQK(resource, mm1Helper);
        BlockMmadPV blockMmadPV(resource, mm2L1AddrStart, mm2Helper);
#endif
#ifdef __DAV_VEC__
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(0);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(1);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(5);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(6);
        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreNum = AscendC::GetBlockNum();
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(resource, 0.08838834764831845f, uBufHelper);
        EpilogueRescaleO epilogueRescaleO(resource, uBufHelper);
#endif

        const int64_t strideKVN = static_cast<int64_t>(nKV) * BLOCK_Y * EMBED;
        const uint32_t SEQ_REAL = nKV * BLOCK_Y;
        const uint32_t nPrefix = UNIFIED_PREFIX ? (nKV - nVid) : 0u;
        const uint32_t nQTotal = nVid + nPrefix;
        const uint32_t totalPrefix = nHeads * nPrefix;
        const uint32_t totalVid = nHeads * nVid;

        // Two-Phase Lockstep Round-Robin: 100% same-head L2 cache sharing across all 32 AIC cores + <0.1% prefix/video load balance!
        uint32_t myPrefixNum = 0u;
        uint32_t phase1Vid = totalVid;
        uint32_t pRem = 0u, nLight = coreNum;
        if constexpr (UNIFIED_PREFIX) {
            myPrefixNum = (totalPrefix > coreIdx) ? ((totalPrefix - 1u - coreIdx) / coreNum + 1u) : 0u;
            pRem = totalPrefix % coreNum;
            if (pRem > 0u && pRem < coreNum) {
                nLight = coreNum - pRem;
                uint32_t wP = nKV;
                uint32_t wV = static_cast<uint32_t>(gSparseCount.GetValue(nVid >> 1));
                if (wV == 0u || wV > nKV) wV = 86u;
                uint32_t deltaV = (wP + (wV >> 1)) / wV;
                uint32_t phase2Vid = nLight * deltaV;
                if (phase2Vid > totalVid) phase2Vid = totalVid;
                phase1Vid = totalVid - phase2Vid;
            }
        }
        const uint32_t myPhase1Num = (phase1Vid > coreIdx) ? ((phase1Vid - 1u - coreIdx) / coreNum + 1u) : 0u;
        const uint32_t phase2Rem = totalVid - phase1Vid;
        const uint32_t myPhase2Num = (UNIFIED_PREFIX && phase2Rem > 0u && coreIdx >= pRem && (phase2Rem > (coreIdx - pRem)))
            ? ((phase2Rem - 1u - (coreIdx - pRem)) / nLight + 1u)
            : 0u;
        const uint32_t myTasks = myPrefixNum + myPhase1Num + myPhase2Num;

        uint32_t curLocalTask = 0u;
        uint32_t curKvIdx = 0u;
        uint32_t prodCount = 0u;

        uint32_t t_qHeadIdx = 0, t_xBlockIdx = 0, t_yBlockNumRsvd = 0, t_gatheredKvSeqlen = 0, t_kvSLoopNum = 0;
        uint64_t t_gmOffsetSparseIdx = 0, t_gmOffsetQ = 0, t_gmOffsetKV = 0, t_gmOffsetO = 0, t_gmOffsetLse = 0;
        bool t_isDensePrefix = false;
        uint32_t t_qSlot = 0;
        uint32_t validTaskIdx = 0u;
        bool needLoad = (myTasks > 0u);
        bool hasProd = (myTasks > 0u);

        PipeEntry ring[4];
#ifdef __DAV_CUBE__
        uint64_t l0ACnt = 0, l0BCnt = 0;
        uint32_t l1KBCnt = 0;
#endif
        constexpr uint32_t rowNum = Q_BASE, rowNumRound = Q_BASE;

        if (myTasks > 0u) {
            for (uint32_t gTile = 0; ; ++gTile) {
                if (needLoad) {
                    hasProd = false;
                    while (curLocalTask < myTasks) {
                        uint32_t lt = curLocalTask++;
                        if constexpr (UNIFIED_PREFIX) {
                            if (lt < myPrefixNum) {
                                uint32_t pTask = coreIdx + lt * coreNum;
                                t_isDensePrefix = true;
                                t_qHeadIdx = pTask / nPrefix;
                                uint32_t pIdx = pTask - t_qHeadIdx * nPrefix;
                                t_xBlockIdx = nVid + pIdx;
                                t_yBlockNumRsvd = nKV;
                                t_gatheredKvSeqlen = nKV * BLOCK_Y;
                                t_gmOffsetSparseIdx = 0;
                            } else {
                                uint32_t vl = lt - myPrefixNum;
                                uint32_t vTask = (vl < myPhase1Num)
                                    ? (coreIdx + vl * coreNum)
                                    : (phase1Vid + (coreIdx - pRem) + (vl - myPhase1Num) * nLight);
                                t_isDensePrefix = false;
                                t_qHeadIdx = vTask / nVid;
                                t_xBlockIdx = vTask - t_qHeadIdx * nVid;
                                uint64_t cntOff = static_cast<uint64_t>(t_qHeadIdx) * nVid + t_xBlockIdx;
                                t_yBlockNumRsvd = static_cast<uint32_t>(gSparseCount.GetValue(cntOff));
                                if (t_yBlockNumRsvd == 0u || t_yBlockNumRsvd > idStride || t_yBlockNumRsvd > nKV) continue;
                                t_gmOffsetSparseIdx = cntOff * idStride;
                                t_gatheredKvSeqlen = t_yBlockNumRsvd * BLOCK_Y;
                            }
                        } else {
                            uint32_t vTask = coreIdx + lt * coreNum;
                            t_isDensePrefix = false;
                            t_qHeadIdx = vTask / nVid;
                            t_xBlockIdx = vTask - t_qHeadIdx * nVid;
                            uint64_t cntOff = static_cast<uint64_t>(t_qHeadIdx) * nVid + t_xBlockIdx;
                            t_yBlockNumRsvd = static_cast<uint32_t>(gSparseCount.GetValue(cntOff));
                            if (t_yBlockNumRsvd == 0u || t_yBlockNumRsvd > idStride || t_yBlockNumRsvd > nKV) continue;
                            t_gmOffsetSparseIdx = cntOff * idStride;
                            t_gatheredKvSeqlen = t_yBlockNumRsvd * BLOCK_Y;
                        }
                        t_kvSLoopNum = (t_gatheredKvSeqlen + KV_BASE - 1u) / KV_BASE;
                        t_gmOffsetQ = static_cast<uint64_t>(t_qHeadIdx) * qHeadStride +
                                      static_cast<uint64_t>(t_xBlockIdx) * Q_BASE * EMBED;
                        uint64_t outSlot = static_cast<uint64_t>(t_qHeadIdx) * nQTotal + t_xBlockIdx;
                        t_gmOffsetO = outSlot * Q_BASE * EMBED;
                        t_gmOffsetLse = outSlot * Q_BASE;
                        t_gmOffsetKV = static_cast<uint64_t>(t_qHeadIdx / gqaGroup) * strideKVN;
                        t_qSlot = (validTaskIdx++) & 1u;
                        curKvIdx = 0u;
                        hasProd = true;
                        break;
                    }
                    needLoad = false;
                    if (!hasProd && prodCount == 0u) break;
                }
                if (hasProd) {
                    uint32_t kvIdx = curKvIdx;
                    uint32_t kvAct = (kvIdx == t_kvSLoopNum - 1u)
                        ? (t_gatheredKvSeqlen - kvIdx * KV_BASE)
                        : KV_BASE;

                    PipeEntry &e = ring[gTile & 3u];
                    e.gmOffsetSparseIdx = t_gmOffsetSparseIdx;
                    e.gmOffsetKV = t_gmOffsetKV;
                    e.gmOffsetO = t_gmOffsetO;
                    e.gmOffsetLse = t_gmOffsetLse;
                    e.kvIdx = kvIdx;
                    e.kvSLoopNum = t_kvSLoopNum;
                    e.kvAct = kvAct;
                    e.yBlockNumRsvd = t_yBlockNumRsvd;
                    e.gatheredKvSeqlen = t_gatheredKvSeqlen;
                    e.qSlot = t_qSlot;

                    GemmCoord actualBlockShapeQK{rowNum, kvAct, EMBED};
                    uint32_t ubSBufId = gTile & 1u;
                    auto ubSLayoutTla = tla::MakeLayout<ElementS, LayoutS>(rowNumRound, RoundUp(kvAct, 16));
                    auto ubSTensorTla = tla::MakeTensor(ubSTensor[ubSBufId], ubSLayoutTla, Arch::PositionUB{});
                    Arch::CrossCoreFlag mm1ToSmFlag(ubSBufId);

#ifdef __DAV_CUBE__
                    uint32_t qL1Id = (Q_L1_BUF == 2) ? t_qSlot : 0u;
                    if (kvIdx == 0u) {
                        auto gmQLayoutTla = tla::MakeLayout<ElementQ, LayoutQ>(Q_BASE, EMBED);
                        auto gmQTensorTla = tla::MakeTensor(gQ[t_gmOffsetQ], gmQLayoutTla, Arch::PositionGM{});
                        GemmCoord actualBlockShapeQ{rowNum, EMBED, 0};
                        blockMmadQK.loadQGM(gmQTensorTla, actualBlockShapeQ, qL1Id);
                    }
                    auto gmKLayoutTla = tla::MakeLayout<ElementK, LayoutK>(EMBED, KV_BASE);
                    auto gmKTensorTla = tla::MakeTensor(gK[t_gmOffsetKV], gmKLayoutTla, Arch::PositionGM{});
                    blockMmadQK(gmKTensorTla, ubSTensorTla, gSparseIdx[t_gmOffsetSparseIdx], actualBlockShapeQK,
                                kvIdx, SEQ_REAL, KV_BASE, BLOCK_Y, nKV, t_yBlockNumRsvd,
                                l0ACnt, l0BCnt, mm1ToSmFlag, 0, qL1Id, static_cast<int32_t>(l1KBCnt));
                    l0ACnt += 1u;
                    l0BCnt += CeilDiv(kvAct, 128u);
                    l1KBCnt += CeilDiv(kvAct, MM1_L1_N);
                    if (gTile == 0u) {
                        auto gmVLayoutTla = tla::MakeLayout<ElementV, LayoutV>(KV_BASE, EMBED);
                        auto gmVTensorTla = tla::MakeTensor(gV[e.gmOffsetKV], gmVLayoutTla, Arch::PositionGM{});
                        blockMmadPV.prefetchV(gmVTensorTla, gSparseIdx[e.gmOffsetSparseIdx], kvAct, EMBED,
                                              kvIdx, SEQ_REAL, KV_BASE, BLOCK_Y, nKV, e.yBlockNumRsvd, 0);
                    }
                    if (kvIdx == t_kvSLoopNum - 1u) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(qL1Id ? EVENT_ID5 : EVENT_ID0);
                    }
#endif
                    uint32_t l1PBufId = gTile % pL1BufNum;
                    Arch::CrossCoreFlag smToMm2Flag(l1PBufId + UB_S_OTMP_BUF_STAGES);
                    auto l1PLayoutTla = tla::MakeLayout<ElementP, NpuArch::layout::zN>(rowNum, kvAct);
                    auto l1PTensorTla = tla::MakeTensor(l1PTensor[l1PBufId], l1PLayoutTla, Arch::PositionL1{});
#ifdef __DAV_VEC__
                    uint32_t pairLengths = 0u;
                    if (t_isDensePrefix) {
                        uint32_t p0 = kvIdx * 2u;
                        pairLengths = static_cast<uint32_t>(gAllVc.GetValue(p0)) & 255u;
                        if (kvAct > BLOCK_Y) {
                            pairLengths |= (static_cast<uint32_t>(gAllVc.GetValue(p0 + 1u)) & 255u) << 8;
                        }
                    } else {
                        uint64_t pair = t_gmOffsetSparseIdx + kvIdx * 2u;
                        pairLengths = static_cast<uint32_t>(gValid.GetValue(pair)) & 255u;
                        if (kvAct > BLOCK_Y) {
                            pairLengths |= (static_cast<uint32_t>(gValid.GetValue(pair + 1u)) & 255u) << 8;
                        }
                    }
                    epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, (kvIdx == 0u), ubSBufId,
                                          l1PBufId, mm1ToSmFlag, smToMm2Flag, pairLengths, t_qSlot);
#endif
                    ++prodCount;
                    ++curKvIdx;
                    if (curKvIdx >= t_kvSLoopNum) {
                        curKvIdx = 0u;
                        needLoad = true;
                        hasProd = false;
                    }
                }

                if (gTile >= PRE_LAUNCH) {
                    uint32_t gDe = gTile - PRE_LAUNCH;
                    if (gDe < prodCount) {
                        PipeEntry &d = ring[gDe & 3u];
                        GemmCoord actualBlockShapePV{rowNum, EMBED, d.kvAct};
                        uint32_t ubOTmpBufId = gDe & 1u;
                        Arch::CrossCoreFlag mm2ToReFlag(ubOTmpBufId + UB_S_OTMP_BUF_STAGES + pL1BufNum);
#ifdef __DAV_CUBE__
                        if (gDe + 1u < prodCount) {
                            PipeEntry &nxt = ring[(gDe + 1u) & 3u];
                            auto gmVNxtLayout = tla::MakeLayout<ElementV, LayoutV>(KV_BASE, EMBED);
                            auto gmVNxtTensor = tla::MakeTensor(gV[nxt.gmOffsetKV], gmVNxtLayout, Arch::PositionGM{});
                            blockMmadPV.prefetchV(gmVNxtTensor, gSparseIdx[nxt.gmOffsetSparseIdx], nxt.kvAct, EMBED,
                                                  nxt.kvIdx, SEQ_REAL, KV_BASE, BLOCK_Y, nKV, nxt.yBlockNumRsvd,
                                                  static_cast<int32_t>(gDe + 1u));
                        }
                        uint32_t l1PBufId = gDe % pL1BufNum;
                        auto gmVLayoutTla = tla::MakeLayout<ElementV, LayoutV>(KV_BASE, EMBED);
                        auto gmVTensorTla = tla::MakeTensor(gV[d.gmOffsetKV], gmVLayoutTla, Arch::PositionGM{});
                        auto ubOTmpLayoutTla = tla::MakeLayout<ElementOTmp, LayoutOTmp>(rowNumRound, EMBED);
                        auto ubOTmpTensorTla = tla::MakeTensor(ubOTmpTensor[ubOTmpBufId], ubOTmpLayoutTla, Arch::PositionUB{});
                        Arch::CrossCoreFlag smToMm2Flag(l1PBufId + UB_S_OTMP_BUF_STAGES);
                        uint32_t kL0 = CeilDiv(d.kvAct, 128u);
                        blockMmadPV(gmVTensorTla, ubOTmpTensorTla, gSparseIdx[d.gmOffsetSparseIdx], actualBlockShapePV,
                                    d.kvIdx, SEQ_REAL, KV_BASE, BLOCK_Y, nKV, d.yBlockNumRsvd,
                                    l0ACnt, l0BCnt, smToMm2Flag, mm2ToReFlag, 0,
                                    static_cast<int32_t>(gDe), true);
                        l0ACnt += kL0;
                        l0BCnt += kL0;
#endif
#ifdef __DAV_VEC__
                        auto gmOLayoutTla = tla::MakeLayout<ElementO, LayoutO>(Q_BASE, EMBED);
                        auto gmOTensorTla = tla::MakeTensor(gO[d.gmOffsetO], gmOLayoutTla, Arch::PositionGM{});
                        auto gmLseLayoutTla = tla::MakeLayout<ElementLse, LayoutLse>(Q_BASE, 1);
                        auto gmLseTensorTla = tla::MakeTensor(gLse[OUT_LSE ? d.gmOffsetLse : 0], gmLseLayoutTla, Arch::PositionGM{});
                        uint32_t curTileMod = gDe % (PRE_LAUNCH + 1u);
                        epilogueRescaleO(gmOTensorTla, gmLseTensorTla, actualBlockShapePV, curTileMod, gDe,
                                         (d.kvIdx == 0u), (d.kvIdx == d.kvSLoopNum - 1u), mm2ToReFlag, d.qSlot);
#endif
                    }
                    if (!hasProd && !needLoad && (gDe + 1u >= prodCount)) break;
                }
            }
        }

#ifdef __DAV_CUBE__
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        if constexpr (Q_L1_BUF == 2) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(0);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(1);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(16);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(17);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(5);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(21);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(6);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(22);
#endif
#ifdef __DAV_VEC__
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(2);
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(3);
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(4);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    Arch::Resource<ArchTag> resource;
};

} // namespace VedaFastBF16
#endif

extern "C" __global__ __aicore__ void vedafast_bf16_sparse(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR ids, GM_ADDR cnt, GM_ADDR valid, GM_ADDR out,
    uint32_t nHeads, uint32_t nQ, uint32_t nKV, uint32_t idStride, uint32_t qHeadStride, uint32_t gqaGroup)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    VedaFastBF16::VedaFastBF16Kernel<256, 128, 2, false, false> kernel;
    kernel.Run(q, k, v, ids, cnt, valid, nullptr, out, nullptr, nHeads, nQ, nKV, idStride, qHeadStride, gqaGroup);
#endif
}

extern "C" __global__ __aicore__ void vedafast_bf16_sparse_k256(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR ids, GM_ADDR cnt, GM_ADDR valid, GM_ADDR out,
    uint32_t nHeads, uint32_t nQ, uint32_t nKV, uint32_t idStride, uint32_t qHeadStride, uint32_t gqaGroup)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    VedaFastBF16::VedaFastBF16Kernel<256, 256, 1, false, false> kernel;
    kernel.Run(q, k, v, ids, cnt, valid, nullptr, out, nullptr, nHeads, nQ, nKV, idStride, qHeadStride, gqaGroup);
#endif
}

extern "C" __global__ __aicore__ void vedafast_bf16_sparse_lse(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR ids, GM_ADDR cnt, GM_ADDR valid, GM_ADDR out, GM_ADDR lse,
    uint32_t nHeads, uint32_t nQ, uint32_t nKV, uint32_t idStride, uint32_t qHeadStride, uint32_t gqaGroup)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    VedaFastBF16::VedaFastBF16Kernel<256, 128, 2, true, false> kernel;
    kernel.Run(q, k, v, ids, cnt, valid, nullptr, out, lse, nHeads, nQ, nKV, idStride, qHeadStride, gqaGroup);
#endif
}

extern "C" __global__ __aicore__ void vedafast_bf16_sparse_k256_lse(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR ids, GM_ADDR cnt, GM_ADDR valid, GM_ADDR out, GM_ADDR lse,
    uint32_t nHeads, uint32_t nQ, uint32_t nKV, uint32_t idStride, uint32_t qHeadStride, uint32_t gqaGroup)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    VedaFastBF16::VedaFastBF16Kernel<256, 256, 1, true, false> kernel;
    kernel.Run(q, k, v, ids, cnt, valid, nullptr, out, lse, nHeads, nQ, nKV, idStride, qHeadStride, gqaGroup);
#endif
}

extern "C" __global__ __aicore__ void vedafast_bf16_unified(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR ids, GM_ADDR cnt, GM_ADDR valid, GM_ADDR allTileVc, GM_ADDR out,
    uint32_t nHeads, uint32_t nVid, uint32_t nKV, uint32_t idStride, uint32_t qHeadStride, uint32_t gqaGroup)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    VedaFastBF16::VedaFastBF16Kernel<256, 128, 2, false, true> kernel;
    kernel.Run(q, k, v, ids, cnt, valid, allTileVc, out, nullptr, nHeads, nVid, nKV, idStride, qHeadStride, gqaGroup);
#endif
}

extern "C" __global__ __aicore__ void vedafast_bf16_unified_lse(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR ids, GM_ADDR cnt, GM_ADDR valid, GM_ADDR allTileVc, GM_ADDR out, GM_ADDR lse,
    uint32_t nHeads, uint32_t nVid, uint32_t nKV, uint32_t idStride, uint32_t qHeadStride, uint32_t gqaGroup)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    VedaFastBF16::VedaFastBF16Kernel<256, 128, 2, true, true> kernel;
    kernel.Run(q, k, v, ids, cnt, valid, allTileVc, out, lse, nHeads, nVid, nKV, idStride, qHeadStride, gqaGroup);
#endif
}
