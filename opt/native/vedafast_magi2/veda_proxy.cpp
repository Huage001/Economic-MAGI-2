/* Ascend 950DT (Arch35) Cube+Vector L0C-to-UB BF16 Streaming Proxy + Exact Merge Kernel.
 * Reuses Arch35 BlockMmadQK / BlockMmadPV (direct L0C->UB & UB->L1 on-chip datapath, zero HBM S/P/OTmp)
 * with bias injection in online softmax and fused (exact_o, exact_m, exact_s) merge on the final KV tile.
 * Supports arbitrary T_c (e.g. 1606, 803, 402) with qBaseTile=128, kvBaseTile=256, embed=128.
 */
#include "kernel_operator.h"
#if __CCE_AICORE__ == 310
#define GEMM_BLOCK_QK_ARCH35_ABF16_C2UB_HPP
#define GEMM_BLOCK_PV_ARCH35_ABF16_C2UB_HPP
#include "native/arch35/kernel_utils.hpp"
#undef GEMM_BLOCK_QK_ARCH35_ABF16_C2UB_HPP
#undef GEMM_BLOCK_PV_ARCH35_ABF16_C2UB_HPP
#include "native/attn_infra/gemm/bsa_gemm_dispatch_policy.hpp"
#include "native/attn_infra/gemm/bsa_gemm_type.hpp"
#include "native/attn_infra/gemm/tile_common/bsa_tile_copy_tla.hpp"
#include "veda_qk.hpp"
#include "veda_pv.hpp"
#include "native/attn_infra/epilogue/tile_common/bsa_epilogue_tile_copy.hpp"
#include "native/attn_infra/epilogue/bsa_epilogue_dispatch_policy.hpp"

using namespace NpuArch;
using namespace tla;

namespace SparkProxyArch35 {

enum class KvSplitStages { ONE, TWO };

template <bool SKIP_SCALE = false>
class ProxyOnlineSoftmaxBF16 {
public:
    using ArchTag = Arch::AtlasA5;
    using ElementInput = bfloat16_t;
    using ElementOutput = bfloat16_t;
    using LayoutOutput = layout::zN;

    static constexpr uint32_t BLOCK_SIZE_IN_BYTE = 32;
    static constexpr uint32_t HALF_REP_SIZE = 128;
    static constexpr uint32_t FLOAT_REP_SIZE = 64;
    static constexpr uint32_t BLOCK_REP_SIZE = 8;
    static constexpr uint32_t ELE_NUM_PER_C0 = 16;
    static constexpr uint32_t C0_NUM_PER_FRACTAL = 16;
    static constexpr uint32_t UB_S_P_BUF_STAGES = 2;
    static constexpr uint32_t UB_DM_BUF_MAX_STAGES = 3;

    __aicore__ inline ProxyOnlineSoftmaxBF16(Arch::Resource<ArchTag> &resource, float scaleValue_,
                                             Epilogue::Block::UBufTileHelper &uBufTileHelper)
    {
        subBlockIdx_ = AscendC::GetSubBlockIdx();
        scaleValue = AscendC::ToBfloat16(scaleValue_);
        MIN_VALUE = AscendC::ToBfloat16(-1.0e30f);
        for (uint32_t i = 0; i < UB_S_P_BUF_STAGES; i++) {
            lsUbTensor[i] = resource.ubBuf.template GetBufferByByte<ElementInput>(
                uBufTileHelper.sStartOffset +
                uBufTileHelper.qBaseTilePerSubCore * uBufTileHelper.kvBaseTilePerSubCore * sizeof(ElementInput) * i);
            lpUbTensor[i] = resource.ubBuf.template GetBufferByByte<ElementOutput>(
                uBufTileHelper.pStartOffset +
                uBufTileHelper.qBaseTilePerSubCore * uBufTileHelper.kvBaseTilePerSubCore * sizeof(ElementOutput) * i);
        }
        lmUbFloatTensor = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.lmStartOffset);
        gmUbTensor[0] = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.gmStartOffset);
        gmUbTensor[1] = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.gmStartOffset + uBufTileHelper.qBaseTilePerSubCore * sizeof(float));
        for (uint32_t i = 0; i < UB_DM_BUF_MAX_STAGES; i++) {
            dmUbTensor[i] = resource.ubBuf.template GetBufferByByte<float>(
                uBufTileHelper.dmStartOffset + uBufTileHelper.qBaseTilePerSubCore * sizeof(float) * i);
        }
        llUbFloatTensor = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.llStartOffset);
        glUbTensor[0] = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.glStartOffset);
        glUbTensor[1] = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.glStartOffset + uBufTileHelper.qBaseTilePerSubCore * sizeof(float));
        biasUbTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(uBufTileHelper.maskStartOffset);
    }

    template <class TensorDst, class TensorSrc>
    __aicore__ inline void CopyPUbToPL1(TensorDst const &dstTensor, TensorSrc const &srcTensor, uint32_t m)
    {
        const uint32_t blockCount = tla::get<1, 1>(srcTensor.shape());
        AscendC::DataCopyParams repeatParams;
        repeatParams.blockCount = blockCount;
        repeatParams.blockLen = m;
        repeatParams.srcStride = tla::get<1, 1>(srcTensor.stride()) / ELE_NUM_PER_C0 - m;
        repeatParams.dstStride = tla::get<1, 1>(dstTensor.stride()) / ELE_NUM_PER_C0 - m;
        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        auto srcOffset = srcTensor.layout()(srcTensor.coord());
        AscendC::DataCopy(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], repeatParams);
    }

    template <class TensorP>
    __aicore__ inline void operator()(TensorP &l1PTensorTla, AscendC::GlobalTensor<ElementInput> &gBiasTile,
                                      GemmCoord actualBlockShape, uint32_t isFirstKvSTile,
                                      uint32_t ubSBufId, uint32_t l1PBufId, uint32_t qSlot,
                                      Arch::CrossCoreFlag mm1ToSmFlag, Arch::CrossCoreFlag smToMm2Flag)
    {
        uint32_t m = 64;
        uint32_t n = actualBlockShape.n();
        uint16_t mRound = 64;
        uint16_t nRound = RoundUp(n, ELE_NUM_PER_C0);
        uint32_t blockStride = mRound;
        constexpr int16_t vlSize = static_cast<int16_t>(AscendC::GetVecLen() / sizeof(ElementInput));
        constexpr int16_t vlFloatSize = static_cast<int16_t>(AscendC::GetVecLen() / sizeof(float));
        int16_t nLoops = AscendC::CeilDivision(n, vlSize) - 1;
        uint32_t tailN = (n - 1) % vlSize + 1;
        int16_t mLoops = AscendC::CeilDivision(m, vlFloatSize) - 1;
        uint32_t tailM = (m - 1) % vlFloatSize + 1;

        __ubuf__ ElementOutput *pAddr = (__ubuf__ ElementOutput *)lpUbTensor[ubSBufId].GetPhyAddr();
        __ubuf__ ElementInput *sAddr = (__ubuf__ ElementInput *)lsUbTensor[ubSBufId].GetPhyAddr();
        __ubuf__ ElementInput *bAddr = (__ubuf__ ElementInput *)biasUbTensor.GetPhyAddr();
        __ubuf__ float *lastMaxAddr = (__ubuf__ float *)gmUbTensor[qSlot].GetPhyAddr();
        __ubuf__ float *lastSumAddr = (__ubuf__ float *)glUbTensor[qSlot].GetPhyAddr();
        __ubuf__ float *nowMaxFloatAddr = (__ubuf__ float *)lmUbFloatTensor.GetPhyAddr();
        __ubuf__ float *nowSumAddr = (__ubuf__ float *)llUbFloatTensor.GetPhyAddr();
        __ubuf__ float *expMaxUbAddr = (__ubuf__ float *)dmUbTensor[l1PBufId].GetPhyAddr();

        // Load 256 BF16 bias values (512B aligned) while waiting for QK Fixpipe
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::DataCopy(biasUbTensor, gBiasTile, 256);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

        Arch::CrossCoreWaitFlag<4, PIPE_V>(mm1ToSmFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

        if (isFirstKvSTile) {
            if (nLoops == 0) {
                ComputeScaleBiasMax<KvSplitStages::ONE>(sAddr, bAddr, lastMaxAddr, m, tailN, scaleValue, MIN_VALUE, nRound);
            } else {
                ComputeScaleBiasMax<KvSplitStages::TWO>(sAddr, bAddr, lastMaxAddr, m, tailN, scaleValue, MIN_VALUE, nRound);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
            AscendC::PipeBarrier<PIPE_V>();
            uint32_t tailNOdd = tailN / 2;
            uint32_t tailNEven = (tailN + 1) / 2;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2);
            if (nLoops == 0) {
                ComputeExpSubSum16<KvSplitStages::ONE>(pAddr, sAddr, lastMaxAddr, lastSumAddr, m, tailN, blockStride,
                                                       nRound, tailNOdd, tailNEven);
            } else {
                ComputeExpSubSum16<KvSplitStages::TWO>(pAddr, sAddr, lastMaxAddr, lastSumAddr, m, tailN, blockStride,
                                                       nRound, tailNOdd, tailNEven);
            }
        } else {
            if (nLoops == 0) {
                ComputeScaleBiasMax<KvSplitStages::ONE>(sAddr, bAddr, nowMaxFloatAddr, m, tailN, scaleValue, MIN_VALUE, nRound);
            } else {
                ComputeScaleBiasMax<KvSplitStages::TWO>(sAddr, bAddr, nowMaxFloatAddr, m, tailN, scaleValue, MIN_VALUE, nRound);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
            AscendC::PipeBarrier<PIPE_V>();
            UpdateMax(nowMaxFloatAddr, lastMaxAddr, mLoops, tailM);
            AscendC::PipeBarrier<PIPE_V>();
            uint32_t tailNOdd = tailN / 2;
            uint32_t tailNEven = (tailN + 1) / 2;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2);
            if (nLoops == 0) {
                ComputeExpSubSum16<KvSplitStages::ONE>(pAddr, sAddr, nowMaxFloatAddr, nowSumAddr, m, tailN,
                                                       blockStride, nRound, tailNOdd, tailNEven);
            } else {
                ComputeExpSubSum16<KvSplitStages::TWO>(pAddr, sAddr, nowMaxFloatAddr, nowSumAddr, m, tailN,
                                                       blockStride, nRound, tailNOdd, tailNEven);
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        Arch::CrossCoreSetFlag<4, PIPE_V>(mm1ToSmFlag);

        uint32_t curNRound = RoundUp(n, ELE_NUM_PER_C0);
        auto ubPLayoutTla = tla::MakeLayout<ElementOutput, LayoutOutput>(mRound, curNRound);
        auto ubPTensorTla = tla::MakeTensor(lpUbTensor[ubSBufId], ubPLayoutTla, Arch::PositionUB{});
        auto ubPTensorTlaTile = GetTile(ubPTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(m, n));
        auto l1PTensorTlaTile = GetTile(l1PTensorTla, tla::MakeCoord(subBlockIdx_ * 64, 0), tla::MakeShape(m, n));
        Arch::CrossCoreWaitFlag<4, PIPE_MTE3>(smToMm2Flag);

        CopyPUbToPL1(l1PTensorTlaTile, ubPTensorTlaTile, m);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2);
        Arch::CrossCoreSetFlag<4, PIPE_MTE3>(smToMm2Flag);
        if (!isFirstKvSTile) {
            UpdateExpSumAndExpMax(lastSumAddr, expMaxUbAddr, lastMaxAddr, nowSumAddr, nowMaxFloatAddr, mLoops, tailM);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

private:
    ElementInput scaleValue;
    ElementInput MIN_VALUE;
    AscendC::LocalTensor<ElementInput> lsUbTensor[UB_S_P_BUF_STAGES];
    AscendC::LocalTensor<ElementOutput> lpUbTensor[UB_S_P_BUF_STAGES];
    AscendC::LocalTensor<float> gmUbTensor[2];
    AscendC::LocalTensor<float> glUbTensor[2];
    AscendC::LocalTensor<float> dmUbTensor[UB_DM_BUF_MAX_STAGES];
    AscendC::LocalTensor<float> lmUbFloatTensor;
    AscendC::LocalTensor<float> llUbFloatTensor;
    AscendC::LocalTensor<ElementInput> biasUbTensor;
    uint32_t subBlockIdx_;

    template <KvSplitStages stage>
    static __simd_vf__ inline void ComputeScaleBiasMax(__ubuf__ ElementInput *srcUb, __ubuf__ ElementInput *biasUb,
                                                       __ubuf__ float *newMaxUb, uint16_t m, uint32_t tailN,
                                                       ElementInput dScale, ElementInput minVal, uint16_t S2BaseSize)
    {}

    template <>
    static __simd_vf__ inline void ComputeScaleBiasMax<KvSplitStages::ONE>(
        __ubuf__ ElementInput *srcUb, __ubuf__ ElementInput *biasUb, __ubuf__ float *newMaxUb,
        uint16_t m, uint32_t tailN, ElementInput dScale, ElementInput minVal, uint16_t S2BaseSize)
    {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZero = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        constexpr static CastTrait castTraitOne  = {RegLayout::ONE,  SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

        RegTensor<ElementInput> minVreg, srcVreg, scaleVreg, biasVreg;
        RegTensor<float> maxFloatVreg0, maxFloatVreg1, maxTmpFloatVreg, maxTmpFloatVreg0, maxTmpFloatVreg1, floorVreg;
        UnalignReg maxUreg;
        MaskReg pregFull = CreateMask<ElementInput, MaskPattern::ALL>();
        MaskReg pregFloatFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<ElementInput>(tailN);

        Duplicate(minVreg, minVal);
        Duplicate(scaleVreg, dScale);
        Duplicate(floorVreg, -1.0e15f);
        LoadAlign(biasVreg, biasUb);
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign(srcVreg, srcUb + i * S2BaseSize);
            if constexpr (!SKIP_SCALE) { Mul(srcVreg, srcVreg, scaleVreg, pregFull); }
            Add(srcVreg, srcVreg, biasVreg, pregFull);
            Select(srcVreg, srcVreg, minVreg, pregTailN);
            StoreAlign<ElementInput, StoreDist::DIST_NORM_B16>(srcUb + i * S2BaseSize, srcVreg, pregTailN);
            Cast<float, ElementInput, castTraitZero>(maxFloatVreg0, srcVreg, pregFull);
            Cast<float, ElementInput, castTraitOne>(maxFloatVreg1, srcVreg, pregFull);
            ReduceMax(maxTmpFloatVreg0, maxFloatVreg0, pregFull);
            ReduceMax(maxTmpFloatVreg1, maxFloatVreg1, pregFull);
            Max(maxTmpFloatVreg, maxTmpFloatVreg0, maxTmpFloatVreg1, pregFloatFull);
            Max(maxTmpFloatVreg, maxTmpFloatVreg, floorVreg, pregFloatFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxTmpFloatVreg, maxUreg, 1);
        }
        vstas(maxUreg, newMaxUb, 0, POST_UPDATE);
    }

    template <>
    static __simd_vf__ inline void ComputeScaleBiasMax<KvSplitStages::TWO>(
        __ubuf__ ElementInput *srcUb, __ubuf__ ElementInput *biasUb, __ubuf__ float *newMaxUb,
        uint16_t m, uint32_t tailN, ElementInput dScale, ElementInput minVal, uint16_t S2BaseSize)
    {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZero = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        constexpr static CastTrait castTraitOne  = {RegLayout::ONE,  SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

        RegTensor<ElementInput> minVreg, srcVreg0, srcVreg1, scaleVreg, biasVreg0, biasVreg1;
        RegTensor<float> maxFloatVreg0, maxFloatVreg1, maxTmpFloatVreg, maxTmpFloatVreg0, maxTmpFloatVreg1, floorVreg;
        UnalignReg maxUreg;
        MaskReg pregFull = CreateMask<ElementInput, MaskPattern::ALL>();
        MaskReg pregFloatFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<ElementInput>(tailN);

        Duplicate(minVreg, minVal);
        Duplicate(scaleVreg, dScale);
        Duplicate(floorVreg, -1.0e15f);
        LoadAlign(biasVreg0, biasUb);
        LoadAlign(biasVreg1, biasUb + HALF_REP_SIZE);
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign(srcVreg0, srcUb + i * S2BaseSize);
            LoadAlign(srcVreg1, srcUb + i * S2BaseSize + HALF_REP_SIZE);
            if constexpr (!SKIP_SCALE) { Mul(srcVreg0, srcVreg0, scaleVreg, pregFull); Mul(srcVreg1, srcVreg1, scaleVreg, pregFull); }
            Add(srcVreg0, srcVreg0, biasVreg0, pregFull);
            Add(srcVreg1, srcVreg1, biasVreg1, pregFull);
            StoreAlign<ElementInput, StoreDist::DIST_NORM_B16>(srcUb + i * S2BaseSize, srcVreg0, pregFull);
            StoreAlign<ElementInput, StoreDist::DIST_NORM_B16>(srcUb + i * S2BaseSize + HALF_REP_SIZE, srcVreg1, pregTailN);
            Max<ElementInput, MaskMergeMode::MERGING>(srcVreg0, srcVreg0, srcVreg1, pregTailN);
            Cast<float, ElementInput, castTraitZero>(maxFloatVreg0, srcVreg0, pregFull);
            Cast<float, ElementInput, castTraitOne>(maxFloatVreg1, srcVreg0, pregFull);
            ReduceMax(maxTmpFloatVreg0, maxFloatVreg0, pregFull);
            ReduceMax(maxTmpFloatVreg1, maxFloatVreg1, pregFull);
            Max(maxTmpFloatVreg, maxTmpFloatVreg0, maxTmpFloatVreg1, pregFloatFull);
            Max(maxTmpFloatVreg, maxTmpFloatVreg, floorVreg, pregFloatFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxTmpFloatVreg, maxUreg, 1);
        }
        vstas(maxUreg, newMaxUb, 0, POST_UPDATE);
    }

    static __simd_vf__ inline void UpdateMax(__ubuf__ float *nowMaxUb, __ubuf__ float *lastMaxUb, uint16_t mLoops, uint32_t tailM)
    {
        using namespace AscendC::Reg;
        RegTensor<float> nowMaxVreg, lastMaxFloatVreg, maxVreg;
        MaskReg pregFloatFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregFloatTailM = UpdateMask<float>(tailM);
        for (uint16_t i = 0; i < mLoops; ++i) {
            LoadAlign(lastMaxFloatVreg, lastMaxUb + i * FLOAT_REP_SIZE);
            LoadAlign(nowMaxVreg, nowMaxUb + i * FLOAT_REP_SIZE);
            Max(maxVreg, nowMaxVreg, lastMaxFloatVreg, pregFloatFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(nowMaxUb + i * FLOAT_REP_SIZE, maxVreg, pregFloatFull);
        }
        LoadAlign(lastMaxFloatVreg, lastMaxUb + mLoops * FLOAT_REP_SIZE);
        LoadAlign(nowMaxVreg, nowMaxUb + mLoops * FLOAT_REP_SIZE);
        Max(maxVreg, nowMaxVreg, lastMaxFloatVreg, pregFloatFull);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(nowMaxUb + mLoops * FLOAT_REP_SIZE, maxVreg, pregFloatTailM);
    }

    template <KvSplitStages stage>
    static __simd_vf__ inline void ComputeExpSubSum16(__ubuf__ ElementOutput *expUb, __ubuf__ ElementInput *srcUb,
                                                      __ubuf__ float *nowMaxUb, __ubuf__ float *expSumUb, uint16_t m,
                                                      uint32_t tailN, uint32_t blockStride, uint16_t S2BaseSize,
                                                      uint32_t tailNOdd, uint32_t tailNEven)
    {}

    template <>
    static __simd_vf__ inline void ComputeExpSubSum16<KvSplitStages::ONE>(
        __ubuf__ ElementOutput *expUb, __ubuf__ ElementInput *srcUb, __ubuf__ float *nowMaxUb, __ubuf__ float *expSumUb,
        uint16_t m, uint32_t tailN, uint32_t blockStride, uint16_t S2BaseSize, uint32_t tailNOdd, uint32_t tailNEven)
    {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZero     = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        constexpr static CastTrait castTraitOne      = {RegLayout::ONE,  SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        constexpr static CastTrait castTraitZeroDown = {RegLayout::ZERO, SatMode::SAT,     MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_ROUND};
        constexpr static CastTrait castTraitOneDown  = {RegLayout::ONE,  SatMode::SAT,     MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_ROUND};

        RegTensor<ElementInput> expVreg, expDstVreg, expDstVreg0, expDstVreg1;
        RegTensor<float> expFloatVreg0, expFloatVreg1, expSumVreg, maxVreg, expDstFloatVreg0, expDstFloatVreg1;
        UnalignReg expSumUreg;
        MaskReg pregFull = CreateMask<ElementInput, MaskPattern::ALL>();
        MaskReg pregFloatFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<ElementInput>(tailN);
        MaskReg pregtailNOdd = UpdateMask<float>(tailNOdd);
        MaskReg pregtailNEven = UpdateMask<float>(tailNEven);
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(maxVreg, nowMaxUb + i);
            Duplicate(expSumVreg, 0);
            LoadAlign(expVreg, srcUb + i * S2BaseSize);
            Cast<float, ElementInput, castTraitZero>(expFloatVreg0, expVreg, pregFull);
            Cast<float, ElementInput, castTraitOne>(expFloatVreg1, expVreg, pregFull);
            FusedExpSub(expDstFloatVreg0, expFloatVreg0, maxVreg, pregtailNEven);
            FusedExpSub(expDstFloatVreg1, expFloatVreg1, maxVreg, pregtailNOdd);
            Add<float, MaskMergeMode::MERGING>(expSumVreg, expSumVreg, expDstFloatVreg0, pregtailNEven);
            Add<float, MaskMergeMode::MERGING>(expSumVreg, expSumVreg, expDstFloatVreg1, pregtailNOdd);
            Cast<ElementInput, float, castTraitZeroDown>(expDstVreg0, expDstFloatVreg0, pregFloatFull);
            Cast<ElementInput, float, castTraitOneDown>(expDstVreg1, expDstFloatVreg1, pregFloatFull);
            Or((RegTensor<uint16_t> &)expDstVreg, (RegTensor<uint16_t> &)expDstVreg0,
               (RegTensor<uint16_t> &)expDstVreg1, pregFull);
            StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(expUb + i * ELE_NUM_PER_C0, expDstVreg,
                                                                     blockStride, pregTailN);
            ReduceSum(expSumVreg, expSumVreg, pregFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(expSumUb, expSumVreg, expSumUreg, 1);
        }
        vstas(expSumUreg, expSumUb, 0, POST_UPDATE);
    }

    template <>
    static __simd_vf__ inline void ComputeExpSubSum16<KvSplitStages::TWO>(
        __ubuf__ ElementOutput *expUb, __ubuf__ ElementInput *srcUb, __ubuf__ float *nowMaxUb, __ubuf__ float *expSumUb,
        uint16_t m, uint32_t tailN, uint32_t blockStride, uint16_t S2BaseSize, uint32_t tailNOdd, uint32_t tailNEven)
    {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZero     = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        constexpr static CastTrait castTraitOne      = {RegLayout::ONE,  SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        constexpr static CastTrait castTraitZeroDown = {RegLayout::ZERO, SatMode::SAT,     MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_ROUND};
        constexpr static CastTrait castTraitOneDown  = {RegLayout::ONE,  SatMode::SAT,     MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_ROUND};

        RegTensor<ElementInput> expVreg0, expVreg1, expOutVreg0, expOutVreg1, expDstVreg0, expDstVreg1, expDstVreg2, expDstVreg3;
        RegTensor<float> expFloatVreg0, expFloatVreg1, expFloatVreg2, expFloatVreg3, expSumVreg, maxVreg;
        RegTensor<float> expDstFloatVreg0, expDstFloatVreg1, expDstFloatVreg2, expDstFloatVreg3;
        UnalignReg expSumUreg;
        MaskReg pregFull = CreateMask<ElementInput, MaskPattern::ALL>();
        MaskReg pregFloatFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<ElementInput>(tailN);
        MaskReg pregtailNOdd = UpdateMask<float>(tailNOdd);
        MaskReg pregtailNEven = UpdateMask<float>(tailNEven);
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(maxVreg, nowMaxUb + i);
            Duplicate(expSumVreg, 0);
            LoadAlign(expVreg0, srcUb + i * S2BaseSize);
            LoadAlign(expVreg1, srcUb + i * S2BaseSize + HALF_REP_SIZE);
            Cast<float, ElementInput, castTraitZero>(expFloatVreg0, expVreg0, pregFull);
            Cast<float, ElementInput, castTraitOne>(expFloatVreg1, expVreg0, pregFull);
            Cast<float, ElementInput, castTraitZero>(expFloatVreg2, expVreg1, pregFull);
            Cast<float, ElementInput, castTraitOne>(expFloatVreg3, expVreg1, pregFull);
            FusedExpSub(expDstFloatVreg0, expFloatVreg0, maxVreg, pregFloatFull);
            FusedExpSub(expDstFloatVreg1, expFloatVreg1, maxVreg, pregFloatFull);
            FusedExpSub(expDstFloatVreg2, expFloatVreg2, maxVreg, pregtailNEven);
            FusedExpSub(expDstFloatVreg3, expFloatVreg3, maxVreg, pregtailNOdd);
            Add<float, MaskMergeMode::MERGING>(expSumVreg, expSumVreg, expDstFloatVreg0, pregFloatFull);
            Add<float, MaskMergeMode::MERGING>(expSumVreg, expSumVreg, expDstFloatVreg1, pregFloatFull);
            Add<float, MaskMergeMode::MERGING>(expSumVreg, expSumVreg, expDstFloatVreg2, pregtailNEven);
            Add<float, MaskMergeMode::MERGING>(expSumVreg, expSumVreg, expDstFloatVreg3, pregtailNOdd);
            Cast<ElementInput, float, castTraitZeroDown>(expDstVreg0, expDstFloatVreg0, pregFloatFull);
            Cast<ElementInput, float, castTraitOneDown>(expDstVreg1, expDstFloatVreg1, pregFloatFull);
            Cast<ElementInput, float, castTraitZeroDown>(expDstVreg2, expDstFloatVreg2, pregFloatFull);
            Cast<ElementInput, float, castTraitOneDown>(expDstVreg3, expDstFloatVreg3, pregFloatFull);
            Or((RegTensor<uint16_t> &)expOutVreg0, (RegTensor<uint16_t> &)expDstVreg0,
               (RegTensor<uint16_t> &)expDstVreg1, pregFull);
            Or((RegTensor<uint16_t> &)expOutVreg1, (RegTensor<uint16_t> &)expDstVreg2,
               (RegTensor<uint16_t> &)expDstVreg3, pregFull);
            StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(expUb + i * ELE_NUM_PER_C0, expOutVreg0,
                                                                     blockStride, pregFull);
            StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(
                expUb + i * ELE_NUM_PER_C0 + blockStride * ELE_NUM_PER_C0 * BLOCK_REP_SIZE, expOutVreg1, blockStride,
                pregTailN);
            ReduceSum(expSumVreg, expSumVreg, pregFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(expSumUb, expSumVreg, expSumUreg, 1);
        }
        vstas(expSumUreg, expSumUb, 0, POST_UPDATE);
    }

    static __simd_vf__ inline void UpdateExpSumAndExpMax(__ubuf__ float *sumUb, __ubuf__ float *expMaxUb,
                                                  __ubuf__ float *maxUb, __ubuf__ float *expSumUb,
                                                  __ubuf__ float *nowMaxUb, uint16_t mLoops, uint32_t tailM)
    {
        using namespace AscendC::Reg;
        RegTensor<float> nowMaxFloatVreg, lastMaxVreg, expMaxVreg, lastExpSumVreg, brcExpSumFloatVreg, updateExpSumVreg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailM = UpdateMask<float>(tailM);
        for (int16_t i = 0; i < mLoops; ++i) {
            LoadAlign(lastMaxVreg, maxUb + i * FLOAT_REP_SIZE);
            LoadAlign(nowMaxFloatVreg, nowMaxUb + i * FLOAT_REP_SIZE);
            FusedExpSub(expMaxVreg, lastMaxVreg, nowMaxFloatVreg, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb + i * FLOAT_REP_SIZE, expMaxVreg, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(maxUb + i * FLOAT_REP_SIZE, nowMaxFloatVreg, pregFull);
            LoadAlign(lastExpSumVreg, sumUb + i * FLOAT_REP_SIZE);
            LoadAlign(brcExpSumFloatVreg, expSumUb + i * FLOAT_REP_SIZE);
            Mul(updateExpSumVreg, expMaxVreg, lastExpSumVreg, pregFull);
            Add(updateExpSumVreg, updateExpSumVreg, brcExpSumFloatVreg, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb + i * FLOAT_REP_SIZE, updateExpSumVreg, pregFull);
        }
        LoadAlign(lastMaxVreg, maxUb + mLoops * FLOAT_REP_SIZE);
        LoadAlign(nowMaxFloatVreg, nowMaxUb + mLoops * FLOAT_REP_SIZE);
        FusedExpSub(expMaxVreg, lastMaxVreg, nowMaxFloatVreg, pregTailM);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb + mLoops * FLOAT_REP_SIZE, expMaxVreg, pregTailM);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(maxUb + mLoops * FLOAT_REP_SIZE, nowMaxFloatVreg, pregTailM);
        LoadAlign(lastExpSumVreg, sumUb + mLoops * FLOAT_REP_SIZE);
        LoadAlign(brcExpSumFloatVreg, expSumUb + mLoops * FLOAT_REP_SIZE);
        Mul(updateExpSumVreg, expMaxVreg, lastExpSumVreg, pregTailM);
        Add(updateExpSumVreg, updateExpSumVreg, brcExpSumFloatVreg, pregTailM);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb + mLoops * FLOAT_REP_SIZE, updateExpSumVreg, pregTailM);
    }
};


template <bool LSE_MODE = false>
class ProxyRescaleMergeBF16 {
public:
    using ArchTag = Arch::AtlasA5;
    using ElementO = bfloat16_t;
    using ElementOTmp = float;

    static constexpr uint32_t UB_OTMP_BUF_STAGES = 2;
    static constexpr uint32_t UB_DM_BUF_MAX_STAGES = 3;

    __aicore__ inline ProxyRescaleMergeBF16(Arch::Resource<ArchTag> &resource,
                                            Epilogue::Block::UBufTileHelper &uBufTileHelper)
    {
        subBlockIdx_ = AscendC::GetSubBlockIdx();
        for (uint32_t i = 0; i < UB_OTMP_BUF_STAGES; i++) {
            loUbTensor[i] = resource.ubBuf.template GetBufferByByte<float>(
                uBufTileHelper.loStartOffset +
                uBufTileHelper.qBaseTilePerSubCore * uBufTileHelper.embedPerSubCore * sizeof(float) * i);
        }
        for (uint32_t i = 0; i < UB_DM_BUF_MAX_STAGES; i++) {
            dmUbTensor32[i] = resource.ubBuf.template GetBufferByByte<float>(
                uBufTileHelper.dmStartOffset + uBufTileHelper.qBaseTilePerSubCore * sizeof(float) * i);
        }
        goUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.goStartOffset);
        goUbTensor16 = resource.ubBuf.template GetBufferByByte<bfloat16_t>(uBufTileHelper.goStartOffset);
        glUbTensor32[0] = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.glStartOffset);
        glUbTensor32[1] = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.glStartOffset + uBufTileHelper.qBaseTilePerSubCore * sizeof(float));
        gmUbTensor32[0] = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.gmStartOffset);
        gmUbTensor32[1] = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.gmStartOffset + uBufTileHelper.qBaseTilePerSubCore * sizeof(float));
        // Scratch (512 floats at lseStartOffset)
        tmp0Ub = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.lseStartOffset + 0);
        tmp1Ub = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.lseStartOffset + 256);
        tmp2Ub = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.lseStartOffset + 512);
        tmp3Ub = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.lseStartOffset + 768);
        wExUb  = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.lseStartOffset + 1024);
        wPrUb  = resource.ubBuf.template GetBufferByByte<float>(uBufTileHelper.lseStartOffset + 1280);
        // Free UB after biasUb (maskStartOffset + 512): exactM(256B), exactS(256B), exactO(16384B)
        uint32_t base = uBufTileHelper.maskStartOffset + 512;
        exactMUb = resource.ubBuf.template GetBufferByByte<bfloat16_t>(base);
        exactSUb = resource.ubBuf.template GetBufferByByte<float>(base + 256);
        exactOUb = resource.ubBuf.template GetBufferByByte<bfloat16_t>(base + 512);
    }

    __aicore__ inline void PrefetchExact(AscendC::GlobalTensor<bfloat16_t> &gO,
                                         AscendC::GlobalTensor<bfloat16_t> &gMEx,
                                         AscendC::GlobalTensor<float> &gSEx,
                                         int64_t rowBase)
    {
        int64_t subRowBase = rowBase + static_cast<int64_t>(subBlockIdx_) * 64;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
        AscendC::DataCopy(exactOUb, gO[subRowBase * 128], 64 * 128);
        if constexpr (!LSE_MODE) {
            AscendC::DataCopy(exactMUb, gMEx[subRowBase], 64);
        }
        AscendC::DataCopy(exactSUb, gSEx[subRowBase], 64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<bfloat16_t> &gO,
                                      AscendC::GlobalTensor<bfloat16_t> &gMEx,
                                      AscendC::GlobalTensor<float> &gSEx,
                                      int64_t rowBase, uint32_t curTileMod, uint32_t ubOTmpBufId, uint32_t qSlot,
                                      bool isFirstKvSTile, bool isLastKvSTile,
                                      Arch::CrossCoreFlag mm2ToReFlag, bool preloadedExact = false)
    {
        __ubuf__ float *goUb = (__ubuf__ float *)goUbTensor32.GetPhyAddr();
        __ubuf__ float *loUb = (__ubuf__ float *)loUbTensor[ubOTmpBufId].GetPhyAddr();
        __ubuf__ float *dmUb = (__ubuf__ float *)dmUbTensor32[curTileMod].GetPhyAddr();

        Arch::CrossCoreWaitFlag<4, PIPE_V>(mm2ToReFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);

        if (isFirstKvSTile) {
            AscendC::DataCopy(goUbTensor32, loUbTensor[ubOTmpBufId], 64 * 128);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            RescaleAccum64x128(goUb, loUb, dmUb);
            AscendC::PipeBarrier<PIPE_V>();
        }

        if (!isLastKvSTile) {
            Arch::CrossCoreSetFlag<4, PIPE_V>(mm2ToReFlag);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            return;
        }

        // Final tile: exact_o + exact_lse already prefetched on tile kvSLoopNum-2!
        int64_t subRowBase = rowBase + static_cast<int64_t>(subBlockIdx_) * 64;
        if (!preloadedExact) {
            PrefetchExact(gO, gMEx, gSEx, rowBase);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);

        if constexpr (LSE_MODE) {
            // exactSUb holds FP32 natural-log LSE directly (effective exactS = 1.0f)!
            AscendC::Max(tmp1Ub, exactSUb, gmUbTensor32[qSlot], 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(tmp2Ub, exactSUb, tmp1Ub, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(tmp2Ub, tmp2Ub, 64);
        } else {
            // Compute row-wise weights wEx, wPr in FP32 (natural log units)
            // tmp0 = me_ln = float(exactM) * LN2
            AscendC::Cast(tmp0Ub, exactMUb, AscendC::RoundMode::CAST_NONE, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(tmp0Ub, tmp0Ub, 0.6931471805599453f, 64);
            AscendC::PipeBarrier<PIPE_V>();
            // tmp1 = top = max(me_ln, mp_ln)
            AscendC::Max(tmp1Ub, tmp0Ub, gmUbTensor32[qSlot], 64);
            AscendC::PipeBarrier<PIPE_V>();
            // tmp2 = we = exactS * exp(me_ln - top)
            AscendC::Sub(tmp2Ub, tmp0Ub, tmp1Ub, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(tmp2Ub, tmp2Ub, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmp2Ub, tmp2Ub, exactSUb, 64);
        }
        // tmp3 = wc = exp(mp_ln - top)
        AscendC::Sub(tmp3Ub, gmUbTensor32[qSlot], tmp1Ub, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(tmp3Ub, tmp3Ub, 64);
        AscendC::PipeBarrier<PIPE_V>();
        // tmp0 = den_tot = we + mass * wc
        AscendC::Mul(tmp0Ub, glUbTensor32[qSlot], tmp3Ub, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(tmp0Ub, tmp0Ub, tmp2Ub, 64);
        AscendC::PipeBarrier<PIPE_V>();
        // wEx = we / den_tot, wPr = wc / den_tot
        AscendC::Div(wExUb, tmp2Ub, tmp0Ub, 64);
        AscendC::Div(wPrUb, tmp3Ub, tmp0Ub, 64);
        // Cast exactO (BF16) -> FP32 in loUbTensor[ubOTmpBufId] (still owned by V until SetCrossCoreSync!)
        AscendC::Cast(loUbTensor[ubOTmpBufId], exactOUb, AscendC::RoundMode::CAST_NONE, 64 * 128);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
        AscendC::PipeBarrier<PIPE_V>();

        // Fused linear combine: go = lo * wEx + go * wPr
        Merge64x128(goUb, loUb, (__ubuf__ float *)wExUb.GetPhyAddr(), (__ubuf__ float *)wPrUb.GetPhyAddr());
        AscendC::PipeBarrier<PIPE_V>();

        // Release loUb back to Cube now!
        Arch::CrossCoreSetFlag<4, PIPE_V>(mm2ToReFlag);

        if constexpr (LSE_MODE) {
            // Write exact combined log-sum-exp (top + ln(den_tot)) back to gSEx for MAGI-2 attention sinks
            AscendC::Ln(tmp0Ub, tmp0Ub, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(tmp1Ub, tmp1Ub, tmp0Ub, 64);
        }
        // Cast FP32 -> BF16 and write back to gO (and merged LSE to gSEx) in-place
        AscendC::Cast(goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_RINT, 64 * 128);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gO[subRowBase * 128], goUbTensor16, 64 * 128);
        if constexpr (LSE_MODE) {
            AscendC::DataCopy(gSEx[subRowBase], tmp1Ub, 64);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    }

private:
    AscendC::LocalTensor<float> loUbTensor[UB_OTMP_BUF_STAGES];
    AscendC::LocalTensor<float> dmUbTensor32[UB_DM_BUF_MAX_STAGES];
    AscendC::LocalTensor<float> goUbTensor32;
    AscendC::LocalTensor<bfloat16_t> goUbTensor16;
    AscendC::LocalTensor<float> glUbTensor32[2];
    AscendC::LocalTensor<float> gmUbTensor32[2];
    AscendC::LocalTensor<float> tmp0Ub, tmp1Ub, tmp2Ub, tmp3Ub, wExUb, wPrUb;
    AscendC::LocalTensor<bfloat16_t> exactMUb, exactOUb;
    AscendC::LocalTensor<float> exactSUb;
    uint32_t subBlockIdx_;

    static __simd_vf__ inline void RescaleAccum64x128(__ubuf__ float *goUb, __ubuf__ float *loUb, __ubuf__ float *dmUb)
    {
        using namespace AscendC::Reg;
        RegTensor<float> dmVreg, go0, go1, lo0, lo1, mul0, mul1;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t i = 0; i < 64; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dmVreg, dmUb + i);
            LoadAlign<float, LoadDist::DIST_NORM>(go0, goUb + i * 128);
            LoadAlign<float, LoadDist::DIST_NORM>(go1, goUb + i * 128 + 64);
            LoadAlign<float, LoadDist::DIST_NORM>(lo0, loUb + i * 128);
            LoadAlign<float, LoadDist::DIST_NORM>(lo1, loUb + i * 128 + 64);
            Mul(mul0, go0, dmVreg, pregFull);
            Mul(mul1, go1, dmVreg, pregFull);
            Add(go0, mul0, lo0, pregFull);
            Add(go1, mul1, lo1, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(goUb + i * 128, go0, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(goUb + i * 128 + 64, go1, pregFull);
        }
    }

    static __simd_vf__ inline void Merge64x128(__ubuf__ float *goUb, __ubuf__ float *exUb,
                                        __ubuf__ float *wEx, __ubuf__ float *wPr)
    {
        using namespace AscendC::Reg;
        RegTensor<float> weVreg, wpVreg, go0, go1, ex0, ex1, t0, t1;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t i = 0; i < 64; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(weVreg, wEx + i);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(wpVreg, wPr + i);
            LoadAlign<float, LoadDist::DIST_NORM>(go0, goUb + i * 128);
            LoadAlign<float, LoadDist::DIST_NORM>(go1, goUb + i * 128 + 64);
            LoadAlign<float, LoadDist::DIST_NORM>(ex0, exUb + i * 128);
            LoadAlign<float, LoadDist::DIST_NORM>(ex1, exUb + i * 128 + 64);
            Mul(t0, ex0, weVreg, pregFull);
            Mul(t1, ex1, weVreg, pregFull);
            Mul(go0, go0, wpVreg, pregFull);
            Mul(go1, go1, wpVreg, pregFull);
            Add(go0, t0, go0, pregFull);
            Add(go1, t1, go1, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(goUb + i * 128, go0, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(goUb + i * 128 + 64, go1, pregFull);
        }
    }
};


template <bool LSE_MODE = false, bool SKIP_SCALE = false, bool Q64_BIAS = false>
class SparkProxyBF16Kernel {
public:
    using ArchTag = Arch::AtlasA5;
    using ElementQ = bfloat16_t;
    using ElementK = bfloat16_t;
    using ElementV = bfloat16_t;
    using ElementS = bfloat16_t;
    using ElementP = bfloat16_t;
    using ElementOTmp = float;

    using L1TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyQK = Gemm::MmadAtlasA5BsaQK<false, false>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, ElementQ, layout::RowMajor, ElementK, layout::ColumnMajor,
        ElementS, layout::RowMajor, void, Gemm::Tile::CopyL0CToUBMode::NO_SPLIT>;
    using BlockMmadQK = Gemm::Block::BlockMmadTla<
        DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, ElementQ, ElementK, ElementS, void, TileCopyQK>;

    using L1TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyPV = Gemm::MmadAtlasA5BsaPV<false>;
    using TileCopyPV = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, ElementP, layout::zN, ElementV, layout::RowMajor,
        ElementOTmp, layout::RowMajor, void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<
        DispatchPolicyPV, L1TileShapePV, L0TileShapePV, ElementP, ElementV, ElementOTmp, void, TileCopyPV>;

    static constexpr uint32_t PRE_LAUNCH = 2;
    static constexpr uint32_t MAX_CROSS_CORE_BUF_STAGES = 3;
    static constexpr uint32_t UB_S_OTMP_BUF_STAGES = 2;
    static constexpr uint32_t EMBED = 128;
    static constexpr uint32_t Q_BASE = 128;
    static constexpr uint32_t KV_BASE = 256;

    __aicore__ inline uint64_t CalcPrefixStages(uint32_t idx, uint32_t s1, uint32_t s2, uint32_t loopNum, bool isMm1)
    {
        if (isMm1) {
            return (idx <= PRE_LAUNCH) ? (idx * s1) : (idx * s1 + (idx - PRE_LAUNCH) * s2);
        } else {
            return (idx < loopNum - PRE_LAUNCH) ? ((idx + 1 + PRE_LAUNCH) * s1 + idx * s2)
                                                : (loopNum * s1 + idx * s2);
        }
    }

    __aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR bias, GM_ADDR denseIdx,
                               GM_ADDR out, GM_ADDR mEx, GM_ADDR sEx,
                               uint32_t nHeads, uint32_t nQ, uint32_t qSeqStride, uint32_t oSeqStride,
                               uint32_t kvSeqlen, uint32_t kvSeqlenAligned, uint32_t biasStride, uint32_t gqaGroup = 1u)
    {
        // L1 tile configuration (416 KB < 512 KB): V needs KRight=256 (64KB per buf)!
        Gemm::Block::Mm1L1TileHelper mm1Helper(128, 128, 128, 128, 2, 2);
        Gemm::Block::Mm2L1TileHelper mm2Helper(128, 128, 256, 256, 3, 2);
        uint32_t mm2L1AddrStart = 128 * 128 * 2 * 2 + 128 * 128 * 2 * 2; // 128 KB (total 448 KB < 512 KB)
        uint32_t mm1L0A = 1, mm1L0B = 2, mm2L0A = 2, mm2L0B = 2;

        // UB layout (251.4 KB < 256 KB)
        uint32_t sOff   = 0;
        uint32_t pOff   = sOff   + 64 * 256 * 2 * 2; // 65536
        uint32_t loOff  = pOff   + 64 * 256 * 2 * 2; // 131072
        uint32_t goOff  = loOff  + 64 * 128 * 4 * 2; // 196608
        uint32_t lmOff  = goOff  + 64 * 128 * 4;     // 229376
        uint32_t gmOff  = lmOff  + 64 * 4;           // 229632
        uint32_t dmOff  = gmOff  + 64 * 2 * 4;       // 230144 (2 slots for gm!)
        uint32_t llOff  = dmOff  + 64 * 3 * 4;       // 230912
        uint32_t glOff  = llOff  + 64 * 4;           // 231168
        uint32_t lseOff = glOff  + 64 * 2 * 4;       // 231680 (2 slots for gl!)
        uint32_t mskOff = lseOff + 64 * 8 * 4;       // 233216
        Epilogue::Block::UBufTileHelper uBufHelper(64, 256, 128, sOff, pOff, loOff, goOff,
                                                   lmOff, gmOff, dmOff, llOff, glOff, lseOff, mskOff);

        AscendC::GlobalTensor<bfloat16_t> gQ, gK, gV, gBias, gO, gMEx;
        AscendC::GlobalTensor<float> gSEx;
        AscendC::GlobalTensor<int32_t> gDenseIdx;
        gQ.SetGlobalBuffer((__gm__ bfloat16_t *)q);
        gK.SetGlobalBuffer((__gm__ bfloat16_t *)k);
        gV.SetGlobalBuffer((__gm__ bfloat16_t *)v);
        gBias.SetGlobalBuffer((__gm__ bfloat16_t *)bias);
        gDenseIdx.SetGlobalBuffer((__gm__ int32_t *)denseIdx);
        gO.SetGlobalBuffer((__gm__ bfloat16_t *)out);
        gMEx.SetGlobalBuffer((__gm__ bfloat16_t *)mEx);
        gSEx.SetGlobalBuffer((__gm__ float *)sEx);

        AscendC::LocalTensor<bfloat16_t> l1PTensor[MAX_CROSS_CORE_BUF_STAGES];
        AscendC::LocalTensor<bfloat16_t> ubSTensor[UB_S_OTMP_BUF_STAGES];
        AscendC::LocalTensor<float> ubOTmpTensor[UB_S_OTMP_BUF_STAGES];
        for (uint32_t i = 0; i < 3; i++) {
            l1PTensor[i] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(mm2L1AddrStart + 128 * 256 * 2 * i);
        }
        for (uint32_t i = 0; i < 2; i++) {
            ubSTensor[i] = resource.ubBuf.template GetBufferByByte<bfloat16_t>(sOff + 64 * 256 * 2 * i);
            ubOTmpTensor[i] = resource.ubBuf.template GetBufferByByte<float>(loOff + 64 * 128 * 4 * i);
        }

        // Init sync flags
#ifdef __DAV_CUBE__
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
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
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(0);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(1);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(5);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(6);
        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreNum = AscendC::GetBlockNum();
        ProxyOnlineSoftmaxBF16<SKIP_SCALE> epilogueSM(resource, 0.08838834764831845f, uBufHelper);
        ProxyRescaleMergeBF16<LSE_MODE> epilogueRE(resource, uBufHelper);
#endif

        const uint32_t kvSLoopNum = CeilDiv(kvSeqlen, KV_BASE);
        const uint32_t totalTasks = nHeads * nQ;
        const uint32_t myTasks = (totalTasks > coreIdx) ? ((totalTasks - 1 - coreIdx) / coreNum + 1) : 0u;
        const uint32_t totalTiles = myTasks * kvSLoopNum;
        if (totalTiles > 0) {
#ifdef __DAV_CUBE__
            uint64_t l0ACnt = 0, l0BCnt = 0;
            uint32_t l1KBCnt = 0;
#endif
            for (uint32_t gTile = 0; gTile < totalTiles + PRE_LAUNCH; ++gTile) {
                if (gTile < totalTiles) {
                    uint32_t qIdx = gTile / kvSLoopNum;
                    uint32_t kvTileIdx = gTile - qIdx * kvSLoopNum;
                    uint32_t qSlot = qIdx & 1u;
                    uint32_t taskIdx = coreIdx + qIdx * coreNum;
                    uint32_t headIdx = taskIdx / nQ;
                    uint32_t qbIdx = taskIdx - headIdx * nQ;
                    int64_t rowBase = static_cast<int64_t>(headIdx) * qSeqStride + static_cast<int64_t>(qbIdx) * Q_BASE;
                    int64_t gmOffsetQ = rowBase * EMBED;
                    int64_t gmOffsetKV = static_cast<int64_t>(headIdx / gqaGroup) * kvSeqlenAligned * EMBED;
                    uint32_t kvAct = (kvTileIdx == kvSLoopNum - 1) ? (kvSeqlen - kvTileIdx * KV_BASE) : KV_BASE;
                    GemmCoord shapeQK{Q_BASE, kvAct, EMBED};
                    uint32_t ubSBufId = gTile & 1u;
                    auto ubSLayout = tla::MakeLayout<bfloat16_t, layout::RowMajor>(Q_BASE, RoundUp(kvAct, 16));
                    auto ubSTensorTla = tla::MakeTensor(ubSTensor[ubSBufId], ubSLayout, Arch::PositionUB{});
                    Arch::CrossCoreFlag mm1ToSmFlag(ubSBufId);
#ifdef __DAV_CUBE__
                    if (kvTileIdx == 0) {
                        auto gmQLayout = tla::MakeLayout<bfloat16_t, layout::RowMajor>(Q_BASE, EMBED);
                        auto gmQTensorTla = tla::MakeTensor(gQ[gmOffsetQ], gmQLayout, Arch::PositionGM{});
                        GemmCoord shapeQ{Q_BASE, EMBED, 0};
                        blockMmadQK.loadQGM(gmQTensorTla, shapeQ, qSlot);
                    }
                    auto gmKLayout = tla::MakeLayout<bfloat16_t, layout::ColumnMajor>(EMBED, KV_BASE);
                    auto gmKTensorTla = tla::MakeTensor(gK[gmOffsetKV], gmKLayout, Arch::PositionGM{});
                    uint32_t nL1 = (kvAct > 128u) ? 2u : 1u;
                    blockMmadQK(gmKTensorTla, ubSTensorTla, gDenseIdx, shapeQK,
                                kvTileIdx, kvSeqlen, KV_BASE, KV_BASE, kvSLoopNum, kvSLoopNum,
                                l0ACnt, l0BCnt, mm1ToSmFlag, 0, qSlot, static_cast<int32_t>(l1KBCnt));
                    l0ACnt += 1;
                    l0BCnt += nL1;
                    l1KBCnt += nL1;
                    if (kvTileIdx == kvSLoopNum - 1) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(qSlot ? EVENT_ID5 : EVENT_ID0);
                    }
#endif
                    uint32_t l1PBufId = gTile % 3u;
                    Arch::CrossCoreFlag smToMm2Flag(l1PBufId + 2);
                    auto l1PLayout = tla::MakeLayout<bfloat16_t, layout::zN>(Q_BASE, kvAct);
                    auto l1PTensorTla = tla::MakeTensor(l1PTensor[l1PBufId], l1PLayout, Arch::PositionL1{});
#ifdef __DAV_VEC__
                    int64_t gmOffsetBias = Q64_BIAS
                        ? (static_cast<int64_t>(taskIdx) * 2 + static_cast<int64_t>(AscendC::GetSubBlockIdx())) * biasStride
                        : static_cast<int64_t>(taskIdx) * biasStride;
                    auto gBiasTile = gBias[gmOffsetBias + kvTileIdx * KV_BASE];
                    epilogueSM(l1PTensorTla, gBiasTile, shapeQK, (kvTileIdx == 0),
                               ubSBufId, l1PBufId, qSlot, mm1ToSmFlag, smToMm2Flag);
#endif
                }
                if (gTile >= PRE_LAUNCH) {
                    uint32_t gDe = gTile - PRE_LAUNCH;
                    uint32_t qIdxDe = gDe / kvSLoopNum;
                    uint32_t kvTileDe = gDe - qIdxDe * kvSLoopNum;
                    uint32_t qSlotDe = qIdxDe & 1u;
                    uint32_t taskIdxDe = coreIdx + qIdxDe * coreNum;
                    uint32_t headIdxDe = taskIdxDe / nQ;
                    uint32_t qbIdxDe = taskIdxDe - headIdxDe * nQ;
                    int64_t rowBaseDe = static_cast<int64_t>(headIdxDe) * oSeqStride + static_cast<int64_t>(qbIdxDe) * Q_BASE;
                    int64_t gmOffsetKVDe = static_cast<int64_t>(headIdxDe / gqaGroup) * kvSeqlenAligned * EMBED;
                    uint32_t kvAct = (kvTileDe == kvSLoopNum - 1) ? (kvSeqlen - kvTileDe * KV_BASE) : KV_BASE;
                    GemmCoord shapePV{Q_BASE, EMBED, kvAct};
                    uint32_t ubOTmpBufId = gDe & 1u;
                    Arch::CrossCoreFlag mm2ToReFlag(ubOTmpBufId + 5);
#ifdef __DAV_CUBE__
                    uint32_t l1PBufId = gDe % 3u;
                    auto gmVLayout = tla::MakeLayout<bfloat16_t, layout::RowMajor>(KV_BASE, EMBED);
                    auto gmVTensorTla = tla::MakeTensor(gV[gmOffsetKVDe], gmVLayout, Arch::PositionGM{});
                    auto ubOLayout = tla::MakeLayout<float, layout::RowMajor>(Q_BASE, EMBED);
                    auto ubOTensorTla = tla::MakeTensor(ubOTmpTensor[ubOTmpBufId], ubOLayout, Arch::PositionUB{});
                    Arch::CrossCoreFlag smToMm2Flag(l1PBufId + 2);
                    uint32_t kL0 = (kvAct > 128u) ? 2u : 1u;
                    blockMmadPV(gmVTensorTla, ubOTensorTla, gDenseIdx, shapePV,
                                kvTileDe, kvSeqlen, KV_BASE, KV_BASE, kvSLoopNum, kvSLoopNum,
                                l0ACnt, l0BCnt, smToMm2Flag, mm2ToReFlag, 0, static_cast<int32_t>(gDe));
                    l0ACnt += kL0;
                    l0BCnt += kL0;
#endif
#ifdef __DAV_VEC__
                    if (kvSLoopNum >= 2 && kvTileDe == kvSLoopNum - 2) {
                        epilogueRE.PrefetchExact(gO, gMEx, gSEx, rowBaseDe);
                    }
                    uint32_t curTileMod = gDe % 3u;
                    epilogueRE(gO, gMEx, gSEx, rowBaseDe, curTileMod, ubOTmpBufId, qSlotDe,
                               (kvTileDe == 0), (kvTileDe == kvSLoopNum - 1), mm2ToReFlag, (kvSLoopNum >= 2));
#endif
                }
            }
        }

        // Release sync flags
#ifdef __DAV_CUBE__
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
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
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(2);
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(3);
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(4);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }


    struct WinPipeEntry {
        int64_t rowBaseO;
        int64_t gmOffsetKV;
        uint32_t cid;
        uint32_t kvIdx;
        uint32_t kvSLoopNum;
        uint32_t kvAct;
        uint32_t qSlot;
    };

    __aicore__ inline void RunWindow(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR bias,
                                     GM_ADDR chunkIds, GM_ADDR chunkCnt,
                                     GM_ADDR out, GM_ADDR mEx, GM_ADDR sEx,
                                     uint32_t nHeads, uint32_t nQ, uint32_t qSeqStride, uint32_t oSeqStride,
                                     uint32_t kvSeqlen, uint32_t kvSeqlenAligned, uint32_t biasStride, uint32_t maxChunks)
    {
        Gemm::Block::Mm1L1TileHelper mm1Helper(128, 128, 128, 128, 2, 2);
        Gemm::Block::Mm2L1TileHelper mm2Helper(128, 128, 256, 256, 3, 2);
        uint32_t mm2L1AddrStart = 128 * 128 * 2 * 2 + 128 * 128 * 2 * 2;
        uint32_t sOff   = 0;
        uint32_t pOff   = sOff   + 64 * 256 * 2 * 2;
        uint32_t loOff  = pOff   + 64 * 256 * 2 * 2;
        uint32_t goOff  = loOff  + 64 * 128 * 4 * 2;
        uint32_t lmOff  = goOff  + 64 * 128 * 4;
        uint32_t gmOff  = lmOff  + 64 * 4;
        uint32_t dmOff  = gmOff  + 64 * 2 * 4;
        uint32_t llOff  = dmOff  + 64 * 3 * 4;
        uint32_t glOff  = llOff  + 64 * 4;
        uint32_t lseOff = glOff  + 64 * 2 * 4;
        uint32_t mskOff = lseOff + 64 * 8 * 4;
        Epilogue::Block::UBufTileHelper uBufHelper(64, 256, 128, sOff, pOff, loOff, goOff,
                                                   lmOff, gmOff, dmOff, llOff, glOff, lseOff, mskOff);

        AscendC::GlobalTensor<bfloat16_t> gQ, gK, gV, gBias, gO, gMEx;
        AscendC::GlobalTensor<float> gSEx;
        AscendC::GlobalTensor<int32_t> gChunkIds, gChunkCnt;
        gQ.SetGlobalBuffer((__gm__ bfloat16_t *)q);
        gK.SetGlobalBuffer((__gm__ bfloat16_t *)k);
        gV.SetGlobalBuffer((__gm__ bfloat16_t *)v);
        gBias.SetGlobalBuffer((__gm__ bfloat16_t *)bias);
        gChunkIds.SetGlobalBuffer((__gm__ int32_t *)chunkIds);
        gChunkCnt.SetGlobalBuffer((__gm__ int32_t *)chunkCnt);
        gO.SetGlobalBuffer((__gm__ bfloat16_t *)out);
        if constexpr (!LSE_MODE) {
            gMEx.SetGlobalBuffer((__gm__ bfloat16_t *)mEx);
        }
        gSEx.SetGlobalBuffer((__gm__ float *)sEx);

        AscendC::LocalTensor<bfloat16_t> ubSTensor[UB_S_OTMP_BUF_STAGES];
        AscendC::LocalTensor<float> ubOTmpTensor[UB_S_OTMP_BUF_STAGES];
        AscendC::LocalTensor<bfloat16_t> l1PTensor[MAX_CROSS_CORE_BUF_STAGES];
        for (uint32_t i = 0; i < UB_S_OTMP_BUF_STAGES; i++) {
            ubSTensor[i] = resource.ubBuf.template GetBufferByByte<bfloat16_t>(sOff + 64 * 256 * 2 * i);
            ubOTmpTensor[i] = resource.ubBuf.template GetBufferByByte<float>(loOff + 64 * 128 * 4 * i);
        }
        for (uint32_t i = 0; i < MAX_CROSS_CORE_BUF_STAGES; i++) {
            l1PTensor[i] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(mm2L1AddrStart + 128 * 256 * 2 * i);
        }

#ifdef __DAV_CUBE__
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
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
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(0);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(1);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(5);
        AscendC::CrossCoreSetFlag<4, PIPE_V>(6);
        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreNum = AscendC::GetBlockNum();
        ProxyOnlineSoftmaxBF16<SKIP_SCALE> epilogueSM(resource, 0.08838834764831845f, uBufHelper);
        ProxyRescaleMergeBF16<LSE_MODE> epilogueRE(resource, uBufHelper);
#endif

        const uint32_t totalChunks = CeilDiv(kvSeqlen, KV_BASE);
        const uint32_t totalTasks = nHeads * nQ;
        const uint32_t myTasks = (totalTasks > coreIdx) ? ((totalTasks - 1u - coreIdx) / coreNum + 1u) : 0u;

        uint32_t curLocalTask = 0u;
        uint32_t curKvIdx = 0u;
        uint32_t prodCount = 0u;
        uint32_t validTaskIdx = 0u;
        bool needLoad = true;
        bool hasProd = false;

        uint32_t t_taskIdx = 0u, t_qbIdx = 0u, t_kvSLoopNum = 0u, t_qSlot = 0u;
        int64_t t_gmOffsetQ = 0, t_gmOffsetKV = 0, t_rowBaseO = 0;
        WinPipeEntry ring[4];

#ifdef __DAV_CUBE__
        uint64_t l0ACnt = 0, l0BCnt = 0;
        uint32_t l1KBCnt = 0;
#endif

        if (myTasks > 0u) {
            for (uint32_t gTile = 0; ; ++gTile) {
                if (needLoad) {
                    hasProd = false;
                    while (curLocalTask < myTasks) {
                        uint32_t lt = curLocalTask++;
                        uint32_t taskIdx = coreIdx + lt * coreNum;
                        uint32_t headIdx = taskIdx / nQ;
                        uint32_t qbIdx = taskIdx - headIdx * nQ;
                        uint32_t nCh = static_cast<uint32_t>(gChunkCnt.GetValue(qbIdx));
                        if (nCh == 0u || nCh > maxChunks) continue;
                        t_taskIdx = taskIdx;
                        t_qbIdx = qbIdx;
                        t_kvSLoopNum = nCh;
                        t_qSlot = (validTaskIdx++) & 1u;
                        int64_t rowBaseQ = static_cast<int64_t>(headIdx) * qSeqStride + static_cast<int64_t>(qbIdx) * Q_BASE;
                        t_gmOffsetQ = rowBaseQ * EMBED;
                        t_rowBaseO = static_cast<int64_t>(headIdx) * oSeqStride + static_cast<int64_t>(qbIdx) * Q_BASE;
                        t_gmOffsetKV = static_cast<int64_t>(headIdx) * kvSeqlenAligned * EMBED;
                        curKvIdx = 0u;
                        hasProd = true;
                        break;
                    }
                    needLoad = false;
                    if (!hasProd && prodCount == 0u) break;
                }

                if (hasProd) {
                    uint32_t kvIdx = curKvIdx;
                    uint32_t cid = static_cast<uint32_t>(gChunkIds.GetValue(static_cast<uint64_t>(t_qbIdx) * maxChunks + kvIdx));
                    uint32_t kvAct = (cid == totalChunks - 1u) ? (kvSeqlen - cid * KV_BASE) : KV_BASE;

                    WinPipeEntry &e = ring[gTile & 3u];
                    e.rowBaseO = t_rowBaseO;
                    e.gmOffsetKV = t_gmOffsetKV;
                    e.cid = cid;
                    e.kvIdx = kvIdx;
                    e.kvSLoopNum = t_kvSLoopNum;
                    e.kvAct = kvAct;
                    e.qSlot = t_qSlot;

                    GemmCoord shapeQK{Q_BASE, kvAct, EMBED};
                    uint32_t ubSBufId = gTile & 1u;
                    auto ubSLayout = tla::MakeLayout<bfloat16_t, layout::RowMajor>(Q_BASE, RoundUp(kvAct, 16));
                    auto ubSTensorTla = tla::MakeTensor(ubSTensor[ubSBufId], ubSLayout, Arch::PositionUB{});
                    Arch::CrossCoreFlag mm1ToSmFlag(ubSBufId);
#ifdef __DAV_CUBE__
                    if (kvIdx == 0u) {
                        auto gmQLayout = tla::MakeLayout<bfloat16_t, layout::RowMajor>(Q_BASE, EMBED);
                        auto gmQTensorTla = tla::MakeTensor(gQ[t_gmOffsetQ], gmQLayout, Arch::PositionGM{});
                        GemmCoord shapeQ{Q_BASE, EMBED, 0};
                        blockMmadQK.loadQGM(gmQTensorTla, shapeQ, t_qSlot);
                    }
                    auto gmKLayout = tla::MakeLayout<bfloat16_t, layout::ColumnMajor>(EMBED, KV_BASE);
                    auto gmKTensorTla = tla::MakeTensor(gK[t_gmOffsetKV], gmKLayout, Arch::PositionGM{});
                    uint32_t nL1 = (kvAct > 128u) ? 2u : 1u;
                    blockMmadQK(gmKTensorTla, ubSTensorTla, gChunkIds, shapeQK,
                                cid, kvSeqlen, KV_BASE, KV_BASE, totalChunks, totalChunks,
                                l0ACnt, l0BCnt, mm1ToSmFlag, 0, t_qSlot, static_cast<int32_t>(l1KBCnt));
                    l0ACnt += 1u;
                    l0BCnt += nL1;
                    l1KBCnt += nL1;
                    if (gTile == 0u) {
                        auto gmVLayout0 = tla::MakeLayout<bfloat16_t, layout::RowMajor>(KV_BASE, EMBED);
                        auto gmVTensor0 = tla::MakeTensor(gV[e.gmOffsetKV], gmVLayout0, Arch::PositionGM{});
                        blockMmadPV.prefetchV(gmVTensor0, gChunkIds, kvAct, EMBED,
                                              cid, kvSeqlen, KV_BASE, KV_BASE, totalChunks, totalChunks, 0);
                    }
                    if (kvIdx == t_kvSLoopNum - 1u) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(t_qSlot ? EVENT_ID5 : EVENT_ID0);
                    }
#endif
                    uint32_t l1PBufId = gTile % 3u;
                    Arch::CrossCoreFlag smToMm2Flag(l1PBufId + 2);
                    auto l1PLayout = tla::MakeLayout<bfloat16_t, layout::zN>(Q_BASE, kvAct);
                    auto l1PTensorTla = tla::MakeTensor(l1PTensor[l1PBufId], l1PLayout, Arch::PositionL1{});
#ifdef __DAV_VEC__
                    int64_t gmOffsetBias = static_cast<int64_t>(t_taskIdx) * biasStride;
                    auto gBiasTile = gBias[gmOffsetBias + static_cast<int64_t>(cid) * KV_BASE];
                    epilogueSM(l1PTensorTla, gBiasTile, shapeQK, (kvIdx == 0u),
                               ubSBufId, l1PBufId, t_qSlot, mm1ToSmFlag, smToMm2Flag);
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
                        WinPipeEntry &d = ring[gDe & 3u];
                        GemmCoord shapePV{Q_BASE, EMBED, d.kvAct};
                        uint32_t ubOTmpBufId = gDe & 1u;
                        Arch::CrossCoreFlag mm2ToReFlag(ubOTmpBufId + 5);
#ifdef __DAV_CUBE__
                        if (gDe + 1u < prodCount) {
                            WinPipeEntry &nxt = ring[(gDe + 1u) & 3u];
                            auto gmVNxtLayout = tla::MakeLayout<bfloat16_t, layout::RowMajor>(KV_BASE, EMBED);
                            auto gmVNxtTensor = tla::MakeTensor(gV[nxt.gmOffsetKV], gmVNxtLayout, Arch::PositionGM{});
                            blockMmadPV.prefetchV(gmVNxtTensor, gChunkIds, nxt.kvAct, EMBED,
                                                  nxt.cid, kvSeqlen, KV_BASE, KV_BASE, totalChunks, totalChunks,
                                                  static_cast<int32_t>(gDe + 1u));
                        }
                        uint32_t l1PBufId = gDe % 3u;
                        auto gmVLayout = tla::MakeLayout<bfloat16_t, layout::RowMajor>(KV_BASE, EMBED);
                        auto gmVTensorTla = tla::MakeTensor(gV[d.gmOffsetKV], gmVLayout, Arch::PositionGM{});
                        auto ubOLayout = tla::MakeLayout<float, layout::RowMajor>(Q_BASE, EMBED);
                        auto ubOTensorTla = tla::MakeTensor(ubOTmpTensor[ubOTmpBufId], ubOLayout, Arch::PositionUB{});
                        Arch::CrossCoreFlag smToMm2Flag(l1PBufId + 2);
                        uint32_t kL0 = (d.kvAct > 128u) ? 2u : 1u;
                        blockMmadPV(gmVTensorTla, ubOTensorTla, gChunkIds, shapePV,
                                    d.cid, kvSeqlen, KV_BASE, KV_BASE, totalChunks, totalChunks,
                                    l0ACnt, l0BCnt, smToMm2Flag, mm2ToReFlag, 0, static_cast<int32_t>(gDe), true);
                        l0ACnt += kL0;
                        l0BCnt += kL0;
#endif
#ifdef __DAV_VEC__
                        if (d.kvSLoopNum >= 2u && d.kvIdx == d.kvSLoopNum - 2u) {
                            epilogueRE.PrefetchExact(gO, gMEx, gSEx, d.rowBaseO);
                        }
                        uint32_t curTileMod = gDe % 3u;
                        epilogueRE(gO, gMEx, gSEx, d.rowBaseO, curTileMod, ubOTmpBufId, d.qSlot,
                                   (d.kvIdx == 0u), (d.kvIdx == d.kvSLoopNum - 1u), mm2ToReFlag, (d.kvSLoopNum >= 2u));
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
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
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
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(2);
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(3);
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(4);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    Arch::Resource<ArchTag> resource;
};

} // namespace SparkProxyArch35
#endif

extern "C" __global__ __aicore__ void vedafast_proxy_bf16_lse_ps(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR bias, GM_ADDR denseIdx,
    GM_ADDR out, GM_ADDR lseEx,
    uint32_t nHeads, uint32_t nQ, uint32_t qSeqStride, uint32_t oSeqStride,
    uint32_t kvSeqlen, uint32_t kvSeqlenAligned, uint32_t biasStride, uint32_t gqaGroup)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    SparkProxyArch35::SparkProxyBF16Kernel<true, true, false> kernel;
    kernel.Run(q, k, v, bias, denseIdx, out, nullptr, lseEx,
               nHeads, nQ, qSeqStride, oSeqStride, kvSeqlen, kvSeqlenAligned, biasStride, gqaGroup);
#endif
}

extern "C" __global__ __aicore__ void vedafast_window_proxy_bf16_lse_ps(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR bias, GM_ADDR chunkIds, GM_ADDR chunkCnt,
    GM_ADDR out, GM_ADDR lseEx,
    uint32_t nHeads, uint32_t nQ, uint32_t qSeqStride, uint32_t oSeqStride,
    uint32_t kvSeqlen, uint32_t kvSeqlenAligned, uint32_t biasStride, uint32_t maxChunks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    SparkProxyArch35::SparkProxyBF16Kernel<true, true, false> kernel;
    kernel.RunWindow(q, k, v, bias, chunkIds, chunkCnt, out, nullptr, lseEx,
                     nHeads, nQ, qSeqStride, oSeqStride, kvSeqlen, kvSeqlenAligned, biasStride, maxChunks);
#endif
}
