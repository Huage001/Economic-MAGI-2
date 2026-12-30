/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file vf_common_def.h
 * \brief
 */

#ifndef VF_COMMON_DEF_H_
#define VF_COMMON_DEF_H_
#include "kernel_tensor.h"

namespace NpuArch::Epilogue::Block::Mxfp4VF {
using namespace AscendC;
using namespace Reg;

#define VMULSCVT false
#define DROPOUT false

constexpr static AscendC::Reg::CastTrait h2iZero = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::Reg::CastTrait h2iOne = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::Reg::CastTrait castTraitZero = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::Reg::CastTrait castTraitOne = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::Reg::CastTrait castTraitTwo = {
    AscendC::Reg::RegLayout::TWO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::Reg::CastTrait castTraitThree = {
    AscendC::Reg::RegLayout::THREE,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr bfloat16_t NUM_127 = static_cast<bfloat16_t>(127.0f);
constexpr bfloat16_t NUM_NEG_127 = static_cast<bfloat16_t>(-127.0f);
constexpr bfloat16_t NUM_NEG_125 = static_cast<bfloat16_t>(-125.0f);
constexpr bfloat16_t ZERO_VALUE = static_cast<bfloat16_t>(0.0f);
constexpr int16_t SHIFT_VALUE = 23;

constexpr uint8_t NUM_128 = static_cast<uint8_t>(128);
constexpr int16_t NUM_2 = static_cast<int16_t>(2);
constexpr int8_t indexSubLength = static_cast<int8_t>(32);

constexpr bfloat16_t LN2 = static_cast<bfloat16_t>(0.6931471806f);
constexpr bfloat16_t INV_LN2 = static_cast<bfloat16_t>(1.4426950409f);
constexpr bfloat16_t NEG_TWO_VALE = static_cast<bfloat16_t>(-2.0f);
constexpr bfloat16_t TWO_VALE = static_cast<bfloat16_t>(2.0f);
constexpr bfloat16_t MIN_VALUE = static_cast<bfloat16_t>(-1.0e30f);

// Included inside Mxfp4VF. A5 scalar multiply and exp do not take bfloat16_t.
// Vector multiplication is BF16. Exponentiation widens in registers only.
constexpr static CastTrait widenEven = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN };
constexpr static CastTrait widenOdd = {
    RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN };

__simd_callee__ inline void BfMul(RegTensor<bfloat16_t>& out,
        RegTensor<bfloat16_t>& in, bfloat16_t factor, MaskReg& mask)
{
    RegTensor<bfloat16_t> scale;
    Duplicate(scale, factor);
    Mul(out, in, scale, mask);
}

__simd_callee__ inline void BfWidenMax(RegTensor<float>& highEven, RegTensor<float>& highOdd,
        RegTensor<bfloat16_t>& rowMax, MaskReg& mask)
{
    Cast<float, bfloat16_t, widenEven>(highEven, rowMax, mask);
    Cast<float, bfloat16_t, widenOdd>(highOdd, rowMax, mask);
}

__simd_callee__ inline void BfExpSubPre(RegTensor<bfloat16_t>& out,
        RegTensor<bfloat16_t>& in, RegTensor<float>& highEven, RegTensor<float>& highOdd, MaskReg& mask)
{
    RegTensor<float> even, odd, v0, v1;
    RegTensor<bfloat16_t> lo, hi;
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    Cast<float, bfloat16_t, widenEven>(even, in, mask);
    Cast<float, bfloat16_t, widenOdd>(odd, in, mask);
    FusedExpSub(v0, even, highEven, full);
    FusedExpSub(v1, odd, highOdd, full);
    Cast<bfloat16_t, float, castTraitZero>(lo, v0, full);
    Cast<bfloat16_t, float, castTraitOne>(hi, v1, full);
    Or((RegTensor<uint16_t>&)out, (RegTensor<uint16_t>&)lo, (RegTensor<uint16_t>&)hi, mask);
}

__simd_callee__ inline void BfExpSub(RegTensor<bfloat16_t>& out,
        RegTensor<bfloat16_t>& in, RegTensor<bfloat16_t>& rowMax, MaskReg& mask)
{
    RegTensor<float> highEven, highOdd;
    BfWidenMax(highEven, highOdd, rowMax, mask);
    BfExpSubPre(out, in, highEven, highOdd, mask);
}

// OCP scales are integer exponent codes between 0 and 125.
// BF16(128 + x) has low byte x for every integer x in [0,127].
// Pack the even and odd codes using integer shifts, without bf16 -> u8 vcvt.
template<bool odd>
__simd_callee__ inline void PackExponent(RegTensor<uint8_t>& dst,
        RegTensor<bfloat16_t>& src, MaskReg& mask)
{
    RegTensor<bfloat16_t> offset;
    RegTensor<uint16_t> tmp;
    // src = floor(log2(Pmax_local)) - floor(log2(Pmax_global)) <= 0.
    // Fuse the OCP bias of 125 with the encoding bias of 128.
    Adds(offset, src, static_cast<bfloat16_t>(253.f), mask);
    Maxs(offset, offset, static_cast<bfloat16_t>(128.f), mask);
    ShiftLefts(tmp, (RegTensor<uint16_t>&)offset, static_cast<int16_t>(8), mask);
    if constexpr (odd) {
        (RegTensor<uint16_t>&)dst = tmp;
    } else {
        ShiftRights((RegTensor<uint16_t>&)dst, tmp, static_cast<int16_t>(8), mask);
    }
}

template <typename T, uint16_t QsBase = 128>
__simd_vf__ inline void apply_q64_union_mask_vf(
    __ubuf__ T *s, uint16_t er0, uint16_t er1, uint16_t or0, uint16_t or1)
{
    MaskReg mask_all = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg mask_lo64 = CreateMask<uint16_t, MaskPattern::VL64>();
    MaskReg mask_hi64;
    MaskNot(mask_hi64, mask_lo64, mask_all);
    RegTensor<T> pad_val, row_val;
    Duplicate(pad_val, MIN_VALUE, mask_all);
    BfMul(pad_val, pad_val, TWO_VALE, mask_all);
    for (uint16_t r = er0; r < er1; ++r) {
        __ubuf__ T *addr = s + (r * QsBase) * 2;
        LoadAlign(row_val, addr);
        Select(row_val, pad_val, row_val, mask_lo64);
        StoreAlign(addr, row_val, mask_all);
    }
    for (uint16_t r = or0; r < or1; ++r) {
        __ubuf__ T *addr = s + (r * QsBase) * 2;
        LoadAlign(row_val, addr);
        Select(row_val, pad_val, row_val, mask_hi64);
        StoreAlign(addr, row_val, mask_all);
    }
}

template <typename T>
__aicore__ inline void ApplyQ64UnionMaskCallVF(
    const AscendC::LocalTensor<T> &srcTensor,
    uint16_t er0, uint16_t er1, uint16_t or0, uint16_t or1)
{
    __ubuf__ T *s_ub = (__ubuf__ T *)srcTensor.GetPhyAddr();
    apply_q64_union_mask_vf<T>(s_ub, er0, er1, or0, or1);
}

} // namespace NpuArch::Epilogue::Block::Mxfp4VF
#endif // VF_COMMON_DEF_H_
