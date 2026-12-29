// PyTorch PrivateUse1 bindings for Fused SwiGLU7 + ConvRot256 + DynamicRowQuant on Ascend 910B3.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <tiling/platform/platform_ascendc.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "aclrtlaunch_w4a8_fused_convrot_quant.h"

static std::tuple<at::Tensor, at::Tensor> run_fused(const at::Tensor &x, uint32_t mode, const char *op_name) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "x must be contiguous bfloat16 [M, cols]");
    const int64_t M = x.size(0);
    const int64_t in_cols = x.size(1);
    const int64_t D = (mode == 0u) ? (in_cols / 2) : in_cols;
    TORCH_CHECK(mode == 1u || (in_cols % 2) == 0, "swiglu7 input width must be even");
    TORCH_CHECK(D > 0 && (D % 256) == 0 && D <= 2048,
                "Expected D % 256 == 0 and D <= 2048, got D=", D);

    const c10::OptionalDeviceGuard guard(x.device());
    auto q_out = at::empty({M, D}, x.options().dtype(at::kChar));
    auto s_out = at::empty({M}, x.options().dtype(at::kFloat));
    if (M == 0) return {q_out, s_out};

    uint32_t grid = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
    TORCH_CHECK(grid > 0, "Failed to query AIV core count");
    const uint32_t rows_per_tile = std::min<uint32_t>(32u, 16384u / (uint32_t)D);
    const uint32_t total_tiles = (uint32_t)((M + rows_per_tile - 1) / rows_per_tile);
    if (total_tiles < grid) grid = total_tiles;

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *xp = x.data_ptr(), *qp = q_out.data_ptr(), *sp = s_out.data_ptr();
    const uint32_t uM = (uint32_t)M, uD = (uint32_t)D;

    auto launch = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(w4a8_fused_convrot_quant)(grid, stream, xp, qp, sp, uM, uD, mode);
        TORCH_CHECK(rc == 0, "w4a8_fused_convrot_quant launch failed rc=", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi(op_name, launch);
    return {q_out, s_out};
}

static std::tuple<at::Tensor, at::Tensor> swiglu7_convrot_quant(const at::Tensor &x) {
    return run_fused(x, 0u, "Magi2SwiGLU7ConvRotQuant");
}
static std::tuple<at::Tensor, at::Tensor> convrot_quant(const at::Tensor &x) {
    return run_fused(x, 1u, "Magi2ConvRotQuant");
}

TORCH_LIBRARY_FRAGMENT(magi2_w4a8, m) {
    m.def("swiglu7_convrot_quant(Tensor x) -> (Tensor, Tensor)");
    m.def("convrot_quant(Tensor x) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(magi2_w4a8, PrivateUse1, m) {
    m.impl("swiglu7_convrot_quant", TORCH_FN(swiglu7_convrot_quant));
    m.impl("convrot_quant", TORCH_FN(convrot_quant));
}
