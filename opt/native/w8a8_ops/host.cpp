#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <tiling/platform/platform_ascendc.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "aclrtlaunch_magi2_swiglu7_quant.h"
#include "aclrtlaunch_magi2_mhc_mix_post.h"

static std::tuple<at::Tensor, at::Tensor> swiglu7_quant(const at::Tensor &x) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "x must be contiguous bf16 [M, 2*D]");
    const int64_t M = x.size(0);
    const int64_t twoD = x.size(1);
    TORCH_CHECK(twoD % 2 == 0, "last dim must be even");
    const int64_t D = twoD / 2;
    TORCH_CHECK(D == 2048 || D == 4096, "magi2_swiglu7_quant supports D in {2048, 4096}");
    TORCH_CHECK(M % 8 == 0, "M must be multiple of 8");

    const c10::OptionalDeviceGuard guard(x.device());
    auto q = at::empty({M, D}, x.options().dtype(at::kChar));
    auto s = at::empty({M}, x.options().dtype(at::kFloat));
    if (M == 0) return std::make_tuple(q, s);

    const uint32_t groups8 = static_cast<uint32_t>(M / 8);
    const uint32_t cores = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
    const uint32_t grid = std::min(cores, groups8);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *px = x.data_ptr(), *pq = q.data_ptr(), *ps = s.data_ptr();
    uint32_t uM = static_cast<uint32_t>(M), uD = static_cast<uint32_t>(D);
    auto launch = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(magi2_swiglu7_quant)(grid, stream, px, pq, ps, uM, uD);
        TORCH_CHECK(rc == 0, "magi2_swiglu7_quant launch failed ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("Magi2SwiGLU7Quant", launch);
    return std::make_tuple(q, s);
}

static at::Tensor mhc_mix_post(
    const at::Tensor &s,
    const at::Tensor &out_b,
    const at::Tensor &h_post,
    const at::Tensor &h_res) {
    TORCH_CHECK(s.dim() == 3 && s.size(1) == 4 && s.scalar_type() == at::kBFloat16 && s.is_contiguous(),
                "s must be contiguous bf16 [T, 4, C]");
    const int64_t T = s.size(0);
    const int64_t C = s.size(2);
    TORCH_CHECK(C % 2048 == 0, "C must be multiple of 2048");
    TORCH_CHECK(out_b.dim() == 2 && out_b.size(0) == T && out_b.size(1) == C
                && out_b.scalar_type() == at::kBFloat16 && out_b.is_contiguous(),
                "out_b must be contiguous bf16 [T, C]");
    TORCH_CHECK(h_post.dim() == 2 && h_post.size(0) == T && h_post.size(1) == 4
                && h_post.scalar_type() == at::kFloat && h_post.is_contiguous(),
                "h_post must be contiguous fp32 [T, 4]");
    TORCH_CHECK(h_res.dim() == 3 && h_res.size(0) == T && h_res.size(1) == 4 && h_res.size(2) == 4
                && h_res.scalar_type() == at::kFloat && h_res.is_contiguous(),
                "h_res must be contiguous fp32 [T, 4, 4]");

    const c10::OptionalDeviceGuard guard(s.device());
    auto y = at::empty_like(s);
    if (T == 0) return y;

    const uint32_t cores = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
    const uint32_t grid = std::min(cores, static_cast<uint32_t>(T));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *ps = s.data_ptr(), *po = out_b.data_ptr(), *php = h_post.data_ptr(), *phr = h_res.data_ptr(), *py = y.data_ptr();
    uint32_t uT = static_cast<uint32_t>(T), uC = static_cast<uint32_t>(C);
    auto launch = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(magi2_mhc_mix_post)(grid, stream, ps, po, php, phr, py, uT, uC);
        TORCH_CHECK(rc == 0, "magi2_mhc_mix_post launch failed ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("Magi2MhcMixPost", launch);
    return y;
}

TORCH_LIBRARY_FRAGMENT(magi2_w8a8, m) {
    m.def("swiglu7_quant(Tensor x) -> (Tensor, Tensor)");
    m.def("mhc_mix_post(Tensor s, Tensor out_b, Tensor h_post, Tensor h_res) -> Tensor");
}
TORCH_LIBRARY_IMPL(magi2_w8a8, PrivateUse1, m) {
    m.impl("swiglu7_quant", TORCH_FN(swiglu7_quant));
    m.impl("mhc_mix_post", TORCH_FN(mhc_mix_post));
}
