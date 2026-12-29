#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <tiling/platform/platform_ascendc.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "aclrtlaunch_magi2_w4a8_unpack_kn.h"

static void unpack_transpose(
    const at::Tensor &q_u8,
    const at::Tensor &s_rel_u8,
    const at::Tensor &codebook,
    const at::Tensor &fp8_lut,
    at::Tensor &out_kn) {
    TORCH_CHECK(q_u8.dim() == 3 && q_u8.scalar_type() == at::kByte && q_u8.is_contiguous(),
                "q_u8 must be contiguous uint8 [E, N, K/2]");
    TORCH_CHECK(s_rel_u8.dim() == 3 && s_rel_u8.scalar_type() == at::kByte && s_rel_u8.is_contiguous(),
                "s_rel_u8 must be contiguous uint8 [E, N, K/16]");
    TORCH_CHECK(codebook.dim() == 1 && codebook.size(0) == 16 && codebook.scalar_type() == at::kFloat && codebook.is_contiguous(),
                "codebook must be contiguous fp32 [16]");
    TORCH_CHECK(fp8_lut.dim() == 1 && fp8_lut.size(0) == 256 && fp8_lut.scalar_type() == at::kFloat && fp8_lut.is_contiguous(),
                "fp8_lut must be contiguous fp32 [256]");
    const uint32_t E = static_cast<uint32_t>(q_u8.size(0));
    const uint32_t N = static_cast<uint32_t>(q_u8.size(1));
    const uint32_t K = static_cast<uint32_t>(q_u8.size(2) * 2);
    TORCH_CHECK(N % 128 == 0 && K % 512 == 0, "N must be multiple of 128 and K multiple of 512");
    TORCH_CHECK(s_rel_u8.size(0) == E && s_rel_u8.size(1) == N && s_rel_u8.size(2) == K / 16,
                "s_rel_u8 shape mismatch");
    TORCH_CHECK(out_kn.dim() == 3 && out_kn.scalar_type() == at::kChar && out_kn.is_contiguous()
                && out_kn.size(0) == E && out_kn.size(1) == K && out_kn.size(2) == N,
                "out_kn must be contiguous int8 [E, K, N]");
    if (E == 0 || N == 0 || K == 0) return;

    const c10::OptionalDeviceGuard guard(q_u8.device());
    const uint32_t total_tiles = E * (N / 128u) * (K / 512u);
    const uint32_t cores = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
    const uint32_t grid = std::min(cores, total_tiles);
    TORCH_CHECK(grid > 0, "Failed to query Ascend AIV cores");

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *p_q = q_u8.data_ptr();
    void *p_sr = s_rel_u8.data_ptr();
    void *p_cb = codebook.data_ptr();
    void *p_fp8 = fp8_lut.data_ptr();
    void *p_out = out_kn.data_ptr();
    auto launch = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(magi2_w4a8_unpack_kn)(grid, stream, p_q, p_sr, p_cb, p_fp8, p_out, E, N, K);
        TORCH_CHECK(rc == 0, "magi2_w4a8_unpack_kn launch failed ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("Magi2W4A8UnpackKN", launch);
}

TORCH_LIBRARY_FRAGMENT(magi2_w4a8, m) {
    m.def("unpack_transpose(Tensor q_u8, Tensor s_rel_u8, Tensor codebook, Tensor fp8_lut, Tensor(a!) out_kn) -> ()");
}
TORCH_LIBRARY_IMPL(magi2_w4a8, PrivateUse1, m) {
    m.impl("unpack_transpose", TORCH_FN(unpack_transpose));
}
