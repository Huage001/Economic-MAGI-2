#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl.h>
#include <cstdint>
#include <string>
#include "aclrtlaunch_rr_w4a16_unpack_nz.h"

namespace {
uint32_t aiv_cores() {
    const char *name = aclrtGetSocName();
    if (name) {
        std::string s(name);
        if (s.find("910B1") != std::string::npos || s.find("910B2") != std::string::npos) return 48;
    }
    return 40;
}

at::Tensor unpack_fp16_nz(
    const at::Tensor &q, const at::Tensor &scale, at::Tensor out
) {
    TORCH_CHECK(q.dim() == 4 && q.scalar_type() == at::kByte && q.is_contiguous(), "q: [E, G, N, 32] uint8 contiguous");
    TORCH_CHECK(scale.dim() == 3 && scale.scalar_type() == at::kHalf && scale.is_contiguous(), "scale: [E, G, N] fp16 contiguous");
    TORCH_CHECK(out.dim() == 3 && out.scalar_type() == at::kHalf, "out: [E, K, N] fp16 (FRACTAL_NZ)");
    const int64_t E = q.size(0);
    const int64_t G = q.size(1);
    const int64_t N = q.size(2);
    const int64_t K = G * 64;
    TORCH_CHECK(q.size(3) == 32 && scale.size(0) == E && scale.size(1) == G && scale.size(2) == N, "shape mismatch");
    TORCH_CHECK(out.size(0) == E && out.size(1) == K && out.size(2) == N, "out shape mismatch");
    TORCH_CHECK(N % 16 == 0 && K % 512 == 0, "N % 16 == 0 and K % 512 == 0 required");

    const c10::OptionalDeviceGuard guard(q.device());
    const uint64_t total_tiles = (uint64_t)E * (uint64_t)(N / 16) * (uint64_t)(K / 512);
    uint32_t grid = aiv_cores();
    if (total_tiles < grid) grid = (uint32_t)total_tiles;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *pq = q.data_ptr(), *ps = scale.data_ptr(), *pout = out.data_ptr();
    uint32_t uE = static_cast<uint32_t>(E), uN = static_cast<uint32_t>(N), uK = static_cast<uint32_t>(K);
    // Capture tensor handles by value so async TaskQueue execution never dereferences freed buffers.
    auto launch = [grid, stream, pq, ps, pout, uE, uN, uK, q_keep = q, s_keep = scale, o_keep = out]() -> int {
        uint32_t ret = ACLRT_LAUNCH_KERNEL(rr_w4a16_unpack_nz)(grid, stream, pq, ps, pout, uE, uN, uK);
        TORCH_CHECK(ret == 0, "rr_w4a16_unpack_nz launch failed: ", ret);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("Magi2RrUnpackFp16Nz", launch);
    return out;
}
} // namespace

TORCH_LIBRARY(magi2_rr, m) {
    m.def("unpack_fp16_nz(Tensor q, Tensor scale, Tensor(a!) out) -> Tensor(a!)");
}
TORCH_LIBRARY_IMPL(magi2_rr, PrivateUse1, m) {
    m.impl("unpack_fp16_nz", unpack_fp16_nz);
}
