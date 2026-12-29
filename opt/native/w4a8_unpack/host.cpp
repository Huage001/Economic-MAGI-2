#include <cstdlib>
// PyTorch PrivateUse1 bindings for Ascend 910B3 W4A8-ConvRot unpack + transpose (ND & direct FRACTAL_NZ).
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <tiling/platform/platform_ascendc.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "aclrtlaunch_w4a8_unpack_transpose.h"

static void run_unpack(
    const at::Tensor &q, const at::Tensor &s_rel, const at::Tensor &codebook,
    const at::Tensor &fp8_lut, at::Tensor &out, uint32_t mode, const char *op_name
) {
    TORCH_CHECK(q.dim() == 3 && q.scalar_type() == at::kByte && q.is_contiguous(),
                "q must be contiguous uint8 [E, N, K/2]");
    const int64_t E = q.size(0);
    const int64_t N = q.size(1);
    const int64_t K = q.size(2) * 2;
    TORCH_CHECK(N > 0 && (N % 64) == 0 && K > 0 && (K % 512) == 0,
                "Expected N % 64 == 0 and K % 512 == 0, got N=", N, " K=", K);
    TORCH_CHECK(s_rel.dim() == 3 && s_rel.scalar_type() == at::kByte && s_rel.is_contiguous() &&
                s_rel.size(0) == E && s_rel.size(1) == N && s_rel.size(2) == K / 16,
                "s_rel must be contiguous uint8 [E, N, K/16]");
    TORCH_CHECK(codebook.dim() == 1 && codebook.size(0) == 16 &&
                codebook.scalar_type() == at::kFloat && codebook.is_contiguous(),
                "codebook must be contiguous float32 [16]");
    TORCH_CHECK(fp8_lut.dim() == 1 && fp8_lut.size(0) == 256 &&
                fp8_lut.scalar_type() == at::kFloat && fp8_lut.is_contiguous(),
                "fp8_lut must be contiguous float32 [256]");
    TORCH_CHECK(out.dim() == 3 && out.scalar_type() == at::kChar && out.is_contiguous() &&
                out.size(0) == E && out.size(1) == K && out.size(2) == N,
                "out must be contiguous int8 [E, K, N]");

    const c10::OptionalDeviceGuard guard(q.device());
    uint32_t grid = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
    TORCH_CHECK(grid > 0, "Failed to query AIV core count");
    if (const char *env_cores = std::getenv("MAGI2_W4A8_UNPACK_CORES")) {
        int c = std::atoi(env_cores);
        if (c > 0 && (uint32_t)c < grid) grid = (uint32_t)c;
    }
    const uint64_t total_tiles = (uint64_t)E * (uint64_t)(N / 64) * (uint64_t)(K / 512);
    if (total_tiles < (uint64_t)grid) grid = (uint32_t)total_tiles;

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *sp = s_rel.data_ptr(), *cp = codebook.data_ptr(), *fp = fp8_lut.data_ptr(), *op = out.data_ptr();
    const uint32_t uE = (uint32_t)E, uN = (uint32_t)N, uK = (uint32_t)K;

    auto launch = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(w4a8_unpack_transpose)(grid, stream, qp, sp, cp, fp, op, uE, uN, uK, mode);
        TORCH_CHECK(rc == 0, "w4a8_unpack_transpose launch failed rc=", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi(op_name, launch);
}

static void unpack_transpose(const at::Tensor &q, const at::Tensor &s_rel, const at::Tensor &cb, const at::Tensor &fp8, at::Tensor &out) {
    run_unpack(q, s_rel, cb, fp8, out, 0u, "Magi2W4A8UnpackTranspose");
}
static void unpack_transpose_nz(const at::Tensor &q, const at::Tensor &s_rel, const at::Tensor &cb, const at::Tensor &fp8, at::Tensor &out) {
    run_unpack(q, s_rel, cb, fp8, out, 1u, "Magi2W4A8UnpackTransposeNZ");
}
static void unpack_transpose_nz_f16(const at::Tensor &q, const at::Tensor &s_rel, const at::Tensor &cb, const at::Tensor &fp8, at::Tensor &out) {
    run_unpack(q, s_rel, cb, fp8, out, 2u, "Magi2W4A8UnpackTransposeNZF16");
}

TORCH_LIBRARY_FRAGMENT(magi2_w4a8, m) {
    m.def("unpack_transpose(Tensor q, Tensor s_rel, Tensor codebook, Tensor fp8_lut, Tensor(a!) out) -> ()");
    m.def("unpack_transpose_nz(Tensor q, Tensor s_rel, Tensor codebook, Tensor fp8_lut, Tensor(a!) out) -> ()");
    m.def("unpack_transpose_nz_f16(Tensor q, Tensor s_rel, Tensor codebook, Tensor fp8_lut, Tensor(a!) out) -> ()");
}
TORCH_LIBRARY_IMPL(magi2_w4a8, PrivateUse1, m) {
    m.impl("unpack_transpose", TORCH_FN(unpack_transpose));
    m.impl("unpack_transpose_nz", TORCH_FN(unpack_transpose_nz));
    m.impl("unpack_transpose_nz_f16", TORCH_FN(unpack_transpose_nz_f16));
}
