#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl.h>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include "aclrtlaunch_ltx_convrot256_quant.h"

namespace {
uint32_t aic_cores() {
    const char *name = aclrtGetSocName();
    if (name) {
        std::string s(name);
        if (s.find("910B1") != std::string::npos || s.find("910B2") != std::string::npos) return 24;
    }
    return 20;
}

uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0u) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Build Comfy ConvRot-256 matrix in Cube L0B nZ fractal layout:
//   base = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]
//   H_256 = kron(base, kron(base, kron(base, base))) / 16.0
//   nZ[kb * 4096 + nb * 256 + ni * 16 + ki] = H_256[kb * 16 + ki, nb * 16 + ni]
at::Tensor build_h256_nz_cpu_f32() {
    static constexpr float base[4][4] = {
        { 1.f,  1.f,  1.f, -1.f},
        { 1.f,  1.f, -1.f,  1.f},
        { 1.f, -1.f,  1.f,  1.f},
        {-1.f,  1.f,  1.f,  1.f},
    };
    std::vector<float> h(256 * 256);
    for (int r = 0; r < 256; ++r) {
        int r3 = (r >> 6) & 3, r2 = (r >> 4) & 3, r1 = (r >> 2) & 3, r0 = r & 3;
        for (int c = 0; c < 256; ++c) {
            int c3 = (c >> 6) & 3, c2 = (c >> 4) & 3, c1 = (c >> 2) & 3, c0 = c & 3;
            h[r * 256 + c] = base[r3][c3] * base[r2][c2] * base[r1][c1] * base[r0][c0] * 0.0625f;
        }
    }
    at::Tensor out = at::empty({256 * 256}, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    float *dst = out.data_ptr<float>();
    for (int kb = 0; kb < 16; ++kb) {
        for (int nb = 0; nb < 16; ++nb) {
            for (int ni = 0; ni < 16; ++ni) {
                for (int ki = 0; ki < 16; ++ki) {
                    int k = kb * 16 + ki;
                    int n = nb * 16 + ni;
                    dst[kb * 4096 + nb * 256 + ni * 16 + ki] = h[k * 256 + n];
                }
            }
        }
    }
    return out;
}

at::Tensor get_h256_nz(const at::Device &dev, at::ScalarType dtype) {
    static std::mutex mu;
    static std::map<std::pair<int, int>, at::Tensor> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto key = std::make_pair(static_cast<int>(dev.index()), static_cast<int>(dtype));
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    at::Tensor h_dev = build_h256_nz_cpu_f32().to(dtype).to(dev).contiguous();
    cache.emplace(key, h_dev);
    return h_dev;
}

at::Tensor get_workspace(const at::Device &dev, uint32_t max_aic) {
    static std::mutex mu;
    static std::map<int, at::Tensor> cache;
    std::lock_guard<std::mutex> lk(mu);
    int idx = static_cast<int>(dev.index());
    auto it = cache.find(idx);
    const int64_t need = static_cast<int64_t>(max_aic) * 2 * 32768;
    if (it != cache.end() && it->second.numel() >= need) return it->second;
    at::Tensor ws = at::empty({need}, at::TensorOptions().dtype(at::kFloat).device(dev));
    cache[idx] = ws;
    return ws;
}

std::tuple<at::Tensor, at::Tensor> convrot256_quant(const at::Tensor &x_in) {
    TORCH_CHECK(x_in.dim() == 2, "convrot256_quant expects 2D [M, K] input");
    TORCH_CHECK(
        x_in.scalar_type() == at::kBFloat16 || x_in.scalar_type() == at::kHalf,
        "convrot256_quant expects bfloat16 or float16 input"
    );
    const int64_t M = x_in.size(0);
    const int64_t K = x_in.size(1);
    TORCH_CHECK(K >= 256 && K <= 16384 && (K % 256 == 0), "K must be a multiple of 256 in [256, 16384]");

    const c10::OptionalDeviceGuard guard(x_in.device());
    at::Tensor x = x_in.is_contiguous() ? x_in : x_in.contiguous();
    at::Tensor q = at::empty({M, K}, x.options().dtype(at::kChar));
    at::Tensor s = at::empty({M}, x.options().dtype(at::kFloat));
    if (M == 0) {
        return {q, s};
    }

    uint32_t uM = static_cast<uint32_t>(M);
    uint32_t uK = static_cast<uint32_t>(K);
    uint32_t is_fp16 = (x.scalar_type() == at::kHalf) ? 1u : 0u;
    uint32_t rpa = 16384u / uK;
    if (rpa > 64u) rpa = 64u;
    if (rpa == 0u) rpa = 1u;
    uint32_t rowsPerAic = rpa * 2u;
    uint32_t totalTiles = (uM + rowsPerAic - 1u) / rowsPerAic;
    uint32_t tileGroup = 8u / gcd_u32(8u, rowsPerAic);
    uint32_t totalGroups = (totalTiles + tileGroup - 1u) / tileGroup;
    uint32_t max_aic = aic_cores();
    uint32_t grid = (totalGroups < max_aic) ? totalGroups : max_aic;

    at::Tensor h_nz = get_h256_nz(x.device(), x.scalar_type());
    at::Tensor ws = get_workspace(x.device(), max_aic);

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *px = x.data_ptr(), *ph = h_nz.data_ptr(), *pws = ws.data_ptr();
    void *pq = q.data_ptr(), *ps = s.data_ptr();
    // Do NOT capture transient at::Tensor handles (x, q, s) in the async TaskQueue lambda:
    // holding strong refs while Python dispatches ahead pins gigabytes of temporary buffers
    // in NPUCachingAllocator (preventing same-stream reuse and bloating empty_cache()).
    // Same-stream FIFO ordering + MakeSureQueueEmpty() before aclrtFree() guarantees pointer validity.
    auto launch = [grid, stream, px, ph, pws, pq, ps, uM, uK, is_fp16]() -> int {
        uint32_t ret = ACLRT_LAUNCH_KERNEL(ltx_convrot256_quant)(
            grid, stream, px, ph, pws, pq, ps, uM, uK, is_fp16
        );
        TORCH_CHECK(ret == 0, "ltx_convrot256_quant launch failed: ", ret);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("Magi2LtxConvRot256Quant", launch);
    return {q, s};
}
} // namespace

TORCH_LIBRARY(magi2_ltx, m) {
    m.def("convrot256_quant(Tensor x) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(magi2_ltx, PrivateUse1, m) {
    m.impl("convrot256_quant", convrot256_quant);
}
