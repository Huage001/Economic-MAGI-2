#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <acl/acl.h>
#include <cstdint>
#include <algorithm>
#include "aclrtlaunch_magi2_g64_scale.h"

namespace {
at::Tensor scale(const at::Tensor &x, const at::Tensor &inv, const at::Tensor &routes, bool counts) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && inv.device()==x.device()
                && routes.device()==x.device(), "all operands must be on the same NPU");
    TORCH_CHECK(x.dim()==2 && x.is_contiguous() &&
                (x.scalar_type()==at::kHalf || x.scalar_type()==at::kBFloat16), "x: contiguous half/bf16 [M,K]");
    TORCH_CHECK(inv.dim()==2 && inv.is_contiguous() && inv.scalar_type()==at::kFloat,
                "inv: contiguous float32 [E,K]");
    TORCH_CHECK(routes.dim()==1 && routes.is_contiguous() &&
                (routes.scalar_type()==at::kInt || routes.scalar_type()==at::kLong),
                "routes: contiguous int32/int64 counts or padded row IDs");
    TORCH_CHECK((x.size(1)==512 || x.size(1)==2048) && inv.size(1)==x.size(1),
                "expected matching K=512 or K=2048");
    TORCH_CHECK(x.size(0)<=(1LL<<24) && inv.size(0)>0 && inv.size(0)<=256, "invalid M or E");
    const uint32_t m=x.size(0), k=x.size(1), e=inv.size(0);
    const uint32_t groups=(m+7)/8;
    // Counts need 32-byte alignment for a single DMA. IDs are padded by the wrapper.
    TORCH_CHECK(counts ? (routes.numel()==e && e%8==0) : (routes.numel()==groups*8),
                "counts must have E entries (E divisible by eight) or IDs padded to a multiple of eight");
    const c10::OptionalDeviceGuard guard(x.device());
    auto y=at::empty({m,k}, x.options().dtype(at::kHalf));
    if (!m) return y;
    const uint32_t grid=std::min<uint32_t>(groups,40);
    const uint32_t flags=(x.scalar_type()==at::kBFloat16 ? 1u:0u) |
                         (routes.scalar_type()==at::kLong ? 2u:0u) | (counts ? 4u:0u);
    // Drain pending host submissions before issuing the kernel on the same
    // stream. Capturing full routed activations in deferred OpCommand closures
    // can retain multiple GiB over consecutive expert calls.
    auto stream=c10_npu::getCurrentNPUStream().stream(true);
    auto rc=ACLRT_LAUNCH_KERNEL(magi2_g64_scale)(
        grid,stream,x.data_ptr(),inv.data_ptr(),routes.data_ptr(),y.data_ptr(),m,k,e,flags);
    TORCH_CHECK(rc==0,"magi2_g64_scale launch failed ",rc);
    return y;
}
}
TORCH_LIBRARY(magi2_g64,m) {
    m.def("scale(Tensor x, Tensor inv, Tensor routes, bool counts) -> Tensor");
}
TORCH_LIBRARY_IMPL(magi2_g64,PrivateUse1,m) {
    m.impl("scale",TORCH_FN(scale));
}
