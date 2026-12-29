// PyTorch PrivateUse1 binding. Separate namespace from the official 950 API.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <tiling/platform/platform_ascendc.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "aclrtlaunch_magi2_sinkhorn4.h"

static at::Tensor mhc(const at::Tensor &x, double eps, int64_t iters) {
    TORCH_CHECK(x.dim()==3 && x.size(1)==4 && x.size(2)==4 && x.scalar_type()==at::kFloat
                && x.stride(1)==4 && x.stride(2)==1 && (x.stride(0)==24 || x.stride(0)==16)
                && !x.requires_grad(), "Expected packed or stride-24 FP32 [T,4,4] inference tensor");
    TORCH_CHECK(x.size(0)<=16777216 && iters>=1 && iters<=100 && eps>0 && eps<=1.0, "Bad Sinkhorn parameters");
    const c10::OptionalDeviceGuard guard(x.device());
    auto y = at::empty(x.sizes(),x.options());
    if (x.numel()==0) return y;
    const uint32_t t=x.size(0), rounds=iters, stride=x.stride(0);
    const uint32_t cores=platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
    const uint32_t grid=std::min(cores, (t+63u)/64u);
    TORCH_CHECK(grid>0, "Failed to query Ascend vector cores");
    auto stream=c10_npu::getCurrentNPUStream().stream(false);
    void *in=x.data_ptr(), *out=y.data_ptr();
    float e=static_cast<float>(eps);
    auto launch=[=]()->int {
        auto rc=ACLRT_LAUNCH_KERNEL(magi2_sinkhorn4)(grid,stream,in,out,t,stride,rounds,e);
        TORCH_CHECK(rc==0,"magi2_sinkhorn4 launch failed ",rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("Magi2Sinkhorn4",launch);
    return y;
}
TORCH_LIBRARY_FRAGMENT(magi2_ascend,m) {
    m.def("npu_mhc_sinkhorn(Tensor x, float eps, int num_iters) -> Tensor");
}
TORCH_LIBRARY_IMPL(magi2_ascend,PrivateUse1,m) {
    m.impl("npu_mhc_sinkhorn",TORCH_FN(mhc));
}
