#include <ATen/ATen.h>
#include <torch/library.h>
#include <tiling/platform/platform_ascendc.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "aclrtlaunch_spark_small_split_v1.h"
at::Tensor split(const at::Tensor &scores,int64_t rt,int64_t lt,int64_t rr){
 TORCH_CHECK(scores.scalar_type()==at::kFloat && scores.dim()==3 && scores.size(1)==3 && scores.is_contiguous(),"expected B3N contiguous float32 scores");uint32_t b=scores.size(0),n=scores.size(2),r=rt,l=lt,t=rr;TORCH_CHECK(n<=512&&n%64==0&&r>0&&r<n&&l>0&&l<r&&t>0&&t<n-r&&r%64==0&&l%64==0&&t%64==0,"invalid capacities");auto out=at::empty({b,n},scores.options().dtype(at::kInt));auto stream=c10_npu::getCurrentNPUStream().stream(false);uint32_t grid=platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();void *sp=scores.data_ptr(),*op=out.data_ptr();
 auto call=[=]()->int{auto rc=ACLRT_LAUNCH_KERNEL(spark_small_split_v1)(grid,stream,sp,op,b,n,r,l,t);TORCH_CHECK(rc==0,"small split launch failed",rc);return 0;};at_npu::native::OpCommand::RunOpApi("spark_small_split",call);return out;
}
TORCH_LIBRARY_FRAGMENT(spark_small_split,m){m.def("split(Tensor scores, int rootTake, int leftTake, int rightTake) -> Tensor");}
TORCH_LIBRARY_IMPL(spark_small_split,PrivateUse1,m){m.impl("split",TORCH_FN(split));}
