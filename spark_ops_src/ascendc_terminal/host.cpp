#include <ATen/ATen.h>
#include <torch/library.h>
#include <tiling/platform/platform_ascendc.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "aclrtlaunch_spark_terminal_partition_v1.h"
at::Tensor partition_write(const at::Tensor &scores,const at::Tensor &ids,const at::Tensor &heads,const at::Tensor &starts,at::Tensor output){
 TORCH_CHECK(scores.device().type()==c10::DeviceType::PrivateUse1 && scores.scalar_type()==at::kFloat && scores.dim()==2 && scores.size(1)==128 && scores.is_contiguous(),"scores must be contiguous B128 float32");
 TORCH_CHECK(ids.scalar_type()==at::kLong && ids.sizes()==scores.sizes() && ids.stride(1)==1,"ids must be row-strided B128 int64");
 TORCH_CHECK(heads.scalar_type()==at::kLong && starts.scalar_type()==at::kLong && heads.is_contiguous() && starts.is_contiguous() && heads.numel()==ids.size(0) && starts.numel()==ids.size(0),"invalid output row descriptors");
 TORCH_CHECK(output.scalar_type()==at::kLong && output.dim()==2 && output.is_contiguous(),"output must be contiguous HN int64");
 TORCH_CHECK(scores.device()==ids.device() && scores.device()==heads.device() && scores.device()==starts.device() && scores.device()==output.device(),"devices differ");
 uint32_t rows=ids.size(0),stride=ids.stride(0),n=output.size(1);auto status=at::empty({rows,8},ids.options().dtype(at::kInt));uint32_t grid=std::min(rows,platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv());auto stream=c10_npu::getCurrentNPUStream().stream(false);
 void *sp=scores.data_ptr(),*ip=ids.data_ptr(),*hp=heads.data_ptr(),*bp=starts.data_ptr(),*op=output.data_ptr(),*st=status.data_ptr();
 auto call=[=]()->int{auto rc=ACLRT_LAUNCH_KERNEL(spark_terminal_partition_v1)(grid,stream,sp,ip,hp,bp,op,st,rows,stride,n);TORCH_CHECK(rc==0,"terminal partition launch failed: ",rc);return 0;};at_npu::native::OpCommand::RunOpApi("spark_terminal_partition",call);return status;
}
TORCH_LIBRARY_FRAGMENT(spark_terminal,m){m.def("partition_write(Tensor scores, Tensor ids, Tensor heads, Tensor starts, Tensor(a!) output) -> Tensor");}
TORCH_LIBRARY_IMPL(spark_terminal,PrivateUse1,m){m.impl("partition_write",TORCH_FN(partition_write));}
