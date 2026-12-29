// Ascend 910B AIV. Each vector lane owns one independent FP32 4x4 matrix.
// Matrix elements stay on chip across the initial softmax and every iteration.
#include "kernel_operator.h"
using namespace AscendC;
constexpr int W=64, N=16*W;

__aicore__ inline void syncv() { PipeBarrier<PIPE_V>(); }

// Transpose byte offsets for converting row-major [64,16] to [16,64] and back.
template<int A, int B>
__aicore__ inline void offsets(LocalTensor<int32_t> out, LocalTensor<int32_t> x,
                                LocalTensor<int32_t> t) {
    ShiftRight(t,x,int32_t(A),N);
    syncv();
    ShiftLeft(out,t,int32_t(A),N);
    syncv();
    Sub(out,x,out,N);
    syncv();
    ShiftLeft(out,out,int32_t(B),N);
    syncv();
    Add(out,out,t,N);
    syncv();
    ShiftLeft(out,out,int32_t(2),N);
    syncv();
}

// Include eps only after reduction. The initial softmax has no denominator epsilon.
template<int S, bool First>
__aicore__ inline void norm4(LocalTensor<float> a, LocalTensor<float> t, float eps) {
    auto b=a[S], c=a[2*S], d=a[3*S], z=t[S];
    if constexpr (First) {
        Max(t,a,b,S); Max(z,c,d,S); syncv();
        Max(t,t,z,S); syncv();
        Sub(a,a,t,S); Sub(b,b,t,S); Sub(c,c,t,S); Sub(d,d,t,S); syncv();
        Exp(a,a,4*S); syncv();
    }
    Add(t,a,b,S); Add(z,c,d,S); syncv();
    Add(t,t,z,S); syncv();
    if constexpr (!First) {
        Adds(t,t,eps,S); syncv();
    }
    Div(a,a,t,S); Div(b,b,t,S); Div(c,c,t,S); Div(d,d,t,S); syncv();
    if constexpr (First) {
        Adds(a,a,eps,4*S); syncv();
    }
}

extern "C" __global__ __aicore__ void magi2_sinkhorn4(
    GM_ADDR input, GM_ADDR output, uint32_t rows, uint32_t stride, uint32_t iters, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 6*N*sizeof(float));
    auto raw=storage.Get<float>(), m=raw[N], tmp=raw[2*N];
    auto ix=raw[3*N].ReinterpretCast<int32_t>();
    auto fwd=raw[4*N].ReinterpretCast<int32_t>(), rev=raw[5*N].ReinterpretCast<int32_t>();
    CreateVecIndex(ix, int32_t(0), N);
    syncv();
    offsets<6,4>(fwd,ix,tmp.ReinterpretCast<int32_t>());
    offsets<4,6>(rev,ix,tmp.ReinterpretCast<int32_t>());
    GlobalTensor<float> src,dst;
    src.SetGlobalBuffer((__gm__ float*)input);
    dst.SetGlobalBuffer((__gm__ float*)output);
    for (uint32_t start=GetBlockIdx()*W; start<rows; start+=GetBlockNum()*W) {
        uint32_t count=rows-start<W ? rows-start : W;
        if (count<W) {
            Duplicate(raw,0.0f,N);
            PipeBarrier<PIPE_ALL>();
        }
        if (stride==16) {
            DataCopy(raw,src[start*16],count*16);
        } else {
            // The projection has 4 pre + 4 post + 16 res columns. Read only
            // the two 32-byte residual blocks and skip the next pre/post.
            DataCopyParams copy{static_cast<uint16_t>(count),2,1,0};
            DataCopy(raw,src[start*24],copy);
        }
        PipeBarrier<PIPE_ALL>();
        Gather(m,raw,fwd.ReinterpretCast<uint32_t>(),uint32_t(0),N);
        syncv();
        for (int r=0;r<4;r++) norm4<W,true>(m[r*4*W],tmp,eps);
        for (uint32_t i=0;i<iters;i++) {
            norm4<4*W,false>(m,tmp,eps);
            for (int r=0;r<4;r++) norm4<W,false>(m[r*4*W],tmp,eps);
        }
        Gather(raw,m,rev.ReinterpretCast<uint32_t>(),uint32_t(0),N);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[start*16],raw,count*16);
        PipeBarrier<PIPE_ALL>();
    }
}
