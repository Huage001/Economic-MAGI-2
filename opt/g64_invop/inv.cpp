// MAGI-2 per-expert inverse channel scaling. 910B3 has 40 AIV cores.
// X is BF16 or FP16, W is FP32. The multiply happens in FP32 before one FP16 cast.
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t TILE=8192;
constexpr uint32_t PANEL=256;

class InvScale {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR inv, GM_ADDR routes, GM_ADDR y,
                               uint32_t m, uint32_t k, uint32_t e, uint32_t flags) {
        width=k;
        experts=e;
        bf16=(flags & 1u)!=0;
        words=(flags & 2u) ? 2u : 1u;
        useCounts=(flags & 4u)!=0;
        tileRows=TILE/width;
        const uint32_t groups=(m+7u)/8u;
        first=(groups*GetBlockIdx()/GetBlockNum())*8u;
        last=(groups*(GetBlockIdx()+1u)/GetBlockNum())*8u;
        if (last>m) last=m;
        xGm.SetGlobalBuffer((__gm__ half*)x);
        yGm.SetGlobalBuffer((__gm__ half*)y);
        invGm.SetGlobalBuffer((__gm__ float*)inv);
        routeGm.SetGlobalBuffer((__gm__ uint32_t*)routes);
        // 32 KiB + 32 KiB + 8 KiB + 32 KiB + 2 KiB at K=2048.
        pipe.InitBuffer(xQ,2,TILE*sizeof(half));
        pipe.InitBuffer(yQ,2,TILE*sizeof(half));
        pipe.InitBuffer(invQ,1,width*sizeof(float));
        pipe.InitBuffer(fp,TILE*sizeof(float));
        pipe.InitBuffer(meta,2*PANEL*sizeof(uint32_t));
    }

    __aicore__ inline void Process() {
        auto info=meta.Get<uint32_t>();
        if (useCounts) {
            // Each core handles the intersection of expert-major runs with its
            // contiguous range. No repeat_interleave or global ID vector.
            DataCopy(info,routeGm[0],experts*words);
            PipeBarrier<PIPE_ALL>();
            uint32_t start=0;
            for (uint32_t j=0; j<experts && start<last; ++j) {
                uint32_t len=info.GetValue(j*words);
                if (len>last-start) len=last-start;
                const uint32_t end=start+len;
                if (end>first && len) {
                    Run(start<first ? first:start,end,j);
                }
                start=end;
            }
            // Guard against short count vectors from invalid caller data.
            if (start<last) Run(start<first ? first:start,last,0);
            return;
        }
        // Alternate input: one expert ID per row. Group consecutive equal IDs.
        for (uint32_t p=first; p<last; p+=PANEL) {
            const uint32_t n=last-p<PANEL ? last-p:PANEL;
            const uint32_t padded=((n+7u)/8u)*8u;
            DataCopy(info,routeGm[p*words],padded*words);
            PipeBarrier<PIPE_ALL>();
            uint32_t pos=0;
            while (pos<n) {
                const uint32_t expert=info.GetValue(pos*words);
                uint32_t next=pos+1;
                while (next<n && info.GetValue(next*words)==expert) ++next;
                Run(p+pos,p+next,expert<experts ? expert:0);
                pos=next;
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    __aicore__ inline void Run(uint32_t begin,uint32_t end,uint32_t expert) {
        auto scale=invQ.AllocTensor<float>();
        DataCopy(scale,invGm[expert*width],width);
        invQ.EnQue(scale);
        scale=invQ.DeQue<float>();
        auto z=fp.Get<float>();
        for (uint32_t i=begin; i<end; i+=tileRows) {
            const uint32_t nr=end-i<tileRows ? end-i:tileRows;
            const uint32_t size=nr*width;
            const uint64_t ofs=static_cast<uint64_t>(i)*width;
            auto x=xQ.AllocTensor<half>();
            DataCopy(x,xGm[ofs],size);
            xQ.EnQue(x);
            x=xQ.DeQue<half>();
            auto y=yQ.AllocTensor<half>();
            if (bf16) {
                auto b=x.ReinterpretCast<bfloat16_t>();
                Cast(z,b,RoundMode::CAST_NONE,size);
            } else {
                Cast(z,x,RoundMode::CAST_NONE,size);
            }
            xQ.FreeTensor(x);
            PipeBarrier<PIPE_V>();
            for (uint32_t r=0; r<nr; ++r) {
                Mul(z[r*width],z[r*width],scale,width);
            }
            PipeBarrier<PIPE_V>();
            Cast(y,z,RoundMode::CAST_RINT,size);
            PipeBarrier<PIPE_V>();
            yQ.EnQue(y);
            y=yQ.DeQue<half>();
            DataCopy(yGm[ofs],y,size);
            yQ.FreeTensor(y);
        }
        invQ.FreeTensor(scale);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN,2> xQ;
    TQue<QuePosition::VECIN,1> invQ;
    TQue<QuePosition::VECOUT,2> yQ;
    TBuf<TPosition::VECCALC> fp,meta;
    GlobalTensor<half> xGm,yGm;
    GlobalTensor<float> invGm;
    GlobalTensor<uint32_t> routeGm;
    uint32_t width,experts,words,tileRows,first,last;
    bool bf16,useCounts;
};
}

extern "C" __global__ __aicore__ void magi2_g64_scale(
    GM_ADDR x, GM_ADDR inv, GM_ADDR routes, GM_ADDR y,
    uint32_t m, uint32_t k, uint32_t e, uint32_t flags) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    InvScale op;
    op.Init(x,inv,routes,y,m,k,e,flags);
    op.Process();
}
