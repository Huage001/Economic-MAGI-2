// Native grouped signed INT4 projections for MAGI s4-g64-v1.
// Each expert owns contiguous input rows. The scheduler and dispatch are shared
// with the W4A16 implementation. No dequantized weight buffer is materialized.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
using BF = __nv_bfloat16;
using H = __half;

struct Args {
    const int *tiles;
    int slots, base, active, experts, m, bm, windowed;
    uint2 *qa;
    float *sa;
};
struct Projection {
    const void *x;
    const float *inv;
    const uint2 *w;
    const void *sw;
    void *out;
    int k, n;
};
template<class T> struct alignas(4) Pair { T x,y; };

template<class T, bool Gate>
__global__ void quantize(Args a, Projection p) {
    // A subgroup of eight lanes packs 64 values after per-expert smoothing.
    const int group = blockIdx.x % (p.k/64);
    const int row = (blockIdx.x / (p.k/64))*16 + threadIdx.x/8;
    const int tile = a.base + blockIdx.y;
    const int expert = a.tiles[tile];
    const int first = a.tiles[tile+a.slots], last = a.tiles[tile+2*a.slots];
    if (expert >= a.experts || first+row >= last || first+row >= a.m) return;
    const int src = !Gate && a.windowed ? int(blockIdx.y)*a.bm+row : first+row;
    const int lane = threadIdx.x % 8;
    const int col = group*64 + lane*8;
    const int idx = (int(blockIdx.y)*(p.k/64)+group)*a.bm + row;
    const uint4 raw = *reinterpret_cast<const uint4*>(
        static_cast<const T*>(p.x)+size_t(src)*p.k+col);
    float v[8], mx = 0.0f;
    #pragma unroll
    for (int j=0;j<8;++j) {
        float z = float(reinterpret_cast<const T*>(&raw)[j]);
        if (p.inv) z *= p.inv[expert*p.k+col+j];
        v[j] = z;
        mx = fmaxf(mx, fabsf(z));
    }
    unsigned mask = 0xffu << (threadIdx.x & 24);
    #pragma unroll
    for (int i=1;i<8;i*=2) mx=fmaxf(mx,__shfl_xor_sync(mask,mx,i,8));
    // PyTorch FP32 division by the scalar 7 uses a rounded reciprocal.
    // Direct division changes BF16 midpoint ties on real smoothed rows.
    const float scale = float(BF(fmaxf(mx*(1.0f/7.0f),1.e-30f)));
    unsigned bits = 0;
    #pragma unroll
    for (int j=0;j<8;++j) {
        int q=__float2int_rn(v[j]/scale);
        q=max(-7,min(7,q));
        bits |= (unsigned(q)&15u) << (4*j);
    }
    reinterpret_cast<unsigned*>(a.qa)[idx*8+lane]=bits;
    if (lane==0) a.sa[idx]=scale;
}

// Both operands use identical 64-bit vector loads, permuting K identically
// within each scale group. Each invocation produces exactly one G64 dot.
__device__ __forceinline__ int4 mma64(uint2 a0,uint2 a1,uint2 b) {
    int4 d;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
        :"=r"(d.x),"=r"(d.y),"=r"(d.z),"=r"(d.w)
        :"r"(a0.x),"r"(a1.x),"r"(a0.y),"r"(a1.y),"r"(b.x),"r"(b.y));
    return d;
}

template<class T, bool Gate, int WM, int WN>
__global__ void project(Args a, Projection p) {
    constexpr int R=WM/16, C=WN/8, P=Gate ? 2 : 1;
    const int tile = a.base + blockIdx.y;
    const int expert = a.tiles[tile];
    if (expert >= a.experts) return;
    const int warp=threadIdx.x/32, lane=threadIdx.x%32;
    const int row = (warp/2)*WM;
    const int first = a.tiles[tile+a.slots], last = min(a.tiles[tile+2*a.slots],a.m);
    if (first+row >= last) return;
    const int col = (int(blockIdx.x)*2 + warp%2)*WN;
    if (col>=p.n) return;
    const int r0 = row + lane/4, c0=col+2*(lane%4);
    const int pitch = P*p.n;
    const int groups = p.k/64;
    float4 sum[P][C][R] = {};
    #pragma unroll 1
    for (int g=0;g<groups;++g) {
        int ai=(blockIdx.y*groups+g)*a.bm + r0;
        size_t wi=(size_t(expert)*groups+g)*pitch+col;
        uint2 av[2*R];
        float ax[2*R];
        #pragma unroll
        for (int i=0;i<2*R;++i) {
            av[i]=a.qa[(ai+8*i)*4+(lane%4)];
            ax[i]=a.sa[ai+8*i];
        }
        #pragma unroll
        for (int b=0;b<P;++b) {
            #pragma unroll
            for (int j=0;j<C;++j) {
                const size_t wc = wi + b*p.n + j*8;
                uint2 ww = p.w[wc*4+lane];
                auto scale = *reinterpret_cast<const Pair<T>*>(
                    static_cast<const T*>(p.sw)+wc+2*(lane%4));
                float s0=float(scale.x),s1=float(scale.y);
                #pragma unroll
                for (int i=0;i<R;++i) {
                    int4 d=mma64(av[2*i],av[2*i+1],ww);
                    float4 &z=sum[b][j][i];
                    z.x=fmaf(float(d.x),ax[2*i]*s0,z.x);
                    z.y=fmaf(float(d.y),ax[2*i]*s1,z.y);
                    z.z=fmaf(float(d.z),ax[2*i+1]*s0,z.z);
                    z.w=fmaf(float(d.w),ax[2*i+1]*s1,z.w);
                }
            }
        }
    }
    const int dst = Gate && a.windowed ? int(blockIdx.y)*a.bm : first;
    #pragma unroll
    for (int i=0;i<R;++i) {
        #pragma unroll
        for (int j=0;j<C;++j) {
            #pragma unroll
            for (int h=0;h<2;++h) {
                int rr=r0+16*i+8*h;
                float4 z=sum[0][j][i];
                float u=h?z.z:z.x, v=h?z.w:z.y;
                if constexpr (Gate) {
                    float4 other=sum[1][j][i];
                    float l=h?other.z:other.x, t=h?other.w:other.y;
                    u=fminf(float(T(u)),7.f);
                    v=fminf(float(T(v)),7.f);
                    l=fminf(7.f,fmaxf(-7.f,float(T(l))));
                    t=fminf(7.f,fmaxf(-7.f,float(T(t))));
                    u=(u*__frcp_rn(1.f+__expf(-1.702f*u)))*(l+1.f);
                    v=(v*__frcp_rn(1.f+__expf(-1.702f*v)))*(t+1.f);
                }
                if (first+rr < last)
                    *reinterpret_cast<Pair<T>*>(static_cast<T*>(p.out)
                      +size_t(dst+rr)*p.n+c0+8*j)={T(u),T(v)};
            }
        }
    }
}

template<class T, bool Gate>
inline void gemm(cudaStream_t stream, Args a, Projection p) {
    constexpr int WM=32, WN=Gate ? 32 : 64;
    dim3 grid((p.n+WN*2-1)/(WN*2),a.active);
    project<T,Gate,WM,WN><<<grid,2*32*(a.bm/WM),0,stream>>>(a,p);
}
template<class T>
inline void compute(cudaStream_t stream, Args a, Projection gate, Projection down, bool bf) {
    dim3 grid((gate.k/64)*(a.bm/16),a.active);
    if (bf) quantize<BF,true><<<grid,128,0,stream>>>(a,gate);
    else quantize<H,true><<<grid,128,0,stream>>>(a,gate);
    gemm<T,true>(stream,a,gate);
    grid.x=(down.k/64)*(a.bm/16);
    quantize<T,false><<<grid,128,0,stream>>>(a,down);
    gemm<T,false>(stream,a,down);
}

extern "C" int grouped_s4(cudaStream_t stream, const int *tiles,
        uint2 *qa,float *sa,const void *x,void *hidden,void *y,
        const uint2 *qw1,const void *sw1,const float *inv1,
        const uint2 *qw2,const void *sw2,const float *inv2,
        int slots,int pass,int bm,int experts,int m,int k,int d,int xb,int wb) {
    Args a{tiles,slots,0,0,experts,m,bm,int(pass<slots),qa,sa};
    Projection gate{x,inv1,qw1,sw1,hidden,k,d};
    Projection down{hidden,inv2,qw2,sw2,y,d,k};
    for (int base=0;base<slots;base+=pass) {
        a.base=base;
        a.active=min(pass,slots-base);
        if (wb) compute<BF>(stream,a,gate,down,xb);
        else compute<H>(stream,a,gate,down,xb);
    }
    return int(cudaGetLastError());
}
