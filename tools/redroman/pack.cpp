// CPU fast path for the uncalibrated rank-0 RedRoman symmetric s4-g64 format.
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>

static inline float widen(uint16_t bf) {
    uint32_t word = uint32_t(bf) << 16;
    float v;
    std::memcpy(&v, &word, 4);
    return v;
}
static inline uint16_t narrow(float v) {
    uint32_t word;
    std::memcpy(&word, &v, 4);
    return (word + 0x7fffu + ((word >> 16) & 1)) >> 16;
}
static inline int16x8_t quant8(float32x4_t a, float32x4_t b, float32x4_t den){
    return vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vdivq_f32(a,den))),
                        vmovn_s32(vcvtnq_s32_f32(vdivq_f32(b,den))));
}
extern "C" int pack64(const uint16_t* src, uint8_t* dst, uint16_t* scales,
                      int64_t e, int64_t n, int64_t groups) {
    int bad=0;
    #pragma omp parallel for schedule(static) reduction(|:bad)
    for (int64_t idx=0;idx<e*n;idx++) {
        const int64_t base=(idx/n)*groups*n+(idx%n);
        for (int64_t g=0;g<groups;g++) {
            auto in=src+(idx*groups+g)*64;
            auto out=dst+(base+g*n)*32;
            float32x4_t v[16], peak=vdupq_n_f32(0);
            for(int j=0;j<16;j++){
                v[j]=vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(in+4*j),16));
                peak=vmaxq_f32(peak,vabsq_f32(v[j]));
            }
            float a=vmaxvq_f32(peak);
            if (!std::isfinite(a)) {bad=1;continue;}
            uint16_t s=narrow(std::max(a/7.f,1.e-30f));
            scales[base+g*n]=s;
            auto den=vdupq_n_f32(widen(s));
            for(int j=0;j<16;j+=4){
                auto q=vcombine_s8(vmovn_s16(quant8(v[j],v[j+1],den)),
                                   vmovn_s16(quant8(v[j+2],v[j+3],den)));
                q=vmaxq_s8(vdupq_n_s8(-7),vminq_s8(q,vdupq_n_s8(7)));
                auto u=vreinterpretq_u16_s8(q);
                auto pairs=vorrq_u16(vandq_u16(u,vdupq_n_u16(15)),
                                vandq_u16(vshrq_n_u16(u,4),vdupq_n_u16(240)));
                vst1_u8(out+2*j,vmovn_u16(pairs));
            }
        }
    }
    return bad;
}
