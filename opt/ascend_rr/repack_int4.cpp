// Modified to scope the OpenMP team size to this repack call.
// CPU repacker: RedRoman [E, G, N, 32] uint8 -> CANN int4pack [E, G*64, N/8] int32.
// Bit-for-bit identical to torch_npu.npu_convert_weight_to_int4pack (little-endian nibble packing).
#include <cstdint>
#include <cstddef>
#include <omp.h>

extern "C" void rr_repack_to_int4pack(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int64_t E,
    int64_t G,
    int64_t N,
    int32_t n_threads
) {
    const int64_t half_n = N >> 1;
    const int64_t src_eg_stride = N * 32;
    const int64_t dst_eg_stride = 64 * half_n;
    const int64_t total_eg = E * G;
    const int threads = n_threads > 0 ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t eg = 0; eg < total_eg; ++eg) {
        const uint8_t* s = src + eg * src_eg_stride;
        uint8_t* d = dst + eg * dst_eg_stride;
        // Process 8 bytes (16 N columns -> 8 dst bytes) at a time for sequential cache-line stores!
        for (int64_t j0 = 0; j0 < half_n; j0 += 8) {
            const int64_t j_end = (j0 + 8 <= half_n) ? (j0 + 8) : half_n;
            const int64_t cnt = j_end - j0;
            uint8_t tile_lo[32][8];
            uint8_t tile_hi[32][8];
            for (int64_t jj = 0; jj < cnt; ++jj) {
                const int64_t j = j0 + jj;
                const uint8_t* s0 = s + (2 * j) * 32;
                const uint8_t* s1 = s + (2 * j + 1) * 32;
                for (int64_t i = 0; i < 32; ++i) {
                    uint8_t b0 = s0[i];
                    uint8_t b1 = s1[i];
                    tile_lo[i][jj] = (uint8_t)((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
                    tile_hi[i][jj] = (uint8_t)((b0 >> 4)    | (b1 & 0xF0u));
                }
            }
            if (cnt == 8) {
                for (int64_t i = 0; i < 32; ++i) {
                    uint64_t v0, v1;
                    __builtin_memcpy(&v0, tile_lo[i], 8);
                    __builtin_memcpy(&v1, tile_hi[i], 8);
                    __builtin_memcpy(d + (2 * i) * half_n + j0, &v0, 8);
                    __builtin_memcpy(d + (2 * i + 1) * half_n + j0, &v1, 8);
                }
            } else {
                for (int64_t i = 0; i < 32; ++i) {
                    for (int64_t jj = 0; jj < cnt; ++jj) {
                        d[(2 * i) * half_n + j0 + jj] = tile_lo[i][jj];
                        d[(2 * i + 1) * half_n + j0 + jj] = tile_hi[i][jj];
                    }
                }
            }
        }
    }
}
