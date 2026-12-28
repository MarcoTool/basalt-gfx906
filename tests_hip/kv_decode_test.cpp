// tests_hip/kv_decode_test.cpp (HIP port) - the fast packed-row decoders of cache_rows.cuh against the value definitions
// (hip_fp8.h's software OCP E4M3 conversion, e2m1_value14), exhaustively:
//  - fp8x8_h2: every E4M3 code (but the NaNs) in every byte position, every scale byte 105..134: the fp16 rounding of
//    value * 2^(b - 127), bit for bit
//  - fp4x8_h2: every E2M1 code in every nibble, every E4M3 scale byte (but the NaNs): the value, bit for bit
//  - e2m1x4_i8: every code in every byte: twice the value as int8
//  - fp8_values / fp4_values (the generic readers): the plain software formulas, bit for bit
//  - e4m3_value_fast: e4m3_value
#include "../src/models/deepseek41/kernels/cache_rows.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace basalt::models::deepseek41;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); return 2; } } while (0)

namespace {

__device__ float ref_e4m3(uint32_t q) { return __half2float(__half(__hip_cvt_fp8_to_halfraw((__hip_fp8_storage_t) q, __HIP_E4M3))); }
__device__ bool is_nan8(uint32_t q) { return (q & 0x7fu) == 0x7fu; }
__device__ uint16_t hbits(uint32_t w, int hi) { return (uint16_t) (hi ? w >> 16 : w & 0xffffu); }
__device__ uint16_t f2h_bits(float f) { return __half_as_ushort(__float2half_rn(f)); }

// thread: code c (0..255) at byte position p (0..7), scale b = 105 + blockIdx.y
__global__ void fp8_kernel(unsigned* bad, unsigned* checked) {
    const uint32_t c = threadIdx.x, b = 105 + blockIdx.y;
    if (is_nan8(c)) return;
    for (int p = 0; p < 8; ++p) {
        uint8_t bytes[8];
        for (int i = 0; i < 8; ++i) bytes[i] = (uint8_t) ((c + 37u * (uint32_t) (i + p)) & 0xffu);
        bytes[p] = (uint8_t) c;
        for (int i = 0; i < 8; ++i) if (is_nan8(bytes[i])) bytes[i] = 0x7e;
        uint2 w;
        std::memcpy(&w, bytes, 8);
        const uint4 o = rows::fp8x8_h2(w, b);
        const uint32_t ow[4] = {o.x, o.y, o.z, o.w};
        for (int i = 0; i < 8; ++i) {
            const float ref = ref_e4m3(bytes[i]) * rows::ue8m0_value(b);
            const uint16_t got = hbits(ow[i >> 1], i & 1), want = f2h_bits(ref);
            // -0 and +0 compare equal
            if (got != want && !((got & 0x7fffu) == 0 && (want & 0x7fffu) == 0)) atomicAdd(bad, 1u);
            atomicAdd(checked, 1u);
        }
    }
}

// thread: code word w = blockIdx.x * 256 + threadIdx.x's low 16 bits spread over two words, scale byte blockIdx.y
__global__ void fp4_kernel(unsigned* bad, unsigned* checked) {
    const uint32_t sb = blockIdx.y;
    if (is_nan8(sb)) return;
    const uint32_t x = blockIdx.x * 256u + threadIdx.x;   // 0..65535: every nibble pair in every position
    const uint32_t words[2] = {x | (x << 16), (x >> 8) | (x << 8) | (x << 24)};
    const float s = ref_e4m3(sb);
    for (int k = 0; k < 2; ++k) {
        const uint4 o = rows::fp4x8_h2(words[k], sb);
        const uint32_t ow[4] = {o.x, o.y, o.z, o.w};
        for (int i = 0; i < 8; ++i) {
            const uint32_t code = (words[k] >> (4 * i)) & 0xfu;
            const float ref = rows::e2m1_value14(code) * 16384.0f * s;
            const uint16_t got = hbits(ow[i >> 1], i & 1), want = f2h_bits(ref);
            if (got != want && !((got & 0x7fffu) == 0 && (want & 0x7fffu) == 0)) atomicAdd(bad, 1u);
            if (__half2float(__ushort_as_half(got)) != ref) atomicAdd(bad, 1u);   // exact, not only rounded
            atomicAdd(checked, 1u);
        }
    }
}

__global__ void misc_kernel(unsigned* bad, unsigned* checked) {
    const uint32_t x = blockIdx.x * 256u + threadIdx.x;   // 0..65535
    // e2m1x4_i8 on the low nibbles of the 4 bytes of (x | x << 16), masked
    const uint32_t w = (x | (x << 16)) & 0x0f0f0f0fu;
    const uint32_t r = rows::e2m1x4_i8(w);
    for (int i = 0; i < 4; ++i) {
        const uint32_t code = (w >> (8 * i)) & 0xfu;
        const float want = 2.0f * rows::e2m1_value14(code) * 16384.0f;
        if ((float) (int8_t) ((r >> (8 * i)) & 0xffu) != want) atomicAdd(bad, 1u);
        atomicAdd(checked, 1u);
    }
    // the generic readers against the plain software formulas
    const uint32_t codes = x | ((x * 2654435761u) & 0xffff0000u);
    for (uint32_t sc = 0; sc < 256; sc += 7) {
        float k[4];
        if (sc >= 105 && sc <= 200) {
            bool nan = false;
            for (int i = 0; i < 4; ++i) nan |= is_nan8((codes >> (8 * i)) & 0xffu);
            if (!nan) {
                rows::fp8_values<4>(codes, sc, k);
                for (int i = 0; i < 4; ++i) {
                    if (k[i] != ref_e4m3((codes >> (8 * i)) & 0xffu) * rows::ue8m0_value(sc)) atomicAdd(bad, 1u);
                    atomicAdd(checked, 1u);
                }
            }
        }
        if (!is_nan8(sc)) {
            rows::fp4_values<4>(codes, sc, k);
            for (int i = 0; i < 4; ++i) {
                const float want = rows::e2m1_value14((codes >> (4 * i)) & 0xfu) * 16384.0f * ref_e4m3(sc);
                if (k[i] != want) atomicAdd(bad, 1u);
                atomicAdd(checked, 1u);
            }
        }
    }
    if (x < 256 && !is_nan8(x)) {
        if (rows::e4m3_value_fast(x) != rows::e4m3_value(x)) atomicAdd(bad, 1u);
        atomicAdd(checked, 1u);
    }
}

}  // namespace

int main() {
    unsigned* d = nullptr;
    CK(hipMalloc(&d, 8 * sizeof(unsigned)));
    CK(hipMemset(d, 0, 8 * sizeof(unsigned)));
    fp8_kernel<<<dim3(1, 30), 256>>>(d, d + 1);
    fp4_kernel<<<dim3(256, 256), 256>>>(d + 2, d + 3);
    misc_kernel<<<256, 256>>>(d + 4, d + 5);
    CK(hipDeviceSynchronize());
    unsigned h[8];
    CK(hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost));
    std::printf("fp8x8_h2:  %u mismatches of %u\n", h[0], h[1]);
    std::printf("fp4x8_h2:  %u mismatches of %u\n", h[2], h[3]);
    std::printf("e2m1x4_i8 + fp8_values + fp4_values + e4m3_value_fast: %u mismatches of %u\n", h[4], h[5]);
    const bool ok = h[0] == 0 && h[2] == 0 && h[4] == 0 && h[1] && h[3] && h[5];
    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
