// swq_test : the shared expert's clamped SwiGLU + q8_1 quantize, swiglu_clamped then native_quantize_q8_1 (the reference)
// against round 8's swiglu_clamped_quantize_q8_1 (must be byte-identical) and round 7's native_swiglu_clamped_quantize_q8_1
// (fast-math, expected to differ). Random gate/up over several scales, some all-zero blocks, values past the limit.
#include <hip/hip_runtime.h>
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace basalt::kernels;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)
int main() {
    const int n_in = 2304, ncols = 256, n = n_in * ncols, nb = n / 32;
    const float limit = 10.0f;
    float *g, *u, *h;
    void *q1, *q2, *q3;
    CK(hipMalloc(&g, n * 4)); CK(hipMalloc(&u, n * 4)); CK(hipMalloc(&h, n * 4));
    CK(hipMalloc(&q1, nb * 36)); CK(hipMalloc(&q2, nb * 36)); CK(hipMalloc(&q3, nb * 36));
    hipStream_t s; CK(hipStreamCreate(&s));
    std::mt19937 rng(7);
    std::vector<float> hg(n), hu(n);
    std::vector<uint8_t> b1(nb * 36), b2(nb * 36), b3(nb * 36);
    long long bad2 = 0, bad3 = 0, total = 0;
    const float scales[] = {1e-4f, 1e-2f, 0.1f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 100.0f, 1e4f};
    for (int rep = 0; rep < 4; ++rep)
    for (float sc : scales) {
        std::normal_distribution<float> nd(0.0f, sc);
        std::normal_distribution<float> gd(rep == 0 ? -1.0f : 0.0f, rep == 3 ? 6.0f : 1.5f);
        for (int i = 0; i < n; ++i) { hg[i] = gd(rng); hu[i] = nd(rng); }
        for (int b = 0; b < nb; b += 37) for (int k = 0; k < 32; ++k) hu[b * 32 + k] = 0.0f;              // zero blocks
        for (int b = 5; b < nb; b += 53) hg[b * 32 + 3] = 1e6f, hu[b * 32 + 3] = -1e6f;                 // past the limit
        for (int b = 11; b < nb; b += 61) for (int k = 0; k < 32; ++k) hu[b * 32 + k] = (k & 1 ? 1 : -1) * sc * 0.5f;   // ties
        CK(hipMemcpy(g, hg.data(), n * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(u, hu.data(), n * 4, hipMemcpyHostToDevice));
        swiglu_clamped(g, u, limit, h, 1, n, n, s);
        native_quantize_q8_1(h, q1, n_in, ncols, s);
        swiglu_clamped_quantize_q8_1(g, u, limit, q2, n, s);
        native_swiglu_clamped_quantize_q8_1(g, u, limit, q3, n_in, ncols, s);
        CK(hipStreamSynchronize(s));
        CK(hipMemcpy(b1.data(), q1, nb * 36, hipMemcpyDeviceToHost));
        CK(hipMemcpy(b2.data(), q2, nb * 36, hipMemcpyDeviceToHost));
        CK(hipMemcpy(b3.data(), q3, nb * 36, hipMemcpyDeviceToHost));
        long long d2 = 0, d3 = 0;
        for (int b = 0; b < nb; ++b) {
            d2 += std::memcmp(&b1[b * 36], &b2[b * 36], 36) != 0;
            d3 += std::memcmp(&b1[b * 36], &b3[b * 36], 36) != 0;
        }
        std::printf("rep %d scale %g: blocks %d, round-8 fused differ %lld, round-7 fused differ %lld\n", rep, sc, nb, d2, d3);
        bad2 += d2; bad3 += d3; total += nb;
    }
    std::printf("TOTAL blocks %lld: round-8 differ %lld, round-7 differ %lld -> %s\n", total, bad2, bad3, bad2 ? "FAIL" : "PASS");
    return bad2 ? 1 : 0;
}
