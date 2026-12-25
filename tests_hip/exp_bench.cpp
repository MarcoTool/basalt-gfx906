#include <chrono>
// exp_bench [gu_type] [d_type] : decode-shape timing of the grouped routed-expert kernel (native_expert_grouped_clamped),
// T = 1, k experts each one entry, a different set of experts every call (cold weights), random IQ blocks.
// Prints us per call and weight GB/s for k = 1..8, plus the kernel split by phase is not available here.
#include <hip/hip_runtime.h>
#include "basalt/kernels/iq_kernels.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace basalt::kernels;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)
int main(int argc, char** argv) {
    const int gu = argc > 1 ? atoi(argv[1]) : 19, dt = argc > 2 ? atoi(argv[2]) : 19;
    const int64_t n_embd = 5120, n_ff = 2304;   // DeepSeek-V4.1-Flash routed experts
    const float limit = 10.0f;
    NativeExpertLayout L = native_expert_layout(gu, dt, n_embd, n_ff, limit);
    const uint64_t stride = native_expert_stride(gu, L.bytes);
    std::printf("types %d/%d blob %zu bytes stride %llu\n", gu, dt, L.bytes, (unsigned long long) stride);
    const int E = 96;   // pool of experts: 96 x 6.9 MB, far beyond the 4 MB L2
    uint8_t* pool = nullptr;
    CK(hipMalloc(&pool, stride * E));
    {
        std::vector<uint8_t> h(stride);
        std::mt19937 rng(1);
        for (auto& b : h) b = (uint8_t) rng();
        // keep fp16 block scales finite: every 2-byte word with an all-ones exponent is cleared
        for (size_t i = 0; i + 1 < h.size(); i += 2) if ((h[i + 1] & 0x7c) == 0x7c) h[i + 1] &= 0x3b;
        for (int e = 0; e < E; ++e) CK(hipMemcpy(pool + stride * e, h.data(), stride, hipMemcpyHostToDevice));
    }
    // activations: one token of q8_1 blocks (36 bytes per 32 values), small ints and scale 1/64
    const size_t xbytes = (size_t) (n_embd / 32) * 36;
    std::vector<uint8_t> xh(xbytes, 0);
    for (int b = 0; b < n_embd / 32; ++b) {
        uint16_t d = 0x2400;   // fp16 1/64
        std::memcpy(&xh[b * 36], &d, 2);
        for (int i = 0; i < 32; ++i) xh[b * 36 + 4 + i] = (uint8_t) (int8_t) ((i * 7 + b) % 15 - 7);
    }
    void* x = nullptr; CK(hipMalloc(&x, xbytes)); CK(hipMemcpy(x, xh.data(), xbytes, hipMemcpyHostToDevice));
    const int KMAX = 8, PLANS = 48;
    void* scr = nullptr; CK(hipMalloc(&scr, native_expert_scratch_bytes(L, KMAX) + 4096));
    float* out = nullptr; CK(hipMalloc(&out, sizeof(float) * n_embd * KMAX));
    // plans: [ptr x KMAX][start x KMAX+1][ng][dst x KMAX][tok x KMAX], one per call, rotating through the pool
    struct Plan { unsigned long long ptr[KMAX]; int32_t start[KMAX + 1]; int32_t ng; int32_t dst[KMAX]; int32_t tok[KMAX]; };
    Plan* dplan = nullptr; CK(hipMalloc(&dplan, sizeof(Plan) * PLANS * (KMAX + 1)));
    hipStream_t s; CK(hipStreamCreate(&s));
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    std::printf("%3s %10s %10s %10s\n", "k", "us/call", "GB/s", "us/expert");
    // round 11: EXP_K=k runs only that k; EXP_WARM=s keeps the card busy s seconds first (the guard's DPM switch to
    // manual 8 needs ~1-2 s of busy samples); EXP_ITERS the timed calls
    const int only_k = std::getenv("EXP_K") ? atoi(std::getenv("EXP_K")) : 0;
    const double warm_s = std::getenv("EXP_WARM") ? atof(std::getenv("EXP_WARM")) : 0.0;
    const int iters = std::getenv("EXP_ITERS") ? atoi(std::getenv("EXP_ITERS")) : 480;
    bool warmed = warm_s <= 0;
    for (int k = 1; k <= KMAX; ++k) {
        if (only_k > 0 && k != only_k) continue;
        std::vector<Plan> hp(PLANS);
        int next = 0;
        for (int p = 0; p < PLANS; ++p) {
            std::memset(&hp[p], 0, sizeof(Plan));
            for (int g = 0; g < k; ++g) {
                hp[p].ptr[g] = (unsigned long long) (pool + stride * (size_t) (next++ % E));
                hp[p].start[g] = g; hp[p].dst[g] = g; hp[p].tok[g] = 0;
            }
            hp[p].start[k] = k; hp[p].ng = k;
        }
        Plan* dp = dplan + (size_t) k * PLANS;
        CK(hipMemcpy(dp, hp.data(), sizeof(Plan) * PLANS, hipMemcpyHostToDevice));
        auto call = [&](int p) {
            Plan* q = dp + p;
            native_expert_grouped_clamped(L, limit, q->ptr, q->start, &q->ng, q->dst, q->tok, k, k, x, scr, out, s);
        };
        for (int p = 0; p < PLANS; ++p) call(p);
        CK(hipStreamSynchronize(s));
        if (!warmed) {
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < warm_s) {
                for (int p = 0; p < PLANS; ++p) call(p);
                CK(hipStreamSynchronize(s));
            }
            warmed = true;
        }
        hipEventRecord(a, s);
        for (int i = 0; i < iters; ++i) call(i % PLANS);
        hipEventRecord(b, s);
        CK(hipEventSynchronize(b));
        float ms = 0; hipEventElapsedTime(&ms, a, b);
        const double us = ms * 1e3 / iters;
        std::printf("%3d %10.1f %10.1f %10.1f\n", k, us, (double) L.bytes * k / (us * 1e-6) / 1e9, us / k);
        if (const char* dump = std::getenv("EXP_DUMP"); dump && k == 6) {   // plan 0's outputs, for a parity check
            call(0);
            CK(hipStreamSynchronize(s));
            std::vector<float> h((size_t) n_embd * k);
            CK(hipMemcpy(h.data(), out, h.size() * 4, hipMemcpyDeviceToHost));
            FILE* f = std::fopen(dump, "wb");
            std::fwrite(h.data(), 4, h.size(), f);
            std::fclose(f);
        }
    }
    return 0;
}
