// tests_hip/mv_bench.cpp - the gfx906 decode matvec (g906_mv) against Basalt's native MMVQ on real GGUF tensors.
//
//   g906_mv_bench SHARD[,SHARD...] TENSOR [--nt 1,2,4,8] [--grouped] [--only old|new] [--stride S] [--noref]
//
// For each column count nt: random heavy-tailed activations quantized by native_quantize_q8_1; a CPU reference on every
// S-th row (ggml-transcribed dequantizers, fp64 dot with the dequantized q8_1 activations: the kernels' own input);
// for each kernel (old = g906 off, new = on) the nmse vs that reference, hot GB/s (same weights every call), cold GB/s
// (rotating weight copies >= 64 MB, so every call reads HBM as decode does), and the multi-column bitwise check (one
// nt-column call against nt one-column calls). GB/s counts the GGUF weight bytes. --grouped: TENSOR is wo_a
// (attn_output_a, 4096 x 8192) run as wo_a_grouped (8 groups of 1024 rows; token t's group g input is column 8t + g).
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/g906_mv.hpp"
#include "basalt/artifact/dequant.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {
bool wo_a_grouped(int type, const void* wo_a, const void* xq, float* oa, int n_tokens, void* stream);
}

#define CK(x)                                                                                        \
    do {                                                                                             \
        hipError_t e_ = (x);                                                                         \
        if (e_ != hipSuccess) {                                                                      \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));   \
            std::exit(2);                                                                            \
        }                                                                                            \
    } while (0)

namespace {

namespace K = basalt::kernels;

bool deq_row(uint32_t type, const uint8_t* p, int n, float* out) {
    switch (type) {
    case 8: for (int b = 0; b < n / 32; ++b) basalt::dequantize_q8_0(p + 34 * b, out + 32 * b); return true;
    case 13: for (int b = 0; b < n / 256; ++b) basalt::dequantize_q5_K(p + 176 * b, out + 256 * b); return true;
    case 14: for (int b = 0; b < n / 256; ++b) basalt::dequantize_q6_K(p + 210 * b, out + 256 * b); return true;
    default: return false;
    }
}

std::vector<int> parse_list(const char* s) {
    std::vector<int> v;
    while (*s) {
        v.push_back(std::atoi(s));
        while (*s && *s != ',') ++s;
        if (*s == ',') ++s;
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: g906_mv_bench SHARD[,SHARD...] TENSOR [--nt 1,2,4] [--grouped] [--only old|new] [--stride S] [--noref]\n");
        return 1;
    }
    std::vector<int> nts = {1};
    bool grouped = false, ref_on = true;
    std::string only, pair_name;
    int stride = 0;
    for (int i = 3; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--nt")) nts = parse_list(argv[++i]);
        else if (!std::strcmp(argv[i], "--grouped")) grouped = true;
        else if (!std::strcmp(argv[i], "--only")) only = argv[++i];
        else if (!std::strcmp(argv[i], "--stride")) stride = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--noref")) ref_on = false;
        else if (!std::strcmp(argv[i], "--pair")) pair_name = argv[++i];
    }
    // the tensor, from whichever shard holds it
    std::vector<std::unique_ptr<basalt::GgufFile>> files;
    const basalt::TensorInfo* ti = nullptr;
    const basalt::GgufFile* tf = nullptr;
    {
        std::string all = argv[1];
        size_t a = 0;
        while (a <= all.size()) {
            size_t b = all.find(',', a);
            if (b == std::string::npos) b = all.size();
            files.emplace_back(new basalt::GgufFile(all.substr(a, b - a)));
            if (!ti) {
                ti = files.back()->find(argv[2]);
                if (ti) tf = files.back().get();
            }
            a = b + 1;
        }
    }
    if (!ti) { std::fprintf(stderr, "tensor %s not found\n", argv[2]); return 1; }
    const int Kd = (int) ti->shape[0], N = (int) ti->shape[1];
    const uint32_t type = ti->type;
    const size_t bytes = basalt::tensor_payload_bytes(*ti);
    const size_t rb = bytes / (size_t) N;
    const uint8_t* host_w = tf->tensor_data(*ti);
    const int G = grouped ? 1024 : 0, NG = grouped ? N / 1024 : 1;
    if (grouped && (Kd != 4096 || N != 8192)) { std::fprintf(stderr, "--grouped wants attn_output_a 4096 x 8192\n"); return 1; }
    if (stride <= 0) stride = N >= 65536 ? 16 : N >= 16384 ? 4 : 1;

    hipStream_t st;
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    const size_t padded = (bytes + 255) / 256 * 256;
    const int copies = (int) std::min<size_t>(64, std::max<size_t>(1, (64u << 20) / padded + 1));
    uint8_t* dw = nullptr;
    CK(hipMalloc(&dw, padded * copies));
    for (int c = 0; c < copies; ++c) CK(hipMemcpy(dw + padded * c, host_w, bytes, hipMemcpyHostToDevice));

    std::printf("%s %s %dx%d (%.2f MB, %d copies)%s\n", argv[2], ti->type_name(), Kd, N, bytes / 1e6, copies,
                grouped ? " grouped 8x1024" : "");
    std::printf("%-4s %-4s %10s %9s %8s %9s %8s %s\n", "nt", "kern", "nmse", "hot_us", "hot_GB/s", "cold_us", "cold_GB/s",
                "multi-col");
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    // --pair TENSOR2: g906_mv_pair(TENSOR, TENSOR2) against the two g906_mv calls, bitwise and timed
    if (!pair_name.empty()) {
        const basalt::TensorInfo* t2 = nullptr;
        const basalt::GgufFile* f2 = nullptr;
        for (auto& f : files)
            if (!t2 && (t2 = f->find(pair_name))) f2 = f.get();
        if (!t2 || t2->type != type || t2->shape != ti->shape) { std::fprintf(stderr, "pair tensor missing or unlike\n"); return 1; }
        uint8_t* dw2 = nullptr;
        CK(hipMalloc(&dw2, padded));
        CK(hipMemcpy(dw2, f2->tensor_data(*t2), bytes, hipMemcpyHostToDevice));
        K::g906_mv_set(true);
        int pfails = 0;
        for (int nt : nts) {
            std::vector<float> x((size_t) nt * Kd);
            for (auto& v : x) v = nd(rng) * (ud(rng) < 0.01f ? 20.f : 1.f);
            float *dx, *ya, *yb, *pa, *pb;
            void* dq;
            CK(hipMalloc(&dx, x.size() * 4));
            CK(hipMalloc(&dq, K::native_q8_1_bytes(Kd, nt)));
            for (float** p : {&ya, &yb, &pa, &pb}) CK(hipMalloc(p, (size_t) nt * N * 4));
            CK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
            K::native_quantize_q8_1(dx, dq, Kd, nt, st);
            auto sep = [&]() { K::native_mmvq((int) type, dw, dq, ya, Kd, N, nt, st); K::native_mmvq((int) type, dw2, dq, yb, Kd, N, nt, st); };
            auto par = [&]() { K::g906_mv_pair((int) type, dw, dw2, dq, pa, pb, Kd, N, nt, st); };
            sep();
            par();
            CK(hipStreamSynchronize(st));
            std::vector<float> a((size_t) nt * N), b(a.size()), c(a.size()), d(a.size());
            CK(hipMemcpy(a.data(), ya, a.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(b.data(), yb, a.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(c.data(), pa, a.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(d.data(), pb, a.size() * 4, hipMemcpyDeviceToHost));
            int64_t diff = 0;
            for (size_t i = 0; i < a.size(); ++i) diff += (std::memcmp(&a[i], &c[i], 4) != 0) + (std::memcmp(&b[i], &d[i], 4) != 0);
            auto timeit = [&](auto&& fn) {
                for (int i = 0; i < 6; ++i) fn();
                double best = 1e30;
                for (int trial = 0; trial < 5; ++trial) {
                    CK(hipEventRecord(e0, st));
                    for (int i = 0; i < 20; ++i) fn();
                    CK(hipEventRecord(e1, st));
                    CK(hipEventSynchronize(e1));
                    float ms;
                    CK(hipEventElapsedTime(&ms, e0, e1));
                    best = std::min(best, ms * 1e3 / 20);
                }
                return best;
            };
            const double ts = timeit(sep), tp = timeit(par);
            pfails += diff != 0;
            std::printf("pair nt %d: two calls %.1f us (%.1f GB/s), pair %.1f us (%.1f GB/s), %s\n", nt, ts, 2 * bytes / (ts * 1e-6) / 1e9,
                        tp, 2 * bytes / (tp * 1e-6) / 1e9, diff ? "DIFF <-- FAIL" : "bitwise");
            CK(hipFree(dx));
            CK(hipFree(dq));
            for (float* p : {ya, yb, pa, pb}) CK(hipFree(p));
        }
        std::printf("MVBENCH %s\n", pfails ? "FAIL" : "PASS");
        return pfails ? 1 : 0;
    }
    std::vector<float> wrow(Kd);
    int fails = 0;
    for (int nt : nts) {
        const int xcols = grouped ? nt * NG : nt;   // q8_1 columns of Kd values
        std::vector<float> x((size_t) xcols * Kd);
        for (auto& v : x) v = nd(rng) * (ud(rng) < 0.01f ? 20.f : 1.f);
        float* dx;
        void* dq;
        float *dy, *dy1;
        const size_t qcol = K::native_q8_1_bytes(Kd, 1);
        CK(hipMalloc(&dx, x.size() * 4));
        CK(hipMalloc(&dq, qcol * xcols));
        CK(hipMalloc(&dy, (size_t) nt * N * 4));
        CK(hipMalloc(&dy1, (size_t) nt * N * 4));
        CK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        K::native_quantize_q8_1(dx, dq, Kd, xcols, st);
        CK(hipStreamSynchronize(st));
        std::vector<uint8_t> q(qcol * xcols);
        CK(hipMemcpy(q.data(), dq, q.size(), hipMemcpyDeviceToHost));
        std::vector<float> xd((size_t) xcols * Kd);
        for (size_t b = 0; b < (size_t) xcols * Kd / 32; ++b) {
            const float d = basalt::fp16_to_fp32(basalt::read_u16(&q[b * 36]));
            for (int i = 0; i < 32; ++i) xd[b * 32 + i] = d * (float) (int8_t) q[b * 36 + 4 + i];
        }
        // reference on every stride-th row
        std::vector<double> ref;
        if (ref_on) {
            ref.assign((size_t) nt * N, 0.0);
            for (int r = 0; r < N; r += stride) {
                deq_row(type, host_w + (size_t) r * rb, Kd, wrow.data());
                for (int t = 0; t < nt; ++t) {
                    const float* xc = xd.data() + (size_t) (grouped ? t * NG + r / G : t) * Kd;
                    double a = 0;
                    for (int k = 0; k < Kd; ++k) a += (double) wrow[k] * xc[k];
                    ref[(size_t) t * N + r] = a;
                }
            }
        }
        auto call = [&](const uint8_t* w, int c0, int nc, float* y) {
            if (grouped)
                basalt::models::deepseek41::wo_a_grouped((int) type, w, (const uint8_t*) dq + (size_t) c0 * NG * qcol,
                                                         y + (size_t) c0 * N, nc, st);
            else
                K::native_mmvq((int) type, w, (const uint8_t*) dq + (size_t) c0 * qcol, y + (size_t) c0 * N, Kd, N, nc, st);
        };
        for (int mode = 0; mode < 2; ++mode) {
            if (!only.empty() && only != (mode ? "new" : "old")) continue;
            K::g906_mv_set(mode == 1);
            CK(hipMemset(dy, 0, (size_t) nt * N * 4));
            call(dw, 0, nt, dy);
            CK(hipStreamSynchronize(st));
            std::vector<float> out((size_t) nt * N), out1((size_t) nt * N);
            CK(hipMemcpy(out.data(), dy, out.size() * 4, hipMemcpyDeviceToHost));
            double e = 0, s = 0;
            int bad = 0;
            if (ref_on)
                for (int t = 0; t < nt; ++t)
                    for (int r = 0; r < N; r += stride) {
                        const double o = out[(size_t) t * N + r], a = ref[(size_t) t * N + r];
                        if (!std::isfinite(o)) ++bad;
                        e += (o - a) * (o - a);
                        s += a * a;
                    }
            const double nmse = ref_on ? e / std::max(s, 1e-30) : 0.0;
            // multi-column: nt one-column calls
            int64_t diff = 0;
            if (nt > 1) {
                CK(hipMemset(dy1, 0, (size_t) nt * N * 4));
                for (int t = 0; t < nt; ++t) call(dw, t, 1, dy1);
                CK(hipStreamSynchronize(st));
                CK(hipMemcpy(out1.data(), dy1, out1.size() * 4, hipMemcpyDeviceToHost));
                for (size_t i = 0; i < out.size(); ++i) diff += std::memcmp(&out[i], &out1[i], 4) != 0;
            }
            auto timeit = [&](int ncopies) {
                for (int i = 0; i < 6; ++i) call(dw + padded * (i % ncopies), 0, nt, dy);
                double best = 1e30;
                const int reps = 20;
                for (int trial = 0; trial < 5; ++trial) {
                    CK(hipEventRecord(e0, st));
                    for (int i = 0; i < reps; ++i) call(dw + padded * ((i + 1) % ncopies), 0, nt, dy);
                    CK(hipEventRecord(e1, st));
                    CK(hipEventSynchronize(e1));
                    float ms;
                    CK(hipEventElapsedTime(&ms, e0, e1));
                    best = std::min(best, ms * 1e3 / reps);
                }
                return best;
            };
            const double hot = timeit(1), cold = timeit(copies);
            const bool ok = (!ref_on || (nmse < 1e-5 && bad == 0)) && diff == 0;
            fails += !ok;
            char mc[48] = "-";
            if (nt > 1) std::snprintf(mc, sizeof mc, diff ? "%lld DIFF" : "bitwise", (long long) diff);
            std::printf("%-4d %-4s %10.2e %9.1f %8.1f %9.1f %8.1f %s%s\n", nt, mode ? "new" : "old", nmse, hot,
                        bytes / (hot * 1e-6) / 1e9, cold, bytes / (cold * 1e-6) / 1e9, mc, ok ? "" : "  <-- FAIL");
            std::fflush(stdout);
        }
        CK(hipFree(dx));
        CK(hipFree(dq));
        CK(hipFree(dy));
        CK(hipFree(dy1));
    }
    CK(hipFree(dw));
    std::printf("MVBENCH %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
