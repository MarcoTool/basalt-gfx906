// tests_hip/mmq_g906_test.cpp (HIP port) - mmq::Context::run on gfx906 (mmq_g906.cu) against a CPU double reference
// (ggml's scalar dequantizer for the weights, the float activations), then a microbench at the DeepSeek prompt shapes:
// 384 experts x R rows, gate 2304 x 5120 (IQ1_S) and down 5120 x 2304 (IQ2_XXS), and the dense Q6_K / Q5_K / Q8_0.
#include "basalt/ggml/ggml.h"
#include "basalt/prefill/moe_mmq.hpp"

#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mmq = basalt::prefill::mmq;
namespace basalt::prefill::mmq::g906 {
void set_variant(int v, int nc, int cg);
}

struct Var { int v, nc, cg; const char* name; };
static std::vector<Var> g_vars = {{2, 0, 0, "v2"}};   // variants run_case times / compares against v1

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

static uint16_t f2h(float f) {   // positive normal values only
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    return (uint16_t) ((e << 10) | ((u >> 13) & 0x3ff));
}

// n_rows rows of `cols` values in `t`: K-quants / Q8_0 quantized from Gaussian floats, i-quants random bytes with a
// sane fp16 scale
static std::vector<uint8_t> make_rows(ggml_type t, int64_t n_rows, int64_t cols, std::mt19937& rng) {
    const size_t rb = ggml_row_size(t, cols);
    std::vector<uint8_t> w(rb * n_rows);
    if (t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K) {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> f((size_t) n_rows * cols);
        for (auto& v : f) v = nd(rng);
        ggml_quantize_chunk(t, f.data(), w.data(), 0, n_rows, cols);
        return w;
    }
    std::uniform_int_distribution<int> ub(0, 255);
    for (auto& b : w) b = (uint8_t) ub(rng);
    const size_t bs = ggml_type_size(t);
    const int64_t nb = n_rows * (cols / 256);
    for (int64_t i = 0; i < nb; ++i) {
        uint8_t* blk = w.data() + i * bs;
        const uint16_t h = f2h(0.01f + 0.01f * (float) (i % 7));
        if (t == GGML_TYPE_IQ1_M) {   // the fp16 d lives in the top nibbles of the 4 scale words @48
            uint16_t sc[4];
            std::memcpy(sc, blk + 48, 8);
            for (int k = 0; k < 4; ++k) sc[k] = (uint16_t) ((sc[k] & 0x0fff) | (((h >> (4 * k)) & 0xf) << 12));
            std::memcpy(blk + 48, sc, 8);
        } else {
            std::memcpy(blk, &h, 2);
        }
    }
    return w;
}

struct Case {
    ggml_type t;
    int64_t w_rows, w_cols;
    int n;
    std::vector<int> rows;   // activation rows per expert
};

static int run_case(const Case& c, bool check, int reps, std::mt19937& rng) {
    const size_t mb = ggml_row_size(c.t, c.w_cols) * c.w_rows;
    std::vector<uint8_t> w;
    w.reserve(mb * c.n);
    for (int e = 0; e < c.n; ++e) {
        auto we = make_rows(c.t, c.w_rows, c.w_cols, rng);
        w.insert(w.end(), we.begin(), we.end());
    }
    std::vector<int32_t> bounds(c.n + 1, 0);
    int max_rows = 0;
    for (int e = 0; e < c.n; ++e) {
        bounds[e + 1] = bounds[e] + c.rows[e];
        max_rows = std::max(max_rows, c.rows[e]);
    }
    const int64_t R = bounds[c.n];
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) R * c.w_cols);
    for (auto& v : x) v = nd(rng);
    void *dw, *dxq;
    float *dx, *dout;
    int32_t *db, *dids;
    CK(hipMalloc(&dw, w.size() + 4096));
    CK(hipMalloc(&dx, x.size() * 4));
    CK(hipMalloc(&dxq, mmq::q8_bytes(R, c.w_cols)));
    CK(hipMalloc(&dout, (size_t) R * c.w_rows * 4));
    CK(hipMalloc(&db, bounds.size() * 4));
    CK(hipMalloc(&dids, R * 4));
    CK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(db, bounds.data(), bounds.size() * 4, hipMemcpyHostToDevice));
    mmq::iota(dids, R, nullptr);
    mmq::quantize(dx, nullptr, dxq, c.t, c.w_cols, c.w_cols, R, nullptr);
    mmq::Context ctx;
    mmq::Product p;
    p.w = dw;
    p.type = c.t;
    p.w_rows = c.w_rows;
    p.w_cols = c.w_cols;
    p.expert_bytes = mb;
    p.n = c.n;
    p.xq = dxq;
    p.bounds = db;
    p.ids = dids;
    p.total_rows = R;
    p.max_rows = max_rows;
    p.dst = dout;
    p.ld_dst = c.w_rows;
    const size_t on = (size_t) R * c.w_rows;
    std::vector<float> ref1(on), outv(on);
    mmq::g906::set_variant(1, 0, 0);
    CK(hipMemset(dout, 0, on * 4));
    ctx.run(p, nullptr);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(ref1.data(), dout, on * 4, hipMemcpyDeviceToHost));
    int bad = 0;
    if (check) {
        for (const Var& v : g_vars) {
            mmq::g906::set_variant(v.v, v.nc, v.cg);
            CK(hipMemset(dout, 0, on * 4));
            ctx.run(p, nullptr);
            CK(hipDeviceSynchronize());
            CK(hipMemcpy(outv.data(), dout, on * 4, hipMemcpyDeviceToHost));
            size_t diff = 0;
            double md = 0, se = 0, sr = 0;
            for (size_t i = 0; i < on; ++i) {
                if (std::memcmp(&outv[i], &ref1[i], 4)) {
                    ++diff;
                    md = std::max(md, (double) std::fabs(outv[i] - ref1[i]));
                }
                se += ((double) outv[i] - ref1[i]) * ((double) outv[i] - ref1[i]);
                sr += (double) ref1[i] * ref1[i];
            }
            // v2 keeps v1's integer and float operations in the same order: bit-identical
            const double rr = std::sqrt(se / std::max(sr, 1e-30));
            const bool f = diff != 0;
            if (f) bad = 1;
            std::printf("  %-12s vs v1: %zu of %zu outputs differ (max abs %.3g, rel RMS %.2g)%s\n", v.name, diff, on, md, rr,
                        f ? "  FAIL" : "");
        }
    }
    mmq::g906::set_variant(g_vars.empty() ? 1 : g_vars[0].v, g_vars.empty() ? 0 : g_vars[0].nc, g_vars.empty() ? 0 : g_vars[0].cg);
    CK(hipMemset(dout, 0, on * 4));
    ctx.run(p, nullptr);
    CK(hipDeviceSynchronize());
    if (check) {
        std::vector<float> out((size_t) R * c.w_rows);
        CK(hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost));
        const auto* tr = ggml_get_type_traits(c.t);
        std::vector<float> wf(c.w_cols);
        double se = 0, sr = 0, worst = 0;
        for (int e = 0; e < c.n; ++e) {
            for (int64_t r = 0; r < c.w_rows; ++r) {
                tr->to_float(w.data() + (size_t) e * mb + r * ggml_row_size(c.t, c.w_cols), wf.data(), c.w_cols);
                for (int a = bounds[e]; a < bounds[e + 1]; ++a) {
                    double ref = 0;
                    for (int64_t k = 0; k < c.w_cols; ++k) ref += (double) wf[k] * x[(size_t) a * c.w_cols + k];
                    const double g = out[(size_t) a * c.w_rows + r];
                    se += (g - ref) * (g - ref);
                    sr += ref * ref;
                    worst = std::max(worst, std::fabs(g - ref));
                }
            }
        }
        const double rel = std::sqrt(se / std::max(sr, 1e-30));
        bad |= !(rel < 2e-2);
        std::printf("%-8s %5lld x %5lld, %d experts, %lld rows: rel RMS %.3g, max abs %.3g  %s\n", ggml_type_name(c.t),
                    (long long) c.w_rows, (long long) c.w_cols, c.n, (long long) R, rel, worst, bad ? "FAIL" : "ok");
    }
    if (reps > 0) {
      std::vector<Var> bv = {{1, 0, 0, "v1"}};
      bv.insert(bv.end(), g_vars.begin(), g_vars.end());
      if (!g_vars.empty()) bv.push_back({1, 0, 0, "v1again"});   // order-bias control
      for (const Var& v : bv) {
        mmq::g906::set_variant(v.v, v.nc, v.cg);
        ctx.run(p, nullptr);
        hipEvent_t a, b;
        CK(hipEventCreate(&a));
        CK(hipEventCreate(&b));
        CK(hipEventRecord(a, nullptr));
        for (int i = 0; i < reps; ++i) ctx.run(p, nullptr);
        CK(hipEventRecord(b, nullptr));
        CK(hipEventSynchronize(b));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, a, b));
        ms /= reps;
        const double gb = (double) w.size() / 1e9 / (ms / 1e3);
        std::printf("bench %-8s %5lld x %5lld, %d experts x ~%lld rows (%lld) %-10s: %.2f ms  (%.0f GB/s weights, %.1f TOPS)\n",
                    ggml_type_name(c.t), (long long) c.w_rows, (long long) c.w_cols, c.n, (long long) (R / c.n),
                    (long long) R, v.name, ms, gb, 2.0 * R * c.w_rows * c.w_cols / (ms / 1e3) / 1e12);
        CK(hipEventDestroy(a));
        CK(hipEventDestroy(b));
      }
    }
    hipFree(dw); hipFree(dx); hipFree(dxq); hipFree(dout); hipFree(db); hipFree(dids);
    return bad;
}

int main(int argc, char** argv) {
    // mmq_g906_test [--bench | --bench-only] [--types iq1_s,q8_0,...] [--vars all]
    int ds = 0;
    bool bench = false, check = true, p3 = false, mid = false;
    std::string types;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench")) bench = true;
        else if (!std::strcmp(argv[i], "--bench-only")) bench = true, check = false;
        else if (!std::strcmp(argv[i], "--p3")) p3 = true;
        else if (!std::strcmp(argv[i], "--mid")) mid = true;
        else if (!std::strcmp(argv[i], "--ds") && i + 1 < argc) ds = std::atoi(argv[++i]), bench = true, check = false;
        else if (!std::strcmp(argv[i], "--types") && i + 1 < argc) types = argv[++i];
        else if (!std::strcmp(argv[i], "--vars") && i + 1 < argc) {
            ++i;
            const std::vector<Var> all = {{2, 0, 0, "v2"}, {2, 32, 2, "v2_32x2"}, {2, 32, 4, "v2_32x4"}, {2, 64, 2, "v2_64x2"},
                                          {2, 64, 4, "v2_64x4"}, {2, 64, 12, "v2_64x2pl"}, {2, 32, 12, "v2_32x2pl"},
                                          {2, 64, 112, "v2_64x2pl_o0"}, {2, 32, 112, "v2_32x2pl_o0"}, {2, 64, 212, "v2_64x2pl_o1"},
                                          {2, 32, 212, "v2_32x2pl_o1"}};
            if (!std::strcmp(argv[i], "all")) g_vars = all;
            else {
                g_vars.clear();
                for (const Var& v : all)
                    if (("," + std::string(argv[i]) + ",").find("," + std::string(v.name) + ",") != std::string::npos) g_vars.push_back(v);
            }
        }
    }
    auto want = [&](ggml_type t) { return types.empty() || (("," + types + ",").find("," + std::string(ggml_type_name(t)) + ",") != std::string::npos); };
    std::mt19937 rng(7);
    int bad = 0;
    std::vector<int> small = {3, 17, 0, 40, 1, 16, 33, 9};
    if (check)
        for (ggml_type t : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_Q4_K,
                            GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
            if (!want(t)) continue;
            bad |= run_case({t, 200, 2304, 8, small}, true, 0, rng);
            bad |= run_case({t, 96, 5120, 3, {5, 64, 21}}, true, 0, rng);
            bad |= run_case({t, 320, 1024, 4, {130, 65, 2, 97}}, true, 0, rng);
        }
    if (ds > 0) {   // r4: DeepSeek-V4.1 dense prompt products at ds rows (Ruby comparison)
        const int R = ds;
        // round 4: the Q6_K int8 copy (v2 default schedule at >= 256 rows) must equal v1 bit for bit (and the CPU ref)
        int qbad = run_case({GGML_TYPE_Q6_K, 512, 1280, 1, {300}}, true, 0, rng);
        qbad |= run_case({GGML_TYPE_Q6_K, 256, 512, 3, {260, 300, 280}}, true, 0, rng);
        std::printf("q6 int8 check: %s\n", qbad ? "FAIL" : "ok");
        for (ggml_type t : {GGML_TYPE_Q6_K}) {
            run_case({t, 512, 5120, 1, {R}}, false, 5, rng);      // attn_kv
            run_case({t, 1280, 5120, 1, {R}}, false, 5, rng);     // attn_q_a
            run_case({t, 32768, 1280, 1, {R}}, false, 5, rng);    // attn_q_b
            run_case({t, 5120, 8192, 1, {R}}, false, 5, rng);     // attn_output_b
            run_case({t, 2304, 5120, 1, {R}}, false, 5, rng);     // shexp gate / up
            run_case({t, 5120, 2304, 1, {R}}, false, 5, rng);     // shexp down
            run_case({t, 1024, 4096, 8, {R, R, R, R, R, R, R, R}}, false, 5, rng);   // attn_output_a (8 groups)
        }
        run_case({GGML_TYPE_Q8_0, 2304, 5120, 1, {R}}, false, 5, rng);
        run_case({GGML_TYPE_Q8_0, 5120, 2304, 1, {R}}, false, 5, rng);
        std::printf("PASSED\n");
        return 0;
    }
    if (bench && mid) {   // ~2K-token prompt: ~28 rows an expert
        std::vector<int> moe(384);
        for (int e = 0; e < 384; ++e) moe[e] = 15 + (e * 37) % 27;   // 15..41
        if (want(GGML_TYPE_IQ1_S)) run_case({GGML_TYPE_IQ1_S, 2304, 5120, 384, moe}, false, 3, rng);
        if (want(GGML_TYPE_IQ2_XXS)) run_case({GGML_TYPE_IQ2_XXS, 5120, 2304, 384, moe}, false, 3, rng);
        for (int e = 0; e < 384; ++e) moe[e] = 8 + (e * 37) % 25;    // 8..32, ~20
        if (want(GGML_TYPE_IQ1_S)) run_case({GGML_TYPE_IQ1_S, 2304, 5120, 384, moe}, false, 3, rng);
        if (want(GGML_TYPE_IQ2_XXS)) run_case({GGML_TYPE_IQ2_XXS, 5120, 2304, 384, moe}, false, 3, rng);
    }
    if (bench && p3) {   // the 845-token prompt's shapes: ~13 rows an expert (6 of 384), dense products at 845 rows
        std::vector<int> moe(384);
        for (int e = 0; e < 384; ++e) moe[e] = 1 + (e * 37) % 25;   // 1..25, ~13 a expert (5.0K rows)
        if (want(GGML_TYPE_IQ1_S)) run_case({GGML_TYPE_IQ1_S, 2304, 5120, 384, moe}, false, 3, rng);
        if (want(GGML_TYPE_IQ1_S)) run_case({GGML_TYPE_IQ1_S, 5120, 2304, 384, moe}, false, 3, rng);
        if (want(GGML_TYPE_IQ2_XXS)) run_case({GGML_TYPE_IQ2_XXS, 5120, 2304, 384, moe}, false, 3, rng);
        if (want(GGML_TYPE_Q6_K)) run_case({GGML_TYPE_Q6_K, 32768, 1280, 1, {845}}, false, 3, rng);   // attn_q_b
        if (want(GGML_TYPE_Q6_K)) run_case({GGML_TYPE_Q6_K, 5120, 8192, 1, {845}}, false, 3, rng);    // attn_output_b
        if (want(GGML_TYPE_Q6_K)) run_case({GGML_TYPE_Q6_K, 2304, 5120, 1, {845}}, false, 3, rng);    // shexp gate / up
        if (want(GGML_TYPE_Q6_K)) run_case({GGML_TYPE_Q6_K, 5120, 2304, 1, {845}}, false, 3, rng);    // shexp down
        if (want(GGML_TYPE_Q5_K)) run_case({GGML_TYPE_Q5_K, 32768, 1280, 1, {845}}, false, 3, rng);
        if (want(GGML_TYPE_Q8_0)) run_case({GGML_TYPE_Q8_0, 2304, 5120, 1, {845}}, false, 3, rng);
    } else if (bench) {
        std::vector<int> moe(384);
        for (int e = 0; e < 384; ++e) moe[e] = 40 + (e * 37) % 33;   // 40..72, ~56 a expert (21.5K rows)
        if (want(GGML_TYPE_IQ1_S)) run_case({GGML_TYPE_IQ1_S, 2304, 5120, 384, moe}, false, 3, rng);
        if (want(GGML_TYPE_IQ2_XXS)) run_case({GGML_TYPE_IQ2_XXS, 2304, 5120, 384, moe}, false, 3, rng);
        if (want(GGML_TYPE_IQ1_S)) run_case({GGML_TYPE_IQ1_S, 5120, 2304, 384, moe}, false, 3, rng);
        if (want(GGML_TYPE_IQ2_XXS)) run_case({GGML_TYPE_IQ2_XXS, 5120, 2304, 384, moe}, false, 3, rng);
        if (want(GGML_TYPE_Q6_K)) run_case({GGML_TYPE_Q6_K, 5120, 5120, 1, {4096}}, false, 3, rng);
        if (want(GGML_TYPE_Q5_K)) run_case({GGML_TYPE_Q5_K, 5120, 5120, 1, {4096}}, false, 3, rng);
        if (want(GGML_TYPE_Q8_0)) run_case({GGML_TYPE_Q8_0, 4608, 5120, 1, {4096}}, false, 3, rng);
    }
    std::printf(bad ? "FAILED\n" : "PASSED\n");
    return bad;
}
