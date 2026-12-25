// win_exp_test [d_type] : verify-window shape of the grouped routed-expert call (native_expert_grouped_clamped) on
// DeepSeek-V4.1-Flash experts (n_embd 5120, n_ff 2304, IQ1_S gate/up, IQ1_S or IQ2_XXS down), random IQ blocks.
// 1. parity: a window of T tokens x 6 experts as ONE call (groups of several entries, the verify path) against T
//    one-token calls (the decode path): bitwise equal rows expected with the g9 window kernel (BASALT_G906_EXPW=1),
//    rel RMS printed either way.
// 2. bench: us per window call for T = 1, 2, 3, 4, 6, 8 with cold weights (a different expert set every call).
#include <hip/hip_runtime.h>
#include "basalt/kernels/iq_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace basalt::kernels;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

constexpr int K = 6, TMAX = 8, NMAX = K * TMAX;
struct Plan {   // one call: groups (expert pointer, entry range), entries (output row, token)
    unsigned long long ptr[NMAX];
    int32_t start[NMAX + 1];
    int32_t ng;
    int32_t ng1 = 0, ng2 = 0;   // round 9 split: one-entry groups first, then the rest (WIN_SPLIT=1)
    int32_t dst[NMAX];
    int32_t tok[NMAX];
    int n_entries;
};

// T tokens, each routed to K distinct experts drawn from `pool_ids` (overlap between tokens as in a window)
Plan window_plan(std::mt19937& rng, int T, const std::vector<int>& pool_ids, uint8_t* pool, uint64_t stride) {
    std::vector<int> ids((size_t) T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick;
        while ((int) pick.size() < K) {
            const int e = pool_ids[rng() % pool_ids.size()];
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        for (int k = 0; k < K; ++k) ids[(size_t) t * K + k] = pick[(size_t) k];
    }
    std::vector<int> uniq;
    for (int r = 0; r < T * K; ++r)
        if (std::find(uniq.begin(), uniq.end(), ids[(size_t) r]) == uniq.end()) uniq.push_back(ids[(size_t) r]);
    Plan p;
    std::memset(&p, 0, sizeof(p));
    int ne = 0;
    for (size_t u = 0; u < uniq.size(); ++u) {
        p.ptr[u] = (unsigned long long) (pool + stride * (size_t) uniq[u]);
        p.start[u] = ne;
        for (int r = 0; r < T * K; ++r)
            if (ids[(size_t) r] == uniq[u]) { p.dst[ne] = r; p.tok[ne] = r / K; ++ne; }
    }
    p.start[uniq.size()] = ne;
    p.ng = (int) uniq.size();
    p.n_entries = ne;
    return p;
}

// round 9 (WIN_SPLIT=1): the same window with its one-entry groups first, for native_expert_grouped_clamped_split
Plan split_plan(const Plan& w) {
    Plan p;
    std::memset(&p, 0, sizeof(p));
    int ng = 0, ne = 0;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) p.ng1 = ng;
        for (int g = 0; g < w.ng; ++g) {
            const int cnt = w.start[g + 1] - w.start[g];
            if ((pass == 0) != (cnt == 1)) continue;
            p.ptr[ng] = w.ptr[g];
            p.start[ng] = ne;
            for (int e = w.start[g]; e < w.start[g + 1]; ++e) { p.dst[ne] = w.dst[e]; p.tok[ne] = w.tok[e]; ++ne; }
            ++ng;
        }
    }
    p.start[ng] = ne;
    p.ng = ng;
    p.ng2 = ng - p.ng1;
    p.n_entries = ne;
    return p;
}

// round 9 (WIN_SPLIT=3): groups of at most 2 entries become one-entry groups (first), larger groups stay (after)
Plan hybrid_plan(const Plan& w) {
    Plan p;
    std::memset(&p, 0, sizeof(p));
    int ng = 0, ne = 0;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) p.ng1 = ng;
        for (int g = 0; g < w.ng; ++g) {
            const int cnt = w.start[g + 1] - w.start[g];
            if ((pass == 0) != (cnt <= 2)) continue;
            if (pass == 0) {
                for (int e = w.start[g]; e < w.start[g + 1]; ++e) { p.ptr[ng] = w.ptr[g]; p.start[ng] = ne; p.dst[ne] = w.dst[e]; p.tok[ne] = w.tok[e]; ++ne; ++ng; }
                continue;
            }
            p.ptr[ng] = w.ptr[g];
            p.start[ng] = ne;
            for (int e = w.start[g]; e < w.start[g + 1]; ++e) { p.dst[ne] = w.dst[e]; p.tok[ne] = w.tok[e]; ++ne; }
            ++ng;
        }
    }
    p.start[ng] = ne;
    p.ng = ng;
    p.ng2 = ng - p.ng1;
    p.n_entries = ne;
    return p;
}

// round 9 (WIN_SPLIT=2): every entry its own group
Plan expand_plan(const Plan& w) {
    Plan p;
    std::memset(&p, 0, sizeof(p));
    int ng = 0;
    for (int g = 0; g < w.ng; ++g)
        for (int e = w.start[g]; e < w.start[g + 1]; ++e) { p.ptr[ng] = w.ptr[g]; p.start[ng] = ng; p.dst[ng] = w.dst[e]; p.tok[ng] = w.tok[e]; ++ng; }
    p.start[ng] = ng;
    p.ng = ng;
    p.n_entries = ng;
    return p;
}

// token t's row of a window plan as a one-token call: its K experts, one entry each, the same output rows
Plan token_plan(const Plan& w, int t) {
    Plan p;
    std::memset(&p, 0, sizeof(p));
    int ng = 0;
    for (int g = 0; g < w.ng; ++g)
        for (int e = w.start[g]; e < w.start[g + 1]; ++e)
            if (w.tok[e] == t) { p.ptr[ng] = w.ptr[g]; p.start[ng] = ng; p.dst[ng] = w.dst[e]; p.tok[ng] = t; ++ng; }
    p.start[ng] = ng;
    p.ng = ng;
    p.n_entries = ng;
    return p;
}

int main(int argc, char** argv) {
    const int dt = argc > 1 ? atoi(argv[1]) : 19;
    const int64_t n_embd = 5120, n_ff = 2304;
    const float limit = 10.0f;
    NativeExpertLayout L = native_expert_layout(19, dt, n_embd, n_ff, limit);
    const uint64_t stride = native_expert_stride(19, L.bytes);
    const int E = 128;   // 128 x 6.9 MB: far beyond the 4 MB L2
    uint8_t* pool = nullptr;
    CK(hipMalloc(&pool, stride * E));
    {
        std::mt19937 rng(7);
        std::vector<uint8_t> h(stride);
        for (int e = 0; e < E; ++e) {
            for (auto& b : h) b = (uint8_t) rng();
            for (size_t i = 0; i + 1 < h.size(); i += 2) if ((h[i + 1] & 0x7c) == 0x7c) h[i + 1] &= 0x3b;   // finite fp16 scales
            CK(hipMemcpy(pool + stride * e, h.data(), stride, hipMemcpyHostToDevice));
        }
    }
    // activations: TMAX tokens of q8_1 blocks (fp16 scale, fp16 sum, 32 int8)
    const int nb = (int) (n_embd / 32);
    std::vector<uint8_t> xh((size_t) TMAX * nb * 36, 0);
    {
        std::mt19937 rng(11);
        for (int t = 0; t < TMAX; ++t)
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = &xh[((size_t) t * nb + b) * 36];
                const uint16_t d = (uint16_t) (0x2000 + rng() % 0x800);
                std::memcpy(blk, &d, 2);
                int sum = 0;
                for (int i = 0; i < 32; ++i) { const int v = (int) (rng() % 255) - 127; blk[4 + i] = (uint8_t) (int8_t) v; sum += v; }
                (void) sum;
            }
    }
    void* x = nullptr;
    CK(hipMalloc(&x, xh.size()));
    CK(hipMemcpy(x, xh.data(), xh.size(), hipMemcpyHostToDevice));
    void* scr = nullptr;
    CK(hipMalloc(&scr, native_expert_scratch_bytes(L, NMAX) + 4096));
    float *oa = nullptr, *ob = nullptr;
    CK(hipMalloc(&oa, sizeof(float) * n_embd * NMAX));
    CK(hipMalloc(&ob, sizeof(float) * n_embd * NMAX));
    const int PLANS = 32;
    Plan* dplan = nullptr;
    CK(hipMalloc(&dplan, sizeof(Plan) * PLANS * (TMAX + 1)));
    hipStream_t s;
    CK(hipStreamCreate(&s));
    const bool split = std::getenv("WIN_SPLIT") && std::getenv("WIN_SPLIT")[0] == '1';
    const bool expand = std::getenv("WIN_SPLIT") && std::getenv("WIN_SPLIT")[0] == '2';
    const bool hybrid = std::getenv("WIN_SPLIT") && std::getenv("WIN_SPLIT")[0] == '3';
    const auto call = [&](const Plan* dp, const Plan& hp, float* out) {
        if ((split || hybrid) && hp.ng1 > 0 && hp.ng2 > 0 && hp.n_entries > hp.ng)
            native_expert_grouped_clamped_split(L, limit, dp->ptr, dp->start, &dp->ng, dp->dst, dp->tok, hp.ng, hp.n_entries,
                                                hp.ng1, x, scr, out, s);
        else
            native_expert_grouped_clamped(L, limit, dp->ptr, dp->start, &dp->ng, dp->dst, dp->tok, hp.ng, hp.n_entries, x, scr, out, s);
    };
    std::mt19937 rng(3);
    std::vector<int> all(E);
    for (int e = 0; e < E; ++e) all[(size_t) e] = e;
    int fails = 0;
    // 1. parity: windows drawn from 12 experts (heavy sharing: groups of up to T entries) and from all 128
    for (int pool_n : {12, 128})
        for (int T : {2, 3, 6, 8}) {
            std::vector<int> ids(all.begin(), all.begin() + pool_n);
            const Plan w0 = window_plan(rng, T, ids, pool, stride);
            const Plan w = split ? split_plan(w0) : expand ? expand_plan(w0) : hybrid ? hybrid_plan(w0) : w0;
            int most = 0;
            for (int g = 0; g < w.ng; ++g) most = std::max(most, w.start[g + 1] - w.start[g]);
            CK(hipMemcpy(dplan, &w, sizeof(Plan), hipMemcpyHostToDevice));
            CK(hipMemset(oa, 0, sizeof(float) * n_embd * NMAX));
            CK(hipMemset(ob, 0, sizeof(float) * n_embd * NMAX));
            call(dplan, w, oa);
            CK(hipStreamSynchronize(s));
            for (int t = 0; t < T; ++t) {
                const Plan p = token_plan(w, t);
                CK(hipMemcpy(dplan + 1 + t, &p, sizeof(Plan), hipMemcpyHostToDevice));
                call(dplan + 1 + t, p, ob);
                CK(hipStreamSynchronize(s));
            }
            std::vector<float> a((size_t) n_embd * T * K), b(a.size());
            CK(hipMemcpy(a.data(), oa, a.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(b.data(), ob, b.size() * 4, hipMemcpyDeviceToHost));
            size_t differ = 0;
            double se = 0, sr = 0;
            bool finite = true;
            for (size_t i = 0; i < a.size(); ++i) {
                differ += std::memcmp(&a[i], &b[i], 4) != 0;
                se += (double) (a[i] - b[i]) * (a[i] - b[i]);
                sr += (double) b[i] * b[i];
                finite = finite && std::isfinite(a[i]) && std::isfinite(b[i]);
            }
            const double rel = std::sqrt(se / std::max(sr, 1e-30));
            const bool ok = finite && sr > 0 && rel < 1e-5;
            fails += !ok;
            std::printf("parity d=%d T=%d pool %3d: %2d groups, %2d entries (most %d a group): rows differing %zu of %zu, rel RMS %.2e  %s\n",
                        dt, T, pool_n, w.ng, w.n_entries, most, differ, a.size(), rel, ok ? (differ ? "ok (not bitwise)" : "bitwise") : "FAIL");
        }
    // 2. bench: windows drawn from 48 experts of the pool (decode-like sharing), a different expert set every call
    hipEvent_t ea, eb;
    hipEventCreate(&ea);
    hipEventCreate(&eb);
    std::printf("%3s %8s %8s %10s %10s %10s\n", "T", "groups", "entries", "us/call", "us/group", "GB/s");
    for (int T : {1, 2, 3, 4, 6, 8}) {
        std::vector<Plan> hp(PLANS);
        double groups = 0;
        for (int p = 0; p < PLANS; ++p) {
            std::vector<int> ids(48);
            const int pool_n = std::getenv("WIN_POOL") ? std::atoi(std::getenv("WIN_POOL")) : 48;
            ids.resize((size_t) pool_n);
            for (int i = 0; i < pool_n; ++i) ids[(size_t) i] = (p * 37 + i * 5) % E;
            hp[(size_t) p] = T == 1 ? token_plan(window_plan(rng, 1, ids, pool, stride), 0) : window_plan(rng, T, ids, pool, stride);
            if (split && T > 1) hp[(size_t) p] = split_plan(hp[(size_t) p]);
            if (expand && T > 1) hp[(size_t) p] = expand_plan(hp[(size_t) p]);
            if (hybrid && T > 1) hp[(size_t) p] = hybrid_plan(hp[(size_t) p]);
            groups += hp[(size_t) p].ng;
        }
        groups /= PLANS;
        Plan* dp = dplan + (size_t) PLANS;   // past the parity plans
        CK(hipMemcpy(dplan, hp.data(), sizeof(Plan) * PLANS, hipMemcpyHostToDevice));
        dp = dplan;
        for (int p = 0; p < PLANS; ++p) call(dp + p, hp[(size_t) p], oa);
        CK(hipStreamSynchronize(s));
        const int iters = 320;
        hipEventRecord(ea, s);
        for (int i = 0; i < iters; ++i) call(dp + i % PLANS, hp[(size_t) (i % PLANS)], oa);
        hipEventRecord(eb, s);
        CK(hipEventSynchronize(eb));
        float ms = 0;
        hipEventElapsedTime(&ms, ea, eb);
        const double us = ms * 1e3 / iters;
        double ent = 0;
        for (auto& q : hp) ent += q.n_entries;
        std::printf("%3d %8.1f %8.1f %10.1f %10.1f %10.1f\n", T, groups, ent / PLANS, us, us / groups,
                    (double) L.bytes * groups / (us * 1e-6) / 1e9);
    }
    std::printf(fails ? "FAILED\n" : "PASSED\n");
    return fails ? 1 : 0;
}
