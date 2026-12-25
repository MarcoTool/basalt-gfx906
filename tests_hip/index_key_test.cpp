// tests_hip/index_key_test.cpp (HIP port) - deepseek41 compress() + index keys on gfx906 against a CPU double reference.
// Random x, weights, norms; fp16 cache format; ratio 1 (HCA) and 2 (CSA, with the gate). Checks comp_kv rows (the
// compressor + its RoPE) and comp_ik rows (index_key_kernel: BF16 512->128 product, RMS norm, RoPE at the group start).
#include "basalt/models/deepseek41/attn_index.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); return 2; } } while (0)

static uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
static double bf16_val(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void rope_last(std::vector<double>& v, int dim, double p, const std::vector<float>& freq) {
    for (int i = 0; i < kRopeDim / 2; ++i) {
        const int c = dim - kRopeDim + 2 * i;
        const double a = p * (double) freq[i], s = std::sin(a), co = std::cos(a);
        const double x0 = v[c], x1 = v[c + 1];
        v[c] = x0 * co - x1 * s;
        v[c + 1] = x0 * s + x1 * co;
    }
}
static void rms(std::vector<double>& v, const std::vector<float>& w, double eps) {
    double ss = 0;
    for (double x : v) ss += x * x;
    const double r = 1.0 / std::sqrt(ss / (double) v.size() + eps);
    for (size_t i = 0; i < v.size(); ++i) v[i] = v[i] * r * w[i];
}

static int run(int ratio, int n_tokens, int embd, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    const float eps = 1e-6f;
    std::vector<float> x((size_t) n_tokens * embd), norm_w(kLatent), idx_norm(kIdxDim), freq(kRopeDim / 2);
    std::vector<uint16_t> w_kv((size_t) kLatent * embd), w_gate((size_t) kLatent * embd), w_ik((size_t) kIdxDim * kLatent);
    for (auto& v : x) v = nd(rng);
    for (auto& v : w_kv) v = to_bf16(nd(rng) * 0.05f);
    for (auto& v : w_gate) v = to_bf16(nd(rng) * 0.05f);
    for (auto& v : w_ik) v = to_bf16(nd(rng) * 0.05f);
    for (auto& v : norm_w) v = ud(rng);
    for (auto& v : idx_norm) v = ud(rng);
    for (int i = 0; i < kRopeDim / 2; ++i) freq[i] = (float) std::pow(10000.0, -2.0 * i / kRopeDim);
    std::vector<int32_t> pos(n_tokens);
    for (int t = 0; t < n_tokens; ++t) pos[t] = 100 + t;   // 100 is even: groups (100,101), ...
    const int n_rows = (pos.back() + 1) / ratio + 1;

    float *dx, *dnorm, *didx, *dfreq, *dskv, *dssc;
    uint16_t *dwkv, *dwg, *dwik;
    int32_t* dpos;
    uint8_t *dckv, *dcik;
    void* ws;
    CK(hipMalloc(&dx, x.size() * 4));
    CK(hipMalloc(&dnorm, kLatent * 4));
    CK(hipMalloc(&didx, kIdxDim * 4));
    CK(hipMalloc(&dfreq, freq.size() * 4));
    CK(hipMalloc(&dskv, 2 * kLatent * 4));
    CK(hipMalloc(&dssc, 2 * kLatent * 4));
    CK(hipMalloc(&dwkv, w_kv.size() * 2));
    CK(hipMalloc(&dwg, w_gate.size() * 2));
    CK(hipMalloc(&dwik, w_ik.size() * 2));
    CK(hipMalloc(&dpos, n_tokens * 4));
    CK(hipMalloc(&dckv, (size_t) n_rows * kLatent * 2));
    CK(hipMalloc(&dcik, (size_t) n_rows * kIdxDim * 2));
    CK(hipMalloc(&ws, 8 << 20));
    CK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dnorm, norm_w.data(), kLatent * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(didx, idx_norm.data(), kIdxDim * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dfreq, freq.data(), freq.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dwkv, w_kv.data(), w_kv.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dwg, w_gate.data(), w_gate.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dwik, w_ik.data(), w_ik.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dpos, pos.data(), n_tokens * 4, hipMemcpyHostToDevice));
    CK(hipMemset(dskv, 0, 2 * kLatent * 4));
    CK(hipMemset(dssc, 0, 2 * kLatent * 4));
    CK(hipMemset(dckv, 0, (size_t) n_rows * kLatent * 2));
    CK(hipMemset(dcik, 0, (size_t) n_rows * kIdxDim * 2));

    CompressArgs a;
    a.ratio = ratio;
    a.rms_eps = eps;
    a.n_embd = embd;
    a.w_kv = dwkv;
    a.w_gate = ratio > 1 ? dwg : nullptr;
    a.norm_w = dnorm;
    a.w_idx_k = dwik;
    a.idx_k_norm_w = didx;
    a.rope_freq = dfreq;
    a.state_kv = dskv;
    a.state_score = dssc;
    a.format = CacheFormat::Fp16;
    a.comp_kv = dckv;
    a.comp_ik = dcik;
    compress(a, dx, dpos, n_tokens, ws, nullptr);
    CK(hipDeviceSynchronize());
    std::vector<__half> ckv((size_t) n_rows * kLatent), cik((size_t) n_rows * kIdxDim);
    CK(hipMemcpy(ckv.data(), dckv, ckv.size() * 2, hipMemcpyDeviceToHost));
    CK(hipMemcpy(cik.data(), dcik, cik.size() * 2, hipMemcpyDeviceToHost));

    // reference
    auto gemv = [&](const std::vector<uint16_t>& w, int t, int out_n, int in_n, const double* in) {
        std::vector<double> y(out_n);
        for (int o = 0; o < out_n; ++o) {
            double s = 0;
            for (int i = 0; i < in_n; ++i) s += bf16_val(w[(size_t) o * in_n + i]) * (in ? in[i] : (double) x[(size_t) t * in_n + i]);
            y[o] = s;
        }
        return y;
    };
    double max_kv = 0, max_ik = 0, ref_kv = 0, ref_ik = 0;
    int checked = 0;
    for (int t = 0; t < n_tokens; ++t) {
        const int p = pos[t];
        if ((p + 1) % ratio) continue;
        std::vector<double> comp(kLatent);
        if (ratio == 1) {
            comp = gemv(w_kv, t, kLatent, embd, nullptr);
        } else {
            std::vector<double> kv0 = gemv(w_kv, t - 1, kLatent, embd, nullptr), kv1 = gemv(w_kv, t, kLatent, embd, nullptr);
            std::vector<double> s0 = gemv(w_gate, t - 1, kLatent, embd, nullptr), s1 = gemv(w_gate, t, kLatent, embd, nullptr);
            for (int c = 0; c < kLatent; ++c) {
                const double m = std::max(s0[c], s1[c]), e0 = std::exp(s0[c] - m), e1 = std::exp(s1[c] - m);
                comp[c] = (kv0[c] * e0 + kv1[c] * e1) / (e0 + e1);
            }
        }
        rms(comp, norm_w, eps);
        std::vector<double> pre = comp;
        const double p0 = (double) (p + 1 - ratio);
        rope_last(comp, kLatent, p0, freq);
        std::vector<double> ik = gemv(w_ik, 0, kIdxDim, kLatent, pre.data());
        rms(ik, idx_norm, eps);
        rope_last(ik, kIdxDim, p0, freq);
        const int row = p / ratio;
        for (int c = 0; c < kLatent; ++c) {
            max_kv = std::max(max_kv, std::fabs((double) __half2float(ckv[(size_t) row * kLatent + c]) - comp[c]));
            ref_kv = std::max(ref_kv, std::fabs(comp[c]));
        }
        for (int c = 0; c < kIdxDim; ++c) {
            max_ik = std::max(max_ik, std::fabs((double) __half2float(cik[(size_t) row * kIdxDim + c]) - ik[c]));
            ref_ik = std::max(ref_ik, std::fabs(ik[c]));
        }
        ++checked;
    }
    // fp16 storage: relative error ~ 2^-11 of the largest value, plus fp32 accumulation
    const bool ok = checked > 0 && max_kv <= 2e-3 * ref_kv && max_ik <= 2e-3 * ref_ik;
    std::printf("ratio %d tokens %d rows %d: comp_kv max|err| %.3g (max|ref| %.3g), comp_ik max|err| %.3g (max|ref| %.3g) %s\n",
                ratio, n_tokens, checked, max_kv, ref_kv, max_ik, ref_ik, ok ? "OK" : "FAIL");
    hipFree(dx); hipFree(dnorm); hipFree(didx); hipFree(dfreq); hipFree(dskv); hipFree(dssc); hipFree(dwkv); hipFree(dwg);
    hipFree(dwik); hipFree(dpos); hipFree(dckv); hipFree(dcik); hipFree(ws);
    return ok ? 0 : 1;
}

int main() {
    std::mt19937 rng(1234);
    int bad = 0;
    bad |= run(1, 8, 5120, rng);
    bad |= run(2, 8, 5120, rng);
    bad |= run(1, 3, 5120, rng);
    std::printf(bad ? "FAILED\n" : "PASSED\n");
    return bad;
}
