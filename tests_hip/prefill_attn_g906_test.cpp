// tests_hip/prefill_attn_g906_test.cpp (HIP port) - the gfx906 prompt attention (sparse_mqa_g906) against the portable
// split-K path (sparse_mqa_tc_portable, fp32) and a CPU double reference, then both timed at the prompt geometry.
//   ds41_prefill_attn_g906_test check        correctness (F16 and Fp8/Fp4 rows; window-only, ratio 2, ratio 1)
//   ds41_prefill_attn_g906_test bench [L..]  attention time per layer for prompts of L tokens (default 845 4096),
//                                            1024-token sub-chunks as attn_batch.cpp runs them
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/prefill_attn.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::deepseek41;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

namespace {

constexpr int kStage = 1024 + kWindow;   // attn_batch.cpp kStageSlots
constexpr int kSub = 1024;
constexpr int kD = kAttnHeadDim;

template <class T> struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t c) : n(c) { CK(hipMalloc(&p, std::max<size_t>(c, 1) * sizeof(T))); }
    ~Dev() { hipFree(p); }
    void up(const T* h, size_t c) { CK(hipMemcpy(p, h, c * sizeof(T), hipMemcpyHostToDevice)); }
    void down(T* h, size_t c) const { CK(hipMemcpy(h, p, c * sizeof(T), hipMemcpyDeviceToHost)); }
};

float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
uint16_t f2h(float f) { return __half_as_ushort(__float2half(f)); }

// E4M3 (OCP) and E2M1 decoders for the CPU reference of the packed rows
double e4m3(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    double v = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
    return s ? -v : v;
}
double e2m1(uint8_t c) {
    static const double t[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return (c & 8) ? -t[c & 7] : t[c & 7];
}

struct Data {
    std::vector<float> q;           // [kSub][64][512]
    std::vector<uint16_t> win16;    // [kStage][512]
    std::vector<uint8_t> win8;      // [kStage][kWinRowBytes]
    std::vector<uint16_t> comp16;   // [n_comp][512]
    std::vector<uint8_t> comp4;     // [n_comp][kCompRowBytes]
    std::vector<float> sinks;
    int n_comp = 0;
};

Data make_data(int n_comp, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    Data d;
    d.n_comp = n_comp;
    d.q.resize((size_t) kSub * kAttnHeads * kD);
    for (auto& v : d.q) v = 3.f * nd(rng);   // scores ~N(0, 3^2): a peaked softmax
    d.win16.resize((size_t) kStage * kD);
    for (auto& v : d.win16) v = f2h(nd(rng));
    d.comp16.resize((size_t) n_comp * kD);
    for (auto& v : d.comp16) v = f2h(nd(rng));
    // packed rows with values of O(1) like the caches' (normed latents): E4M3 exponents 11..15 under a 2^-7 scale,
    // E2M1 codes under E4M3 scales 0.25..0.5 (random codes over the whole E4M3 range give scores in the hundreds, where
    // the fp16 rounding of the queries alone moves the softmax by percents)
    std::uniform_int_distribution<int> byte(0, 255), wexp(11, 15), wsc(119, 121), csc(0x28, 0x30);
    d.win8.resize((size_t) kStage * kWinRowBytes);
    for (int r = 0; r < kStage; ++r) {
        uint8_t* row = &d.win8[(size_t) r * kWinRowBytes];
        for (int i = 0; i < kD; ++i) {
            int b;
            do b = (byte(rng) & 0x87) | (wexp(rng) << 3); while ((b & 0x7f) == 0x7f);
            row[i] = (uint8_t) b;
        }
        for (int i = 0; i < kD / 32; ++i) row[kD + i] = (uint8_t) wsc(rng);
    }
    d.comp4.resize((size_t) n_comp * kCompRowBytes);
    for (int r = 0; r < n_comp; ++r) {
        uint8_t* row = &d.comp4[(size_t) r * kCompRowBytes];
        for (int i = 0; i < kD / 2; ++i) row[i] = (uint8_t) byte(rng);
        for (int i = 0; i < kD / 16; ++i) row[kD / 2 + i] = (uint8_t) csc(rng);
    }
    d.sinks.resize(kAttnHeads);
    for (auto& v : d.sinks) v = 2.f * nd(rng);
    return d;
}

// One sub-chunk's per-token arrays (attn_batch.cpp upload_positions + an indexer-like selection).
struct Chunk {
    int T = 0, ratio = 0;
    std::vector<int32_t> pos, start, n, lim, sel;
};
Chunk make_chunk(int pos0, int T, int ratio, int n_comp, std::mt19937& rng) {
    Chunk c;
    c.T = T;
    c.ratio = ratio;
    c.pos.resize(T), c.start.resize(T), c.n.resize(T), c.lim.resize(T);
    for (int t = 0; t < T; ++t) {
        const int p = pos0 + t;
        c.pos[t] = p;
        c.start[t] = std::max(0, p - (kWindow - 1));
        c.n[t] = p - c.start[t] + 1;
        c.lim[t] = ratio == 2 ? (p + 1) / 2 : p + 1;
    }
    if (!ratio) return c;
    c.sel.resize((size_t) T * kTopK);
    std::vector<int32_t> ids;
    for (int t = 0; t < T; ++t) {
        const int vis = std::min(c.lim[t], n_comp);
        int32_t* s = &c.sel[(size_t) t * kTopK];
        ids.resize(vis);
        std::iota(ids.begin(), ids.end(), 0);
        if (vis > kTopK) {   // a random top-k of the visible rows
            for (int i = 0; i < kTopK; ++i) std::swap(ids[i], ids[i + rng() % (vis - i)]);
            ids.resize(kTopK);
        }
        int k = 0;
        for (int v : ids) s[k++] = v;
        for (; k < kTopK; ++k) s[k] = (rng() & 1) ? -1 : std::min(n_comp - 1, vis + (int) (rng() % 64));   // masked picks
        std::shuffle(s, s + kTopK, rng);
    }
    return c;
}

struct DevCase {
    Dev<int32_t> pos, start, n, lim, sel;
    DevCase(const Chunk& c) : pos(c.T), start(c.T), n(c.T), lim(c.T), sel(std::max<size_t>(c.sel.size(), 1)) {
        pos.up(c.pos.data(), c.T);
        start.up(c.start.data(), c.T);
        n.up(c.n.data(), c.T);
        lim.up(c.lim.data(), c.T);
        if (!c.sel.empty()) sel.up(c.sel.data(), c.sel.size());
    }
};

MqaArgs args_for(const Chunk& c, const DevCase& dc, bool packed, const float* q, const void* win, const void* comp,
                 const float* sinks, float* out) {
    MqaArgs a;
    a.n_tokens = c.T;
    a.q = q;
    a.win = win;
    a.win_type = packed ? LatentType::Fp8 : LatentType::F16;
    a.win_cap = kStage;
    a.win_start = dc.start.p;
    a.win_n = dc.n.p;
    if (c.ratio) {
        a.comp = comp;
        a.comp_type = packed ? LatentType::Fp4 : LatentType::F16;
        a.sel = dc.sel.p;
        a.n_sel = kTopK;
        a.comp_limit = dc.lim.p;
    }
    a.sinks = sinks;
    a.pos = dc.pos.p;
    a.rope = c.ratio ? rope_table_compressed() : rope_table_window();
    a.out = out;
    return a;
}

// CPU double reference of token t, all heads -> ref[64][512]
void cpu_ref(const Data& d, const Chunk& c, bool packed, int t, std::vector<double>& ref) {
    const RopeTable rope = c.ratio ? rope_table_compressed() : rope_table_window();
    auto win_row = [&](int slot, std::vector<double>& k) {
        if (!packed) {
            for (int i = 0; i < kD; ++i) k[i] = h2f(d.win16[(size_t) slot * kD + i]);
        } else {
            const uint8_t* row = &d.win8[(size_t) slot * kWinRowBytes];
            for (int i = 0; i < kD; ++i) k[i] = e4m3(row[i]) * std::ldexp(1.0, (int) row[kD + i / 32] - 127);
        }
    };
    auto comp_row = [&](int id, std::vector<double>& k) {
        if (!packed) {
            for (int i = 0; i < kD; ++i) k[i] = h2f(d.comp16[(size_t) id * kD + i]);
        } else {
            const uint8_t* row = &d.comp4[(size_t) id * kCompRowBytes];
            for (int i = 0; i < kD; ++i) k[i] = e2m1((row[i / 2] >> (4 * (i & 1))) & 15) * e4m3(row[kD / 2 + i / 16]);
        }
    };
    std::vector<std::vector<double>> keys;
    std::vector<double> k(kD);
    for (int j = 0; j < c.n[t]; ++j) {
        win_row((c.start[t] + j) % kStage, k);
        keys.push_back(k);
    }
    if (c.ratio)
        for (int j = 0; j < kTopK; ++j) {
            const int id = c.sel[(size_t) t * kTopK + j];
            if (id >= 0 && id < c.lim[t]) {
                comp_row(id, k);
                keys.push_back(k);
            }
        }
    ref.assign((size_t) kAttnHeads * kD, 0.0);
    const double scale = 1.0 / std::sqrt(512.0);
    for (int h = 0; h < kAttnHeads; ++h) {
        const float* qh = &d.q[((size_t) t * kAttnHeads + h) * kD];
        std::vector<double> s(keys.size());
        double m = d.sinks[h];
        for (size_t j = 0; j < keys.size(); ++j) {
            double x = 0;
            for (int i = 0; i < kD; ++i) x += (double) qh[i] * keys[j][i];
            s[j] = x * (double) 0.044194174f;
            m = std::max(m, s[j]);
        }
        (void) scale;
        double den = std::exp(d.sinks[h] - m);
        double* o = &ref[(size_t) h * kD];
        for (size_t j = 0; j < keys.size(); ++j) {
            const double p = std::exp(s[j] - m);
            den += p;
            for (int i = 0; i < kD; ++i) o[i] += p * keys[j][i];
        }
        for (int i = 0; i < kD; ++i) o[i] /= den;
        for (int i = 0; i < kAttnRopeDim / 2; ++i) {
            const int dd = kAttnNopeDim + 2 * i;
            const double ang = (double) c.pos[t] * (double) rope.step[i];
            const double cs = std::cos(ang) * rope.mscale, sn = std::sin(ang) * rope.mscale;
            const double x0 = o[dd], x1 = o[dd + 1];
            o[dd] = x0 * cs + x1 * sn;
            o[dd + 1] = -x0 * sn + x1 * cs;
        }
    }
}

struct Err {
    double max_abs = 0, max_ref = 0, se = 0, sr = 0;
    void add(double got, double ref) {
        const double e = std::fabs(got - ref);
        max_abs = std::max(max_abs, e);
        max_ref = std::max(max_ref, std::fabs(ref));
        se += e * e;
        sr += ref * ref;
    }
    double rel() const { return max_abs / std::max(max_ref, 1e-30); }
    double rms() const { return std::sqrt(se / std::max(sr, 1e-300)); }
};

template <class F> double time_ms(F&& f, int reps) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    f();   // warm
    CK(hipDeviceSynchronize());
    std::vector<float> ts;
    for (int r = 0; r < reps; ++r) {
        CK(hipEventRecord(e0, nullptr));
        f();
        CK(hipEventRecord(e1, nullptr));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        ts.push_back(ms);
    }
    hipEventDestroy(e0);
    hipEventDestroy(e1);
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

struct Gpu {
    Dev<float> q, sinks, out_old, out_new, ws;
    Dev<uint16_t> win16, comp16;
    Dev<uint8_t> win8, comp4;
    Gpu(const Data& d)
        : q(d.q.size()), sinks(kAttnHeads), out_old((size_t) kSub * kAttnHeads * kD), out_new((size_t) kSub * kAttnHeads * kD),
          ws(sparse_mqa_workspace_floats(kAttnMaxTokens, kTopK) + 64), win16(d.win16.size()), comp16(d.comp16.size()),
          win8(d.win8.size()), comp4(d.comp4.size()) {
        q.up(d.q.data(), d.q.size());
        sinks.up(d.sinks.data(), kAttnHeads);
        win16.up(d.win16.data(), d.win16.size());
        comp16.up(d.comp16.data(), d.comp16.size());
        win8.up(d.win8.data(), d.win8.size());
        comp4.up(d.comp4.data(), d.comp4.size());
    }
    MqaArgs args(const Chunk& c, const DevCase& dc, bool packed, float* out) {
        return args_for(c, dc, packed, q.p, packed ? (const void*) win8.p : (const void*) win16.p,
                        packed ? (const void*) comp4.p : (const void*) comp16.p, sinks.p, out);
    }
};

int check(std::mt19937& rng) {
    const int n_comp = 4096;
    Data d = make_data(n_comp, rng);
    Gpu g(d);
    struct Cfg { int pos0, T, ratio; };
    const Cfg cfgs[] = {{0, 200, 0}, {0, 300, 2}, {0, 700, 1}, {1500, 300, 2}, {3000, 256, 1}, {3500, 37, 1}};
    int bad = 0;
    for (const Cfg& cf : cfgs)
        for (int packed = 0; packed < 2; ++packed) {
            Chunk c = make_chunk(cf.pos0, cf.T, cf.ratio, n_comp, rng);
            DevCase dc(c);
            MqaArgs ao = g.args(c, dc, packed, g.out_old.p), an = g.args(c, dc, packed, g.out_new.p);
            sparse_mqa_tc_portable(ao, g.ws.p, nullptr);
            if (!sparse_mqa_g906(an, nullptr)) {
                std::printf("sparse_mqa_g906 declined\n");
                return 1;
            }
            CK(hipDeviceSynchronize());
            const size_t nel = (size_t) c.T * kAttnHeads * kD;
            std::vector<float> oo(nel), on(nel);
            g.out_old.down(oo.data(), nel);
            g.out_new.down(on.data(), nel);
            Err en;
            for (size_t i = 0; i < nel; ++i) en.add(on[i], oo[i]);
            Err cn, co;
            std::vector<double> ref;
            for (int t : {0, 1, c.T / 3, c.T / 2, c.T - 2, c.T - 1}) {
                cpu_ref(d, c, packed, t, ref);
                for (size_t i = 0; i < ref.size(); ++i) {
                    cn.add(on[(size_t) t * kAttnHeads * kD + i], ref[i]);
                    co.add(oo[(size_t) t * kAttnHeads * kD + i], ref[i]);
                }
            }
            const bool ok = cn.rel() < 1e-2 && en.rel() < 1e-2 && std::isfinite(en.max_abs);
            bad += !ok;
            std::printf("pos0 %4d T %4d ratio %d %s | new vs portable: max %.3e (rel %.3e) rms %.3e | vs CPU: new rel %.3e rms %.3e, portable rel %.3e rms %.3e  %s\n",
                        cf.pos0, cf.T, cf.ratio, packed ? "fp8/fp4" : "f16    ", en.max_abs, en.rel(), en.rms(), cn.rel(), cn.rms(),
                        co.rel(), co.rms(), ok ? "ok" : "FAIL");
        }
    std::printf("%s\n", bad ? "FAILED" : "PASSED");
    return bad ? 1 : 0;
}

int bench(const std::vector<int>& lens, std::mt19937& rng) {
    const int maxL = *std::max_element(lens.begin(), lens.end());
    Data d = make_data(maxL + 64, rng);
    Gpu g(d);
    const int reps = 5;
    for (int packed = 0; packed < 2; ++packed)
        for (int L : lens) {
            double tot_old[3] = {0, 0, 0}, tot_new[3] = {0, 0, 0}, err = 0;
            for (int ratio = 0; ratio < 3; ++ratio)
                for (int p0 = 0; p0 < L; p0 += kSub) {
                    Chunk c = make_chunk(p0, std::min(kSub, L - p0), ratio, d.n_comp, rng);
                    DevCase dc(c);
                    MqaArgs ao = g.args(c, dc, packed, g.out_old.p), an = g.args(c, dc, packed, g.out_new.p);
                    tot_old[ratio] += time_ms([&] { sparse_mqa_tc_portable(ao, g.ws.p, nullptr); }, reps);
                    tot_new[ratio] += time_ms([&] { sparse_mqa_g906(an, nullptr); }, reps);
                    const size_t nel = (size_t) c.T * kAttnHeads * kD;
                    std::vector<float> oo(nel), on(nel);
                    g.out_old.down(oo.data(), nel);
                    g.out_new.down(on.data(), nel);
                    Err e;
                    for (size_t i = 0; i < nel; ++i) e.add(on[i], oo[i]);
                    err = std::max(err, e.rel());
                }
            const char* nm[3] = {"window-only", "ratio 1   ", "ratio 2   "};
            for (int r = 0; r < 3; ++r)
                std::printf("%s L %5d %s: portable %8.2f ms  g906 %7.2f ms  (x%.1f)\n", packed ? "fp8/fp4" : "f16    ", L, nm[r],
                            tot_old[r], tot_new[r], tot_old[r] / tot_new[r]);
            // DeepSeek-V4.1-Flash: layers 0-1 window-only, 2-19 ratio 2, 20-39 ratio 1
            const double mo = 2 * tot_old[0] + 20 * tot_old[1] + 18 * tot_old[2], mn = 2 * tot_new[0] + 20 * tot_new[1] + 18 * tot_new[2];
            std::printf("%s L %5d 40 layers: portable %8.1f ms  g906 %7.1f ms  (x%.1f)  max rel err vs portable %.2e\n",
                        packed ? "fp8/fp4" : "f16    ", L, mo, mn, mo / mn, err);
        }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::mt19937 rng(1234);
    const std::string mode = argc > 1 ? argv[1] : "check";
    if (mode == "check") return check(rng);
    std::vector<int> lens;
    for (int i = 2; i < argc; ++i) lens.push_back(std::atoi(argv[i]));
    if (lens.empty()) lens = {845, 4096};
    return bench(lens, rng);
}
