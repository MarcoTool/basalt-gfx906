#include "warp32.h"
#include "hip/hip_runtime.h"
// HIP port (gfx906): DeepSeek-V4.1 prompt-chunk sparse MQA on v_dot2_f32_f16 (fp16 pairs, fp32 accumulate), without
// matrix cores and within 64 KiB of LDS. One block per (token, 32 heads), 512 threads; the token's key list (window
// slots, then the selected compressed rows that are visible, compacted) is walked in tiles of 16 keys. A tile is staged
// once as fp16 (the packed Fp8 / Fp4 rows decoded on the way in) and serves all 32 heads as both K and V:
//   scores   S[32 heads][16 keys]: a lane owns a 4-head x 4-key tile over 32 of the 512 dims (Q and K from LDS, 8
//            chunks of 4 dims, the next chunk's reads in flight); the 16 lanes of a DPP row that share a tile meet in
//            a reduce-scatter (row_mirror / row_half_mirror / quad_perm), one finished score a lane. A wave owns 4
//            heads, so all 16 keys of its heads end in the wave.
//   softmax  in that wave, a lane a (head, key): a head's keys are a quad in each DPP row (quad_perm, then
//            ds_bpermute across rows); the running max starts at the sink with weight 1, so the sink joins the
//            denominator with no value (as the fused upstream kernel). 3 barriers a tile.
//   values   a lane owns 8 heads x 4 dims; P as fp16 key pairs (broadcast reads) against the two keys' values
//            repacked into pairs (v_perm), so the weighted sum is v_dot2 as well; the next pair's values and the next
//            tile's rows (global) are in flight meanwhile.
// Rounding as upstream's mqa_tc_fused: the scaled queries and the softmax weights in fp16, everything else fp32.
// Output: normalised, inverse RoPE on dims 448..511, fp32 [T][64][512] (sparse_mqa's layout).
#include "basalt/models/deepseek41/prefill_attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "cache_rows.cuh"
#include "mqa_tc_helpers.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {
namespace g906 {

typedef _Float16 hv2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ hv2 h2(uint32_t v) { return __builtin_bit_cast(hv2, v); }
__device__ __forceinline__ uint32_t u32(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }

constexpr int kH = 32;                          // heads a block (two blocks a token)
constexpr int kThreads = 512;                   // 8 waves
constexpr int kNK = 16;                         // keys a tile
constexpr int kLd = kAttnHeadDim + 8;           // halves a staged row (Q and K)
constexpr int kMaxKeys = kAttnWindow + 512;     // window + top-k
static_assert(kH * kNK == kThreads, "softmax: a lane a (head, key)");
static_assert((kH / 4) * (kNK / 4) * 16 == kThreads, "scores: 4x4 tiles, 16 lanes a tile");
static_assert((kH / 8) * (kAttnHeadDim / 4) == kThreads, "values: 8 heads x 4 dims a lane");
static_assert(kNK * (kAttnHeadDim / 16) == kThreads, "staging: 16 dims of one key a lane");

template <int CTRL>
__device__ __forceinline__ float dpp(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xf, 0xf, true));
}
constexpr int kRowMirror = 0x140, kRowHalfMirror = 0x141, kXor2 = 0x4e, kXor1 = 0xb1;

// One step of the reduce-scatter over a DPP row: the partner (CTRL) differs from this lane in the bit that `hi` holds;
// this lane keeps the upper half of its N sums when hi is set and adds the partner's copy of that half.
template <int N, int CTRL>
__device__ __forceinline__ void halve(float* v, bool hi) {
#pragma unroll
    for (int x = 0; x < N / 2; ++x) {
        const float send = hi ? v[x] : v[x + N / 2];
        const float keep = hi ? v[x + N / 2] : v[x];
        v[x] = keep + dpp<CTRL>(send);
    }
}

__device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float step, float mscale) {
    float s, c;
    sincosf(pos * step, &s, &c);
    c *= mscale;
    s = -s * mscale;   // inverse rotation
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

template <bool kPacked>
__global__ void __launch_bounds__(kThreads) mqa_g906_kernel(MqaArgs a) {
    __shared__ __align__(16) uint16_t qh[kH * kLd];          // scaled queries, fp16
    __shared__ __align__(16) uint16_t kt[kNK * kLd];         // the tile's rows, fp16
    __shared__ __align__(16) uint32_t ph[kNK / 2][kH];       // P as fp16 key pairs
    __shared__ __align__(16) float alpha_s[kH];
    __shared__ __align__(16) float linv_s[kH];
    __shared__ int keyrow[kMaxKeys];
    __shared__ int wsum[kThreads / 64];

    const int tid = (int) threadIdx.x;
    const int hb = (int) blockIdx.x * kH, t = (int) blockIdx.y;
    const int lane = tid & 63, wid = tid >> 6;

    // ---- the key list: window slots, then the visible selected rows in their order
    const int wn = a.win_n[t];
    if (tid < wn) {
        int r = (int) (((int64_t) a.win_start[t] + tid) % a.win_cap);
        if (r < 0) r += a.win_cap;
        keyrow[tid] = r;
    }
    int n_comp = 0;
    if (a.sel != nullptr && a.n_sel > 0) {
        const int lim = a.comp_limit[t];
        int id = -1;
        if (tid < a.n_sel) id = a.sel[(size_t) t * a.n_sel + tid];
        const bool ok = id >= 0 && id < lim;
        const unsigned long long bal = __ballot(ok);
        const int pre = __popcll(bal & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wid] = __popcll(bal);
        __syncthreads();
        int off = 0;
#pragma unroll
        for (int w = 0; w < kThreads / 64; ++w) {
            const int c = wsum[w];
            off += w < wid ? c : 0;
            n_comp += c;
        }
        if (ok) keyrow[wn + off + pre] = id;
    }
    const int n_keys = wn + n_comp;

    // ---- scaled queries -> fp16
    {
        const float4* qg = reinterpret_cast<const float4*>(a.q + ((size_t) t * a.heads + hb) * kAttnHeadDim);
        const float s = a.scale;
#pragma unroll
        for (int i = tid; i < kH * kAttnHeadDim / 4; i += kThreads) {
            const float4 v = qg[i];
            const int h = i >> 7, e = (i & 127) * 4;
            *reinterpret_cast<uint2*>(qh + h * kLd + e) =
                make_uint2(u32(__floats2half2_rn(v.x * s, v.y * s)), u32(__floats2half2_rn(v.z * s, v.w * s)));
        }
    }

    // ---- staging: key kk of the tile, dims [16 c, 16 c + 16)
    const int kk = tid >> 5, c = tid & 31;
    const uint8_t* win_base = static_cast<const uint8_t*>(a.win);
    const uint8_t* comp_base = static_cast<const uint8_t*>(a.comp);
    uint4 ga = make_uint4(0, 0, 0, 0), gb = make_uint4(0, 0, 0, 0);
    uint32_t gs = 0;
    int kind = 0;   // 0 none (zeros), 1 window, 2 compressed
    auto fetch = [&](int j0) {
        const int j = j0 + kk;
        kind = 0;
        if (j < n_keys) {
            const int r = keyrow[j];
            if (j < wn) {
                kind = 1;
                if constexpr (kPacked) {
                    const uint8_t* row = win_base + (size_t) r * kWinRowBytes;
                    ga = reinterpret_cast<const uint4*>(row)[c];
                    gs = row[kLatent + (c >> 1)];
                } else {
                    const uint4* row = reinterpret_cast<const uint4*>(win_base + (size_t) r * (kAttnHeadDim * 2));
                    ga = row[2 * c];
                    gb = row[2 * c + 1];
                }
            } else {
                kind = 2;
                if constexpr (kPacked) {
                    const uint8_t* row = comp_base + (size_t) r * kCompRowBytes;
                    const uint2 u = reinterpret_cast<const uint2*>(row)[c];
                    ga.x = u.x;
                    ga.y = u.y;
                    gs = row[kLatent / 2 + c];
                } else {
                    const uint4* row = reinterpret_cast<const uint4*>(comp_base + (size_t) r * (kAttnHeadDim * 2));
                    ga = row[2 * c];
                    gb = row[2 * c + 1];
                }
            }
        }
    };
    auto store = [&]() {
        uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
        if constexpr (kPacked) {
            using mqa_tc::e4m3x2_to_h2;
            using mqa_tc::fp4x8_to_h8;
            if (kind == 1) {
                const __half2 hs = __float2half2_rn(rows::ue8m0_value(gs));
                lo = make_uint4(e4m3x2_to_h2(ga.x & 0xffffu, hs), e4m3x2_to_h2(ga.x >> 16, hs),
                                e4m3x2_to_h2(ga.y & 0xffffu, hs), e4m3x2_to_h2(ga.y >> 16, hs));
                hi = make_uint4(e4m3x2_to_h2(ga.z & 0xffffu, hs), e4m3x2_to_h2(ga.z >> 16, hs),
                                e4m3x2_to_h2(ga.w & 0xffffu, hs), e4m3x2_to_h2(ga.w >> 16, hs));
            } else if (kind == 2) {
                const __half2 hs = __half2half2(__half(__hip_cvt_fp8_to_halfraw((__hip_fp8_storage_t) gs, __HIP_E4M3)));
                lo = fp4x8_to_h8(ga.x, hs);
                hi = fp4x8_to_h8(ga.y, hs);
            }
        } else {
            if (kind != 0) {
                lo = ga;
                hi = gb;
            }
        }
        uint16_t* dst = kt + kk * kLd + 16 * c;
        *reinterpret_cast<uint4*>(dst) = lo;
        *reinterpret_cast<uint4*>(dst + 8) = hi;
    };

    // lane roles
    const int ds = tid & 15, mt = tid >> 4;        // scores: d-slice, 4x4 tile
    const int qhg = mt >> 2, qkg = mt & 3;         //   heads 4 qhg.. (a wave), keys 4 qkg..
    const int sh = 4 * qhg + (ds >> 2), sk = 4 * qkg + (ds & 3);   // softmax: the lane's finished score
    const int vhg = tid >> 7, vdg = tid & 127;     // values: heads 8 vhg.., dims 4 vdg..

    float m_run = a.sinks[a.head0 + hb + sh], l_run = 1.f;
    float o[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;

    const int n_tiles = (n_keys + kNK - 1) / kNK;
    if (n_tiles > 0) {
        __syncthreads();   // keyrow[] complete
        fetch(0);
    }
#pragma unroll 1
    for (int it = 0; it < n_tiles; ++it) {
        __syncthreads();   // the previous tile's values are read (and Q is in place)
        store();
        __syncthreads();

        // scores: 8 chunks of 4 dims (a DPP row covers 64 dims of a chunk), the next chunk's reads in flight
        float acc[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = 0.f;
        {
            auto ld = [&](int ch, uint2* q, uint2* k) {
#pragma unroll
                for (int i = 0; i < 4; ++i) q[i] = *reinterpret_cast<const uint2*>(qh + (4 * qhg + i) * kLd + 64 * ch + 4 * ds);
#pragma unroll
                for (int j = 0; j < 4; ++j) k[j] = *reinterpret_cast<const uint2*>(kt + (4 * qkg + j) * kLd + 64 * ch + 4 * ds);
            };
            auto mac = [&](const uint2* q, const uint2* k) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float x = acc[i * 4 + j];
                        x = __builtin_amdgcn_fdot2(h2(q[i].x), h2(k[j].x), x, false);
                        x = __builtin_amdgcn_fdot2(h2(q[i].y), h2(k[j].y), x, false);
                        acc[i * 4 + j] = x;
                    }
            };
            uint2 qa[4], ka[4], qb[4], kb[4];
            ld(0, qa, ka);
#pragma unroll
            for (int ch = 0; ch < 8; ch += 2) {
                ld(ch + 1, qb, kb);
                mac(qa, ka);
                __builtin_amdgcn_sched_barrier(0);   // keep one chunk of reads in flight, not more (VGPRs)
                if (ch + 2 < 8) ld(ch + 2, qa, ka);
                mac(qb, kb);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        halve<16, kRowMirror>(acc, (ds & 8) != 0);
        halve<8, kRowHalfMirror>(acc, (ds & 4) != 0);
        halve<4, kXor2>(acc, (ds & 2) != 0);
        halve<2, kXor1>(acc, (ds & 1) != 0);
        // online softmax, in the wave that owns the head: its 16 keys are a quad in each of the 4 DPP rows
        {
            const float s = it * kNK + sk < n_keys ? acc[0] : -INFINITY;
            float mx = s;
            mx = fmaxf(mx, dpp<kXor1>(mx));
            mx = fmaxf(mx, dpp<kXor2>(mx));
            mx = fmaxf(mx, __shfl_xor(mx, 16, 64));
            mx = fmaxf(mx, __shfl_xor(mx, 32, 64));
            const float mn = fmaxf(m_run, mx);
            const float al = __expf(m_run - mn);
            const float p = __expf(s - mn);
            float sum = p;
            sum += dpp<kXor1>(sum);
            sum += dpp<kXor2>(sum);
            sum += __shfl_xor(sum, 16, 64);
            sum += __shfl_xor(sum, 32, 64);
            l_run = l_run * al + sum;
            m_run = mn;
            const float pn = dpp<kXor1>(p);
            if ((sk & 1) == 0) ph[sk >> 1][sh] = u32(__floats2half2_rn(p, pn));
            if (sk == 0) alpha_s[sh] = al;
        }
        __syncthreads();

        // the next tile's rows in flight during the values (not during the scores: VGPRs)
        if (it + 1 < n_tiles) fetch((it + 1) * kNK);
        // values
        {
            const float4 a0 = *reinterpret_cast<const float4*>(alpha_s + 8 * vhg);
            const float4 a1 = *reinterpret_cast<const float4*>(alpha_s + 8 * vhg + 4);
            const float al[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o[i][0] *= al[i];
                o[i][1] *= al[i];
                o[i][2] *= al[i];
                o[i][3] *= al[i];
            }
            // the next key pair's values in flight (P is a broadcast read at use)
            uint2 v0 = *reinterpret_cast<const uint2*>(kt + 4 * vdg), v1 = *reinterpret_cast<const uint2*>(kt + kLd + 4 * vdg);
#pragma unroll
            for (int jp = 0; jp < kNK / 2; ++jp) {
                uint2 nv0, nv1;
                if (jp + 1 < kNK / 2) {
                    nv0 = *reinterpret_cast<const uint2*>(kt + (2 * jp + 2) * kLd + 4 * vdg);
                    nv1 = *reinterpret_cast<const uint2*>(kt + (2 * jp + 3) * kLd + 4 * vdg);
                }
                const uint4 p0 = *reinterpret_cast<const uint4*>(&ph[jp][8 * vhg]);
                const uint4 p1 = *reinterpret_cast<const uint4*>(&ph[jp][8 * vhg + 4]);
                const uint32_t vp[4] = {__builtin_amdgcn_perm(v1.x, v0.x, 0x05040100u), __builtin_amdgcn_perm(v1.x, v0.x, 0x07060302u),
                                        __builtin_amdgcn_perm(v1.y, v0.y, 0x05040100u), __builtin_amdgcn_perm(v1.y, v0.y, 0x07060302u)};
                const uint32_t pp[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int e = 0; e < 4; ++e) o[i][e] = __builtin_amdgcn_fdot2(h2(pp[i]), h2(vp[e]), o[i][e], false);
                if (jp + 1 < kNK / 2) {
                    v0 = nv0;
                    v1 = nv1;
                }
            }
        }
    }

    if (sk == 0) linv_s[sh] = 1.f / l_run;
    __syncthreads();
    const int d0 = 4 * vdg;
    const float pos_f = (float) a.pos[t];
    float st0 = 0.f, st1 = 0.f;
    if (d0 >= kAttnNopeDim) {
        st0 = a.rope.step[(d0 - kAttnNopeDim) >> 1];
        st1 = a.rope.step[((d0 - kAttnNopeDim) >> 1) + 1];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = 8 * vhg + i;
        const float li = linv_s[h];
        float x0 = o[i][0] * li, x1 = o[i][1] * li, x2 = o[i][2] * li, x3 = o[i][3] * li;
        if (d0 >= kAttnNopeDim) {
            rotate_pair(x0, x1, pos_f, st0, a.rope.mscale);
            rotate_pair(x2, x3, pos_f, st1, a.rope.mscale);
        }
        *reinterpret_cast<float4*>(a.out + ((size_t) t * a.heads + hb + h) * kAttnHeadDim + d0) = make_float4(x0, x1, x2, x3);
    }
}

}  // namespace g906
}  // namespace

bool sparse_mqa_g906(const MqaArgs& a, void* stream) {
    static const bool on = [] {
        const char* v = std::getenv("BASALT_G906_ATTN");
        return !(v != nullptr && v[0] == '0');
    }();
    if (!on || a.n_tokens < 1 || a.n_tokens > 65535 || a.n_sel < 0 || a.n_sel > 512 || a.win_cap < 1) return false;
    // round 5: a head range (heads head0.. of `heads` a token) for the split across cards
    if (a.heads < g906::kH || a.heads > kAttnHeads || a.heads % g906::kH != 0 || a.head0 < 0 || a.head0 + a.heads > kAttnHeads) return false;
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    bool packed;
    if (a.win_type == LatentType::Fp8 && (!sparse || a.comp_type == LatentType::Fp4)) packed = true;
    else if (a.win_type == LatentType::F16 && (!sparse || a.comp_type == LatentType::F16)) packed = false;
    else return false;
    const dim3 grid(a.heads / g906::kH, a.n_tokens);
    hipStream_t s = (hipStream_t) stream;
    if (packed) g906::mqa_g906_kernel<true><<<grid, g906::kThreads, 0, s>>>(a);
    else g906::mqa_g906_kernel<false><<<grid, g906::kThreads, 0, s>>>(a);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(std::string("mqa_g906: ") + hipGetErrorString(e));
    return true;
}

}  // namespace basalt::models::deepseek41
