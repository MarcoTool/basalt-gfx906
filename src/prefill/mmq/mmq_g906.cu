// SPDX-License-Identifier: MIT
// Third-party notice (see THIRD_PARTY_NOTICES.md):
//   Portions of this file (the items layout of k_mmqk_items and the Mmqk<T> block decoders) are adapted from
//   ruby-gfx906 (https://github.com/G0ldd1/ruby-gfx906), Copyright (c) 2026 G0ldd1, MIT License.
//   The GGUF block layouts and decoding follow ggml, Copyright (c) 2023-2026 The ggml authors, MIT License.
//   Modifications for Basalt-gfx906 are distributed under the MIT License, as Basalt (LICENSE).
//
// src/prefill/mmq/mmq_g906.cu (HIP port, gfx906) - the prompt path's MoE / dense products without tensor cores.
//
// Replaces llama.cpp's mma-only MMQ (mul_mat_q) behind mmq::Context::run. Items layout after ruby-gfx906's
// k_mmqk_items (mv_mmq.inc), but the weights are read in the ggml row layout Basalt keeps (no v4 repack):
//   grid.x = groups of 64 * WV weight rows (one lane a row, WV waves a block sharing the LDS codebook grid),
//   grid.y = (expert, chunk of NC activation rows); a lane loads its row's superblock (256 values; 128 for Q8_0) as
//   dwords, realigns them (blocks are 2-byte aligned), decodes 64 values at a time to 16 int8x4 words and float scales
//   and dots them against the chunk's activation rows with v_dot4 (sdot4). The activations stay in llama.cpp's
//   block_q8_1_mmq layout (mmq::quantize / gather_q8 / swiglu_clamped_quantize unchanged): block column kb of row r at
//   block kb * R + r, 128 values + 4 scales (D4: float d per 32; DS4: half2 (d, sum) per 32), read through uniform
//   (scalar) loads. K order is sequential per lane: results differ from ggml's MMQ by float rounding only.
//
// Decoders are ruby-gfx906's Mmqk<T> (ggml block byte layouts) with the codebooks in LDS.
#include "mmq_common.cuh"
#include "mmq.cuh"
#include "basalt/prefill/moe_mmq.hpp"

#include <hip/hip_runtime.h>

#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>

namespace basalt::prefill::mmq::g906 {
namespace {

// gfx906 port, round 4: a Q6_K matrix unpacked to int8 for the v2 products (lossless; see Ck<kQ6I8>)
constexpr ggml_type kQ6I8 = (ggml_type) 5;   // an unused ggml slot (the removed Q4_3), so the enum value is in range
constexpr int kQ6I8Bytes = 276;   // a superblock: 256 int8 values (q - 32, natural order), 16 int8 scales, fp32 d

#define G9_CAS __attribute__((address_space(4)))

__device__ __forceinline__ uint32_t rd32_(const uint32_t* w, int B) {
    return B % 4 == 0 ? w[B / 4] : __builtin_amdgcn_alignbyte(w[B / 4 + 1], w[B / 4], B % 4);
}
__device__ __forceinline__ uint32_t rd16_(const uint32_t* w, int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFFFu; }
__device__ __forceinline__ uint32_t rd8_(const uint32_t* w, int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFu; }
__device__ __forceinline__ float h2f_bits(uint32_t h) {
    __half_raw r;
    r.x = (uint16_t) h;
    return __half2float(__half(r));
}
__device__ __forceinline__ uint32_t sgn_t(uint32_t nib) { return __umul24(nib, 0x00204081u) & 0x01010101u; }
__device__ __forceinline__ uint32_t sgn_m(uint32_t t) { return __builtin_amdgcn_perm(0u, 0u, t | 0x0C0C0C0Cu); }
__device__ __forceinline__ int apply_sgn(uint32_t g, uint32_t nib) {
    const uint32_t t = sgn_t(nib);
    return (int) ((g ^ sgn_m(t)) + t);
}
__device__ __forceinline__ uint32_t ksigns8(uint32_t s7) { return s7 | ((__builtin_popcount(s7) & 1u) << 7); }
__device__ __forceinline__ int iq1_c8(uint32_t b, uint32_t bias) {
    return (int) ((((b << 3) | 0x80808080u) - bias) ^ 0x80808080u);
}
__device__ __forceinline__ void scale_min_k4(const uint32_t* w, int S, int j, int& sc, int& m) {
    if (j < 4) {
        sc = (int) rd8_(w, S + j) & 63;
        m = (int) rd8_(w, S + j + 4) & 63;
    } else {
        sc = ((int) rd8_(w, S + j + 4) & 0xF) | (((int) rd8_(w, S + j - 4) >> 6) << 4);
        m = ((int) rd8_(w, S + j + 4) >> 4) | (((int) rd8_(w, S + j) >> 6) << 4);
    }
}

// The activation sub-block (32 values) of one row: its 8 qs words, d and (DS4) the partial sum.
struct Y {
    const G9_CAS int* q;   // 8 ints
    float d, s;
};

// kind of dot: 1 = one scale a sub-block (s[ib]); 2 = two 16-value halves (s[2ib], s[2ib+1]); M = scale + min (K4/K5)
template <int KIND>
__device__ __forceinline__ void dot64(const int (&q)[16], const float (&s)[4], const Y (&y)[2], float& acc) {
#pragma unroll
    for (int ib = 0; ib < 2; ++ib) {
        if constexpr (KIND == 1) {
            int t = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) t = __builtin_amdgcn_sdot4(q[8 * ib + i], y[ib].q[i], t, false);
            acc = fmaf(s[ib] * (float) t, y[ib].d, acc);
        } else if constexpr (KIND == 2) {
            int t0 = 0, t1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) t0 = __builtin_amdgcn_sdot4(q[8 * ib + i], y[ib].q[i], t0, false);
#pragma unroll
            for (int i = 4; i < 8; ++i) t1 = __builtin_amdgcn_sdot4(q[8 * ib + i], y[ib].q[i], t1, false);
            acc = fmaf(s[2 * ib] * (float) t0 + s[2 * ib + 1] * (float) t1, y[ib].d, acc);
        } else {
            int t = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) t = __builtin_amdgcn_sdot4(q[8 * ib + i], y[ib].q[i], t, false);
            acc = fmaf(s[ib] * (float) t, y[ib].d, acc);
            acc = fmaf(-s[2 + ib], y[ib].s, acc);
        }
    }
}

template <ggml_type T> struct Dec { static constexpr bool ok = false; };

// superblock of SB values, BS bytes; KIND of dot; LDS codebook words
template <> struct Dec<GGML_TYPE_IQ1_S> {
    static constexpr bool ok = true;
    static constexpr int SB = 256, BS = 50, KIND = 1, LDS = 2048;
    static __device__ __forceinline__ void decode(const uint32_t* w, int c, int (&q)[16], float (&s)[4], const uint32_t* lds) {
        const float d = h2f_bits(rd16_(w, 0));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t qs = rd32_(w, 2 + 4 * j), qh = rd16_(w, 34 + 2 * j);
            const uint32_t bias = (qh & 0x8000u) ? 0x09090909u : 0x07070707u;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t g = lds[((qs >> (8 * l)) & 0xFF) | (((qh >> (3 * l)) & 7) << 8)];
                q[8 * k + 2 * l] = iq1_c8(g & 0x0F0F0F0Fu, bias);
                q[8 * k + 2 * l + 1] = iq1_c8((g >> 4) & 0x0F0F0F0Fu, bias);
            }
            s[k] = d * (float) (2 * ((qh >> 12) & 7) + 1) * 0.125f;
        }
    }
};
template <> struct Dec<GGML_TYPE_IQ1_M> {
    static constexpr bool ok = true;
    static constexpr int SB = 256, BS = 56, KIND = 2, LDS = 2048;
    static __device__ __forceinline__ void decode(const uint32_t* w, int c, int (&q)[16], float (&s)[4], const uint32_t* lds) {
        const uint32_t sc0 = rd16_(w, 48), sc1 = rd16_(w, 50), sc2 = rd16_(w, 52), sc3 = rd16_(w, 54);
        const float d = h2f_bits((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const uint32_t sw = c == 0 ? sc0 : c == 1 ? sc1 : c == 2 ? sc2 : sc3;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t qs = rd32_(w, 4 * j), qh = rd16_(w, 32 + 2 * j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t nib = (qh >> (4 * l)) & 0xF;
                const uint32_t g = lds[((qs >> (8 * l)) & 0xFF) | ((nib & 7) << 8)];
                const uint32_t bias = (nib & 8) ? 0x09090909u : 0x07070707u;
                q[8 * k + 2 * l] = iq1_c8(g & 0x0F0F0F0Fu, bias);
                q[8 * k + 2 * l + 1] = iq1_c8((g >> 4) & 0x0F0F0F0Fu, bias);
            }
            s[2 * k] = d * (float) (2 * ((sw >> (6 * k)) & 7) + 1) * 0.125f;
            s[2 * k + 1] = d * (float) (2 * ((sw >> (6 * k + 3)) & 7) + 1) * 0.125f;
        }
    }
};
template <> struct Dec<GGML_TYPE_IQ2_XXS> {
    static constexpr bool ok = true;
    static constexpr int SB = 256, BS = 66, KIND = 1, LDS = 512;
    static __device__ __forceinline__ void decode(const uint32_t* w, int c, int (&q)[16], float (&s)[4], const uint32_t* lds) {
        const float d = h2f_bits(rd16_(w, 0));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t q2 = rd32_(w, 2 + 8 * j), aux = rd32_(w, 6 + 8 * j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gi = (q2 >> (8 * l)) & 0xFF;
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * l, 7));
                q[8 * k + 2 * l] = apply_sgn(lds[2 * gi], s8 & 15);
                q[8 * k + 2 * l + 1] = apply_sgn(lds[2 * gi + 1], s8 >> 4);
            }
            s[k] = d * (float) (2 * (aux >> 28) + 1) * 0.125f;
        }
    }
};
template <> struct Dec<GGML_TYPE_IQ2_XS> {
    static constexpr bool ok = true;
    static constexpr int SB = 256, BS = 74, KIND = 2, LDS = 1024;
    static __device__ __forceinline__ void decode(const uint32_t* w, int c, int (&q)[16], float (&s)[4], const uint32_t* lds) {
        const float d = h2f_bits(rd16_(w, 0));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = 2 * c + k;
            const uint32_t qa = rd32_(w, 2 + 8 * j), qb = rd32_(w, 6 + 8 * j), sc = rd8_(w, 66 + j);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qq = ((l < 2 ? qa : qb) >> (16 * (l & 1))) & 0xFFFF;
                const uint32_t gi = qq & 0x1FF, s8 = ksigns8(qq >> 9);
                q[8 * k + 2 * l] = apply_sgn(lds[2 * gi], s8 & 15);
                q[8 * k + 2 * l + 1] = apply_sgn(lds[2 * gi + 1], s8 >> 4);
            }
            s[2 * k] = d * (0.5f + (float) (sc & 0x0F)) * 0.25f;
            s[2 * k + 1] = d * (0.5f + (float) (sc >> 4)) * 0.25f;
        }
    }
};
template <> struct Dec<GGML_TYPE_Q4_K> {
    static constexpr bool ok = true;
    static constexpr int SB = 256, BS = 144, KIND = 3, LDS = 0;
    static __device__ __forceinline__ void decode(const uint32_t* w, int c, int (&q)[16], float (&s)[4], const uint32_t*) {
        const uint32_t dm = rd32_(w, 0);
        const float d = h2f_bits(dm & 0xFFFFu), dmin = h2f_bits(dm >> 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = rd32_(w, 16 + 32 * c + 4 * i);
            q[i] = (int) (v & 0x0F0F0F0Fu);
            q[8 + i] = (int) ((v >> 4) & 0x0F0F0F0Fu);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int sc, m;
            scale_min_k4(w, 4, 2 * c + k, sc, m);
            s[k] = d * (float) sc;
            s[2 + k] = dmin * (float) m;
        }
    }
};
template <> struct Dec<GGML_TYPE_Q5_K> {
    static constexpr bool ok = true;
    static constexpr int SB = 256, BS = 176, KIND = 3, LDS = 0;
    static __device__ __forceinline__ void decode(const uint32_t* w, int c, int (&q)[16], float (&s)[4], const uint32_t*) {
        const uint32_t dm = rd32_(w, 0);
        const float d = h2f_bits(dm & 0xFFFFu), dmin = h2f_bits(dm >> 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = rd32_(w, 48 + 32 * c + 4 * i), h = rd32_(w, 16 + 4 * i);
            q[i] = (int) ((v & 0x0F0F0F0Fu) | (((h >> (2 * c)) & 0x01010101u) << 4));
            q[8 + i] = (int) (((v >> 4) & 0x0F0F0F0Fu) | (((h >> (2 * c + 1)) & 0x01010101u) << 4));
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int sc, m;
            scale_min_k4(w, 4, 2 * c + k, sc, m);
            s[k] = d * (float) sc;
            s[2 + k] = dmin * (float) m;
        }
    }
};
template <> struct Dec<GGML_TYPE_Q6_K> {
    static constexpr bool ok = true;
    static constexpr int SB = 256, BS = 210, KIND = 2, LDS = 0;
    static __device__ __forceinline__ void decode(const uint32_t* w, int c, int (&q)[16], float (&s)[4], const uint32_t*) {
        const int n = c >> 1, hi = c & 1;
        const float d = h2f_bits(rd16_(w, 208));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t l0 = rd32_(w, 64 * n + 4 * i), l1 = rd32_(w, 64 * n + 32 + 4 * i), h = rd32_(w, 128 + 32 * n + 4 * i);
            const uint32_t r0 = ((hi ? l0 >> 4 : l0) & 0x0F0F0F0Fu) | (((h >> (4 * hi)) & 0x03030303u) << 4);
            const uint32_t r1 = ((hi ? l1 >> 4 : l1) & 0x0F0F0F0Fu) | (((h >> (4 * hi + 2)) & 0x03030303u) << 4);
            q[i] = (int) (((r0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            q[8 + i] = (int) (((r1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
        // values: q[0..7] = sub-block A (32 values), q[8..15] = sub-block B; Q6_K's scale is per 16 values:
        // A = q1 (or q3) of l 0..31 -> scales sc[o] (l < 16), sc[o + 1] (l >= 16)
        const int o = 8 * n + 4 * hi;
        // KIND 2 pairs s[2ib], s[2ib+1] with words 0-3 / 4-7 of sub-block ib: words 0-3 = l 0..15, 4-7 = l 16..31
        s[0] = d * (float) (int8_t) rd8_(w, 192 + o);
        s[1] = d * (float) (int8_t) rd8_(w, 192 + o + 1);
        s[2] = d * (float) (int8_t) rd8_(w, 192 + o + 2);
        s[3] = d * (float) (int8_t) rd8_(w, 192 + o + 3);
    }
};
// Q8_0: a "superblock" of 4 blocks (128 values, 136 bytes); chunk c = blocks 2c, 2c + 1
template <> struct Dec<GGML_TYPE_Q8_0> {
    static constexpr bool ok = true;
    static constexpr int SB = 128, BS = 136, KIND = 1, LDS = 0;
    static __device__ __forceinline__ void decode(const uint32_t* w, int c, int (&q)[16], float (&s)[4], const uint32_t*) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int B = 34 * (2 * c + k);
            s[k] = h2f_bits(rd16_(w, B));
#pragma unroll
            for (int i = 0; i < 8; ++i) q[8 * k + i] = (int) rd32_(w, B + 2 + 4 * i);
        }
        s[2] = s[3] = 0.f;
    }
};

template <ggml_type T>
__device__ __forceinline__ void lds_init(uint32_t* lds) {
    if constexpr (T == GGML_TYPE_IQ2_XXS) {
        const uint32_t* g = (const uint32_t*) iq2xxs_grid;
        for (int i = threadIdx.x; i < 512; i += blockDim.x) lds[i] = g[i];
    }
    if constexpr (T == GGML_TYPE_IQ2_XS) {
        const uint32_t* g = (const uint32_t*) iq2xs_grid;
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) lds[i] = g[i];
    }
    if constexpr (T == GGML_TYPE_IQ1_S || T == GGML_TYPE_IQ1_M)
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) lds[i] = iq1s_grid_gpu[i];
}

constexpr int kWaves = 4;   // waves a block (they share the LDS grid)

// One block: weight rows [blockIdx.x * 64 kWaves, +64 kWaves) of expert e, activation rows [r0, r0 + nr), nr <= NC.
template <ggml_type T, int NC, bool DS4>
__global__ void __launch_bounds__(64 * kWaves) mmq_items_kernel(const uint8_t* __restrict__ w0, size_t expert_bytes,
                                                                const uint8_t* const* __restrict__ w_ptrs, size_t row_bytes,
                                                                int n_rows_w, int n_sb, const uint8_t* __restrict__ xq,
                                                                int64_t total_rows, const int32_t* __restrict__ bounds,
                                                                const int32_t* __restrict__ ids, float* __restrict__ dst,
                                                                int64_t ld_dst, int chunks) {
    using D = Dec<T>;
    constexpr int NW = (D::BS + 3) / 4 + 1;   // dwords loaded for one superblock (plus one for the realignment)
    const int e = blockIdx.y / chunks, ch = blockIdx.y - e * chunks;
    const int b0 = bounds[e], b1 = bounds[e + 1];
    const int r0 = b0 + ch * NC;
    if (r0 >= b1) return;
    const int nr = min(NC, b1 - r0);
    __shared__ uint32_t lgrid[D::LDS > 0 ? D::LDS : 1];
    if constexpr (D::LDS > 0) {
        lds_init<T>(lgrid);
        __syncthreads();
    }
    const int row = (blockIdx.x * kWaves + (int) (threadIdx.x >> 6)) * 64 + (threadIdx.x & 63);
    if ((blockIdx.x * kWaves + (int) (threadIdx.x >> 6)) * 64 >= n_rows_w) return;   // the whole wave is past the end
    const int rrow = row < n_rows_w ? row : n_rows_w - 1;
    const uint8_t* wbase = (w_ptrs ? w_ptrs[e] : w0 + (size_t) e * expert_bytes) + (size_t) rrow * row_bytes;
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.f;
    constexpr int U = D::SB / 128;   // block_q8_1_mmq units a superblock
    for (int j = 0; j < n_sb; ++j) {
        const uint8_t* p = wbase + (size_t) j * D::BS;
        const uint32_t sh = (uint32_t) (uintptr_t) p & 3u;
        const uint32_t* pa = (const uint32_t*) ((uintptr_t) p & ~(uintptr_t) 3);
        const int need = (int) ((sh + D::BS + 3) >> 2);
        uint32_t raw[NW], w[NW];
#pragma unroll
        for (int k = 0; k < NW; ++k) raw[k] = k < need ? __builtin_nontemporal_load(pa + k) : 0u;
#pragma unroll
        for (int k = 0; k < NW - 1; ++k) w[k] = __builtin_amdgcn_alignbyte(raw[k + 1], raw[k], sh);
        w[NW - 1] = 0;
#pragma unroll
        for (int c = 0; c < D::SB / 64; ++c) {
            int q[16];
            float s[4];
            D::decode(w, c, q, s, lgrid);
            const int64_t kb = (int64_t) j * U + c / 2;   // block_q8_1_mmq column
            const int sub = 2 * (c & 1);                 // first of the chunk's two 32-value sub-blocks
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                if (t < nr) {
                    const uint8_t* yb = xq + (size_t) (kb * total_rows + r0 + t) * sizeof(block_q8_1_mmq);
                    const G9_CAS uint32_t* yh = (const G9_CAS uint32_t*) yb;
                    Y y[2];
#pragma unroll
                    for (int ib = 0; ib < 2; ++ib) {
                        const uint32_t hw = yh[sub + ib];
                        if constexpr (DS4) {
                            y[ib].d = h2f_bits(hw & 0xFFFFu);
                            y[ib].s = h2f_bits(hw >> 16);
                        } else {
                            y[ib].d = __uint_as_float(hw);
                            y[ib].s = 0.f;
                        }
                        y[ib].q = (const G9_CAS int*) (yb + 16 + 32 * (sub + ib));
                    }
                    dot64<D::KIND>(q, s, y, acc[t]);
                }
            }
        }
    }
    if (row >= n_rows_w) return;
#pragma unroll
    for (int t = 0; t < NC; ++t)
        if (t < nr) dst[(int64_t) ids[r0 + t] * ld_dst + row] = acc[t];
}

template <ggml_type T>
bool launch_t(const Product& p, hipStream_t s) {
    using D = Dec<T>;
    if (p.w_cols % D::SB != 0) return false;
    constexpr int NC = 16;
    const bool ds4 = mmq_get_q8_1_ds_layout(T) == MMQ_Q8_1_DS_LAYOUT_DS4;
    if (D::KIND == 3 && !ds4) return false;   // the K-quant mins need the partial sums
    const int n_sb = (int) (p.w_cols / D::SB);
    const size_t row_bytes = (size_t) n_sb * D::BS;
    const int chunks = (int) ((p.max_rows + NC - 1) / NC);
    const dim3 grid((unsigned) ((p.w_rows + 64 * kWaves - 1) / (64 * kWaves)), (unsigned) (p.n * chunks));
    if (grid.y > 65535u * 16u) return false;
    const uint8_t* w0 = (const uint8_t*) p.w;
    const uint8_t* const* wp = (const uint8_t* const*) p.w_ptrs;
    if (ds4)
        mmq_items_kernel<T, NC, true><<<grid, 64 * kWaves, 0, s>>>(w0, p.expert_bytes, wp, row_bytes, (int) p.w_rows, n_sb,
                                                                 (const uint8_t*) p.xq, p.total_rows, p.bounds, p.ids, p.dst,
                                                                 p.ld_dst, chunks);
    else
        mmq_items_kernel<T, NC, false><<<grid, 64 * kWaves, 0, s>>>(w0, p.expert_bytes, wp, row_bytes, (int) p.w_rows, n_sb,
                                                                  (const uint8_t*) p.xq, p.total_rows, p.bounds, p.ids, p.dst,
                                                                  p.ld_dst, chunks);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// v2 (track F): wide column tiles. The v1 kernel decodes a 64-value chunk once a NC = 16 activation-row chunk and
// branches around every activation row (each row a basic block of 16 dependent sdot4s and its own scalar-load wait);
// with ~56 rows an expert it decodes every weight 4 times and v_dot4 is ~51 % of its VALU stream.
// v2 keeps the per-lane math (same decoded int8 words and float scales, same sdot4 sums, same per-32 float update, in
// the same K order: outputs are bit-identical to v1) and changes the schedule:
//  - an expert's rows split into ceil(r / NC) near-equal chunks (NC 32 / 64), so a decoded chunk feeds ~r / nch rows;
//  - the K loop runs chunk by chunk (not unrolled): a chunk's few weight sections are loaded straight from the row
//    (aligned dwords, realigned with v_alignbyte) one chunk ahead, so the unrolled column loop stays small in I-cache;
//  - activation rows go in branch-free groups of CG (rows past nr read in-bounds padding: q8_bytes keeps 128 spare
//    blocks; their sums are never stored), giving CG x 2 independent sdot4 chains and one scalar-load wait a group;
//  - the grid runs chunks fastest within a weight row group, so blocks in flight share the row group in L2.
// Requires even weight addresses (blocks are 2-byte aligned, so a 2-byte field never straddles a dword).

// raw words for a section of N realigned words at byte a: the N dwords from a & ~3 and the dword holding a + 4N - 1
#define G9_GAS __attribute__((address_space(1)))
typedef const G9_GAS uint8_t* gptr;
template <int N>
__device__ __forceinline__ void lsec(gptr a, uint32_t* r) {
    const uintptr_t u = (uintptr_t) a;
    const G9_GAS uint32_t* pa = (const G9_GAS uint32_t*) (u & ~(uintptr_t) 3);
#pragma unroll
    for (int k = 0; k < N; ++k) r[k] = pa[k];
    r[N] = *(const G9_GAS uint32_t*) ((u + 4 * N - 1) & ~(uintptr_t) 3);
}
template <int N>
__device__ __forceinline__ void rsec(const uint32_t* r, uint32_t sh, uint32_t* o) {
#pragma unroll
    for (int k = 0; k < N; ++k) o[k] = __builtin_amdgcn_alignbyte(r[k + 1], r[k], sh);
}
__device__ __forceinline__ uint32_t ld_dw(gptr a) { return *(const G9_GAS uint32_t*) ((uintptr_t) a & ~(uintptr_t) 3); }
__device__ __forceinline__ uint32_t lo16_at(uint32_t r, uint32_t sh) { return (r >> (8 * sh)) & 0xFFFFu; }

// K-quant 6-bit scale / min j = 2c + k of a chunk: S = the 12 scale bytes as 3 words
__device__ __forceinline__ void scale_min_c(const uint32_t (&S)[3], int c, int k, int& sc, int& m) {
    const int hs = 16 * (c & 1) + 8 * k;
    const int a = (int) ((S[0] >> hs) & 0xFF), b = (int) ((S[1] >> hs) & 0xFF), cc = (int) ((S[2] >> hs) & 0xFF);
    if (c < 2) {
        sc = a & 63;
        m = b & 63;
    } else {
        sc = (cc & 0xF) | ((a >> 6) << 4);
        m = (cc >> 4) | ((b >> 6) << 4);
    }
}

// Chunk loaders / decoders: load(p, c, r) fetches the raw words chunk c of the superblock at p needs; decode(r, sh, c)
// (sh = p & 3) produces exactly Dec<T>::decode's q / s.
template <ggml_type T> struct Ck { static constexpr bool ok = false; };

template <> struct Ck<GGML_TYPE_IQ1_S> {
    static constexpr bool ok = true, DS4 = true;
    static constexpr int SB = 256, BS = 50, KIND = 1, LDS = 2048, NR = 6;
    static __device__ __forceinline__ void load(gptr p, int c, uint32_t (&r)[NR]) {
        r[0] = ld_dw(p);
        lsec<2>(p + 2 + 8 * c, r + 1);
        lsec<1>(p + 34 + 4 * c, r + 4);
    }
    static __device__ __forceinline__ void decode(const uint32_t (&r)[NR], uint32_t sh, int c, int (&q)[16], float (&s)[4],
                                                  const uint32_t* lds) {
        const float d = h2f_bits(lo16_at(r[0], sh));
        const uint32_t sh2 = (sh + 2) & 3;
        uint32_t qs[2], qh[1];
        rsec<2>(r + 1, sh2, qs);
        rsec<1>(r + 4, sh2, qh);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t qw = qs[k], h = (qh[0] >> (16 * k)) & 0xFFFFu;
            const uint32_t bias = (h & 0x8000u) ? 0x09090909u : 0x07070707u;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t g = lds[((qw >> (8 * l)) & 0xFF) | (((h >> (3 * l)) & 7) << 8)];
                q[8 * k + 2 * l] = iq1_c8(g & 0x0F0F0F0Fu, bias);
                q[8 * k + 2 * l + 1] = iq1_c8((g >> 4) & 0x0F0F0F0Fu, bias);
            }
            s[k] = d * (float) (2 * ((h >> 12) & 7) + 1) * 0.125f;
        }
    }
};
template <> struct Ck<GGML_TYPE_IQ1_M> {
    static constexpr bool ok = true, DS4 = false;
    static constexpr int SB = 256, BS = 56, KIND = 2, LDS = 2048, NR = 8;
    static __device__ __forceinline__ void load(gptr p, int c, uint32_t (&r)[NR]) {
        lsec<2>(p + 8 * c, r);
        lsec<1>(p + 32 + 4 * c, r + 3);
        lsec<2>(p + 48, r + 5);
    }
    static __device__ __forceinline__ void decode(const uint32_t (&r)[NR], uint32_t sh, int c, int (&q)[16], float (&s)[4],
                                                  const uint32_t* lds) {
        uint32_t qs[2], qh[1], sc[2];
        rsec<2>(r, sh, qs);
        rsec<1>(r + 3, sh, qh);
        rsec<2>(r + 5, sh, sc);
        const uint32_t sc0 = sc[0] & 0xFFFFu, sc1 = sc[0] >> 16, sc2 = sc[1] & 0xFFFFu, sc3 = sc[1] >> 16;
        const float d = h2f_bits((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const uint32_t sw = ((c < 2 ? sc[0] : sc[1]) >> (16 * (c & 1))) & 0xFFFFu;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t qw = qs[k], h = (qh[0] >> (16 * k)) & 0xFFFFu;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t nib = (h >> (4 * l)) & 0xF;
                const uint32_t g = lds[((qw >> (8 * l)) & 0xFF) | ((nib & 7) << 8)];
                const uint32_t bias = (nib & 8) ? 0x09090909u : 0x07070707u;
                q[8 * k + 2 * l] = iq1_c8(g & 0x0F0F0F0Fu, bias);
                q[8 * k + 2 * l + 1] = iq1_c8((g >> 4) & 0x0F0F0F0Fu, bias);
            }
            s[2 * k] = d * (float) (2 * ((sw >> (6 * k)) & 7) + 1) * 0.125f;
            s[2 * k + 1] = d * (float) (2 * ((sw >> (6 * k + 3)) & 7) + 1) * 0.125f;
        }
    }
};
template <> struct Ck<GGML_TYPE_IQ2_XXS> {
    static constexpr bool ok = true, DS4 = false;
    static constexpr int SB = 256, BS = 66, KIND = 1, LDS = 512, NR = 6;
    static __device__ __forceinline__ void load(gptr p, int c, uint32_t (&r)[NR]) {
        r[0] = ld_dw(p);
        lsec<4>(p + 2 + 16 * c, r + 1);
    }
    static __device__ __forceinline__ void decode(const uint32_t (&r)[NR], uint32_t sh, int c, int (&q)[16], float (&s)[4],
                                                  const uint32_t* lds) {
        const float d = h2f_bits(lo16_at(r[0], sh));
        uint32_t w[4];
        rsec<4>(r + 1, (sh + 2) & 3, w);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t q2 = w[2 * k], aux = w[2 * k + 1];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gi = (q2 >> (8 * l)) & 0xFF;
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * l, 7));
                q[8 * k + 2 * l] = apply_sgn(lds[2 * gi], s8 & 15);
                q[8 * k + 2 * l + 1] = apply_sgn(lds[2 * gi + 1], s8 >> 4);
            }
            s[k] = d * (float) (2 * (aux >> 28) + 1) * 0.125f;
        }
    }
};
template <> struct Ck<GGML_TYPE_IQ2_XS> {
    static constexpr bool ok = true, DS4 = false;
    static constexpr int SB = 256, BS = 74, KIND = 2, LDS = 1024, NR = 7;
    static __device__ __forceinline__ void load(gptr p, int c, uint32_t (&r)[NR]) {
        r[0] = ld_dw(p);
        lsec<4>(p + 2 + 16 * c, r + 1);
        r[6] = ld_dw(p + 66 + 2 * c);
    }
    static __device__ __forceinline__ void decode(const uint32_t (&r)[NR], uint32_t sh, int c, int (&q)[16], float (&s)[4],
                                                  const uint32_t* lds) {
        const float d = h2f_bits(lo16_at(r[0], sh));
        uint32_t w[4];
        rsec<4>(r + 1, (sh + 2) & 3, w);
        const uint32_t sc2 = lo16_at(r[6], (sh + 2 + 2 * (uint32_t) c) & 3);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t qa = w[2 * k], qb = w[2 * k + 1], sc = (sc2 >> (8 * k)) & 0xFF;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qq = ((l < 2 ? qa : qb) >> (16 * (l & 1))) & 0xFFFF;
                const uint32_t gi = qq & 0x1FF, s8 = ksigns8(qq >> 9);
                q[8 * k + 2 * l] = apply_sgn(lds[2 * gi], s8 & 15);
                q[8 * k + 2 * l + 1] = apply_sgn(lds[2 * gi + 1], s8 >> 4);
            }
            s[2 * k] = d * (0.5f + (float) (sc & 0x0F)) * 0.25f;
            s[2 * k + 1] = d * (0.5f + (float) (sc >> 4)) * 0.25f;
        }
    }
};
template <> struct Ck<GGML_TYPE_Q4_K> {
    static constexpr bool ok = true, DS4 = true;
    static constexpr int SB = 256, BS = 144, KIND = 3, LDS = 0, NR = 15;
    static __device__ __forceinline__ void load(gptr p, int c, uint32_t (&r)[NR]) {
        lsec<1>(p, r);
        lsec<3>(p + 4, r + 2);
        lsec<8>(p + 16 + 32 * c, r + 6);
    }
    static __device__ __forceinline__ void decode(const uint32_t (&r)[NR], uint32_t sh, int c, int (&q)[16], float (&s)[4],
                                                  const uint32_t*) {
        uint32_t dm[1], S[3], v[8];
        rsec<1>(r, sh, dm);
        rsec<3>(r + 2, sh, S);
        rsec<8>(r + 6, sh, v);
        const float d = h2f_bits(dm[0] & 0xFFFFu), dmin = h2f_bits(dm[0] >> 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = (int) (v[i] & 0x0F0F0F0Fu);
            q[8 + i] = (int) ((v[i] >> 4) & 0x0F0F0F0Fu);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int sc, m;
            scale_min_c(S, c, k, sc, m);
            s[k] = d * (float) sc;
            s[2 + k] = dmin * (float) m;
        }
    }
};
template <> struct Ck<GGML_TYPE_Q5_K> {
    static constexpr bool ok = true, DS4 = true;
    static constexpr int SB = 256, BS = 176, KIND = 3, LDS = 0, NR = 24;
    static __device__ __forceinline__ void load(gptr p, int c, uint32_t (&r)[NR]) {
        lsec<1>(p, r);
        lsec<3>(p + 4, r + 2);
        lsec<8>(p + 16, r + 6);
        lsec<8>(p + 48 + 32 * c, r + 15);
    }
    static __device__ __forceinline__ void decode(const uint32_t (&r)[NR], uint32_t sh, int c, int (&q)[16], float (&s)[4],
                                                  const uint32_t*) {
        uint32_t dm[1], S[3], h[8], v[8];
        rsec<1>(r, sh, dm);
        rsec<3>(r + 2, sh, S);
        rsec<8>(r + 6, sh, h);
        rsec<8>(r + 15, sh, v);
        const float d = h2f_bits(dm[0] & 0xFFFFu), dmin = h2f_bits(dm[0] >> 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = (int) ((v[i] & 0x0F0F0F0Fu) | (((h[i] >> (2 * c)) & 0x01010101u) << 4));
            q[8 + i] = (int) (((v[i] >> 4) & 0x0F0F0F0Fu) | (((h[i] >> (2 * c + 1)) & 0x01010101u) << 4));
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int sc, m;
            scale_min_c(S, c, k, sc, m);
            s[k] = d * (float) sc;
            s[2 + k] = dmin * (float) m;
        }
    }
};
template <> struct Ck<GGML_TYPE_Q6_K> {
    static constexpr bool ok = true, DS4 = false;
    static constexpr int SB = 256, BS = 210, KIND = 2, LDS = 0, NR = 29;
    static __device__ __forceinline__ void load(gptr p, int c, uint32_t (&r)[NR]) {
        const int n = c >> 1, hi = c & 1;
        lsec<16>(p + 64 * n, r);
        lsec<8>(p + 128 + 32 * n, r + 17);
        lsec<1>(p + 192 + 8 * n + 4 * hi, r + 26);
        r[28] = ld_dw(p + 208);
    }
    static __device__ __forceinline__ void decode(const uint32_t (&r)[NR], uint32_t sh, int c, int (&q)[16], float (&s)[4],
                                                  const uint32_t*) {
        const int hi = c & 1;
        uint32_t l[16], h[8], sc[1];
        rsec<16>(r, sh, l);
        rsec<8>(r + 17, sh, h);
        rsec<1>(r + 26, sh, sc);
        const float d = h2f_bits(lo16_at(r[28], sh));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r0 = ((l[i] >> (4 * hi)) & 0x0F0F0F0Fu) | (((h[i] >> (4 * hi)) & 0x03030303u) << 4);
            const uint32_t r1 = ((l[8 + i] >> (4 * hi)) & 0x0F0F0F0Fu) | (((h[i] >> (4 * hi + 2)) & 0x03030303u) << 4);
            q[i] = (int) (((r0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            q[8 + i] = (int) (((r1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) s[k] = d * (float) (int8_t) ((sc[0] >> (8 * k)) & 0xFF);
    }
};
// round 4: the int8 copy of a Q6_K superblock: chunk c's 16 words are its values 64c.. in order (what Ck<Q6_K>::decode
// makes), the scales word 4c.. and d (the fp32 of the fp16): the same q and s as Ck<Q6_K>, dword-aligned, no realign
template <> struct Ck<kQ6I8> {
    static constexpr bool ok = true, DS4 = false;
    static constexpr int SB = 256, BS = kQ6I8Bytes, KIND = 2, LDS = 0, NR = 18;
    static __device__ __forceinline__ void load(gptr p, int c, uint32_t (&r)[NR]) {
        const G9_GAS uint32_t* w = (const G9_GAS uint32_t*) p;
#pragma unroll
        for (int k = 0; k < 16; ++k) r[k] = w[16 * c + k];
        r[16] = w[64 + c];
        r[17] = w[68];
    }
    static __device__ __forceinline__ void decode(const uint32_t (&r)[NR], uint32_t, int, int (&q)[16], float (&s)[4],
                                                  const uint32_t*) {
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = (int) r[i];
        const float d = __uint_as_float(r[17]);
#pragma unroll
        for (int k = 0; k < 4; ++k) s[k] = d * (float) (int8_t) ((r[16] >> (8 * k)) & 0xFF);
    }
};
template <> struct Ck<GGML_TYPE_Q8_0> {
    static constexpr bool ok = true, DS4 = false;
    static constexpr int SB = 128, BS = 136, KIND = 1, LDS = 0, NR = 18;
    static __device__ __forceinline__ void load(gptr p, int c, uint32_t (&r)[NR]) { lsec<17>(p + 68 * c, r); }
    static __device__ __forceinline__ void decode(const uint32_t (&r)[NR], uint32_t sh, int, int (&q)[16], float (&s)[4],
                                                  const uint32_t*) {
        uint32_t o[17];
        rsec<17>(r, sh, o);
        s[0] = h2f_bits(o[0] & 0xFFFFu);
        s[1] = h2f_bits(o[8] >> 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = (int) __builtin_amdgcn_alignbyte(o[i + 1], o[i], 2);
            q[8 + i] = (int) o[9 + i];
        }
        s[2] = s[3] = 0.f;
    }
};


// CG activation rows (yq / ys: their chunk qs / scale words, YB bytes apart) against one decoded chunk: dot64's math per
// row, with the CG x 2 sdot4 chains interleaved (the int sums and the float update order are unchanged)
template <int KIND, bool DS4, int CG>
__device__ __forceinline__ void dotg(const int (&q)[16], const float (&s)[4], const uint8_t* yq, const uint8_t* ys,
                                     float* acc) {
    constexpr int YB = (int) sizeof(block_q8_1_mmq);
    constexpr int NT = KIND == 2 ? 4 : 2;   // int partial sums a row (KIND 2: per 16 values)
    int t[CG][NT];
#pragma unroll
    for (int u = 0; u < CG; ++u)
#pragma unroll
        for (int k = 0; k < NT; ++k) t[u][k] = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int u = 0; u < CG; ++u) {
            const G9_CAS int* y = (const G9_CAS int*) (yq + u * YB);
#pragma unroll
            for (int ib = 0; ib < 2; ++ib) {
                const int k = KIND == 2 ? 2 * ib + (i >> 2) : ib;
                t[u][k] = __builtin_amdgcn_sdot4(q[8 * ib + i], y[8 * ib + i], t[u][k], false);
            }
        }
#pragma unroll
    for (int u = 0; u < CG; ++u) {
        const G9_CAS uint32_t* yh = (const G9_CAS uint32_t*) (ys + u * YB);
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            const uint32_t hw = yh[ib];
            float d, sm = 0.f;
            if constexpr (DS4) {
                d = h2f_bits(hw & 0xFFFFu);
                sm = h2f_bits(hw >> 16);
            } else {
                d = __uint_as_float(hw);
            }
            if constexpr (KIND == 1) {
                acc[u] = fmaf(s[ib] * (float) t[u][ib], d, acc[u]);
            } else if constexpr (KIND == 2) {
                acc[u] = fmaf(s[2 * ib] * (float) t[u][2 * ib] + s[2 * ib + 1] * (float) t[u][2 * ib + 1], d, acc[u]);
            } else {
                acc[u] = fmaf(s[ib] * (float) t[u][ib], d, acc[u]);
                acc[u] = fmaf(-s[2 + ib], sm, acc[u]);
            }
        }
    }
}


// software-pipelined variant (PL): a group's activation words are loaded one group ahead into SGPRs; an explicit
// lgkmcnt(0) at the top of each group (scalar loads return out of order, so only 0 is exact) covers the group's own
// loads before the next group's are issued, so the wait no longer swallows the next group's latency.
template <int CG>
struct YG {
    int q[CG][16];
    uint32_t h[CG][2];
};
template <int CG>
__device__ __forceinline__ void yload(YG<CG>& y, const uint8_t* yq, const uint8_t* ys) {
    constexpr int YB = (int) sizeof(block_q8_1_mmq);
#pragma unroll
    for (int u = 0; u < CG; ++u) {
        const G9_CAS int* a = (const G9_CAS int*) (yq + u * YB);
        const G9_CAS uint32_t* b = (const G9_CAS uint32_t*) (ys + u * YB);
#pragma unroll
        for (int k = 0; k < 16; ++k) y.q[u][k] = a[k];
        y.h[u][0] = b[0];
        y.h[u][1] = b[1];
    }
}
template <int KIND, bool DS4, int CG>
__device__ __forceinline__ void ycomp(const int (&q)[16], const float (&s)[4], const YG<CG>& y, float* acc) {
    constexpr int NT = KIND == 2 ? 4 : 2;
    int t[CG][NT];
#pragma unroll
    for (int u = 0; u < CG; ++u)
#pragma unroll
        for (int k = 0; k < NT; ++k) t[u][k] = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int u = 0; u < CG; ++u)
#pragma unroll
            for (int ib = 0; ib < 2; ++ib) {
                const int k = KIND == 2 ? 2 * ib + (i >> 2) : ib;
                t[u][k] = __builtin_amdgcn_sdot4(q[8 * ib + i], y.q[u][8 * ib + i], t[u][k], false);
            }
#pragma unroll
    for (int u = 0; u < CG; ++u) {
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            const uint32_t hw = y.h[u][ib];
            float d, sm = 0.f;
            if constexpr (DS4) {
                d = h2f_bits(hw & 0xFFFFu);
                sm = h2f_bits(hw >> 16);
            } else {
                d = __uint_as_float(hw);
            }
            if constexpr (KIND == 1) {
                acc[u] = fmaf(s[ib] * (float) t[u][ib], d, acc[u]);
            } else if constexpr (KIND == 2) {
                acc[u] = fmaf(s[2 * ib] * (float) t[u][2 * ib] + s[2 * ib + 1] * (float) t[u][2 * ib + 1], d, acc[u]);
            } else {
                acc[u] = fmaf(s[ib] * (float) t[u][ib], d, acc[u]);
                acc[u] = fmaf(-s[2 + ib], sm, acc[u]);
            }
        }
    }
}

#ifndef G9V2_WPE
#define G9V2_WPE 2
#endif

// block: 4 waves = 256 weight rows (one a lane) of expert blockIdx.y; blockIdx.x: (row group, row chunk)
template <ggml_type T, int NC, int CG, bool PL>
__global__ void __launch_bounds__(64 * kWaves) __attribute__((amdgpu_waves_per_eu(G9V2_WPE)))
mmq_v2_kernel(const uint8_t* __restrict__ w0, size_t expert_bytes, const uint8_t* const* __restrict__ w_ptrs,
              size_t row_bytes, int n_rows_w, int n_sb, const uint8_t* __restrict__ xq, int64_t total_rows,
              const int32_t* __restrict__ bounds, const int32_t* __restrict__ ids, float* __restrict__ dst,
              int64_t ld_dst, int nchmax) {
    using C = Ck<T>;
    constexpr int CPS = C::SB / 64;   // 64-value chunks a superblock
    constexpr int YB = (int) sizeof(block_q8_1_mmq);
    const int e = blockIdx.y;
    // blockIdx.x = row group * nchmax + chunk (chunks fastest), or with nchmax < 0 (n_rg = -nchmax) chunk * n_rg + row
    // group: row groups fastest, so blocks in flight share fewer activation rows (scalar cache)
    int rg, ch;
    if (nchmax > 0) {
        rg = (int) blockIdx.x / nchmax;
        ch = (int) blockIdx.x - rg * nchmax;
    } else {
        ch = (int) blockIdx.x / -nchmax;
        rg = (int) blockIdx.x - ch * -nchmax;
    }
    const int b0 = bounds[e], b1 = bounds[e + 1], r = b1 - b0;
    const int nch = (r + NC - 1) / NC;
    if (ch >= nch) return;
    const int cs = (r + nch - 1) / nch;
    const int r0 = b0 + ch * cs;
    const int nr = min(cs, b1 - r0);
    if (nr <= 0) return;
    __shared__ uint32_t lgrid[C::LDS > 0 ? C::LDS : 1];
    if constexpr (C::LDS > 0) {
        lds_init<T>(lgrid);
        __syncthreads();
    }
    const int rbase = (rg * kWaves + (int) (threadIdx.x >> 6)) * 64;
    if (rbase >= n_rows_w) return;   // the whole wave is past the end
    const int row = rbase + (int) (threadIdx.x & 63);
    const int rrow = row < n_rows_w ? row : n_rows_w - 1;
    gptr p = (gptr) (w_ptrs ? w_ptrs[e] : w0 + (size_t) e * expert_bytes) + (size_t) rrow * row_bytes;
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.f;
    const uint8_t* yb0 = xq + (size_t) r0 * YB;
    const size_t ykb = (size_t) total_rows * YB;
    uint32_t rc[C::NR];
    C::load(p, 0, rc);
    const int nchunks = n_sb * CPS;
    int c = 0;
#pragma unroll 1
    for (int i = 0; i < nchunks; ++i) {
        int cn = c + 1;
        gptr pn = p;
        if (cn == CPS) {
            cn = 0;
            pn = p + C::BS;
        }
        if (i + 1 == nchunks) {   // nothing left: reload this chunk rather than read past the row
            cn = c;
            pn = p;
        }
        uint32_t rn[C::NR];
        C::load(pn, cn, rn);
        int q[16];
        float s[4];
        C::decode(rc, (uint32_t) (uintptr_t) p & 3u, c, q, s, lgrid);
        const uint8_t* yk = yb0 + (size_t) (i >> 1) * ykb;   // block_q8_1_mmq column i / 2 of activation row r0
        const uint8_t* yq = yk + 16 + 64 * (i & 1);
        const uint8_t* ys = yk + 8 * (i & 1);
        int nrl = nr;
        asm volatile("" : "+s"(nrl));   // keep the group tests in the loop (hoisted, they spill SGPRs)
        if constexpr (PL) {
            constexpr int NG = NC / CG;
            YG<CG> ya, yb;
            yload<CG>(ya, yq, ys);
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                if (g * CG < nrl) {
                    __builtin_amdgcn_s_waitcnt(0xC07F);   // lgkmcnt(0): group g's rows are in
                    if (g + 1 < NG) yload<CG>(g & 1 ? ya : yb, yq + (size_t) (g + 1) * CG * YB, ys + (size_t) (g + 1) * CG * YB);
                    __builtin_amdgcn_sched_barrier(0);   // keep the wait and the next loads ahead of this group's math
                    ycomp<C::KIND, C::DS4, CG>(q, s, g & 1 ? yb : ya, acc + g * CG);
                }
            }
        } else {
#pragma unroll
            for (int g = 0; g < NC / CG; ++g)
                if (g * CG < nrl) dotg<C::KIND, C::DS4, CG>(q, s, yq + (size_t) g * CG * YB, ys + (size_t) g * CG * YB, acc + g * CG);
        }
#pragma unroll
        for (int k = 0; k < C::NR; ++k) rc[k] = rn[k];
        p = pn;
        c = cn;
    }
    if (row >= n_rows_w) return;
#pragma unroll
    for (int t = 0; t < NC; ++t)
        if (t < nr) dst[(int64_t) ids[r0 + t] * ld_dst + row] = acc[t];
}

// round 4: Q6_K superblocks (ggml block_q6_K: ql[128], qh[64], scales[16], d fp16) -> kQ6I8, 64 threads a superblock
__global__ void __launch_bounds__(64) q6k_to_i8_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    const int64_t sb = blockIdx.x;
    const uint8_t* b = src + sb * 210;
    uint8_t* o = dst + sb * kQ6I8Bytes;
    const int t = (int) threadIdx.x;   // values 4t .. 4t + 3
    uint32_t w = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = 4 * t + k, n = j >> 7, quarter = (j >> 5) & 3, l = j & 31;
        const uint32_t ql = b[64 * n + l + 32 * (quarter & 1)];
        const uint32_t qh = b[128 + 32 * n + l];
        const int q = (int) (((quarter >> 1) ? (ql >> 4) : (ql & 0xFu)) | (((qh >> (2 * quarter)) & 3u) << 4)) - 32;
        w |= (uint32_t) (uint8_t) (int8_t) q << (8 * k);
    }
    ((uint32_t*) o)[t] = w;
    if (t < 4) {
        uint32_t sc = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) sc |= (uint32_t) b[192 + 4 * t + k] << (8 * k);
        ((uint32_t*) o)[64 + t] = sc;
    }
    if (t == 4) ((uint32_t*) o)[68] = __float_as_uint(h2f_bits((uint32_t) b[208] | ((uint32_t) b[209] << 8)));
}

// per (device, stream): the int8 copy's scratch, grown on demand and freed with the prompt path's contexts
std::mutex g_q6_mu;
std::map<std::pair<int, hipStream_t>, std::pair<void*, size_t>> g_q6_scratch;
int g_q6i8 = -1;   // BASALT_Q6_I8 (default on); test hook set_q6i8

// round 5: converted copies of static weights, per (device, stream), least recently used replaced first
struct Q6Cached {
    const void* w = nullptr;
    size_t bytes = 0, cap = 0;
    void* buf = nullptr;
    uint64_t use = 0;
};
constexpr size_t kQ6Cache = 6;   // a layer's attention matrices (wkv, q_a, q_b, output_a, output_b) and one more
std::map<std::pair<int, hipStream_t>, std::vector<Q6Cached>> g_q6_cache;
uint64_t g_q6_tick = 0;
int g_q6_cache_on = -1;

// The cached copy of `w` (fresh = false: already converted), or a buffer to convert into (fresh = true); nullptr: none.
void* q6_cached(hipStream_t s, const void* w, size_t bytes, bool& fresh) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    std::lock_guard<std::mutex> lk(g_q6_mu);
    std::vector<Q6Cached>& v = g_q6_cache[{dev, s}];
    ++g_q6_tick;
    for (Q6Cached& c : v)
        if (c.w == w && c.bytes == bytes) {
            c.use = g_q6_tick;
            fresh = false;
            return c.buf;
        }
    fresh = true;
    Q6Cached* slot = nullptr;
    if (v.size() < kQ6Cache) {
        v.push_back({});
        slot = &v.back();
    } else {
        for (Q6Cached& c : v)   // the least recently used copy whose buffer fits, else the least recently used
            if (c.cap >= bytes && (!slot || c.use < slot->use)) slot = &c;
        if (!slot) {
            slot = &v[0];
            for (Q6Cached& c : v)
                if (c.use < slot->use) slot = &c;
        }
    }
    if (slot->buf && slot->cap < bytes) {
        // round 5: a cached buffer is only reused for a copy that fits; a bigger one is allocated anew (the old one
        // waits for its last reader on this stream)
        hipStreamSynchronize(s);
        hipFree(slot->buf);
        slot->buf = nullptr;
    }
    if (!slot->buf) {
        if (hipMalloc(&slot->buf, bytes) != hipSuccess) {
            (void) hipGetLastError();
            slot->buf = nullptr;
            slot->w = nullptr;
            slot->bytes = slot->cap = 0;
            return nullptr;
        }
        slot->cap = bytes;
    }
    slot->w = w;
    slot->bytes = bytes;
    slot->use = g_q6_tick;
    return slot->buf;
}

void* q6_scratch(hipStream_t s, size_t bytes) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    std::lock_guard<std::mutex> lk(g_q6_mu);
    auto& e = g_q6_scratch[{dev, s}];
    if (e.second >= bytes) return e.first;
    if (e.first) {
        hipStreamSynchronize(s);
        hipFree(e.first);
        e = {nullptr, 0};
    }
    void* p = nullptr;
    if (hipMalloc(&p, bytes) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    e = {p, bytes};
    return p;
}

int g_variant = -1, g_nc = 0, g_cg = 0, g_pl = 0, g_ord = -1;   // 1: v1 kernel; 2: v2 (BASALT_G906=1|2, BASALT_G906_NC, BASALT_G906_CG)

template <ggml_type T, int NC, int CG, bool PL>
void launch_v2_t(const Product& p, hipStream_t s, int n_sb, size_t row_bytes, int ord) {
    const int nch = (int) ((p.max_rows + NC - 1) / NC);
    const unsigned n_rg = (unsigned) ((p.w_rows + 64 * kWaves - 1) / (64 * kWaves));
    const dim3 grid(n_rg * (unsigned) nch, (unsigned) p.n);
    const int nchmax = ord ? -(int) n_rg : nch;
    mmq_v2_kernel<T, NC, CG, PL><<<grid, 64 * kWaves, 0, s>>>((const uint8_t*) p.w, p.expert_bytes,
                                                          (const uint8_t* const*) p.w_ptrs, row_bytes, (int) p.w_rows,
                                                          n_sb, (const uint8_t*) p.xq, p.total_rows, p.bounds, p.ids,
                                                          p.dst, p.ld_dst, nchmax);
}

// Default schedule (track F microbench, hip/patches/F.md). What decides it is the scalar cache: every block streams its
// activation rows through s_load, so the rows in flight per CU (blocks a CU x rows a block) must stay small:
//  - experts averaging fewer than kV1Rows rows keep v1 (a decode feeds ~as many rows either way; v1's 4 waves a SIMD
//    and unrolled superblock edge it out there);
//  - otherwise NC 64 (32 for Q8_0, whose decode is cheap), CG 2, pipelined loads; row groups fastest for experts (the
//    blocks in flight share their expert chunk's rows), and for dense products when row groups outnumber row chunks.
constexpr int kV1Rows = 18;
template <ggml_type T>
bool pick_v2(const Product& p, int& nc, int& cg, int& pl, int& ord) {
    if (p.n > 1 && p.total_rows < (int64_t) kV1Rows * p.n) return false;
    cg = 2;
    pl = 1;
    nc = T == GGML_TYPE_Q8_0 ? 32 : 64;
    if (p.n > 1) {
        ord = 1;
    } else {
        const int64_t n_rg = (p.w_rows + 64 * kWaves - 1) / (64 * kWaves), nch = (p.max_rows + nc - 1) / nc;
        ord = n_rg >= nch ? 1 : 0;
    }
    return true;
}

template <ggml_type T>
bool launch_v2(const Product& p, hipStream_t s) {
    using C = Ck<T>;
    if (p.w_cols % C::SB != 0 || p.max_rows <= 0) return false;
    if (C::DS4 != (mmq_get_q8_1_ds_layout(T) == MMQ_Q8_1_DS_LAYOUT_DS4)) return false;
    if (((uintptr_t) p.w & 1) != 0) return false;   // 2-byte fields must not straddle dwords
    if (p.n > 65535) return false;
    const int n_sb = (int) (p.w_cols / C::SB);
    const size_t row_bytes = (size_t) n_sb * C::BS;
    int nc = g_nc, cg = g_cg, pl = g_pl, ord = g_ord < 0 ? 0 : g_ord;
    if (nc == 0 && !pick_v2<T>(p, nc, cg, pl, ord)) return false;
    if (cg == 0) cg = 2;
    if (pl && nc == 64) launch_v2_t<T, 64, 2, true>(p, s, n_sb, row_bytes, ord);
    else if (pl) launch_v2_t<T, 32, 2, true>(p, s, n_sb, row_bytes, ord);
    else if (nc == 64 && cg == 4) launch_v2_t<T, 64, 4, false>(p, s, n_sb, row_bytes, ord);
    else if (nc == 64) launch_v2_t<T, 64, 2, false>(p, s, n_sb, row_bytes, ord);
    else if (cg == 4) launch_v2_t<T, 32, 4, false>(p, s, n_sb, row_bytes, ord);
    else launch_v2_t<T, 32, 2, false>(p, s, n_sb, row_bytes, ord);
    return true;
}

template <ggml_type T>
bool launch_any(const Product& p, hipStream_t s) {
    if (g_variant < 0) {
        const char* v = std::getenv("BASALT_G906");
        g_variant = v && *v == '1' ? 1 : 2;
        if (const char* n = std::getenv("BASALT_G906_NC")) g_nc = std::atoi(n);
        if (const char* n = std::getenv("BASALT_G906_CG")) g_cg = std::atoi(n);
        if (const char* n = std::getenv("BASALT_G906_PL")) g_pl = std::atoi(n);
        if (const char* n = std::getenv("BASALT_G906_ORD")) g_ord = std::atoi(n);
    }
    if constexpr (T == GGML_TYPE_Q6_K) {   // round 4: the v2 products on a transient int8 copy
        if (g_q6i8 < 0) {
            const char* e = std::getenv("BASALT_Q6_I8");
            g_q6i8 = e && *e ? std::atoi(e) : 1;
        }
        int nc = 0, cg = 0, pl = 0, ord = 0;
        const int n_sb = (int) (p.w_cols / 256);
        const size_t row_bytes = (size_t) n_sb * 210;
        if (g_q6i8 && g_variant == 2 && g_nc == 0 && !p.w_ptrs && p.w_cols % 256 == 0 && p.max_rows >= 256 &&
            (p.n == 1 || p.expert_bytes == (size_t) p.w_rows * row_bytes) && pick_v2<T>(p, nc, cg, pl, ord) &&
            nc == 64 && cg == 2 && pl) {
            const int64_t sbs = (int64_t) p.n * p.w_rows * n_sb;
            if (g_q6_cache_on < 0) {
                const char* e = std::getenv("BASALT_Q6_CACHE");
                g_q6_cache_on = !(e && e[0] == '0');
            }
            bool fresh = true;
            void* sc = p.w_static && g_q6_cache_on ? q6_cached(s, p.w, (size_t) sbs * kQ6I8Bytes, fresh) : nullptr;
            if (!sc) {
                fresh = true;
                sc = q6_scratch(s, (size_t) sbs * kQ6I8Bytes);
            }
            if (sc) {
                if (fresh) q6k_to_i8_kernel<<<(unsigned) sbs, 64, 0, s>>>((const uint8_t*) p.w, (uint8_t*) sc);
                Product q = p;
                q.w = sc;
                q.expert_bytes = (size_t) p.w_rows * n_sb * kQ6I8Bytes;
                // NC 32 for matrices of <= 2304 rows (attn_kv 0.79 -> 0.45 ms, q_a 0.89 -> 0.69, shexp gate/up 1.58 -> 1.15,
                // attn_output_a's 8 x 1024 3.59 -> 3.41 at 1024 rows), NC 64 above (q_b 4.87 vs 6.56, output_b 4.60 vs 6.22);
                // BASALT_Q6_I8=2 / 3 forces 32 / 64
                const bool nc32 = g_q6i8 == 2 || (g_q6i8 == 1 && p.w_rows <= 2304);
                if (nc32) launch_v2_t<kQ6I8, 32, 2, true>(q, s, n_sb, (size_t) n_sb * kQ6I8Bytes, ord);
                else launch_v2_t<kQ6I8, 64, 2, true>(q, s, n_sb, (size_t) n_sb * kQ6I8Bytes, ord);
                return true;
            }
        }
    }
    if (g_variant == 2 && launch_v2<T>(p, s)) return true;
    return launch_t<T>(p, s);
}

}  // namespace

bool supported(int t) {
    switch ((ggml_type) t) {
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

// test hook (round 4): the Q6_K int8 copy on / off
void set_q6i8(int on) { g_q6i8 = on; }

// round 4: frees the int8 copies' scratch of the current device (the prompt path's contexts close)
void release_scratch() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return;
    std::lock_guard<std::mutex> lk(g_q6_mu);
    for (auto it = g_q6_cache.begin(); it != g_q6_cache.end();) {
        if (it->first.first == dev) {
            hipStreamSynchronize(it->first.second);
            for (Q6Cached& c : it->second)
                if (c.buf) hipFree(c.buf);
            it = g_q6_cache.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_q6_scratch.begin(); it != g_q6_scratch.end();) {
        if (it->first.first == dev) {
            if (it->second.first) {
                hipStreamSynchronize(it->first.second);
                hipFree(it->second.first);
            }
            it = g_q6_scratch.erase(it);
        } else {
            ++it;
        }
    }
}

// test hook: 1 = v1 kernel, 2 = v2; nc 0 = default schedule; cg = CG + 10 PL + 100 (order + 1)
void set_variant(int v, int nc, int cg) {
    g_variant = v;
    g_nc = nc;
    g_cg = cg % 10;
    g_pl = cg / 10 % 10;
    g_ord = cg >= 100 ? cg / 100 - 1 : -1;
}

bool run(const Product& p, void* stream) {
    const hipStream_t s = (hipStream_t) stream;
    switch ((ggml_type) p.type) {
        case GGML_TYPE_IQ1_S: return launch_any<GGML_TYPE_IQ1_S>(p, s);
        case GGML_TYPE_IQ1_M: return launch_any<GGML_TYPE_IQ1_M>(p, s);
        case GGML_TYPE_IQ2_XXS: return launch_any<GGML_TYPE_IQ2_XXS>(p, s);
        case GGML_TYPE_IQ2_XS: return launch_any<GGML_TYPE_IQ2_XS>(p, s);
        case GGML_TYPE_Q4_K: return launch_any<GGML_TYPE_Q4_K>(p, s);
        case GGML_TYPE_Q5_K: return launch_any<GGML_TYPE_Q5_K>(p, s);
        case GGML_TYPE_Q6_K: return launch_any<GGML_TYPE_Q6_K>(p, s);
        case GGML_TYPE_Q8_0: return launch_any<GGML_TYPE_Q8_0>(p, s);
        default: return false;
    }
}

}  // namespace basalt::prefill::mmq::g906
