// SPDX-License-Identifier: MIT
// Third-party notice (see THIRD_PARTY_NOTICES.md):
//   The ROW kernel decoders and header sharing are derived from the gfx906 llama.cpp patch in mi50-playground
//   (https://github.com/G0ldd1/mi50-playground, ggml/src/ggml-cuda/g906-mmvq.cuh; repository MIT License,
//   Copyright (c) 2026 Peasant Smith and the Project Maya contributors, Copyright (c) 2026 Niko1221 and the Strata
//   contributors), as ported to ruby-gfx906 (https://github.com/G0ldd1/ruby-gfx906, src/kernels/mv_row.inc),
//   Copyright (c) 2026 G0ldd1, MIT License. That code carries Copyright (c) 2023-2026 The ggml authors, MIT License.
//   Modifications for Basalt-gfx906 are distributed under the MIT License, as Basalt (LICENSE).
//
// g906_mv.cuh - gfx906 (wave64) decode matvec kernels for Q5_K, Q6_K and Q8_0 on row-major GGUF weights and Q8_1
// activations. Included by g906_mv.cu inside basalt::kernels::(anonymous).
//
// The per-chunk decoders and the header sharing are the ROW kernel of the llama.cpp gfx906 patch
// (G0ldd1/mi50-playground, ggml/src/ggml-cuda/g906-mmvq.cuh) as ported to ruby-gfx906 (src/kernels/mv_row.inc);
// Q8_0, the row slots and the block-diagonal (grouped) mode are new here.
// Copyright (c) 2023-2026 The ggml authors. MIT License (see native_mmvq.cu).
//
// Layout. A lane owns one 32-weight chunk of a row (chunk c of super-block sb: c = 0..7; for Q8_0 a "super-block" is 8
// consecutive 34-byte blocks), holds that chunk's activations for all NC columns in registers, and reads the chunk
// of each of its R rows. The 8 lanes of a super-block share its header (scales, d) through shuffles: each loads one
// dword of it. A row of K weights has nch = K / 32 chunks; a slot of sw = round8(nch / CPT) lanes covers one row
// (CPT chunks a lane), and a block holds S slots side by side (S * sw threads), so a short row (K 1280: 40 lanes,
// K 2304: 72) does not leave most of a wave idle. Slot s of block b takes rows (b * S + s) * R .. + R - 1.
//
// Reduction. Each lane's R x NC partials are summed over its 8-lane group by a reduce-scatter (rounds 4, 2, 1: every
// add is own + partner, the same tree as an all-reduce, whatever R x NC is), the groups' sums go to LDS, and one
// thread a (row, column) adds its slot's sw / 8 group sums in group order. A row's value therefore depends only on
// K (nch, sw) - not on R, S or NC: every column of an NC-column call is bitwise the one-column call's, and the grouped
// mode is bitwise the per-group calls.
//
// The integer dot of a chunk is order-free; the float math per 16 (Q6_K) / 32 (Q5_K pair, Q8_0) weights is
// d_x * d_w * scale * isum as in ggml's dequantized dot (Q6_K's q - 32 comes off as 32 * the activation sum,
// Q5_K's min as dmin * m * the activation sum: exact integers).
namespace g906 {

typedef unsigned int u4v __attribute__((ext_vector_type(4)));

struct Q81 {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ int dot4(int a, int b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
// loads at 2- or 4-byte aligned addresses (gfx9 unaligned mode, as ruby-gfx906 does)
__device__ __forceinline__ u4v ld16(const void* p) { return *(const u4v*) p; }
__device__ __forceinline__ uint32_t ld4(const void* p) { return *(const uint32_t*) p; }
__device__ __forceinline__ uint32_t ld2(const void* p) { return *(const unsigned short*) p; }
__device__ __forceinline__ float h2f_lo(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) (w & 0xffffu))); }
__device__ __forceinline__ float h2f_hi(uint32_t w) { return h2f_lo(w >> 16); }
__device__ __forceinline__ int isum16(const u4v a) {
    int s = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) s = dot4(0x01010101, (int) a[k], s);
    return s;
}

// ---- Q5_K / (Q4_K) activations: 16 values of q8_1 block 2p at l0 and of block 2p + 1 (p = c / 2, l0 = 16 (c % 2))
struct YK {
    u4v a, b;
    float da, db;
    int sa, sb;
};
__device__ __forceinline__ void load_yk(const Q81* y, int c, YK& v) {
    const int p = c >> 1, l0 = (c & 1) * 16;
    const Q81* ya = y + 2 * p;
    v.a = ld16(ya->qs + l0);
    v.b = ld16(ya[1].qs + l0);
    v.da = __low2float(ya->ds);
    v.db = __low2float(ya[1].ds);
    v.sa = isum16(v.a);
    v.sb = isum16(v.b);
}

// Q5_K: 176-byte super-block (dm, scales[12], qh[32], qs[128]); chunk c = qs bytes 16c..: low nibbles sub-block 2p,
// high 2p + 1 (p = c / 2), 5th bit from qh[l0 + i] bits 2p / 2p + 1.
struct Q5K {
    static constexpr int BS = 176;
    typedef YK Y;
    struct Wr { uint32_t hd, qhd; u4v q; };   // header dword (c & 3), qh dword c (of 8), quants
    struct W { u4v h, qh, q; };
    struct S { float d, dmin; int sa, ma, sb, mb, ja; };
    static __device__ __forceinline__ void load_y(const Q81* y, int c, Y& v) { load_yk(y, c, v); }
    static __device__ __forceinline__ void load(const uint8_t* blk, int c, Wr& w) {
        w.hd = ld4(blk + 4 * (c & 3));
        w.qhd = ld4(blk + 16 + 4 * c);
        w.q = ld16(blk + 48 + 16 * c);
    }
    static __device__ __forceinline__ void full(const Wr& r, int base, int c, W& w) {
        w.h[0] = __shfl(r.hd, base + 0, 64); w.h[1] = __shfl(r.hd, base + 1, 64);
        w.h[2] = __shfl(r.hd, base + 2, 64); w.h[3] = __shfl(r.hd, base + 3, 64);
        const int o = (c & 1) * 4;
        w.qh[0] = __shfl(r.qhd, base + o + 0, 64); w.qh[1] = __shfl(r.qhd, base + o + 1, 64);
        w.qh[2] = __shfl(r.qhd, base + o + 2, 64); w.qh[3] = __shfl(r.qhd, base + o + 3, 64);
        w.q = r.q;
    }
    static __device__ __forceinline__ void prep(const W& w, int c, S& s) {
        auto byte = [&](int k) {
            const uint32_t x = k < 4 ? w.h[1] : k < 8 ? w.h[2] : w.h[3];
            return (int) ((x >> (8 * (k & 3))) & 255u);
        };
        auto smin = [&](int j, int& sc, int& m) {
            if (j < 4) { sc = byte(j) & 63; m = byte(j + 4) & 63; }
            else { sc = (byte(j + 4) & 15) | ((byte(j - 4) >> 6) << 4); m = (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4); }
        };
        const int p = c >> 1;
        smin(2 * p, s.sa, s.ma);
        smin(2 * p + 1, s.sb, s.mb);
        s.d = h2f_lo(w.h[0]);
        s.dmin = h2f_hi(w.h[0]);
        s.ja = 2 * p;
    }
    static __device__ __forceinline__ void dec(const W& w, const S& s, int (&g)[8]) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = (int) w.q[k], h = (int) w.qh[k];
            g[k] = (q & 0x0F0F0F0F) | (((h >> s.ja) & 0x01010101) << 4);
            g[4 + k] = ((q >> 4) & 0x0F0F0F0F) | (((h >> (s.ja + 1)) & 0x01010101) << 4);
        }
    }
    static __device__ __forceinline__ float comb(int ia, int ib, const S& s, const Y& v) {
        return v.da * (s.d * (float) (s.sa * ia) - s.dmin * (float) (s.ma * v.sa)) +
               v.db * (s.d * (float) (s.sb * ib) - s.dmin * (float) (s.mb * v.sb));
    }
};

// Q6_K: 210-byte super-block (ql[128], qh[64], scales[16] int8, d). Chunk c: n = c / 4, sub = c % 4; ql bytes
// 64n + 16sub..: low nibbles weights 128n + 16sub + i, high 128n + 64 + 16sub + i; their 2 high bits from
// qh[32n + 16(sub & 1) + i] at shifts 2(sub >> 1) and 2(sub >> 1) + 4; scales 8n + sub and 8n + 4 + sub. q in 0..63, the
// -32 comes off as 32 x the activation sum.
struct Q6K {
    static constexpr int BS = 210;
    struct Y { u4v a, b; float da, db; int sa, sb; };
    struct Wr { uint32_t hd; u4v qh, q; };   // lanes 0..3: scales dword c; lanes 4..7: d
    struct W { u4v sc; uint32_t dd; u4v qh, q; };
    struct S { float fa, fb; int sh; };
    static __device__ __forceinline__ void load_y(const Q81* y, int c, Y& v) {
        const int n = c >> 2, sub = c & 3, off = 16 * (sub & 1);
        const Q81* ya = y + 4 * n + (sub >> 1);
        const Q81* yb = ya + 2;
        v.a = ld16(ya->qs + off);
        v.b = ld16(yb->qs + off);
        v.da = __low2float(ya->ds);
        v.db = __low2float(yb->ds);
        v.sa = isum16(v.a);
        v.sb = isum16(v.b);
    }
    static __device__ __forceinline__ void load(const uint8_t* blk, int c, Wr& w) {
        const int n = c >> 2, sub = c & 3;
        w.hd = c < 4 ? ld4(blk + 192 + 4 * c) : ld2(blk + 208);
        w.qh = ld16(blk + 128 + 32 * n + 16 * (sub & 1));
        w.q = ld16(blk + 64 * n + 16 * sub);
    }
    static __device__ __forceinline__ void full(const Wr& r, int base, int, W& w) {
        w.sc[0] = __shfl(r.hd, base + 0, 64); w.sc[1] = __shfl(r.hd, base + 1, 64);
        w.sc[2] = __shfl(r.hd, base + 2, 64); w.sc[3] = __shfl(r.hd, base + 3, 64);
        w.dd = __shfl(r.hd, base + 4, 64);
        w.qh = r.qh;
        w.q = r.q;
    }
    static __device__ __forceinline__ void prep(const W& w, int c, S& s) {
        const int n = c >> 2, sub = c & 3;
        const int ka = 8 * n + sub, kb = ka + 4;
        const int sa = (int) (int8_t) (w.sc[ka >> 2] >> (8 * (ka & 3)));
        const int sb = (int) (int8_t) (w.sc[kb >> 2] >> (8 * (kb & 3)));
        const float d = h2f_lo(w.dd);
        s.fa = d * (float) sa;
        s.fb = d * (float) sb;
        s.sh = 2 * (sub >> 1);
    }
    static __device__ __forceinline__ void dec(const W& w, const S& s, int (&g)[8]) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = (int) w.q[k], h = (int) (w.qh[k] >> s.sh);
            g[k] = (q & 0x0F0F0F0F) | ((h & 0x03030303) << 4);
            g[4 + k] = ((q >> 4) & 0x0F0F0F0F) | (((h >> 4) & 0x03030303) << 4);
        }
    }
    static __device__ __forceinline__ float comb(int ia, int ib, const S& s, const Y& v) {
        return v.da * s.fa * (float) (ia - 32 * v.sa) + v.db * s.fb * (float) (ib - 32 * v.sb);
    }
};

// Q8_0: 34-byte blocks (d, qs[32]); chunk c of "super-block" sb = block 8 sb + c, its activations = q8_1 block 8 sb + c.
struct Q80 {
    static constexpr int BS = 8 * 34;
    struct Y { u4v a, b; float d; };
    struct Wr { uint32_t d; u4v q0, q1; };
    typedef Wr W;
    struct S { float d; };
    static __device__ __forceinline__ void load_y(const Q81* y, int c, Y& v) {
        const Q81* yc = y + c;
        v.a = ld16(yc->qs);
        v.b = ld16(yc->qs + 16);
        v.d = __low2float(yc->ds);
    }
    static __device__ __forceinline__ void load(const uint8_t* blk, int c, Wr& w) {
        const uint8_t* b = blk + 34 * c;
        w.d = ld2(b);
        w.q0 = ld16(b + 2);
        w.q1 = ld16(b + 18);
    }
    static __device__ __forceinline__ void full(const Wr& r, int, int, W& w) { w = r; }
    static __device__ __forceinline__ void prep(const W& w, int, S& s) { s.d = h2f_lo(w.d); }
    static __device__ __forceinline__ void dec(const W& w, const S&, int (&g)[8]) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { g[k] = (int) w.q0[k]; g[4 + k] = (int) w.q1[k]; }
    }
    static __device__ __forceinline__ float comb(int ia, int ib, const S& s, const Y& v) { return s.d * v.d * (float) (ia + ib); }
};

template <class Q>
__device__ __forceinline__ float dotd(const int (&g)[8], const typename Q::S& s, const typename Q::Y& v) {
    int ra = 0, rb = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        ra = dot4(g[k], (int) v.a[k], ra);
        rb = dot4(g[4 + k], (int) v.b[k], rb);
    }
    return Q::comb(ra, rb, s, v);
}

// reduce-scatter of M partials over the 8 lanes of a group (rounds O = 4, 2, 1); idx: the first partial this lane
// ends with (M / 8 of them when M >= 8, else 1, held by every lane of its 8 / M subgroup)
template <int M, int O> struct rs8 {
    static __device__ __forceinline__ void go(float* v, int lane, int& idx) {
        if constexpr (O > 0) {
            if constexpr (M > 1) {
                constexpr int h = M / 2;
                const bool hi = (lane & O) != 0;
#pragma unroll
                for (int i = 0; i < h; ++i) {
                    const float keep = hi ? v[h + i] : v[i];
                    const float send = hi ? v[i] : v[h + i];
                    v[i] = keep + __shfl_xor(send, O, 64);
                }
                idx += hi ? h : 0;
                rs8<h, O / 2>::go(v, lane, idx);
            } else {
                v[0] += __shfl_xor(v[0], O, 64);
                rs8<1, O / 2>::go(v, lane, idx);
            }
        }
    }
};
template <int M> struct rs8<M, 0> {
    static __device__ __forceinline__ void go(float*, int, int&) {}
};

constexpr int pow2_ceil(int n) { return n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : n <= 16 ? 16 : n <= 32 ? 32 : 64; }

// the loads above it stay above it: the scheduler would otherwise sink each load next to its first use (measured on
// Q8_0: load, wait, dot, load, ... - one load in flight a lane, 2x slower)
__device__ __forceinline__ void loads_issued() { __builtin_amdgcn_sched_barrier(0); }

// the 8-lane reduce-scatter of a lane's M partials, then its share parked in LDS at pg[off + ...]
template <int M>
__device__ __forceinline__ void park(float (&v)[pow2_ceil(M)], int lane, float* pg) {
    constexpr int P = pow2_ceil(M);
    int idx = 0;
    rs8<P, 4>::go(v, lane, idx);
    constexpr int HOLD = P >= 8 ? P / 8 : 1;
    if (P >= 8 || (lane & (8 / P - 1)) == 0) {
#pragma unroll
        for (int i = 0; i < HOLD; ++i)
            if (idx + i < M) pg[idx + i] = v[i];
    }
}

// Two matrices of one shape on one input in one launch: rows [0, nsplit) are vx / dst, rows [nsplit, nrows) are
// vx2 / dst2 (their row r - nsplit). nsplit = nrows: one matrix.
struct Pair {
    const uint8_t* vx2;
    float* dst2;
    int nsplit;
    const int32_t* rmap;   // weight row of output row r: rmap[r] (one matrix, no pair); null: r
};
__device__ __forceinline__ const uint8_t* wrow(const uint8_t* vx, const Pair& pr, int row, int row_bytes) {
    if (pr.rmap) return vx + (size_t) pr.rmap[row] * row_bytes;
    return row < pr.nsplit ? vx + (size_t) row * row_bytes : pr.vx2 + (size_t) (row - pr.nsplit) * row_bytes;
}

// a slot's row sums: (row, column) e of slot s adds its slot's sw / 8 group sums in group order; part rows of n0
__device__ __forceinline__ void finish(const float* part, float* __restrict__ dst, const Pair& pr, int n0, int nc,
                                       int rows_slot, int sw, int S, int nrows, int os_col) {
    const int gps = sw >> 3;
    for (int o = (int) threadIdx.x; o < S * n0; o += (int) blockDim.x) {
        const int s = o / n0, e = o - s * n0, r = e / nc, j = e - r * nc;
        const int row = ((int) blockIdx.x * S + s) * rows_slot + r;
        if (row < nrows) {
            const float* p = part + (size_t) s * gps * n0 + e;
            float a = 0.0f;
            for (int q = 0; q < gps; ++q) a += p[q * n0];
            float* o2 = row < pr.nsplit ? dst + row : pr.dst2 + (row - pr.nsplit);
            o2[(size_t) j * os_col] = a;
        }
    }
}

// One column (NC 1) or a few: R rows a slot, all their weights loaded before any math.
// nch: chunks a row; sw: lanes a slot (a multiple of 8, >= nch / CPT); blockDim.x = S * sw.
// Row r (global) uses activation column j at y + (r / grp) * ys_grp + j * ys_col (q8_1 blocks; grp 0: no groups) and writes
// dst[j * os_col + r]; a slot's rows must share r / grp.
template <class Q, int NC, int R, int CPT, int MAXT>
__global__ void __launch_bounds__(MAXT) mv_kernel(const uint8_t* __restrict__ vx, const Q81* __restrict__ y,
                                                  float* __restrict__ dst, int nch, int sw, int nrows, int row_bytes,
                                                  int ys_col, int os_col, int grp, int ys_grp, Pair pr) {
    extern __shared__ float part[];
    constexpr int N0 = R * NC;
    const int t = threadIdx.x, lane = t & 63, base = lane & ~7;
    const int S = (int) blockDim.x / sw;
    const int slot = t / sw, sl = t - slot * sw;
    const int row0 = ((int) blockIdx.x * S + slot) * R;
    pdl_wait();
    const Q81* yg = y + (size_t) (grp > 0 ? min(row0, nrows - 1) / grp : 0) * ys_grp;
    typename Q::Y Y[CPT][NC];
    int cc[CPT], sbk[CPT];
    bool live[CPT];
#pragma unroll
    for (int k = 0; k < CPT; ++k) {
        const int i = sl + sw * k;
        live[k] = i < nch;
        const int ic = live[k] ? i : nch - 1;
        cc[k] = ic & 7;
        sbk[k] = ic >> 3;
#pragma unroll
        for (int j = 0; j < NC; ++j) Q::load_y(yg + (size_t) j * ys_col + sbk[k] * 8, cc[k], Y[k][j]);
    }
    typename Q::Wr W[R][CPT];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint8_t* wx = wrow(vx, pr, min(row0 + r, nrows - 1), row_bytes);
#pragma unroll
        for (int k = 0; k < CPT; ++k) Q::load(wx + (size_t) sbk[k] * Q::BS, cc[k], W[r][k]);
    }
    loads_issued();
    constexpr int P = pow2_ceil(N0);
    float v[P];
#pragma unroll
    for (int i = 0; i < P; ++i) v[i] = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int k = 0; k < CPT; ++k) {
            typename Q::W w;
            typename Q::S sc;
            Q::full(W[r][k], base, cc[k], w);
            Q::prep(w, cc[k], sc);
            int g[8];
            Q::dec(w, sc, g);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float d = dotd<Q>(g, sc, Y[k][j]);
                v[r * NC + j] += live[k] ? d : 0.0f;
            }
        }
    }
    park<N0>(v, lane, part + (t >> 3) * N0);
    __syncthreads();
    finish(part, dst, pr, N0, NC, R, sw, S, nrows, os_col);
}

// NC columns (2..8), one chunk a lane (nch <= 256): a slot takes rt rows (rt a multiple of RU), RU at a time; the next
// RU rows' weights are loaded before the current RU rows' math, the activations once for all rt rows. Each RU group's
// partials are reduced over the 8-lane groups at once and parked in LDS, so the registers do not grow with rt.
// Bitwise the CPT 1 mv_kernel's row values (same chunk a lane, same trees).
template <class Q, int NC, int RU, int MAXT>
__global__ void __launch_bounds__(MAXT) mvn_kernel(const uint8_t* __restrict__ vx, const Q81* __restrict__ y,
                                                   float* __restrict__ dst, int nch, int sw, int nrows, int row_bytes,
                                                   int ys_col, int os_col, int grp, int ys_grp, int rt, Pair pr) {
    extern __shared__ float part[];
    const int t = threadIdx.x, lane = t & 63, base = lane & ~7;
    const int S = (int) blockDim.x / sw;
    const int slot = t / sw, sl = t - slot * sw;
    const int row0 = ((int) blockIdx.x * S + slot) * rt;
    pdl_wait();
    const Q81* yg = y + (size_t) (grp > 0 ? min(row0, nrows - 1) / grp : 0) * ys_grp;
    const bool live = sl < nch;
    const int ic = live ? sl : nch - 1;
    const int cc = ic & 7, sbk = ic >> 3;
    typename Q::Y Y[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) Q::load_y(yg + (size_t) j * ys_col + sbk * 8, cc, Y[j]);
    const size_t cof = (size_t) sbk * Q::BS;
    typename Q::Wr W[RU];
#pragma unroll
    for (int u = 0; u < RU; ++u) Q::load(wrow(vx, pr, min(row0 + u, nrows - 1), row_bytes) + cof, cc, W[u]);
    const int n0 = rt * NC;
    float* pg = part + (t >> 3) * n0;
    for (int rr = 0; rr < rt; rr += RU) {
        typename Q::Wr Wn[RU];
        const bool more = rr + RU < rt;
        if (more) {
#pragma unroll
            for (int u = 0; u < RU; ++u)
                Q::load(wrow(vx, pr, min(row0 + rr + RU + u, nrows - 1), row_bytes) + cof, cc, Wn[u]);
        }
        loads_issued();
        constexpr int M = RU * NC;
        float v[pow2_ceil(M)];
#pragma unroll
        for (int i = 0; i < pow2_ceil(M); ++i) v[i] = 0.0f;
#pragma unroll
        for (int u = 0; u < RU; ++u) {
            typename Q::W w;
            typename Q::S sc;
            Q::full(W[u], base, cc, w);
            Q::prep(w, cc, sc);
            int g[8];
            Q::dec(w, sc, g);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float d = dotd<Q>(g, sc, Y[j]);
                v[u * NC + j] += live ? d : 0.0f;
            }
        }
        park<M>(v, lane, pg + rr * NC);
        if (more) {
#pragma unroll
            for (int u = 0; u < RU; ++u) W[u] = Wn[u];
        }
    }
    __syncthreads();
    finish(part, dst, pr, n0, NC, rt, sw, S, nrows, os_col);
}

}  // namespace g906
