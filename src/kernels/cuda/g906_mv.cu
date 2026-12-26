// SPDX-License-Identifier: MIT
// Third-party notice: part of the gfx906 matvec derived from mi50-playground / ruby-gfx906 (MIT) and ggml (MIT,
// Copyright (c) 2023-2026 The ggml authors); see src/kernels/cuda/g906_mv.cuh and THIRD_PARTY_NOTICES.md.
// g906_mv.cu - gfx906 (wave64) decode matvec for Q5_K, Q6_K and Q8_0 (include/basalt/kernels/g906_mv.hpp).
// Kernels in g906_mv.cuh. MIT License, Copyright (c) 2023-2026 The ggml authors (see native_mmvq.cu).
//
// Built without -ffast-math and with FMA contraction only inside an expression: reassociation or cross-statement
// contraction would let the compiler order a row's sums differently in the 1-column and the NC-column kernels, and
// the multi-column contract (every column bitwise the 1-column call's) would hold only by luck.
#include "basalt/kernels/g906_mv.hpp"
#include "basalt/kernels/pdl.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

#pragma clang fp contract(on)

namespace basalt::kernels {
namespace {

#include "g906_mv.cuh"

int g_on = -1;

int env_int(const char* n, int d) {
    const char* e = std::getenv(n);
    return e && *e ? std::atoi(e) : d;
}

struct Plan {
    int nch, cpt, sw, S, maxt;
    int R;        // 1 column: rows a slot (all loaded at once)
    int rt, ru;   // 2+ columns: rows a slot, rows a step
    g906::Pair pr;   // the second matrix (rows from pr.nsplit on), or nsplit = rows
};

int pow2_floor(int n) {
    int p = 1;
    while (p * 2 <= n) p *= 2;
    return p;
}

// rows a slot for 1 column (isolated benchmark on the DeepSeek-V4.1 shapes, MI50)
int default_r(int type, int N) {
    if (type == 8) return N >= 2048 ? 8 : 2;   // Q8_0 5120 x 2304: 532 GB/s at 8 rows, 490 at 2
    if (N < 4096) return 2;
    if (type == 14 && N >= 65536) return 8;
    return 4;
}

// slots a block: the most lanes busy per launched wave, then the most slots
int pick_s(int sw, int maxt) {
    int best = 1;
    double bu = 0.0;
    for (int s = 1; s * sw <= maxt; ++s) {
        const int thr = s * sw;
        const double u = double(thr) / double((thr + 63) / 64 * 64);
        if (u >= bu - 1e-9) {
            bu = u;
            best = s;
        }
    }
    return best;
}

bool make_plan(int type, int K, int N, int nc, int group_rows, Plan& p) {
    if (type != 8 && type != 13 && type != 14) return false;
    if (K <= 0 || N <= 0 || nc < 1 || nc > 8) return false;
    if (K % (type == 8 ? 32 : 256)) return false;
    p.nch = K / 32;
    p.cpt = (p.nch + 255) / 256;
    if (p.cpt > 2 || (p.cpt > 1 && nc > 1)) return false;
    p.sw = ((p.nch + p.cpt - 1) / p.cpt + 7) / 8 * 8;
    static const int maxt_env = env_int("BASALT_G906_MAXT", 256);
    p.maxt = nc == 1 && p.cpt == 1 && maxt_env == 512 ? 512 : 256;
    static const int s_env = env_int("BASALT_G906_S", 0);
    p.S = s_env > 0 ? std::max(1, std::min(s_env, p.maxt / p.sw)) : pick_s(p.sw, p.maxt);
    static const int r_env = env_int("BASALT_G906_R", 0);
    p.R = std::min(8, pow2_floor(r_env > 0 ? r_env : default_r(type, N)));
    if (group_rows > 0)
        while (p.R > 1 && group_rows % p.R) p.R /= 2;
    static const int ru_env = env_int("BASALT_G906_RU", 0);
    p.ru = ru_env == 2 ? 2 : 1;   // 2 rows a step measured 0-10% slower at 2-8 columns
    static const int rt_env = env_int("BASALT_G906_RT", 0);
    // rows a slot: the most (up to 32) that still leave ~150 blocks (2.5 a CU): q_b / wo_b / LM head 32, shared expert 8
    p.rt = rt_env > 0 ? pow2_floor(rt_env) : std::max(1, std::min(32, pow2_floor(N / (p.S * 150))));
    p.rt = std::max(p.rt, p.ru);
    while (p.rt > p.ru && size_t(p.S * p.sw / 8) * p.rt * nc * 4 > 32768) p.rt /= 2;   // LDS
    if (group_rows > 0) {   // a slot's rows in one group
        while (p.rt > 1 && group_rows % p.rt) p.rt /= 2;
        if (p.rt % p.ru) p.ru = 1;
    }
    return true;
}

template <class Q, int R, int CPT, int MAXT>
void launch1(const void* w, const void* x, float* y, const Plan& p, int N, int rb, int ys_col, int os_col, int grp,
             int ys_grp, hipStream_t s) {
    const int rows_blk = p.S * R;
    const unsigned grid = unsigned((N + rows_blk - 1) / rows_blk);
    const size_t smem = size_t(p.S * p.sw / 8) * R * sizeof(float);
    g906::mv_kernel<Q, 1, R, CPT, MAXT><<<grid, p.S * p.sw, smem, s>>>(
        static_cast<const uint8_t*>(w), static_cast<const g906::Q81*>(x), y, p.nch, p.sw, N, rb, ys_col, os_col, grp,
        ys_grp, p.pr);
}

template <class Q, int CPT, int MAXT>
bool by_r(const void* w, const void* x, float* y, const Plan& p, int N, int rb, int ys_col, int os_col, int grp,
          int ys_grp, hipStream_t s) {
    switch (p.R) {
    case 1: launch1<Q, 1, CPT, MAXT>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s); return true;
    case 2: launch1<Q, 2, CPT, MAXT>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s); return true;
    case 4: launch1<Q, 4, CPT, MAXT>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s); return true;
    case 8: launch1<Q, 8, CPT, MAXT>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s); return true;
    default: return false;
    }
}

template <class Q, int NC, int RU>
void launchn(const void* w, const void* x, float* y, const Plan& p, int N, int rb, int ys_col, int os_col, int grp,
             int ys_grp, hipStream_t s) {
    const int rows_blk = p.S * p.rt;
    const unsigned grid = unsigned((N + rows_blk - 1) / rows_blk);
    const size_t smem = size_t(p.S * p.sw / 8) * p.rt * NC * sizeof(float);
    g906::mvn_kernel<Q, NC, RU, 256><<<grid, p.S * p.sw, smem, s>>>(
        static_cast<const uint8_t*>(w), static_cast<const g906::Q81*>(x), y, p.nch, p.sw, N, rb, ys_col, os_col, grp,
        ys_grp, p.rt, p.pr);
}

template <class Q, int NC>
bool by_ru(const void* w, const void* x, float* y, const Plan& p, int N, int rb, int ys_col, int os_col, int grp,
           int ys_grp, hipStream_t s) {
    if (p.ru == 2) launchn<Q, NC, 2>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    else launchn<Q, NC, 1>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    return true;
}

template <class Q>
bool by_nc(int nc, const void* w, const void* x, float* y, const Plan& p, int N, int rb, int ys_col, int os_col,
           int grp, int ys_grp, hipStream_t s) {
    switch (nc) {
    case 1:
        if (p.cpt == 2) return by_r<Q, 2, 256>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
        if (p.maxt == 512) return by_r<Q, 1, 512>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
        return by_r<Q, 1, 256>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    case 2: return by_ru<Q, 2>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    case 3: return by_ru<Q, 3>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    case 4: return by_ru<Q, 4>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    case 5: return by_ru<Q, 5>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    case 6: return by_ru<Q, 6>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    case 7: return by_ru<Q, 7>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    case 8: return by_ru<Q, 8>(w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    default: return false;
    }
}

bool dispatch(int type, int nc, const void* w, const void* x, float* y, const Plan& p, int N, int rb, int ys_col,
              int os_col, int grp, int ys_grp, hipStream_t s) {
    switch (type) {
    case 8: return by_nc<g906::Q80>(nc, w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    case 13: return by_nc<g906::Q5K>(nc, w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    case 14: return by_nc<g906::Q6K>(nc, w, x, y, p, N, rb, ys_col, os_col, grp, ys_grp, s);
    default: return false;
    }
}

int row_bytes(int type, int K) { return type == 8 ? K / 32 * 34 : type == 13 ? K / 256 * 176 : K / 256 * 210; }

// columns a launch: up to 8 (1 for rows of more than 256 chunks); BASALT_G906_NCMAX lowers it. A remainder below
// the width is split with the launch before it (9 -> 5 + 4, not 8 + 1).
template <class F>
bool by_columns(int ncols, int nch, F&& f) {
    static const int env = env_int("BASALT_G906_NCMAX", 8);
    const int cmax = nch > 256 ? 1 : std::max(1, std::min(8, env));
    int c0 = 0;
    while (c0 < ncols) {
        int c = std::min(cmax, ncols - c0);
        const int rest = ncols - c0 - c;
        if (rest > 0 && rest < cmax && cmax > 4) c = (c + rest + 1) / 2;
        if (!f(c0, c)) return false;
        c0 += c;
    }
    return true;
}

bool aligned_ok(const void* w, const void* x, const float* y) {
    return !(reinterpret_cast<std::uintptr_t>(w) & 1) && !(reinterpret_cast<std::uintptr_t>(x) & 3) &&
           !(reinterpret_cast<std::uintptr_t>(y) & 3);
}

}  // namespace

void g906_mv_set(bool on) { g_on = on ? 1 : 0; }

bool g906_mv_on() {
    if (g_on < 0) g_on = env_int("BASALT_G906_MV", 1) != 0 ? 1 : 0;
    return g_on != 0;
}

bool g906_mv(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
             void* stream) {
    if (!g906_mv_on() || !weights || !x_q8_1 || !y || ncols < 1 || !aligned_ok(weights, x_q8_1, y))
        return false;
    Plan p;
    if (!make_plan(ggml_type, n_in, n_out, 1, 0, p)) return false;
    const auto s = static_cast<hipStream_t>(stream);
    const int rb = row_bytes(ggml_type, n_in), ys = n_in / 32;
    return by_columns(ncols, p.nch, [&](int c0, int c) {
        Plan q;
        if (!make_plan(ggml_type, n_in, n_out, c, 0, q)) return false;
        q.pr = {static_cast<const uint8_t*>(weights), y + size_t(c0) * n_out, n_out};
        return dispatch(ggml_type, c, weights, static_cast<const uint8_t*>(x_q8_1) + size_t(c0) * ys * 36,
                        y + size_t(c0) * n_out, q, n_out, rb, ys, n_out, 0, 0, s);
    });
}

bool g906_mv_pair(int ggml_type, const void* w_a, const void* w_b, const void* x_q8_1, float* y_a, float* y_b, int n_in,
                  int n_out, int ncols, void* stream) {
    if (!g906_mv_on() || !w_a || !w_b || !x_q8_1 || !y_a || !y_b || ncols < 1 ||
        !aligned_ok(w_a, x_q8_1, y_a) || !aligned_ok(w_b, x_q8_1, y_b) || n_out > (1 << 29))
        return false;
    Plan p;
    if (!make_plan(ggml_type, n_in, 2 * n_out, 1, 0, p)) return false;
    const auto s = static_cast<hipStream_t>(stream);
    const int rb = row_bytes(ggml_type, n_in), ys = n_in / 32;
    const bool ok = by_columns(ncols, p.nch, [&](int c0, int c) {
        Plan q;
        if (!make_plan(ggml_type, n_in, 2 * n_out, c, 0, q)) return false;
        q.pr = {static_cast<const uint8_t*>(w_b), y_b + size_t(c0) * n_out, n_out};
        return dispatch(ggml_type, c, w_a, static_cast<const uint8_t*>(x_q8_1) + size_t(c0) * ys * 36,
                        y_a + size_t(c0) * n_out, q, 2 * n_out, rb, ys, n_out, 0, 0, s);
    });
    if (ok && hipGetLastError() != hipSuccess) throw std::runtime_error("g906_mv_pair: launch failed");
    return ok;
}

bool g906_mv_rows(int ggml_type, const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in,
                  int n_out, void* stream) {
    if (!g906_mv_on() || !weights || !rows || !x_q8_1 || !y || !aligned_ok(weights, x_q8_1, y)) return false;
    Plan p;
    if (!make_plan(ggml_type, n_in, n_out, 1, 0, p)) return false;
    p.pr = {static_cast<const uint8_t*>(weights), y, n_out, rows};
    return dispatch(ggml_type, 1, weights, x_q8_1, y, p, n_out, row_bytes(ggml_type, n_in), n_in / 32, n_out, 0, 0,
                    static_cast<hipStream_t>(stream));
}

bool g906_mv_grouped(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                     int group_rows, int ncols, int x_col_blocks, int x_group_blocks, int y_col, void* stream) {
    if (!g906_mv_on() || !weights || !x_q8_1 || !y || ncols < 1 || !aligned_ok(weights, x_q8_1, y))
        return false;
    if (group_rows <= 0 || n_out % group_rows) return false;
    Plan p;
    if (!make_plan(ggml_type, n_in, n_out, 1, group_rows, p)) return false;
    const auto s = static_cast<hipStream_t>(stream);
    const int rb = row_bytes(ggml_type, n_in);
    return by_columns(ncols, p.nch, [&](int c0, int c) {
        Plan q;
        if (!make_plan(ggml_type, n_in, n_out, c, group_rows, q)) return false;
        q.pr = {static_cast<const uint8_t*>(weights), y + size_t(c0) * y_col, n_out};
        return dispatch(ggml_type, c, weights, static_cast<const uint8_t*>(x_q8_1) + size_t(c0) * x_col_blocks * 36,
                        y + size_t(c0) * y_col, q, n_out, rb, x_col_blocks, y_col, group_rows, x_group_blocks, s);
    });
}

}  // namespace basalt::kernels
