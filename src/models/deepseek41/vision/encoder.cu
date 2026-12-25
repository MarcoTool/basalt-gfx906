#include "warp32.h"
#include "hip/hip_runtime.h"
// DeepSeek-V4.1 vision encoder on one gfx906 device (HIP port of the CUDA encoder).
// gfx906 has fast fp16 dot products and no bf16 math, so every weight is held as fp16 on the card (an F16 projector
// is uploaded as is; BF16 / F32 tensors are converted on the host at load) and every product takes fp16 inputs with
// fp32 accumulation and fp32 output. The residual stream, the attention scores and the aligner output stay fp32.
// Attention is one fused kernel (k_flash): fp16 q/k/v, online softmax in fp32, no score matrix in memory.
// The graph follows llama.cpp's mtmd deepseek4v encoder (MIT).
#include "basalt/core/device_copy.hpp"
#include "basalt/models/deepseek41/vision.hpp"

#include <hipblas/hipblas.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::models::deepseek41 {

namespace {

constexpr int E = 1024, F = 2816, H = 16, D = 64, QKV = 3 * E, MERGED = 9 * E;

using half_t = __half;

__device__ __forceinline__ float ldf(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float ldf(const half_t* p, size_t i) { return __half2float(p[i]); }

// The layer products' output type: fp32 accumulate and output (HSS, default) or, with BASALT_VISION_GEMM=hhh, fp16
// compute and output (HHH: twice the rate on gfx906; parity checked against the HSS path and llama.cpp).
bool layer_hhh() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_VISION_GEMM");
        return e && (e[0] == 'h' || e[0] == 'H') && (e[1] == 'h' || e[1] == 'H') && (e[2] == 'h' || e[2] == 'H');
    }();
    return v;
}

float bf16_to_f(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

__global__ void k_rmsnorm(const float* x, const float* w, half_t* ob, float* of, float eps) {
    __shared__ float red[8];
    const float* r = x + (size_t) blockIdx.x * E;
    float s = 0.f;
    for (int i = threadIdx.x; i < E; i += 256) s += r[i] * r[i];
    for (int m = 16; m; m >>= 1) s += w32_shfl_xor(0xffffffffu, s, m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; ++i) t += red[i];
    const float inv = rsqrtf(t / E + eps);
    for (int i = threadIdx.x; i < E; i += 256) {
        const float v = r[i] * inv * w[i];
        if (ob) ob[(size_t) blockIdx.x * E + i] = __float2half(v);
        if (of) of[(size_t) blockIdx.x * E + i] = v;
    }
}

// g [n][3072] + bias -> q, k (rotated), v; all [n][1024] fp32. Pair p of a head turns (x[p], x[p + 32]); pairs 0..15
// use the patch row, 16..31 the patch column, each with frequencies 10000^(-e/16).
template <class T>
__global__ void k_qkv(const T* g, const float* bias, half_t* q, half_t* k, half_t* v, int n, int gx) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) n * E) return;
    const int t = (int) (idx / E), c = (int) (idx % E);
    const int h = c / D, p = c % D;
    const T* row = g + (size_t) t * QKV;
    v[idx] = __float2half(ldf(row, 2 * E + c) + bias[2 * E + c]);
    if (p >= 32) return;
    const int e = p & 15;
    const float pos = (float) (p < 16 ? t / gx : t % gx);
    const float theta = pos * powf(10000.f, -(float) e / 16.f);
    float sn, cs;
    sincosf(theta, &sn, &cs);
    for (int which = 0; which < 2; ++which) {
        const int base = which * E + h * D;
        const float x0 = ldf(row, base + p) + bias[base + p], x1 = ldf(row, base + p + 32) + bias[base + p + 32];
        half_t* o = (which ? k : q) + (size_t) t * E + h * D;
        o[p] = __float2half(x0 * cs - x1 * sn);
        o[p + 32] = __float2half(x0 * sn + x1 * cs);
    }
}

// Fused attention for one head and FB queries per block: o = softmax(q k^T * scale) v over [n][E] fp16 rows (head h
// at column h*D). Keys go in tiles of FB: the S tile by v_dot2 from LDS, an online softmax (row max and sum shared by
// the 16 lanes of a row group), P (fp16) written over the K tile, then O += P V from LDS (V stored transposed).
// 256 threads: thread (ty, tx) owns query rows ty*4..+3; key columns tx*4..+3 for S, value columns tx*4..+3 for O.
constexpr int FB = 64, LDP = FB + 8;   // padded LDS row (144 B)
typedef _Float16 h2v __attribute__((ext_vector_type(2)));

__device__ __forceinline__ h2v as_h2(uint32_t u) { return __builtin_bit_cast(h2v, u); }

__device__ __forceinline__ float dot8(const uint4& a, const uint4& b, float c) {
    c = __builtin_amdgcn_fdot2(as_h2(a.x), as_h2(b.x), c, false);
    c = __builtin_amdgcn_fdot2(as_h2(a.y), as_h2(b.y), c, false);
    c = __builtin_amdgcn_fdot2(as_h2(a.z), as_h2(b.z), c, false);
    return __builtin_amdgcn_fdot2(as_h2(a.w), as_h2(b.w), c, false);
}

__global__ __launch_bounds__(256) void k_flash(const half_t* __restrict__ q, const half_t* __restrict__ k,
                                               const half_t* __restrict__ v, half_t* __restrict__ o, int n, float scale_log2) {
    __shared__ __align__(16) half_t sQ[FB * LDP], sK[FB * LDP], sVT[D * LDP];   // sK holds P after the S tile
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int h = blockIdx.y, q0 = blockIdx.x * FB;
    for (int c = tid; c < FB * 8; c += 256) {
        const int r = c >> 3, part = (c & 7) * 8, qi = q0 + r;
        const uint4 val = qi < n ? *(const uint4*) (q + (size_t) qi * E + h * D + part) : make_uint4(0, 0, 0, 0);
        *(uint4*) (sQ + r * LDP + part) = val;
    }
    float m[4], l[4], acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    }
    for (int k0 = 0; k0 < n; k0 += FB) {
        __syncthreads();   // the previous tile's P and V reads are done
        for (int c = tid; c < FB * 8; c += 256) {
            const int r = c >> 3, part = (c & 7) * 8, ki = k0 + r;
            const uint4 kv = ki < n ? *(const uint4*) (k + (size_t) ki * E + h * D + part) : make_uint4(0, 0, 0, 0);
            const uint4 vv = ki < n ? *(const uint4*) (v + (size_t) ki * E + h * D + part) : make_uint4(0, 0, 0, 0);
            *(uint4*) (sK + r * LDP + part) = kv;
            const half_t* vh = (const half_t*) &vv;
#pragma unroll
            for (int j = 0; j < 8; ++j) sVT[(part + j) * LDP + r] = vh[j];
        }
        __syncthreads();
        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = 0.f;
#pragma unroll 2
        for (int d = 0; d < D; d += 8) {
            uint4 qa[4], kb[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) qa[i] = *(const uint4*) (sQ + (ty * 4 + i) * LDP + d);
#pragma unroll
            for (int j = 0; j < 4; ++j) kb[j] = *(const uint4*) (sK + (tx * 4 + j) * LDP + d);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) s[i][j] = dot8(qa[i], kb[j], s[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[i][j] = k0 + tx * 4 + j < n ? s[i][j] * scale_log2 : -INFINITY;
                mx = fmaxf(mx, s[i][j]);
            }
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 16));
            const float mn = fmaxf(m[i], mx), alpha = exp2f(m[i] - mn);
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[i][j] = exp2f(s[i][j] - mn);
                sum += s[i][j];
            }
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) sum += __shfl_xor(sum, off, 16);
            l[i] = l[i] * alpha + sum;
            m[i] = mn;
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] *= alpha;
        }
        __syncthreads();   // every lane is done reading the K tile: P goes over it
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half_t* pr = sK + (ty * 4 + i) * LDP + tx * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) pr[j] = __float2half(s[i][j]);
        }
        __syncthreads();
#pragma unroll 2
        for (int kk = 0; kk < FB; kk += 8) {
            uint4 pa[4], vb[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) pa[i] = *(const uint4*) (sK + (ty * 4 + i) * LDP + kk);
#pragma unroll
            for (int j = 0; j < 4; ++j) vb[j] = *(const uint4*) (sVT + (tx * 4 + j) * LDP + kk);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = dot8(pa[i], vb[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int qi = q0 + ty * 4 + i;
        if (qi >= n) continue;
        const float inv = 1.f / l[i];
        half_t* orow = o + (size_t) qi * E + h * D + tx * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) orow[j] = __float2half(acc[i][j] * inv);
    }
}

__global__ void k_to_h(const float* a, half_t* b, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = __float2half(a[i]);
}

// x[t][c] += g[t][c] (+ bias[c])
template <class T>
__global__ void k_residual(float* x, const T* g, const float* bias, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += ldf(g, i) + (bias ? bias[i % cols] : 0.f);
}

__global__ void k_bias_add(float* x, const float* bias, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += bias[i % cols];
}

template <class T>
__global__ void k_swiglu(const T* gate, const T* up, half_t* y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = ldf(gate, i);
        y[i] = __float2half(a / (1.f + __expf(-a)) * ldf(up, i));
    }
}

// merged row (oy, ox), column c * 9 + ky * 3 + kx = the ViT output of patch (oy*3 + ky, ox*3 + kx), zero past the grid
__global__ void k_merge(const float* y, half_t* out, int gx, int gy, int lw, int lh) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) lw * lh * MERGED) return;
    const int col = (int) (i % MERGED);
    const size_t row = i / MERGED;
    const int oy = (int) (row / lw), ox = (int) (row % lw);
    const int c = col / 9, ky = (col % 9) / 3, kx = col % 3;
    const int py = oy * 3 + ky, px = ox * 3 + kx;
    out[i] = __float2half(py < gy && px < gx ? y[((size_t) py * gx + px) * E + c] : 0.f);
}

// h = fp16(gelu_erf(g + bias))
__global__ void k_gelu(const float* g, const float* bias, half_t* y, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = g[i] + bias[i % cols];
        y[i] = __float2half(0.5f * a * (1.f + erff(a * 0.70710678118654752f)));
    }
}

// block rows: START, then lh rows of (lw merged rows, NEWLINE), END
__global__ void k_assemble(const float* aligned, const float* start, const float* end, const float* nl, float* out,
                           int lw, int lh, int width) {
    const int r = blockIdx.x;
    const float* src;
    if (r == 0) src = start;
    else if (r == lh * (lw + 1) + 1) src = end;
    else {
        const int j = r - 1, row = j / (lw + 1), col = j % (lw + 1);
        src = col == lw ? nl : aligned + ((size_t) row * lw + col) * width;
    }
    for (int i = threadIdx.x; i < width; i += blockDim.x) out[(size_t) r * width + i] = src[i];
}

}  // namespace

struct VisionEncoder::Impl {
    int layers = 0, proj = 0, cap = 0, ng_cap = 0, tok_cap = 0;
    float eps = 1e-6f;
    hipblasHandle_t blas = nullptr;   // borrowed from the VisionBlas
    struct Layer {
        float *ln1, *ln2, *bqkv, *bo;
        half_t *wqkv, *wo, *wgate, *wup, *wdown;
    };
    std::vector<Layer> L;
    std::vector<void*> owned;
    float *bpatch = nullptr, *postw = nullptr, *b1 = nullptr, *b2 = nullptr, *start = nullptr, *endv = nullptr, *nl = nullptr;
    half_t *wpatch = nullptr, *w1 = nullptr, *w2 = nullptr;
    std::vector<void*> work;
    float *d_rows = nullptr, *x = nullptr, *g = nullptr, *g2 = nullptr, *y = nullptr, *aout = nullptr, *dout = nullptr;
    half_t *act = nullptr, *mrg = nullptr, *h1 = nullptr, *qh = nullptr, *kh = nullptr, *vh = nullptr;
    std::string err;

    ~Impl() {
        for (void* p : owned) hipFree(p);
        for (void* p : work) hipFree(p);
    }

    // A failed hipMalloc stays the thread's last error, which the next launch check would read as its own: it is cleared.
    void* upload_bytes(const void* src, size_t bytes) {
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) {
            hipGetLastError();
            return nullptr;
        }
        owned.push_back(p);
        if (basalt::core::device_copy(p, src, bytes, hipMemcpyHostToDevice) != hipSuccess) return nullptr;
        return p;
    }
    template <class T>
    T* alloc(T*& slot, size_t count) {
        void* p = nullptr;
        if (hipMalloc(&p, count * sizeof(T)) != hipSuccess) {
            hipGetLastError();
            return nullptr;
        }
        work.push_back(p);
        return slot = (T*) p;
    }

    // Y[M][N] = X[M][K] . W[N][K]^T (fp16 inputs, fp32 accumulate and output) with arbitrary row strides
    bool gemm(const half_t* X, int ldx, const half_t* W, int ldw, float* Y, int ldy, int M, int N, int K) {
        const float one = 1.f, zero = 0.f;
        return hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K, &one, W, HIP_R_16F, ldw, X, HIP_R_16F, ldx, &zero, Y,
                             HIP_R_32F, ldy, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS;
    }

    // Y[M][N] = X[M][K] . W[N][K]^T for the layer products: HSS into fp32 Y, or HHH into fp16 Y (layer_hhh())
    bool gemm_l(const half_t* X, int ldx, const half_t* W, int ldw, void* Y, int ldy, int M, int N, int K) {
        if (!layer_hhh()) return gemm(X, ldx, W, ldw, (float*) Y, ldy, M, N, K);
        const _Float16 one = 1, zero = 0;
        return hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K, &one, W, HIP_R_16F, ldw, X, HIP_R_16F, ldx, &zero, Y,
                             HIP_R_16F, ldy, HIPBLAS_COMPUTE_16F, HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS;
    }

    // A tensor as fp16 on the card, from an F16 (as is), BF16 or F32 projector tensor.
    half_t* weight_h(const basalt::vision::Mmproj& m, const std::string& n, int64_t elems, std::string& e) {
        const basalt::vision::TensorRef* t = m.find(n);
        if (!t) { e = "the projector has no tensor " + n; return nullptr; }
        if (t->elems() != elems || (t->type != 0 && t->type != 1 && t->type != 30)) {
            e = "tensor " + n + " has an unexpected type or size";
            return nullptr;
        }
        if (t->type == 1) return (half_t*) upload_bytes(t->data, (size_t) elems * 2);
        std::vector<half_t> h((size_t) elems);
        for (int64_t i = 0; i < elems; ++i)
            h[i] = __float2half(t->type == 0 ? ((const float*) t->data)[i] : bf16_to_f(((const uint16_t*) t->data)[i]));
        return (half_t*) upload_bytes(h.data(), h.size() * 2);
    }
    // A tensor as fp32 on the card, from an F32 (as is), F16 or BF16 projector tensor.
    float* weight_f(const basalt::vision::Mmproj& m, const std::string& n, int64_t elems, std::string& e) {
        const basalt::vision::TensorRef* t = m.find(n);
        if (!t) { e = "the projector has no tensor " + n; return nullptr; }
        if (t->elems() != elems || (t->type != 0 && t->type != 1 && t->type != 30)) {
            e = "tensor " + n + " has an unexpected type or size";
            return nullptr;
        }
        if (t->type == 0) return (float*) upload_bytes(t->data, (size_t) elems * 4);
        std::vector<float> f((size_t) elems);
        for (int64_t i = 0; i < elems; ++i)
            f[i] = t->type == 1 ? __half2float(((const half_t*) t->data)[i]) : bf16_to_f(((const uint16_t*) t->data)[i]);
        return (float*) upload_bytes(f.data(), f.size() * 4);
    }

    bool load(const basalt::vision::Mmproj& m, std::string& e) {
        const auto& hp = m.hp();
        if (hp.embd != E || hp.heads != H || hp.ffn != F || hp.patch != kVisionPatch || hp.merge != 3 || hp.layers < 1) {
            e = "unexpected projector hyper-parameters";
            return false;
        }
        layers = hp.layers;
        proj = hp.proj;
        eps = hp.eps;
        auto f32 = [&](const std::string& n, int64_t elems) { return weight_f(m, n, elems, e); };
        auto f16 = [&](const std::string& n, int64_t elems) { return weight_h(m, n, elems, e); };
        wpatch = f16("v.patch_embd.weight", (int64_t) E * kVisionPatchValues);
        bpatch = f32("v.patch_embd.bias", E);
        postw = f32("v.post_ln.weight", E);
        w1 = f16("mm.1.weight", (int64_t) MERGED * proj);
        b1 = f32("mm.1.bias", proj);
        w2 = f16("mm.2.weight", (int64_t) proj * proj);
        b2 = f32("mm.2.bias", proj);
        start = f32("v.token_embd.img_start", proj);
        endv = f32("v.token_embd.img_end", proj);
        nl = f32("v.image_newline", proj);
        if (!wpatch || !bpatch || !postw || !w1 || !b1 || !w2 || !b2 || !start || !endv || !nl) return false;
        L.assign(layers, {});
        for (int i = 0; i < layers; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            Layer& y = L[i];
            y.ln1 = f32(p + "ln1.weight", E);
            y.ln2 = f32(p + "ln2.weight", E);
            y.bqkv = f32(p + "attn_qkv.bias", QKV);
            y.bo = f32(p + "attn_out.bias", E);
            y.wqkv = f16(p + "attn_qkv.weight", (int64_t) QKV * E);
            y.wo = f16(p + "attn_out.weight", (int64_t) E * E);
            y.wgate = f16(p + "ffn_gate.weight", (int64_t) F * E);
            y.wup = f16(p + "ffn_up.weight", (int64_t) F * E);
            y.wdown = f16(p + "ffn_down.weight", (int64_t) E * F);
            if (!y.ln1 || !y.ln2 || !y.bqkv || !y.bo || !y.wqkv || !y.wo || !y.wgate || !y.wup || !y.wdown) return false;
        }
        return true;
    }

    void drop_work() {
        for (void* p : work) hipFree(p);
        work.clear();
        d_rows = x = g = g2 = y = aout = dout = nullptr;
        act = mrg = h1 = qh = kh = vh = nullptr;
        cap = ng_cap = tok_cap = 0;
    }

    // Grows the work buffers to hold n patches, ng merged cells and ntok block rows; on failure none are held, so a retry
    // after the caller made room allocates them all again.
    bool ensure(int n, int ng, int ntok) {
        if (n <= cap && ng <= ng_cap && ntok <= tok_cap) return true;
        const int want = std::max(n, cap), want_ng = std::max(ng, ng_cap), want_tok = std::max(ntok, tok_cap);
        drop_work();
        const size_t N = want;
        const bool ok = alloc(d_rows, N * kVisionPatchValues) && alloc(x, N * E) && alloc(g, N * QKV) && alloc(g2, N * F) &&
                        alloc(qh, N * E) && alloc(kh, N * E) && alloc(vh, N * E) && alloc(y, N * E) && alloc(act, N * F) && alloc(aout, (size_t) want_ng * proj) &&
                        alloc(mrg, (size_t) want_ng * MERGED) && alloc(h1, (size_t) want_ng * proj) &&
                        alloc(dout, (size_t) want_tok * proj);
        if (!ok) {
            drop_work();
            return false;
        }
        cap = want;
        ng_cap = want_ng;
        tok_cap = want_tok;
        return true;
    }

    // The bytes ensure(n, ng, ntok) holds.
    size_t work_bytes(int n, int ng, int ntok) const {
        const size_t N = n;
        return N * kVisionPatchValues * sizeof(float) + N * (2 * E + QKV + F) * sizeof(float) +
               N * (F + 3 * E) * sizeof(half_t) + (size_t) ng * proj * sizeof(float) +
               (size_t) ng * (MERGED + proj) * sizeof(half_t) + (size_t) ntok * proj * sizeof(float);
    }
};

VisionEncoder::VisionEncoder() : impl_(new Impl) {}
VisionEncoder::~VisionEncoder() = default;
int VisionEncoder::width() const { return impl_->proj; }

struct VisionBlas::Impl {
    hipblasHandle_t blas = nullptr;
    ~Impl() {
        if (blas) hipblasDestroy(blas);
    }
};

VisionBlas::VisionBlas() : impl_(new Impl) {}
VisionBlas::~VisionBlas() = default;

bool VisionBlas::open(std::string& err) {
    if (impl_->blas) return true;
    if (hipblasCreate(&impl_->blas) != HIPBLAS_STATUS_SUCCESS) {
        impl_->blas = nullptr;
        err = "cannot create the product handle";
        return false;
    }
    // the first product of each kind loads its kernels; the encoder runs an fp32 kind (attention) and an fp16 kind
    constexpr int n = 64;
    void* buf = nullptr;
    bool ok = hipMalloc(&buf, 3 * (size_t) n * n * sizeof(float)) == hipSuccess;
    if (ok) {
        float* a = (float*) buf;
        float* b = a + n * n;
        float* c = b + n * n;
        hipMemset(buf, 0, 3 * (size_t) n * n * sizeof(float));
        const float one = 1.f, zero = 0.f;
        ok = hipblasGemmEx(impl_->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, n, n, n, &one, a, HIP_R_32F, n, b, HIP_R_32F, n, &zero, c,
                           HIP_R_32F, n, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS &&
             hipblasGemmEx(impl_->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, n, n, n, &one, a, HIP_R_16F, n, b, HIP_R_16F, n, &zero, c,
                           HIP_R_32F, n, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS &&
             hipStreamSynchronize(nullptr) == hipSuccess;
        hipFree(buf);
    } else {
        hipGetLastError();
    }
    if (!ok) {
        hipblasDestroy(impl_->blas);
        impl_->blas = nullptr;
        err = "cannot run the first products of the image encoder";
    }
    return ok;
}

bool VisionEncoder::init(const basalt::vision::Mmproj& mp, VisionBlas& blas, std::string& err) {
    if (!blas.open(err)) return false;
    impl_->blas = blas.impl_->blas;
    if (!impl_->load(mp, err)) {
        if (err.empty()) err = "cannot upload the projector weights";
        return false;
    }
    return true;
}

bool VisionEncoder::reserve(const VisionPlan& pl, std::string& err) {
    Impl& s = *impl_;
    const int n = pl.n_patches(), ng = pl.lw * pl.lh, ntok = pl.n_tokens();
    if (s.ensure(n, ng, ntok)) return true;
    err = "no device memory for the image encoder's work buffers (" + std::to_string(s.work_bytes(n, ng, ntok) >> 20) + " MiB)";
    return false;
}

bool VisionEncoder::fits(const VisionPlan& pl) const {
    const Impl& s = *impl_;
    return pl.n_patches() <= s.cap && pl.lw * pl.lh <= s.ng_cap && pl.n_tokens() <= s.tok_cap;
}

static int blocks(size_t n) { return (int) ((n + 255) / 256); }

template <class T>
static bool layers(VisionEncoder::Impl& s, const VisionPlan& pl, int n, dim3 fgrid, float scale_log2) {
    bool ok = true;
    T* g = (T*) s.g;
    T* g2 = (T*) s.g2;
    for (int l = 0; l < s.layers && ok; ++l) {
        const VisionEncoder::Impl::Layer& Ly = s.L[l];
        k_rmsnorm<<<n, 256>>>(s.x, Ly.ln1, s.act, nullptr, s.eps);
        ok &= s.gemm_l(s.act, E, Ly.wqkv, E, g, QKV, n, QKV, E);
        k_qkv<T><<<blocks((size_t) n * E), 256>>>(g, Ly.bqkv, s.qh, s.kh, s.vh, n, pl.gx);
        k_flash<<<fgrid, 256>>>(s.qh, s.kh, s.vh, s.act, n, scale_log2);
        ok &= s.gemm_l(s.act, E, Ly.wo, E, g, E, n, E, E);
        k_residual<T><<<blocks((size_t) n * E), 256>>>(s.x, g, Ly.bo, (size_t) n * E, E);
        k_rmsnorm<<<n, 256>>>(s.x, Ly.ln2, s.act, nullptr, s.eps);
        ok &= s.gemm_l(s.act, E, Ly.wgate, E, g, F, n, F, E);
        ok &= s.gemm_l(s.act, E, Ly.wup, E, g2, F, n, F, E);
        k_swiglu<T><<<blocks((size_t) n * F), 256>>>(g, g2, s.act, (size_t) n * F);
        ok &= s.gemm_l(s.act, F, Ly.wdown, F, g, E, n, E, F);
        k_residual<T><<<blocks((size_t) n * E), 256>>>(s.x, g, (const float*) nullptr, (size_t) n * E, E);
    }
    return ok;
}

bool VisionEncoder::encode(const std::vector<float>& rows, const VisionPlan& pl, std::vector<float>& out, std::string& err) {
    Impl& s = *impl_;
    const int n = pl.n_patches(), ng = pl.lw * pl.lh, ntok = pl.n_tokens();
    if ((size_t) n * kVisionPatchValues != rows.size()) {
        err = "patch rows do not match the plan";
        return false;
    }
    if (!reserve(pl, err)) return false;
    basalt::core::device_copy(s.d_rows, rows.data(), rows.size() * sizeof(float), hipMemcpyHostToDevice);
    // patch embedding: the rows are bf16-rounded values in [-1, 1], exact in fp16
    k_to_h<<<blocks((size_t) n * kVisionPatchValues), 256>>>(s.d_rows, s.act, (size_t) n * kVisionPatchValues);
    bool ok = s.gemm(s.act, kVisionPatchValues, s.wpatch, kVisionPatchValues, s.x, E, n, E, kVisionPatchValues);
    k_bias_add<<<blocks((size_t) n * E), 256>>>(s.x, s.bpatch, (size_t) n * E, E);
    const float scale_log2 = 0.125f * 1.4426950408889634f;   // 1/sqrt(D) in base 2
    const dim3 fgrid((unsigned) ((n + FB - 1) / FB), (unsigned) H);
    if (layer_hhh()) ok &= layers<half_t>(s, pl, n, fgrid, scale_log2);
    else ok &= layers<float>(s, pl, n, fgrid, scale_log2);
    if (!ok) {
        err = "a product failed";
        return false;
    }
    k_rmsnorm<<<n, 256>>>(s.x, s.postw, nullptr, s.y, s.eps);
    k_merge<<<blocks((size_t) ng * MERGED), 256>>>(s.y, s.mrg, pl.gx, pl.gy, pl.lw, pl.lh);
    ok &= s.gemm(s.mrg, MERGED, s.w1, MERGED, s.aout, s.proj, ng, s.proj, MERGED);
    k_gelu<<<blocks((size_t) ng * s.proj), 256>>>(s.aout, s.b1, s.h1, (size_t) ng * s.proj, s.proj);
    ok &= s.gemm(s.h1, s.proj, s.w2, s.proj, s.aout, s.proj, ng, s.proj, s.proj);
    k_bias_add<<<blocks((size_t) ng * s.proj), 256>>>(s.aout, s.b2, (size_t) ng * s.proj, s.proj);
    k_assemble<<<ntok, 256>>>(s.aout, s.start, s.endv, s.nl, s.dout, pl.lw, pl.lh, s.proj);
    out.resize((size_t) ntok * s.proj);
    const hipError_t ce = basalt::core::device_copy(out.data(), s.dout, out.size() * sizeof(float), hipMemcpyDeviceToHost);
    if (!ok || ce != hipSuccess) {
        err = ok ? std::string("encode failed: ") + hipGetErrorString(ce) : "a product failed";
        return false;
    }
    return true;
}

}  // namespace basalt::models::deepseek41
