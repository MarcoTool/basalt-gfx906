// include/hip_compat.h (HIP port) - force-included into every HIP translation unit (CMake `-include`).
// CUDA intrinsics and runtime calls that hipify-perl leaves untranslated, mapped for gfx906 (MI50, wave64).
// Integer SIMD-in-a-word helpers follow CUDA's semantics (wrapping per byte); the dot products use gfx906's v_dot4.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <stdexcept>
#include "warp32.h"

#ifndef BASALT_HIP
#define BASALT_HIP 1
#endif

// Kernels that use NVIDIA-only hardware (tensor-core mma, ldmatrix, cp.async, TMA, fp8/fp4 cvt, clusters) are compiled
// as stubs on gfx906: their host launcher throws this before any launch.
#define BASALT_GFX906_STUB(name) throw std::runtime_error(std::string(name) + ": not ported to gfx906 yet")

// ---- bf16 conversions CUDA has and ROCm's hip_bf16.h lacks ----
__host__ __device__ inline __hip_bfloat16 __float2bfloat16_rn(float f) { return __float2bfloat16(f); }
__host__ __device__ inline __hip_bfloat162 __floats2bfloat162_rn(float a, float b) {
    return __halves2bfloat162(__float2bfloat16(a), __float2bfloat16(b));
}

#if defined(__HIP__)
// ---- PDL (programmatic dependent launch): no such thing on ROCm; stream order already gives the same results ----
__device__ __forceinline__ void cudaGridDependencySynchronize() {}
__device__ __forceinline__ void cudaTriggerProgrammaticLaunchCompletion() {}

// ---- __byte_perm: HIP's (amd_device_functions.h) indexes an 8-byte array with each selector nibble, which for a
// selector known only at run time (ggml's get_int_from_table_16, the MXFP4/E2M1 decoders) puts the array in scratch
// memory: ~16 scratch loads per call. v_perm_b32 is the hardware byte permute; CUDA's 3-bit selector nibbles become
// its byte selectors 0..7, where 0..3 are the bytes of the second source (x) and 4..7 of the first (y).
__device__ __forceinline__ unsigned basalt_byte_perm(unsigned x, unsigned y, unsigned s) {
    const unsigned sel = (s & 0x7u) | ((s & 0x70u) << 4) | ((s & 0x700u) << 8) | ((s & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
}
#define __byte_perm(x, y, s) basalt_byte_perm((unsigned) (x), (unsigned) (y), (unsigned) (s))

// ---- 4 x int8 dot products ----
__device__ __forceinline__ int __dp4a(int a, int b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
__device__ __forceinline__ unsigned __dp4a(unsigned a, unsigned b, unsigned c) {
    return __builtin_amdgcn_udot4(a, b, c, false);
}
__device__ __forceinline__ int __dp2a_lo(int a, int b, int c) {
    const short2 va = *reinterpret_cast<const short2*>(&a);
    const char4 vb = *reinterpret_cast<const char4*>(&b);
    return c + va.x * vb.x + va.y * vb.y;
}

// ---- byte-wise SIMD helpers (CUDA semantics) ----
namespace basalt_hip_detail {
template <class F> __device__ __forceinline__ unsigned bytewise(unsigned a, unsigned b, F f) {
    unsigned r = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) r |= (f((a >> (8 * i)) & 0xffu, (b >> (8 * i)) & 0xffu) & 0xffu) << (8 * i);
    return r;
}
}  // namespace basalt_hip_detail
// gfx906 port, round 11 (BASALT_BYTEOPS_SWAR, default 1; build with -DBASALT_BYTEOPS_SWAR=0 for the per-byte loop):
// the four byte-lane ops as SWAR words (Hacker's Delight 2-18): the same 32-bit result for every input (tests_hip/
// swar_test.cpp checks all byte pairs in every lane plus random words), ~5 VALU instead of ~16-20. IQ2_XXS / IQ2_XS /
// IQ2_S signs went through __vcmpne4 + __vsub4 four times a sub-block: most of the g9p IQ2_XXS down kernel's VALU.
#ifndef BASALT_BYTEOPS_SWAR
#define BASALT_BYTEOPS_SWAR 1
#endif
#if BASALT_BYTEOPS_SWAR
namespace basalt_hip_detail {
__device__ __forceinline__ unsigned swar_ne0(unsigned x) {   // 0xff in each byte of x that is not 0
    const unsigned t = (((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x) & 0x80808080u;
    return (t << 1) - (t >> 7);                              // bit 7 of each byte -> 0xff (mod 2^32 for the top byte)
}
}  // namespace basalt_hip_detail
__device__ __forceinline__ unsigned __vadd4(unsigned a, unsigned b) {
    return ((a & 0x7f7f7f7fu) + (b & 0x7f7f7f7fu)) ^ ((a ^ b) & 0x80808080u);
}
__device__ __forceinline__ unsigned __vsub4(unsigned a, unsigned b) {
    return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u);
}
__device__ __forceinline__ unsigned __vcmpeq4(unsigned a, unsigned b) { return ~basalt_hip_detail::swar_ne0(a ^ b); }
__device__ __forceinline__ unsigned __vcmpne4(unsigned a, unsigned b) { return basalt_hip_detail::swar_ne0(a ^ b); }
#else
__device__ __forceinline__ unsigned __vadd4(unsigned a, unsigned b) {
    return basalt_hip_detail::bytewise(a, b, [](unsigned x, unsigned y) { return x + y; });
}
__device__ __forceinline__ unsigned __vsub4(unsigned a, unsigned b) {
    return basalt_hip_detail::bytewise(a, b, [](unsigned x, unsigned y) { return x - y; });
}
__device__ __forceinline__ unsigned __vcmpeq4(unsigned a, unsigned b) {
    return basalt_hip_detail::bytewise(a, b, [](unsigned x, unsigned y) { return x == y ? 0xffu : 0u; });
}
__device__ __forceinline__ unsigned __vcmpne4(unsigned a, unsigned b) {
    return basalt_hip_detail::bytewise(a, b, [](unsigned x, unsigned y) { return x != y ? 0xffu : 0u; });
}
#endif
__device__ __forceinline__ int __vsubss4(int a, int b) {
    return (int) basalt_hip_detail::bytewise((unsigned) a, (unsigned) b, [](unsigned x, unsigned y) {
        int d = (int) (int8_t) x - (int) (int8_t) y;
        d = d < -128 ? -128 : (d > 127 ? 127 : d);
        return (unsigned) d;
    });
}
__device__ __forceinline__ int __vaddss4(int a, int b) {
    return (int) basalt_hip_detail::bytewise((unsigned) a, (unsigned) b, [](unsigned x, unsigned y) {
        int d = (int) (int8_t) x + (int) (int8_t) y;
        d = d < -128 ? -128 : (d > 127 ? 127 : d);
        return (unsigned) d;
    });
}

// ---- cache-hinted loads (__ldcg / __ldcs / __ldca / __ldlu / __ldcv): plain loads on gfx906; HIP has only __half ones ----
template <class T> __device__ __forceinline__ T __ldcg(const T* p) { return *p; }
template <class T> __device__ __forceinline__ T __ldcs(const T* p) { return *p; }
template <class T> __device__ __forceinline__ T __ldca(const T* p) { return *p; }
template <class T> __device__ __forceinline__ T __ldlu(const T* p) { return *p; }
template <class T> __device__ __forceinline__ T __ldcv(const T* p) { return *p; }
template <class T> __device__ __forceinline__ void __stcg(T* p, T v) { *p = v; }
template <class T> __device__ __forceinline__ void __stcs(T* p, T v) { *p = v; }
template <class T> __device__ __forceinline__ void __stwt(T* p, T v) { *p = v; }

// ---- misc ----
__device__ __forceinline__ void __trap() { __builtin_trap(); }
// only reached from stubbed cp.async helpers: an LDS address as an integer
__device__ __forceinline__ size_t __cvta_generic_to_shared(const void* p) { return (size_t) (uint32_t) (uintptr_t) p; }
__device__ __forceinline__ void __nanosleep(unsigned) { __builtin_amdgcn_s_sleep(2); }
#endif  // __HIP__
