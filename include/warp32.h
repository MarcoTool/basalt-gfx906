// CUDA warp-32 code on AMD wave64 (gfx906): every wave runs two 32-lane warps, lanes 0-31 and 32-63. Shuffles take
// width 32 (they stay inside a half), ballots / any / all / activemask return the 32 bits of the caller's half, and
// warpSize-dependent code sees 32. port.sh renames the CUDA intrinsics to these (ROCm's own *_sync take 64-bit masks).
// (hip/tree copy: the device helpers are guarded so plain host C++ that includes a hipified header still compiles.)
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

#define BASALT_WARP 32

#if defined(__HIP__) || defined(__HIPCC__)
__device__ __forceinline__ unsigned w32_half() { return __lane_id() & 32u; }
template <class T> __device__ __forceinline__ T w32_shfl_xor(unsigned, T v, int m, int w = 32) { return __shfl_xor(v, m, w > 32 ? 32 : w); }
template <class T> __device__ __forceinline__ T w32_shfl(unsigned, T v, int src, int w = 32) { return __shfl(v, src, w > 32 ? 32 : w); }
template <class T> __device__ __forceinline__ T w32_shfl_down(unsigned, T v, unsigned d, int w = 32) { return __shfl_down(v, d, w > 32 ? 32 : w); }
template <class T> __device__ __forceinline__ T w32_shfl_up(unsigned, T v, unsigned d, int w = 32) { return __shfl_up(v, d, w > 32 ? 32 : w); }
__device__ __forceinline__ unsigned w32_ballot(unsigned, int p) { return (unsigned) (__ballot(p) >> w32_half()); }
__device__ __forceinline__ unsigned w32_activemask() { return (unsigned) (__builtin_amdgcn_read_exec() >> w32_half()); }
__device__ __forceinline__ int w32_any(unsigned m, int p) { return w32_ballot(m, p) != 0u; }
__device__ __forceinline__ int w32_all(unsigned m, int p) { return w32_ballot(m, p) == w32_activemask(); }
__device__ __forceinline__ void w32_syncwarp(unsigned = 0xffffffffu) { __builtin_amdgcn_wave_barrier(); }
// __reduce_*_sync over the caller's 32-lane half (all 32 lanes of the half must take part, as Basalt's callers do)
#define BASALT_W32_REDUCE(name, op)                                                                      template <class T> __device__ __forceinline__ T w32_reduce_##name(unsigned, T v) {                       _Pragma("unroll") for (int o = 16; o > 0; o >>= 1) { const T u = __shfl_xor(v, o, 32); v = op; }         return v;                                                                                        }
BASALT_W32_REDUCE(add, v + u)
BASALT_W32_REDUCE(min, (u < v ? u : v))
BASALT_W32_REDUCE(max, (u > v ? u : v))
BASALT_W32_REDUCE(or, (v | u))
BASALT_W32_REDUCE(and, (v & u))
BASALT_W32_REDUCE(xor, (v ^ u))
#undef BASALT_W32_REDUCE
// __match_any_sync: the lanes of the caller's half (among the active ones) holding the same value, as a 32-bit mask
template <class T> __device__ __forceinline__ unsigned w32_match_any(unsigned, T v) {
    unsigned todo = w32_activemask(), result = 0;
    while (todo) {
        const int src = __ffs(todo) - 1;
        const T s = __shfl(v, src, 32);
        const unsigned m = w32_ballot(0u, v == s);
        if (v == s) result = m;
        todo &= ~m;
    }
    return result;
}
#endif
