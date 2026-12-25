#pragma once
// gfx906 (wave64) decode matvec, src/kernels/cuda/g906_mv.cu: GGUF Q5_K (13), Q6_K (14) and Q8_0 (8) row-major weights
// times Q8_1 activations, with native_mmvq's shapes (native_mmvq.hpp): n_in is the contiguous reduction dimension,
// activation column j at x_q8_1 + j * n_in / 32 blocks, output column j at y + j * n_out. Any ncols >= 1 (columns
// beyond the kernel's width run in further launches); every column is bitwise the one-column call's, whatever ncols
// is. Returns false, launching nothing, for a type, shape or pointer it does not take (the caller runs its own kernel).
// A null stream is the legacy default stream (wo_a_grouped takes one).
//
// native_mmvq / native_q5_k_mmvq / native_q6_k_mmvq / native_q8_0_mmvq route through it when it is on.
// BASALT_G906_MV=0 (read once) turns it off; the setter is for tests (set before graph capture).
// Tuning overrides (read once, for benchmarks): BASALT_G906_R (rows a slot), BASALT_G906_S (slots a block),
// BASALT_G906_MAXT (256 or 512 threads a block, one column), BASALT_G906_NCMAX (columns a launch), BASALT_G906_RT /
// BASALT_G906_RU (2+ columns: rows a slot / rows a step).

#include <cstdint>

namespace basalt::kernels {

bool g906_mv(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
             void* stream);

// Block-diagonal rows: row r of `weights` (n_out rows of n_in) times activation column j at
// x_q8_1 + (r / group_rows) * x_group_blocks + j * x_col_blocks (q8_1 blocks of 32), written to y[j * y_col + r].
// Bitwise the g906_mv one-column call of each group's slice. group_rows must divide n_out.
// (DeepSeek-V4.1 wo_a; native_q8_0_mmvq_heads.)
bool g906_mv_grouped(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                     int group_rows, int ncols, int x_col_blocks, int x_group_blocks, int y_col, void* stream);

// Two matrices of one type and shape on the same input in one launch (the shared expert's gate and up): y_a = w_a x,
// y_b = w_b x, each bitwise its own g906_mv call. Throws on a failed launch.
bool g906_mv_pair(int ggml_type, const void* w_a, const void* w_b, const void* x_q8_1, float* y_a, float* y_b, int n_in,
                  int n_out, int ncols, void* stream);

// One column over selected rows: y[r] = weight row rows[r] times x, the bits of that row in a g906_mv call
// (native_q6_k_mmvq_rows).
bool g906_mv_rows(int ggml_type, const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in,
                  int n_out, void* stream);

void g906_mv_set(bool on);
bool g906_mv_on();

}  // namespace basalt::kernels
