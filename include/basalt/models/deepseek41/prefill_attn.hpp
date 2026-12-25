// include/basalt/models/deepseek41/prefill_attn.hpp - tensor-core sparse MQA for prompt chunks.
#pragma once

#include "basalt/models/deepseek41/attn.hpp"

namespace basalt::models::deepseek41 {

/// sparse_mqa with the scores and the weighted sum on fp16 tensor cores (fp32 accumulate, fp32 softmax). Same
/// arguments, workspace and result layout as sparse_mqa; the latents are the caches' (Fp8 window and Fp4 compressed,
/// whose values are exact in fp16, or F16 both). Queries and the softmax weights are rounded to fp16.
void sparse_mqa_tc(const MqaArgs& a, float* workspace, void* stream);

/// HIP port (gfx906): the prompt kernel on v_dot2_f32_f16 (prefill_attn_g906.cu), one launch for all a.n_tokens, no
/// workspace. Reads (Fp8, Fp4) and (F16, F16); returns false without launching for anything else or when the
/// environment sets BASALT_G906_ATTN=0. Queries and softmax weights rounded to fp16 (as the tensor-core kernel).
bool sparse_mqa_g906(const MqaArgs& a, void* stream);
/// HIP port: the portable fallback, the decode split-K sparse_mqa in groups of kAttnMaxTokens (workspace: sparse_mqa's
/// for kAttnMaxTokens tokens).
void sparse_mqa_tc_portable(const MqaArgs& a, float* workspace, void* stream);

}  // namespace basalt::models::deepseek41
