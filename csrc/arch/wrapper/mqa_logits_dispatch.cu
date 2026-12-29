// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Dispatch non-paged MQA to the dtype-specific Tensor adapters.
#include "mqa_logits/dispatch.h"
#include "mqa_logits/common/backend.hpp"

namespace deepgemm {
torch::Tensor mqa_logits(
    const torch::Tensor &q_fp, const torch::Tensor &kv_fp, const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    const torch::optional<torch::Tensor> &kv_sf, int64_t max_seqlen_k,
    const torch::optional<torch::Tensor> &q_sf) {
    TORCH_CHECK(q_fp.defined() && kv_fp.defined(), "mqa_logits requires defined Q and K");
    if (q_sf.has_value() && q_sf->defined()) {
#if defined(DEEPGEMM_ENABLE_GFX936) || defined(DEEPGEMM_ENABLE_GFX938)
        TORCH_CHECK(kv_sf.has_value() && kv_sf->defined(),
                    "mqa_logits MXFP8/MXFP4 requires both q_scale and kv_scale (packed UE8M0 int32)");
        return mqa::mx::mqa_logits_mx(
            q_fp, *q_sf, kv_fp, *kv_sf, weights, cu_seq_len_k_start, cu_seq_len_k_end,
            seq_len, seq_len_kv, num_heads, head_dim, max_seqlen_k);
#else
        TORCH_CHECK(false, "mqa_logits MXFP8/MXFP4 was not built; enable gfx936 or gfx938");
#endif
    }
    if (q_fp.scalar_type() == torch::kBFloat16 && kv_fp.scalar_type() == torch::kInt8) {
#if defined(DEEPGEMM_ENABLE_GFX936) || defined(DEEPGEMM_ENABLE_GFX938)
        TORCH_CHECK(kv_sf.has_value() && kv_sf->defined(),
                    "mqa_logits BF16/FP4 requires packed UE8M0 int32 scales");
        return mqa::bf16_fp4::mqa_logits_bf16_fp4(
            q_fp, kv_fp, weights, cu_seq_len_k_start, cu_seq_len_k_end, *kv_sf, max_seqlen_k);
#else
        TORCH_CHECK(false, "mqa_logits BF16/FP4 was not built; enable gfx936 or gfx938");
#endif
    }
    TORCH_CHECK(q_fp.scalar_type() == kv_fp.scalar_type(), "mqa_logits Q/K dtype must match");
    if (q_fp.scalar_type() == torch::kFloat8_e4m3fn) {
#if defined(DEEPGEMM_ENABLE_GFX938)
        return mqa::fp8::mqa_logits_fp8(
            q_fp, kv_fp, weights, cu_seq_len_k_start, cu_seq_len_k_end,
            seq_len, seq_len_kv, num_heads, head_dim, kv_sf, max_seqlen_k);
#else
        TORCH_CHECK(false, "mqa_logits FP8 was not built; enable gfx938");
#endif
    }
    if (q_fp.scalar_type() == torch::kInt8) {
#if defined(DEEPGEMM_ENABLE_GFX936) || defined(DEEPGEMM_ENABLE_GFX938)
        return mqa::int8::mqa_logits_int8(
            q_fp, kv_fp, weights, cu_seq_len_k_start, cu_seq_len_k_end,
            seq_len, seq_len_kv, num_heads, head_dim, kv_sf, max_seqlen_k);
#else
        TORCH_CHECK(false, "mqa_logits INT8 was not built; enable gfx936 or gfx938");
#endif
    }
    if (q_fp.scalar_type() == torch::kBFloat16) {
#if defined(DEEPGEMM_ENABLE_GFX936) || defined(DEEPGEMM_ENABLE_GFX938)
        return mqa::bf16::mqa_logits_bf16(
            q_fp, kv_fp, weights, cu_seq_len_k_start, cu_seq_len_k_end,
            seq_len, seq_len_kv, num_heads, head_dim, kv_sf, max_seqlen_k);
#else
        TORCH_CHECK(false, "mqa_logits BF16 was not built; enable gfx936 or gfx938");
#endif
    }
    TORCH_CHECK(false, "mqa_logits supports BF16, INT8, FP8 E4M3FN, BF16/FP4, MXFP8 and MXFP4 Q/K only");
}
} // namespace deepgemm
