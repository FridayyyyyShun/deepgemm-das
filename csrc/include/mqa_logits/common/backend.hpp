// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once

#include <cstdint>
#include <torch/extension.h>

namespace deepgemm::mqa::bf16 {
// The BF16 adapter rejects unsupported architectures.
// Output is FP32 [M,W] with align(W,256) row stride.
torch::Tensor mqa_logits_bf16(
    const torch::Tensor &q_fp, const torch::Tensor &kv_fp, const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    const torch::optional<torch::Tensor> &kv_sf, int64_t max_seqlen_k);
} // namespace deepgemm::mqa::bf16

namespace deepgemm::mqa::int8 {
// Tensor adapter for INT8 Q.
torch::Tensor mqa_logits_int8(
    const torch::Tensor &q_fp, const torch::Tensor &kv_fp, const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    const torch::optional<torch::Tensor> &kv_sf, int64_t max_seqlen_k);
} // namespace deepgemm::mqa::int8

namespace deepgemm::mqa::fp8 {
// Tensor adapter for FP8 Q.
torch::Tensor mqa_logits_fp8(
    const torch::Tensor &q_fp, const torch::Tensor &kv_fp, const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    const torch::optional<torch::Tensor> &kv_sf, int64_t max_seqlen_k);
} // namespace deepgemm::mqa::fp8

namespace deepgemm::mqa::bf16_fp4 {

torch::Tensor mqa_logits_bf16_fp4(
    const torch::Tensor& q_fp,
    const torch::Tensor& kv_fp,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seq_len_k_start,
    const torch::Tensor& cu_seq_len_k_end,
    const torch::Tensor& kv_sf,
    int64_t max_seqlen_k);

}  // namespace deepgemm::mqa::bf16_fp4

namespace deepgemm::mqa::mx {
// SM100-compatible MXFP8 / MXFP4 MQA logits (dual UE8M0 scales, BF16 or FP32 weights/output).
torch::Tensor mqa_logits_mx(
    const torch::Tensor &q_fp, const torch::Tensor &q_sf,
    const torch::Tensor &kv_fp, const torch::Tensor &kv_sf,
    const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim, int64_t max_seqlen_k);
} // namespace deepgemm::mqa::mx

namespace deepgemm::mqa::mx_fp8 {
// gfx938 single-scale FP8 MMAC fast path for SM100 MXFP8 / MXFP4.
// Returns true if launched; sets *fallback_flag = 1 on extreme scale/spread for zero-sync fallback.
bool try_launch_mqa_logits_mx_fp8(
    const torch::Tensor &q_fp, const torch::Tensor &q_sf,
    const torch::Tensor &kv_fp, const torch::Tensor &kv_sf,
    const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    torch::Tensor &logits, torch::Tensor &flag_buf,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    int64_t max_seqlen_k, bool is_fp4, bool bf16_io);
} // namespace deepgemm::mqa::mx_fp8
