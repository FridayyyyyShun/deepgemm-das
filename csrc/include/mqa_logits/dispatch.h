// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include <torch/extension.h>

namespace deepgemm {
// Non-paged MQA. Tensor validation and output ownership remain in each dtype adapter.
torch::Tensor mqa_logits(
    const torch::Tensor &q_fp, const torch::Tensor &kv_fp, const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    const torch::optional<torch::Tensor> &kv_sf, int64_t max_seqlen_k,
    const torch::optional<torch::Tensor> &q_sf = torch::nullopt);
} // namespace deepgemm
