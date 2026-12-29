// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include <torch/extension.h>
#include <cstdint>
#include <limits>
#include <ATen/core/LegacyTypeDispatch.h>

namespace deepgemm::mqa::common {
inline int64_t checked_logits_width(int64_t max_seqlen_k) {
    TORCH_CHECK(max_seqlen_k > 0 &&
                    max_seqlen_k <= std::numeric_limits<int32_t>::max(),
                "mqa_logits: max_seqlen_k must be in [1, INT32_MAX]");
    return max_seqlen_k;
}

// Both the starting address and the row stride must be 1024-byte aligned.
// Overallocate by at most one row-alignment unit for a possibly offset block.
template <at::ScalarType DType = at::kFloat>
inline torch::Tensor allocate_logits(const torch::Tensor &q_fp, int64_t seq_len, int64_t max_seqlen_k) {
    static_assert(DType == at::kFloat || DType == at::kBFloat16);
    constexpr int64_t alignment = 1024;
    constexpr int64_t element_bytes = DType == at::kFloat ? sizeof(float) : sizeof(at::BFloat16);
    constexpr int64_t unit = alignment / element_bytes;
    constexpr int64_t padding = unit - 1;
    const int64_t stride_logits = (max_seqlen_k + padding) / unit * unit;
    TORCH_CHECK(seq_len >= 0 &&
                    seq_len <= (std::numeric_limits<int64_t>::max() / element_bytes - padding) / stride_logits,
                "mqa_logits: output span exceeds signed 64-bit range");
    auto storage = torch::empty({seq_len * stride_logits + padding}, q_fp.options().dtype(DType));
    const auto address = reinterpret_cast<uintptr_t>(storage.data_ptr());
    const int64_t offset = int64_t((alignment - address % alignment) % alignment) / element_bytes;
    // This is fresh, private output storage, with no user aliases or history.
    // Skip autograd view-history construction only for this metadata operation;
    // do not use InferenceMode: the returned tensor keeps a normal version counter.
    TORCH_INTERNAL_ASSERT(!storage.requires_grad());
    at::AutoDispatchBelowADInplaceOrView view_guard;
    return storage.as_strided({seq_len, max_seqlen_k}, {stride_logits, 1}, offset);
}
} // namespace deepgemm::mqa::common
