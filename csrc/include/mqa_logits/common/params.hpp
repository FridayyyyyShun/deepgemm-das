// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include <cstdint>
#include <type_traits>

namespace deepgemm::mqa::common {
struct MqaParams {
    // Internal host/device launch arguments for window-relative output.
    uint32_t max_seqlen_k = 0;
    // Q [M,H,D] and K [N,D] are contiguous. Only weights and output need a row stride.
    const uint8_t *q;
    const uint8_t *kv;
    const float *weights;
    const float *kv_sf; /* per-KV-token scale; nullptr selects unit scale */
    float *logits;
    int64_t seq_len, seq_len_kv, num_heads, head_dim;
    int64_t stride_weights, stride_logits;
    /* Optional contiguous signed int32 [M] bounds, clamped to [0,N] on
     * device. Null bounds mean 0/N. An end <= start denotes an empty window. */
    const int32_t *cu_seq_len_k_start;
    const int32_t *cu_seq_len_k_end;
};

static_assert(std::is_standard_layout_v<MqaParams>);
} // namespace deepgemm::mqa::common

namespace deepgemm::mqa::fp8 {
using MqaFp8Params = common::MqaParams;
} // namespace deepgemm::mqa::fp8

namespace deepgemm::mqa::int8 {
using MqaInt8Params = common::MqaParams;
} // namespace deepgemm::mqa::int8

namespace deepgemm::mqa::bf16 {
using MqaBf16Params = common::MqaParams;
} // namespace deepgemm::mqa::bf16
