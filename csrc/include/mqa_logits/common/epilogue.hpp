// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "mqa_logits/common/types.hpp"
#include "mqa_logits/common/params.hpp"
#include "mqa_logits/common/window.hpp"

namespace deepgemm::mqa::common {
struct RowWindow { int32_t start, end; };

// Apply ReLU to each completed MMAC dot, before weights and per-key scales.
// Ordinary formats follow fmaxf(dot, 0). MX keeps a NaN dot through ReLU.
template <bool IsMX>
__device__ __forceinline__ float mmac_relu(float dot) {
#if defined(__gfx938__)
    // MMAC produces a signaling NaN. With dot first, max3 quiets it and
    // selects zero on the second comparison. A single max keeps it as NaN.
    if constexpr (IsMX)
        asm("v_max_f32_e32 %0, 0, %0" : "+v"(dot));
    else
        asm("v_max3_f32 %0, %0, 0, 0" : "+v"(dot));
#elif defined(__gfx936__)
    if constexpr (IsMX) {
        // MX dequantization canonicalizes either E4M3FN NaN to positive
        // BF16 NaN. Its MMAC result survives this signed integer max.
        const int bits = __builtin_bit_cast(int, dot);
        return __builtin_bit_cast(float, __builtin_elementwise_max(bits, 0));
    } else {
        asm("v_max_f32_e32 %0, 0, %0" : "+v"(dot));
    }
#endif
    return dot;
}

__device__ __forceinline__ RowWindow clamp_row_window(
    int32_t start, int32_t end, int32_t seq_len_kv, uint32_t max_seqlen_k) {
    start = start < 0 ? 0 : (start > seq_len_kv ? seq_len_kv : start);
    end = end < 0 ? 0 : (end > seq_len_kv ? seq_len_kv : end);
    const int64_t limit = int64_t(start) + int64_t(max_seqlen_k);
    return {start, int32_t(end < limit ? end : limit)};
}

template <bool Packet = true, class Params>
__device__ __forceinline__ TileWindow load_tile_window(const Params &p, int64_t m0,
    int64_t n0, int vm, int vn, int lane, RowWindow &row) {
    bool any = false, covered = true;
    row = {0, 0};
    if (lane < vm) {
        const int32_t seq_len_kv = int32_t(p.seq_len_kv);
        const int32_t start = p.cu_seq_len_k_start ? p.cu_seq_len_k_start[m0 + lane] : 0;
        const int32_t end = p.cu_seq_len_k_end ? p.cu_seq_len_k_end[m0 + lane] : seq_len_kv;
        row = clamp_row_window(start, end, seq_len_kv, p.max_seqlen_k);
        any = row.start < row.end && row.start < int32_t(n0 + vn) && row.end > int32_t(n0);
        // The full fast path writes complete four-float packets, including N tails.
        covered = row.start <= int32_t(n0) &&
            int64_t(row.end) >= n0 + (Packet ? ((vn + 3) & ~3) : vn);
    }
    // Conditional loads must reconverge before full-wave collectives.
    return {__ballot(any) != 0, __ballot(!covered) == 0};
}

__device__ __forceinline__ RowWindow shuffle_row_window(RowWindow w, int row, bool full = false) {
    const int32_t start = __shfl(w.start, row, 64);
    const int32_t end = full ? 0 : __shfl(w.end, row, 64);
    return {start, end};
}

template <class Params, class Value>
__device__ __forceinline__ void store_logits4(const Params &p, int64_t row,
    int64_t col, Value value, RowWindow w, bool tile_full) {
    static_assert(sizeof(Value) == 16);
    const int32_t c = int32_t(col);
    const int64_t packet_index = row * p.stride_logits + int64_t(c - w.start);
    if (tile_full || (w.start <= c && c + 3 < w.end)) {
        float *dst = p.logits + packet_index;
        // Subtracting w.start can leave dst aligned to a float but not a
        // four-float vector. memcpy only requires float alignment here.
        __builtin_memcpy(dst, &value, 16);
    } else if (w.start <= c + 3 && c < w.end) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (w.start <= c + j && c + j < w.end)
                p.logits[packet_index + j] = value[j];
    }
}

} // namespace deepgemm::mqa::common
