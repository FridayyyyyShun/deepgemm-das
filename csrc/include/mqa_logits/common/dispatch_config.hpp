// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Host dispatch types, tile constants and grid validation for non-paged MQA.

#pragma once
#include "mqa_logits/common/params.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace deepgemm::mqa::common {
struct LaunchGrid {
    uint32_t x = 0, y = 0;
};

using Kernel = void (*)(MqaParams);

inline constexpr int kM64BlockM = 64;
inline constexpr int kM64BlockN = 256;
inline constexpr int kTiledThreads = 256;

inline bool make_tiled_grid(int64_t seq_len, int64_t seq_len_kv, int block_q, int block_kv,
                            uint32_t max_x, uint32_t max_y, LaunchGrid &grid) {
    grid = {};
    if (seq_len < 0 || seq_len_kv < 0 || block_q <= 0 || block_kv <= 0)
        return false;
    if (!seq_len || !seq_len_kv)
        return true;
    // Divide before rounding up to avoid overflow for int64 dimensions.
    const uint64_t x = seq_len_kv / block_kv + (seq_len_kv % block_kv != 0);
    const uint64_t y = seq_len / block_q + (seq_len % block_q != 0);
    if (x > max_x || y > max_y)
        return false;
    grid = {uint32_t(x), uint32_t(y)};
    return true;
}

inline bool make_tiled_grid(const MqaParams &p, int block_q, int block_kv, uint32_t max_x,
                            uint32_t max_y, LaunchGrid &grid) {
    if ((p.head_dim != 32 && p.head_dim != 64 && p.head_dim != 128) ||
        p.num_heads < 1 || p.num_heads > 128 || (p.num_heads & (p.num_heads - 1))) {
        grid = {};
        return false;
    }
    return make_tiled_grid(p.seq_len, p.seq_len_kv, block_q, block_kv, max_x, max_y, grid);
}
} // namespace deepgemm::mqa::common

namespace deepgemm::mqa::bf16 {
inline constexpr int kBlockN = 256;
} // namespace deepgemm::mqa::bf16

namespace deepgemm::mqa::int8 {
// M64 issues signed 32-bit byte offsets for up to 64 rows of weights.
inline constexpr int64_t kMaxM64WeightStride = int64_t{1} << 23;
} // namespace deepgemm::mqa::int8
