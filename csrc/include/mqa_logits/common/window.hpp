// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace deepgemm::mqa::common {
template <int Rows> __device__ __forceinline__ int tail_rows(int64_t remaining) {
    return remaining <= 0 ? 0 : remaining >= Rows ? Rows : int(remaining);
}

struct TileWindow {
    bool any, full;
};
} // namespace deepgemm::mqa::common
