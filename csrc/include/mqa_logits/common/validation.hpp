// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "mqa_logits/common/output.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>
#include <limits>

namespace deepgemm::mqa::common {
enum class MqaArch { Gfx936, Gfx938 };

inline MqaArch check_arch(const char *arch, const char *backend) {
    const bool is_gfx936 = std::strncmp(arch, "gfx936", 6) == 0;
    const bool is_gfx938 = std::strncmp(arch, "gfx938", 6) == 0;
    TORCH_CHECK(is_gfx936 || is_gfx938, backend, " requires gfx936/gfx938, got ", arch);
#ifndef DEEPGEMM_ENABLE_GFX936
    TORCH_CHECK(!is_gfx936, backend, " was not built for gfx936; include gfx936 in PYTORCH_ROCM_ARCH");
#endif
#ifndef DEEPGEMM_ENABLE_GFX938
    TORCH_CHECK(!is_gfx938, backend, " was not built for gfx938; include gfx938 in PYTORCH_ROCM_ARCH");
#endif
    return is_gfx936 ? MqaArch::Gfx936 : MqaArch::Gfx938;
}

inline MqaArch check_device(const hipDeviceProp_t &prop, const char *backend) {
    const auto arch = check_arch(prop.gcnArchName, backend);
    TORCH_CHECK(prop.warpSize == 64, backend, " requires wave64, got wave", prop.warpSize);
    return arch;
}

inline void check_tensor(const torch::Tensor &t, const torch::Tensor &q_fp,
                         at::ScalarType dtype, const char *name, const char *backend) {
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == q_fp.device(), backend, ": ", name,
                " must be on Q's CUDA/HIP device");
    TORCH_CHECK(t.scalar_type() == dtype, backend, ": ", name, " must have dtype ", dtype,
                ", got ", t.scalar_type());
}

// Check the signed 64-bit element span, pointer alignment and virtual address overflow.
template <uint64_t Bytes, uint64_t Alignment = 4, typename GetPointer>
auto checked_pointer(GetPointer get_pointer, int64_t rows, int64_t stride, int64_t width,
                     const char *name, const char *backend) {
    static_assert(Bytes > 0 && Alignment > 0 && !(Alignment & (Alignment - 1)));
    const uint64_t limit = uint64_t(std::numeric_limits<int64_t>::max()) / Bytes;
    TORCH_CHECK(rows > 0 && width > 0 && stride >= width && uint64_t(width) <= limit &&
                    uint64_t(rows - 1) <= (limit - width) / uint64_t(stride),
                backend, ": ", name, " address span exceeds signed 64-bit range");
    auto pointer = get_pointer();
    const uint64_t address = reinterpret_cast<uintptr_t>(pointer);
    TORCH_CHECK((address & (Alignment - 1)) == 0, backend, ": ", name,
                " requires ", Alignment, "-byte pointer alignment");
    const uint64_t row_width_bytes = uint64_t(width) * Bytes;
    const uint64_t row_stride_bytes = uint64_t(rows == 1 ? width : stride) * Bytes;
    const uint64_t addr_limit = std::numeric_limits<uint64_t>::max();
    TORCH_CHECK(row_width_bytes <= addr_limit - address &&
                    uint64_t(rows - 1) <= (addr_limit - address - row_width_bytes) / row_stride_bytes,
                backend, ": ", name, " address span overflows");
    return pointer;
}
} // namespace deepgemm::mqa::common
