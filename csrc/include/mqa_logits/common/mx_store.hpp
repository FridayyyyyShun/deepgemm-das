// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "mqa_logits/common/epilogue.hpp"
#include <type_traits>

namespace deepgemm::mqa::common {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
#if defined(__gfx938__)
// Native RNE preserves NaNs, including the all-ones result of a gfx938 MMAC/ReLU.
// The inline forms work across DTK versions with different builtin signatures.
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    asm("v_cvt_bf16_f32 %0, %0" : "+v"(x));
    return uint16_t(__builtin_bit_cast(uint32_t, x));
}

__device__ __forceinline__ I2 pack_f4_to_bf16_i2(F4 v) {
    I2 packed;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(packed[0]) : "v"(v[0]), "v"(v[1]));
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(packed[1]) : "v"(v[2]), "v"(v[3]));
    return packed;
}
#else
// Round finite values to nearest even. Integer rounding can wrap a NaN
// such as 0xffffffff to zero, or discard its entire payload and yield Inf.
__device__ __forceinline__ uint32_t rne_hi16(uint32_t u) {
    const uint32_t rounded = u + 0x7fffu + ((u >> 16) & 1u);
    return __builtin_isnan(__builtin_bit_cast(float, u)) ? 0x7fc00000u : rounded;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    return uint16_t(rne_hi16(__builtin_bit_cast(uint32_t, x)) >> 16);
}

// Keep the whole-vector bit_cast for AICC.
__device__ __forceinline__ I2 pack_f4_to_bf16_i2(F4 v) {
    const I4 iv = __builtin_bit_cast(I4, v);
    const uint32_t u0 = rne_hi16(uint32_t(iv[0]));
    const uint32_t u1 = rne_hi16(uint32_t(iv[1]));
    const uint32_t u2 = rne_hi16(uint32_t(iv[2]));
    const uint32_t u3 = rne_hi16(uint32_t(iv[3]));
    return {int(__builtin_amdgcn_perm(u1, u0, 0x07060302u)),
            int(__builtin_amdgcn_perm(u3, u2, 0x07060302u))};
}
#endif

// Skip conversion when the producer already rounded the packet before LDS.
template <class Packet>
__device__ __forceinline__ I2 bf16_store_packet(Packet value) {
    if constexpr (std::is_same_v<Packet, I2>)
        return value;
    else
        return pack_f4_to_bf16_i2(value);
}

// All MX backends use the same window-relative offsets. A full packet may
// start at an unaligned local column, so use memcpy for vector stores.
template <bool Bf16Out, class Params, class Packet>
__device__ __forceinline__ void store_mx_logits4(
    const Params &p, int64_t row, int64_t col, Packet value, RowWindow w, bool tile_full) {
    constexpr bool Prepacked = std::is_same_v<Packet, I2>;
    static_assert(std::is_same_v<Packet, F4> || (Bf16Out && Prepacked));
    const int32_t c = int32_t(col);
    const int64_t packet_index = row * p.stride_logits + int64_t(c - w.start);
    if constexpr (Bf16Out) {
        auto *logits = reinterpret_cast<uint16_t *>(p.logits);
        if (tile_full || (w.start <= c && c + 3 < w.end)) {
            const I2 packed = bf16_store_packet(value);
            __builtin_memcpy(logits + packet_index, &packed, 8);
        } else if (w.start <= c + 3 && c < w.end) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (w.start <= c + j && c + j < w.end) {
                    if constexpr (Prepacked)
                        logits[packet_index + j] = uint16_t(uint32_t(value[j / 2]) >> (16 * (j % 2)));
                    else
                        logits[packet_index + j] = f32_to_bf16_rne(value[j]);
                }
        }
    } else {
        auto *logits = reinterpret_cast<float *>(p.logits);
        if (tile_full || (w.start <= c && c + 3 < w.end)) {
            __builtin_memcpy(logits + packet_index, &value, 16);
        } else if (w.start <= c + 3 && c < w.end) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (w.start <= c + j && c + j < w.end)
                    logits[packet_index + j] = value[j];
        }
    }
}
#endif
} // namespace deepgemm::mqa::common
