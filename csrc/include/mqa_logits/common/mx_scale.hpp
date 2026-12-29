// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace deepgemm::mqa::common {

// Set the high bit in each byte with threshold <= magnitude < 0x7f.
// Signs have been masked off, so neither addition carries between bytes.
__device__ __forceinline__ uint32_t fp8x4_finite_ge(uint32_t magnitudes, uint32_t threshold) {
    const uint32_t ge = magnitudes + (128u - threshold) * 0x01010101u;
    const uint32_t nan = magnitudes + 0x01010101u;
    return ge & ~nan & 0x80808080u;
}

template <int G>
__device__ __forceinline__ void sf_min_max(uint32_t sf, uint32_t &lo, uint32_t &hi) {
    static_assert(G == 1 || G == 2 || G == 4);
    lo = hi = sf & 0xffu;
#pragma unroll
    for (int i = 1; i < G; ++i) {
        const uint32_t e = (sf >> (8 * i)) & 0xffu;
        lo = min(lo, e);
        hi = max(hi, e);
    }
}

// Stage 1 assigns two adjacent lanes per group and 2*G lanes per vector.
// A finite group of signed zeros can use any scale. Keep hi unchanged because
// the MXFP8 repair kernels derive it again from the original packed scales.
template <int G, bool IsFP4>
__device__ __forceinline__ bool fit_mx_exponents(
    uint32_t payload_bits, uint32_t max_spread, uint32_t hi, uint32_t &lo, uint32_t &exponent) {
    static_assert(G == 2 || G == 4);
    const bool in_range = lo >= 32u && hi <= 220u;
    if (__builtin_expect(in_range && hi - lo <= max_spread, true))
        return true;
    if (!in_range)
        return false;
    // Repair forms the FP32 ratio 2^(exponent-hi) by writing exponent bits.
    if (!IsFP4 && hi - lo > 126u)
        return false;

    // OR the already loaded payload words, then ignore the sign bits.
    constexpr uint32_t magnitude = IsFP4 ? 0x77777777u : 0x7f7f7f7fu;
    const uint32_t floor_exp = hi - max_spread;
    // Every lane of this vector takes the same branch. Test both halves
    // before adjusting the exponent, even if just one lane is nonzero.
    const uint64_t unsafe = __ballot(exponent < floor_exp && (payload_bits & magnitude) != 0);
    constexpr unsigned lanes = 2 * G;
    const unsigned first = (threadIdx.x & 63u) & ~(lanes - 1u);
    if (((unsafe >> first) & ((1u << lanes) - 1u)) != 0)
        return false;

    // A group below the floor has zero payload in both halves.
    lo = floor_exp;
    exponent = max(exponent, floor_exp);
    return true;
}
} // namespace deepgemm::mqa::common
