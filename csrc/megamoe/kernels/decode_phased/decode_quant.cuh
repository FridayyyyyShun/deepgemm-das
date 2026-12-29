// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Decode-path L1 activation quantization (full-row single scale).
// The unified LL/HT paths quantize inside the L1 GEMM epilogue with a
// group-128 scale; the decode backend instead writes BF16 from the L1
// epilogue and runs this standalone pass, which is cheaper at 16-row tiles
// because it drops the cross-warp amax reduction from the epilogue.
//
// Key tricks kept from the source:
//   * amax in the integer domain: for bf16 the positive half compares
//     identically as unsigned, so the whole reduction is LOP3/IMAX;
//   * `__uint_as_float(magnitude << 16)` rebuilds the float without any
//     bf16 -> float conversion;
//   * one scale for the whole row.  The scale is stored at
//     `scales[row * ScaleStride]`, i.e. slot 0 of the existing group-wise
//     l2_sf row (ScaleStride = intermediate / kGroupQuantSize), so the
//     unified buffer layout does not change.

#include "params.h"
#include "activation_device.cuh"

namespace deep_gemm::mega::hcu::decode_pair32 {

__device__ __forceinline__ float decode_quant_clamp(float value, float limit) {
    return fminf(fmaxf(value, -limit), limit);
}

template <uint32_t Width, uint32_t Waves, uint32_t ScaleStride, uint32_t Lanes,
          bool InterleavedPairs, bool InputRow = false, bool BatchHT = false>
__device__ __forceinline__ void quantize_l1_rows_fast_fp8(
    const uint16_t* activation, uint8_t* output, float* scales, uint32_t valid_rows,
    uint32_t first_row = UINT32_MAX) {
    using Packed = uint32_t __attribute__((vector_size(16)));
    using Vec2U32 = uint32_t __attribute__((vector_size(8)));
    using FloatPair = __attribute__((__vector_size__(2 * sizeof(float)))) float;
    constexpr uint32_t columns_per_lane = 8;
    constexpr uint32_t vectors_per_lane = Width / (Lanes * columns_per_lane);
    static_assert(Width % (Lanes * columns_per_lane) == 0);
    static_assert(!InterleavedPairs || (Lanes % 4 == 0));

    const uint32_t lane = threadIdx.x % Lanes;
    const uint32_t restored_lane =
        (lane & ~3u) | ((lane & 1u) << 1) | ((lane & 2u) >> 1);
    const uint32_t initial_row = first_row == UINT32_MAX ? threadIdx.x / Lanes : first_row;

    // HT uses 24 groups of 32 lanes, with nine vector reads per row.
    // Start the next two rows early and wait only for the one being packed.
    // Reading a valid row for a short final batch keeps vmcnt uniform.
    constexpr uint32_t kBatch = BatchHT ? 3 : 1;
    static_assert(!BatchHT || (Lanes == 32 && Waves == 24 && Width == 2304));
    for (uint32_t start = initial_row; start < valid_rows; start += Waves * kBatch) {
        Packed storage[kBatch][vectors_per_lane];
        #pragma unroll
        for (uint32_t r = 0; r < kBatch; ++r) {
            const uint32_t next = start + r * Waves;
            const uint32_t row = next < valid_rows ? next : start;
            if constexpr (BatchHT) {
                #pragma unroll
                for (uint32_t i = 0; i < vectors_per_lane; ++i) {
                    const uint32_t off = row * (2 * Width) + (lane + i * Lanes) * 16;
                    asm volatile("global_load_dwordx4 %0, %1, %2"
                                 : "=v"(storage[r][i]) : "v"(off), "s"(activation) : "memory");
                }
            } else {
                const auto* values = reinterpret_cast<const Packed*>(activation + row * Width);
                #pragma unroll
                for (uint32_t i = 0; i < vectors_per_lane; ++i) {
                    const uint64_t addr = reinterpret_cast<uint64_t>(values + lane + i * Lanes);
                    asm volatile("global_load_dwordx4 %0, %1, off\n\t"
                                 : "=v"(storage[r][i]) : "v"(addr));
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0; r < kBatch; ++r) {
            const uint32_t row = start + r * Waves;
            auto& loaded = storage[r];
            if constexpr (BatchHT) {
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(%0)" :: "n"((kBatch - 1 - r) * vectors_per_lane) : "memory");
                __builtin_amdgcn_sched_barrier(0);
                if (row >= valid_rows) continue;
            } else {
                asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            }
            auto* quantized = reinterpret_cast<Vec2U32*>(output + row * Width);
            // The hardware wait needs an SSA edge to keep register consumers after it.
            #pragma unroll
            for (uint32_t i = 0; i < vectors_per_lane; ++i)
                asm volatile("" : "+v"(loaded[i]));

            uint32_t mag_pk = 0u;
            if constexpr (BatchHT) {
                // Reduce along four independent chains to hide the max latency.
                uint32_t peak[4] = {};
                #pragma unroll
                for (uint32_t i = 0; i < vectors_per_lane; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t pair = loaded[i][j] & 0x7fff7fffu;
                        asm("v_pk_max_i16 %0, %0, %1" : "+v"(peak[j]) : "v"(pair));
                    }
                }
                asm("v_pk_max_i16 %0, %0, %1" : "+v"(peak[0]) : "v"(peak[2]));
                asm("v_pk_max_i16 %0, %0, %1" : "+v"(peak[1]) : "v"(peak[3]));
                asm("v_pk_max_i16 %0, %1, %2" : "=v"(mag_pk) : "v"(peak[0]), "v"(peak[1]));
            } else {
                #pragma unroll
                for (uint32_t i = 0; i < vectors_per_lane; ++i) {
                    const uint32_t m0 = loaded[i][0] & 0x7fff7fffu;
                    const uint32_t m1 = loaded[i][1] & 0x7fff7fffu;
                    const uint32_t m2 = loaded[i][2] & 0x7fff7fffu;
                    const uint32_t m3 = loaded[i][3] & 0x7fff7fffu;
                    asm("v_pk_max_i16 %0, %0, %1\n\t"
                        "v_pk_max_i16 %0, %0, %2\n\t"
                        "v_pk_max_i16 %0, %0, %3\n\t"
                        "v_pk_max_i16 %0, %0, %4"
                        : "+&v"(mag_pk) : "v"(m0), "v"(m1), "v"(m2), "v"(m3));
                }
            }
            uint32_t magnitude = max(mag_pk & 0xffffu, mag_pk >> 16);
            #pragma unroll
            for (uint32_t mask = Lanes / 2; mask; mask /= 2) {
                magnitude = max(magnitude,
                                static_cast<uint32_t>(__shfl_xor(static_cast<int>(magnitude), mask)));
            }

            const float amax = fmaxf(__uint_as_float(magnitude << 16), InputRow ? 1.0e-4f : 1.0e-10f);
            const float scale = amax * (1.0f / 448.0f);
            const float inv_scale = 448.0f * __frcp_rn(amax);
            const FloatPair inv_pair{inv_scale, inv_scale};
            if (lane == 0) {
                const uint64_t sf_addr = reinterpret_cast<uint64_t>(scales + row * ScaleStride);
                if constexpr (InputRow)
                    asm volatile("global_store_dword %0, %1, off slc\n\t" :: "v"(sf_addr), "v"(scale));
                else
                    asm volatile("global_store_dword %0, %1, off\n\t" :: "v"(sf_addr), "v"(scale));
            }

            auto cvt_pair = [&](uint32_t w0, uint32_t w1) __attribute__((always_inline)) -> uint32_t {
                FloatPair p0{__uint_as_float(w0 << 16), __uint_as_float(w0 & 0xffff0000u)};
                FloatPair p1{__uint_as_float(w1 << 16), __uint_as_float(w1 & 0xffff0000u)};
                asm("v_pk_mul_f32 %0, %0, %2\n\t"
                    "v_pk_mul_f32 %1, %1, %2"
                    : "+&v"(p0), "+&v"(p1) : "v"(inv_pair));
                uint32_t pk = __builtin_hcu_cvt_pk_fp8_f32(p0[0], p0[1], 0u, false);
                pk = __builtin_hcu_cvt_pk_fp8_f32(p1[0], p1[1], pk, true);
                return pk;
            };

            #pragma unroll
            for (uint32_t i = 0; i < vectors_per_lane; ++i) {
                const uint32_t pk0 = cvt_pair(loaded[i][0], loaded[i][1]);
                const uint32_t pk1 = cvt_pair(loaded[i][2], loaded[i][3]);
                if constexpr (BatchHT && !InterleavedPairs) {
                    // Pair32 already produced eight consecutive channels.
                    const uint32_t off = row * Width + (i * Lanes + lane) * 8;
                    const Vec2U32 bytes{pk0, pk1};
                    asm volatile("global_store_dwordx2 %0, %1, %2"
                                 :: "v"(off), "v"(bytes), "s"(output) : "memory");
                } else if constexpr (BatchHT) {
                    // Store the two halves of a four-lane group directly in
                    // interleaved order, without exchanging data between lanes.
                    const uint32_t off = row * Width + (i * Lanes + (lane & ~3u)) * 8 + (lane & 3u) * 4;
                    asm volatile("global_store_dword %0, %1, %2\n\t"
                                 "global_store_dword %0, %3, %2 offset:16"
                                 :: "v"(off), "v"(pk0), "s"(output), "v"(pk1) : "memory");
                } else if constexpr (InterleavedPairs) {
                    const bool odd = (lane & 1u) != 0;
                    const uint32_t peer = __shfl_xor(odd ? pk0 : pk1, 1);
                    const Vec2U32 out2 = odd ? Vec2U32{peer, pk1} : Vec2U32{pk0, peer};
                    const uint64_t qaddr = reinterpret_cast<uint64_t>(quantized + restored_lane + i * Lanes);
                    asm volatile("global_store_dwordx2 %0, %1, off\n\t" :: "v"(qaddr), "v"(out2));
                } else {
                    const Vec2U32 out2{pk0, pk1};
                    const uint64_t qaddr = reinterpret_cast<uint64_t>(quantized + lane + i * Lanes);
                    if constexpr (InputRow)
                        asm volatile("global_store_dwordx2 %0, %1, off slc\n\t" :: "v"(qaddr), "v"(out2));
                    else
                        asm volatile("global_store_dwordx2 %0, %1, off\n\t" :: "v"(qaddr), "v"(out2));
                }
            }
        }
    }
}

#pragma float_control(precise, on, push)
// Width  : row length in elements (== intermediate_hidden)
// Waves  : rows processed in parallel per call
// QuantMode: 0 -> qmax/amax, 1 -> rcpf(scale), 2 -> 1/scale, 3 -> amax/qmax
template <uint32_t Width, uint32_t Waves = 16, uint32_t QuantMode = 0,
          uint32_t ScaleStride = 1, uint32_t Lanes = kWarpSize, bool IsInt8 = false,
          bool InterleavedPairs = false, bool FastHTFp8 = false, bool Swizzle = false>
__device__ __forceinline__ void quantize_decode_l1_rows(
    const uint16_t* activation, uint8_t* output, float* scales, uint32_t valid_rows,
    uint32_t first_row = UINT32_MAX) {
    if constexpr (FastHTFp8 && !IsInt8) {
        quantize_l1_rows_fast_fp8<Width, Waves, ScaleStride, Lanes, InterleavedPairs, false, true>(
            activation, output, scales, valid_rows, first_row);
        return;
    }
    using Packed = uint32_t __attribute__((vector_size(16)));
    constexpr uint32_t columns_per_lane = 8;
    constexpr uint32_t vectors_per_lane = Width / (Lanes * columns_per_lane);
    constexpr float qmax = IsInt8 ? 127.0f : 448.0f;
    static_assert(Width % (Lanes * columns_per_lane) == 0);
    static_assert(!InterleavedPairs || (!IsInt8 && Lanes % 4 == 0));
    uint32_t tid = threadIdx.x;
    if constexpr (Swizzle) asm volatile("" : "+v"(tid));
    const uint32_t lane = tid % Lanes;
    const uint32_t restored_lane =
        (lane & ~3u) | ((lane & 1u) << 1) | ((lane & 2u) >> 1);
    const uint32_t initial_row = first_row == UINT32_MAX ? tid / Lanes : first_row;
    for (uint32_t row = initial_row; row < valid_rows; row += Waves) {
        auto* values = reinterpret_cast<const Packed*>(activation + row * Width);
        auto* quantized = reinterpret_cast<uint2*>(output + row * Width);
        Packed loaded[vectors_per_lane];
        uint32_t magnitude = 0;
        #pragma unroll
        for (uint32_t i = 0; i < vectors_per_lane; ++i)
            loaded[i] = __builtin_nontemporal_load(values + lane + i * Lanes);
        #pragma unroll
        for (uint32_t i = 0; i < vectors_per_lane; ++i) {
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                magnitude = max(magnitude, loaded[i][j] & 0x7fffu);
                magnitude = max(magnitude, (loaded[i][j] >> 16) & 0x7fffu);
            }
        }
        if constexpr (Swizzle) {
            // Each aligned half-wave owns an independent row.
            static_assert(Lanes == 32);
            auto reduce = [&](auto step) {
                constexpr int pattern = 0x1f | (decltype(step)::value << 10);
                magnitude = max(magnitude, uint32_t(__builtin_amdgcn_ds_swizzle(magnitude, pattern)));
            };
            reduce(std::integral_constant<int, 16>{});
            reduce(std::integral_constant<int, 8>{});
            reduce(std::integral_constant<int, 4>{});
            reduce(std::integral_constant<int, 2>{});
            reduce(std::integral_constant<int, 1>{});
        } else {
            #pragma unroll
            for (uint32_t mask = Lanes / 2; mask; mask /= 2)
                magnitude = max(magnitude, __shfl_xor(magnitude, mask));
        }
        const float amax = fmaxf(__uint_as_float(magnitude << 16), 1.0e-10f);
        const float scale = QuantMode == 3 ? amax / qmax : amax * (1.0f / qmax);
        float inv_scale;
        if constexpr (QuantMode == 1)
            inv_scale = __builtin_amdgcn_rcpf(scale);
        else if constexpr (QuantMode == 2 || QuantMode == 3)
            inv_scale = 1.0f / scale;
        else
            inv_scale = qmax / amax;
        if (lane == 0) scales[row * ScaleStride] = scale;
        #pragma unroll
        for (uint32_t i = 0; i < vectors_per_lane; ++i) {
            uint32_t packed[2]{};
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t pair = loaded[i][j];
                if constexpr (IsInt8) {
                    const float lo = __uint_as_float(pair << 16) * inv_scale;
                    const float hi = __uint_as_float(pair & 0xffff0000u) * inv_scale;
                    const uint32_t bytes = static_cast<uint8_t>(fp32_to_int8(lo)) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(fp32_to_int8(hi))) << 8);
                    packed[j / 2] |= bytes << ((j % 2) * 16);
                } else {
                    const float2 values2 = make_float2(
                        decode_quant_clamp(__uint_as_float(pair << 16) * inv_scale, 448.0f),
                        decode_quant_clamp(__uint_as_float(pair & 0xffff0000u) * inv_scale, 448.0f));
                    const auto fp8 = __hip_cvt_float2_to_fp8x2(values2, __HIP_SATFINITE, __HIP_E4M3);
                    packed[j / 2] |= static_cast<uint32_t>(__builtin_bit_cast(uint16_t, fp8)) << ((j % 2) * 16);
                }
            }
            if constexpr (InterleavedPairs) {
                // The low/high dwords hold four contiguous columns from
                // distinct fragments. Pair adjacent lanes, then swap the
                // two index bits to write the original FP8 order.
                const bool odd = (lane & 1u) != 0;
                const uint32_t peer = __shfl_xor(packed[odd ? 0 : 1], 1);
                quantized[restored_lane + i * Lanes] = odd
                    ? make_uint2(peer, packed[1]) : make_uint2(packed[0], peer);
            } else {
                quantized[lane + i * Lanes] = make_uint2(packed[0], packed[1]);
            }
        }
    }
}
#pragma float_control(pop)

} // namespace deep_gemm::mega::hcu::decode_pair32
