// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Fused MegaMoE kernel for HCU gfx938 --UNIFIED SPLIT-BLOCK architecture.
// Single kernel covering both the LL (low-latency) and HT (high-throughput)
// paths; the GEMM family is selected by the instantiated block-M:
//   kBlockMTile <= 48  -> LL channelwise/groupwise GEMM
//   kBlockMTile >= 64  -> HT GEMM with A staged in LDS and B in registers
// Both families read the same packed weights. The launch specializes the
// B reader, activation packing and return order together.
//
// Block split by role:
//   - Blocks 0..kNumDispatchSMs-1 dispatch tokens, then participate in L2.
//   - The remaining blocks run both GEMMs and the fused activations.
//
// Benefits over the original fused-block design:
//   1. Role-internal sync uses __syncthreads (hardware barrier) instead of
//      SubsetBarrier (software spin-loop in SMEM).
//   2. GEMM uses all 16 warps (kNumMathWarps=16) instead of 8, doubling
//      compute parallelism per epilogue block.
//   3. Cross-role sync uses grid_sync (atomic counter) instead of
//      sync_dispatch_epilogue (SubsetBarrier within a block).
//
// Sync structure:
//
// DISPATCH blocks (0..kNumDispatchSMs-1, all 16 warps):
//   1. __syncthreads                     --after count tokens per expert
//   2. __syncthreads                     --after stake out SM offsets
//   3. grid_sync(dispatch)               --after write src_token_topk_idx
//      __syncthreads                     --grid_sync is thread0-only; hold all
//                                          threads until the sync completes
//   4. __syncthreads                     --after broadcast recv_count
//   5. grid_sync(dispatch)               --before rank_barrier
//   6. rank_barrier                      --cross-rank
//   7. grid_sync(all)                    --cross-role: dispatch ready to pull
//      __syncthreads
//   8. pull loop
//   9. __syncthreads                     --after pull (all dispatch warps done)
//
// EPILOGUE blocks (kNumDispatchSMs..63, all 16 warps):
//   1. grid_sync(all)                    --cross-role: wait for dispatch broadcast
//   2. for_each_block:
//      Linear1: wait L1 arrival ->L1 GEMM (16 warps) ->SwiGLU+quant ->signal L2 arrival
//      Linear2: wait L2 arrival ->L2 GEMM (16 warps) ->epilogue scatter
//   3. __syncthreads                     --after for_each_block
//
// ALL blocks (0..63):
//   4. grid_sync(all)                    --all blocks finished
//   5. rank_barrier                      --cross-rank
//   6. cleanup workspace
//   7. rank_barrier                      --post-cleanup cross-rank
//   8. combine (all warps participate)

#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include "params.h"
#include "workspace.cuh"
#include "buffer_layout.cuh"
#include "comm.cuh"
#include "warp_reduce.cuh"
#include "scheduler.cuh"
#include "gemm_device.cuh"
#include "gemm_device_ht.cuh"
#include "activation_device.cuh"
#include "decode_phased/decode_quant.cuh"

namespace deep_gemm::mega::hcu {

#if DG_MEGAMOE_DBUG
// Global debug counters for scatter tracking (max 128 tokens * 6 topk)
__device__ uint32_t g_scatter_total[128 * 6];
__device__ uint32_t g_scatter_zero_total[128 * 6];
#endif

// Grid sync counter indices for split-block architecture (shared with split kernel)
#ifndef DG_MEGA_SPLIT_GRID_SYNC_DEFINED
#define DG_MEGA_SPLIT_GRID_SYNC_DEFINED
constexpr uint32_t kSplitDispatchGridSyncIndex   = 0;  // dispatch blocks only
constexpr uint32_t kSplitCrossRoleGridSyncIndex  = 1;  // all blocks (cross-role)
constexpr uint32_t kSplitCombineGridSyncIndex    = 2;  // all blocks (pre-rank_barrier)

// Cross-rank barrier tags
constexpr uint32_t kSplitBeforePullBarrierTag    = 1;
constexpr uint32_t kSplitAfterCleanupBarrierTag  = 3;
#endif

constexpr bool supports_ht_packed_return(uint32_t hidden, uint32_t intermediate_hidden) {
    return hidden >= 1024 && hidden <= 8192 && hidden % 1024 == 0 &&
        intermediate_hidden % 384 == 0;
}

// The row staging buffer aliases HT L2 scratch. Enable it only where
// L2 returns straight from registers or LDS.
constexpr bool unified_ht_row_scale_geometry(
    uint32_t bm, uint32_t bk, uint32_t hidden, uint32_t intermediate,
    uint32_t l1_bn, uint32_t l1_waves, uint32_t launch_waves,
    uint32_t l2_bn, uint32_t l2_waves) {
    return DG_MEGAMOE_DBUG == 0 && bk == 64 && l1_bn == 768 &&
        l1_waves == 12 && launch_waves == 12 && intermediate % 384 == 0 &&
        intermediate % 256 == 0 && intermediate <= hidden &&
        supports_ht_packed_return(hidden, intermediate) &&
        ((bm == 128 && l2_bn == 768 && l2_waves == 12 &&
            (hidden % 768 == 0 || hidden % 768 == 512)) ||
         (bm == 64 && l2_bn == 512 && l2_waves == 8 && hidden % 512 == 0));
}

#if defined(__gfx938__)
using megamoe_vec4i_t = __attribute__((__vector_size__(16))) int32_t;

// The symmetric allocation holds a BF16 row for each (token, route).
// V4.1 packs those slots token-major, with a scale line after each N tile.
// A rank can use a different GEMM family than its peers, so the addressing
// depends only on the shared return format, never on the local tile shape.
constexpr uint32_t kV41PackedRowBytes = 5120 +
    ((5120 + kReturnTileColumns - 1) / kReturnTileColumns) * kReturnScaleStride;
static_assert(kV41PackedRowBytes + kReturnScaleStride - 1 <= 5120 * sizeof(hip_bfloat16));

template <bool MmacOrder>
static __device__ __forceinline__ void* combine_slot(
    const Buffer& buffer, uint32_t token, uint32_t route) {
    if constexpr (MmacOrder) {
        const uint64_t slot = static_cast<uint64_t>(token) * buffer.num_ranks + route;
        return buffer.base + slot * kV41PackedRowBytes;
    }
    return buffer.get_data_buffer(token, route);
}

// Issue the first two A stages before setting up B and the epilogue.
// Waves 0..7 cover stage 0. Waves 8..11 and 0..3 share stage 1.
// The stage height matches the GEMM specialization selected for this tile.
template <uint32_t Width>
static __device__ __forceinline__ void prime_ht_a(
    const void* matrix, char* lds, uint32_t valid_rows, uint32_t warp) {
    const uint64_t address = reinterpret_cast<uint64_t>(matrix);
    const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds));
    const uint32_t height = (valid_rows <= 32 ? 32 : align_u32(valid_rows, 16));
    auto load = [&](uint32_t tile, uint32_t stage) __attribute__((always_inline)) {
        const uint32_t row = tile * 16;
        if (row < valid_rows) {
            const uint64_t src = address + static_cast<uint64_t>(row) * Width + stage * 128;
            const vec4_u32 desc{broadcast_lane0(static_cast<uint32_t>(src)),
                                broadcast_lane0(static_cast<uint32_t>(src >> 32)), Width, 0u};
            const uint32_t dst = broadcast_lane0((base + 128 * (row + stage * height)) | 0x80000000u);
            asm volatile("matrix_load_128x16_b8 %0, %1, moffset:0 t lds"
                         :: "s"(desc), "s"(dst) : "memory");
        }
    };
    const uint32_t wi = broadcast_lane0(warp);
    load(wi, 0);
    if (wi >= 8) load(wi - 8, 1);
    else if (wi < 4) load(wi + 4, 1);
}

// A lane reads two consecutive INT8 dwords. Its second dword and the
// matching lane's first dword form two contiguous BF16 output vectors
// after exchanging the high/low halves with lane ^ 2.
template <bool Pair32>
static __device__ __forceinline__ megamoe_vec4i_t restore_return_pairs(
    megamoe_vec4i_t value, uint32_t lane) {
    if constexpr (Pair32) return value;
    const bool high = (lane & 2u) != 0;
    megamoe_vec4i_t result;
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const auto peer = __shfl_xor(high ? value[i] : value[i + 2], 2, kWarpSize);
        result[i] = high ? peer : value[i];
        result[i + 2] = high ? value[i + 2] : peer;
    }
    return result;
}

template <bool Pair32>
__device__ __forceinline__ uint32_t restored_return_column(uint32_t column) {
    if constexpr (Pair32)
        return (column & ~56u) | ((column & 48u) >> 1) | ((column & 8u) << 2);
    // Within a 64-column group, the lane bits [2 1 0] map to [0 1 2].
    return (column & ~63u) | ((column & 8u) << 2) | (column & 16u) | ((column & 32u) >> 2);
}

// One wave scatters a complete LL row. Each 16-lane subgroup quantizes
// 64 columns and the wave writes 256 contiguous bytes from the LDS tile.
template <bool MmacOrder, bool Pair32>
static __device__ __forceinline__ void scatter_ll_l2_returns(
    const float* tile, uint32_t column_base, uint8_t* const* destinations,
    uint32_t rows, uint32_t hidden) {
    constexpr uint32_t kColumnsPerLane = kLLPackedTileColumns / kWarpSize;
    constexpr uint32_t kLanesPerGroup = 64 / kColumnsPerLane;
    static_assert(kColumnsPerLane == 4 && kReturnTileColumns % kLLPackedTileColumns == 0);
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint32_t column = lane * kColumnsPerLane;
    constexpr float qmax = 127.0f;
    const uint32_t payload_base = column_base + packed_return_payload_padding(column_base);
    const uint32_t scale_group = column_base / 64 + lane / kLanesPerGroup;
    for (uint32_t row = threadIdx.x / kWarpSize; row < rows; row += blockDim.x / kWarpSize) {
        const auto values = *reinterpret_cast<const vec<float, kColumnsPerLane>*>(
            tile + row * kLLPackedRowStride + column);
        auto* dst = destinations[row];
        float peak = fmaxf(fmaxf(fabsf(values[0]), fabsf(values[1])),
                           fmaxf(fabsf(values[2]), fabsf(values[3])));
        #pragma unroll
        for (uint32_t step = kLanesPerGroup / 2; step > 0; step >>= 1)
            peak = fmaxf(peak, __shfl_xor(peak, step, kWarpSize));
        const float inverse = peak > 0.0f ? qmax * __frcp_rn(peak) : 0.0f;
        if ((lane % kLanesPerGroup) == 0)
            *reinterpret_cast<float*>(dst + packed_return_scale_offset(hidden, scale_group)) =
                peak * (1.0f / qmax);
        *reinterpret_cast<uint32_t*>(dst + payload_base +
            (MmacOrder ? mmac_return_column<Pair32>(column) : column)) = pack_ht_return_four(
            values[0] * inverse, values[1] * inverse, values[2] * inverse, values[3] * inverse);
    }
}

// Fallback for tiles that stage their L2 output in BF16. A wave owns one
// 64-column group and scatters its quantized bytes in the same layout as HT.
template <bool MmacOrder, bool Pair32>
static __device__ __forceinline__ void scatter_staged_l2_returns(
    const hip_bfloat16* tile, uint32_t stride, uint32_t columns, uint32_t column_base,
    uint8_t* const* destinations,
    uint32_t rows, uint32_t hidden) {
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint32_t groups = columns / kWarpSize;
    for (uint32_t item = threadIdx.x / kWarpSize; item < rows * groups;
         item += blockDim.x / kWarpSize) {
        const uint32_t row = item / groups;
        const uint32_t local_column = (item % groups) * kWarpSize;
        const uint32_t column = column_base + local_column;
        const float value = static_cast<float>(tile[row * stride + local_column + lane]);
        auto* slot = destinations[row];
        const float peak = warp_reduce_max(fabsf(value));
        constexpr float qmax = 127.0f;
        const float q = peak > 0.0f ? value * (qmax * __frcp_rn(peak)) : 0.0f;
        const uint32_t offset = column + packed_return_payload_padding(column);
        if (lane == 0)
            *reinterpret_cast<float*>(slot + packed_return_scale_offset(hidden, column / 64)) =
                peak * (1.0f / qmax);

        const uint32_t byte = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(q, -127.0f), 127.0f))) & 0xffu;
        const uint32_t byte1 = __shfl_xor(byte, 1, kWarpSize);
        const uint32_t byte2 = __shfl_xor(byte, 2, kWarpSize);
        const uint32_t byte3 = __shfl_xor(byte, 3, kWarpSize);
        if ((lane & 3) == 0)
            *reinterpret_cast<uint32_t*>(slot + offset + (MmacOrder ? mmac_return_column<Pair32>(lane) : lane)) =
                byte | (byte1 << 8) | (byte2 << 16) | (byte3 << 24);
    }
}

template <uint32_t kHidden, uint32_t kTopk, bool MmacOrder, bool Pair32>
static __device__ __forceinline__ void combine_ll_l2_returns(
    hip_bfloat16* y, const BufferSlices* slices, uint32_t num_tokens) {
    constexpr uint32_t kVectorColumns = 8;
    constexpr uint32_t kColumnsPerWave = kHidden / 2;
    constexpr uint32_t kChunks = kColumnsPerWave / (kVectorColumns * kWarpSize);
    constexpr uint32_t kGroups = kColumnsPerWave / 64;
    static_assert(kHidden % (2 * kVectorColumns * kWarpSize) == 0 && kGroups <= kWarpSize);
    using ReturnVector = __attribute__((__vector_size__(8))) uint32_t;
    using FloatPair = vec<float, 2>;
    const uint32_t warp = threadIdx.x / kWarpSize;
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint32_t tokens_per_block = blockDim.x / (2 * kWarpSize);
    const uint32_t wave_column = (warp & 1u) * kColumnsPerWave;

    for (uint32_t token = blockIdx.x * tokens_per_block + warp / 2;
         token < num_tokens; token += gridDim.x * tokens_per_block) {
        const auto* indices = slices->input_topk_idx_buffer.get_data_buffer<int64_t>(token);
        const auto* topk_weights = slices->input_topk_weights_buffer.get_data_buffer<float>(token);
        uint64_t bases[kTopk] = {};
        float weights[kTopk] = {};
        float scales[kTopk] = {};
        #pragma unroll
        for (uint32_t k = 0; k < kTopk; ++k) {
            if (indices[k] >= 0) {
                bases[k] = align_u64(reinterpret_cast<uint64_t>(
                    combine_slot<MmacOrder>(slices->combine_token_buffer, token, k)), kReturnScaleStride);
                weights[k] = topk_weights[k];
                if (lane < kGroups) {
                    const uint32_t group = wave_column / 64 + lane;
                    scales[k] = *reinterpret_cast<const float*>(bases[k] + packed_return_scale_offset(kHidden, group));
                }
            }
        }

        #pragma unroll
        for (uint32_t chunk = 0; chunk < kChunks; ++chunk) {
            const uint32_t column_in_wave = (chunk * kWarpSize + lane) * kVectorColumns;
            const uint32_t column = wave_column + column_in_wave;
            const uint32_t offset = column + packed_return_payload_padding(column);
            ReturnVector payloads[kTopk];
            #pragma unroll
            for (uint32_t k = 0; k < kTopk; ++k) {
                if (bases[k] != 0)
                    asm volatile("global_load_dwordx2 %0, %1, off\n\t"
                                 : "=v"(payloads[k]) : "v"(bases[k] + offset));
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

            FloatPair accum[kVectorColumns / 2] = {};
            #pragma unroll
            for (uint32_t k = 0; k < kTopk; ++k) {
                if (bases[k] != 0) {
                    const float weight = weights[k] *
                        __shfl(scales[k], column_in_wave / 64, kWarpSize);
                    const FloatPair weight_pair{weight, weight};
                    #pragma unroll
                    for (uint32_t w = 0; w < kVectorColumns / 4; ++w) {
                        const uint32_t word = payloads[k][w];
                        const FloatPair low{static_cast<float>(static_cast<int8_t>(word)),
                                        static_cast<float>(static_cast<int8_t>(word >> 8))};
                        const FloatPair high{static_cast<float>(static_cast<int8_t>(word >> 16)),
                                         static_cast<float>(static_cast<int8_t>(word >> 24))};
                        asm("v_pk_fma_f32 %0, %1, %2, %0" : "+&v"(accum[w * 2]) : "v"(weight_pair), "v"(low));
                        asm("v_pk_fma_f32 %0, %1, %2, %0" : "+&v"(accum[w * 2 + 1]) : "v"(weight_pair), "v"(high));
                    }
                }
            }
            megamoe_vec4i_t out;
            #pragma unroll
            for (uint32_t i = 0; i < kVectorColumns / 2; ++i)
                out[i] = static_cast<int32_t>(pack_bf16x2_ht(accum[i][0], accum[i][1]));
            const uint32_t dst = MmacOrder ? restored_return_column<Pair32>(column) : column;
            if constexpr (MmacOrder) out = restore_return_pairs<Pair32>(out, lane);
            *reinterpret_cast<megamoe_vec4i_t*>(y + static_cast<uint64_t>(token) * kHidden + dst) = out;
        }
    }
}

// Split each staged return row across two waves, as in the direct HT path.
template <bool MmacOrder, bool Pair32>
static __device__ __forceinline__ void combine_staged_l2_returns(
    hip_bfloat16* y, const BufferSlices* slices, uint32_t num_tokens,
    uint32_t hidden, uint32_t topk) {
    constexpr uint32_t kVectorColumns = 8;
    constexpr uint32_t kWavesPerToken = 2;
    const uint32_t warp = threadIdx.x / kWarpSize;
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint32_t tokens_per_block = blockDim.x / (kWavesPerToken * kWarpSize);
    const uint32_t half_columns = hidden / kWavesPerToken;
    const uint32_t start_column = (warp % kWavesPerToken) * half_columns;
    using ReturnVector = __attribute__((__vector_size__(8))) uint32_t;
    for (uint32_t token = blockIdx.x * tokens_per_block + warp / kWavesPerToken;
         token < num_tokens; token += gridDim.x * tokens_per_block) {
        const auto* indices = slices->input_topk_idx_buffer.get_data_buffer<int64_t>(token);
        const auto* weights = slices->input_topk_weights_buffer.get_data_buffer<float>(token);
        for (uint32_t column = start_column + lane * kVectorColumns;
             column < start_column + half_columns; column += kWarpSize * kVectorColumns) {
            float accum[kVectorColumns] = {};
            for (uint32_t k = 0; k < topk; ++k) {
                if (indices[k] < 0) continue;
                const uint64_t base =
                    reinterpret_cast<uint64_t>(combine_slot<MmacOrder>(slices->combine_token_buffer, token, k));
                const auto* slot = reinterpret_cast<const uint8_t*>(align_u64(base, kReturnScaleStride));
                float scale = 0.0f;
                const uint32_t first_lane = lane & ~(64 / kVectorColumns - 1);
                if (lane == first_lane)
                    scale = *reinterpret_cast<const float*>(
                        slot + packed_return_scale_offset(hidden, column / 64));
                scale = __shfl(scale, first_lane, kWarpSize);
                const float weight = weights[k] * scale;
                const auto* payload = slot + column + packed_return_payload_padding(column);
                const ReturnVector values = *reinterpret_cast<const ReturnVector*>(payload);
                #pragma unroll
                for (uint32_t j = 0; j < kVectorColumns; j += 4) {
                    const uint32_t word = values[j / 4];
                    #pragma unroll
                    for (uint32_t b = 0; b < 4; ++b)
                        accum[j + b] = fmaf(weight, static_cast<float>(
                            static_cast<int8_t>(word >> (8 * b))), accum[j + b]);
                }
            }
            megamoe_vec4i_t out;
            #pragma unroll
            for (uint32_t j = 0; j < kVectorColumns / 2; ++j)
                out[j] = static_cast<int32_t>(pack_bf16x2_ht(accum[2 * j], accum[2 * j + 1]));
            const uint32_t dst = MmacOrder ? restored_return_column<Pair32>(column) : column;
            if constexpr (MmacOrder) out = restore_return_pairs<Pair32>(out, lane);
            *reinterpret_cast<megamoe_vec4i_t*>(y + static_cast<uint64_t>(token) * hidden + dst) = out;
        }
    }
}

static __device__ __forceinline__ void accumulate_return_four(
    float* acc, int32_t word, float eff_s) {
    float q0, q1, q2, q3;
    asm("v_cvt_f32_i32_sdwa %0, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0\n\t"
        "v_cvt_f32_i32_sdwa %1, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1\n\t"
        "v_cvt_f32_i32_sdwa %2, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2\n\t"
        "v_cvt_f32_i32_sdwa %3, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3"
        : "=&v"(q0), "=&v"(q1), "=&v"(q2), "=&v"(q3) : "v"(word));
    using Pair = vec<float, 2>;
    const Pair in_lo{q0, q1}, in_hi{q2, q3}, scale{eff_s, eff_s};
    Pair out_lo{acc[0], acc[1]}, out_hi{acc[2], acc[3]};
    asm("v_pk_fma_f32 %0, %1, %2, %0" : "+&v"(out_lo) : "v"(scale), "v"(in_lo));
    asm("v_pk_fma_f32 %0, %1, %2, %0" : "+&v"(out_hi) : "v"(scale), "v"(in_hi));
    acc[0] = out_lo[0];
    acc[1] = out_lo[1];
    acc[2] = out_hi[0];
    acc[3] = out_hi[1];
}

// The two waves for a token each read 40 scale groups and five 512-byte
// stripes. Fetch the next stripes while combining the current one. A masked
// slot is allocated but may contain arbitrary bytes from an earlier launch.
template <uint32_t kTopk, bool Pair32>
static __device__ __forceinline__ void combine_s64_l2_returns(
    hip_bfloat16* y, const BufferSlices& slices, uint32_t num_tokens,
    uint32_t sm, uint32_t warp, uint32_t lane) {
    static_assert(kTopk == 3 || kTopk == 6);
    constexpr uint32_t kTokenBytes = 5120 * sizeof(hip_bfloat16);
    constexpr uint32_t kStripes = 5, kPrefetch = 3;
    constexpr uint32_t kTokensPerBlock = 12 / 2;
    using Payload = __attribute__((__vector_size__(8))) int32_t;
    auto uniform = [](uint64_t p) {
        return static_cast<uint64_t>(broadcast_lane0(static_cast<uint32_t>(p))) |
              (static_cast<uint64_t>(broadcast_lane0(static_cast<uint32_t>(p >> 32))) << 32);
    };
    const uint32_t start = (warp & 1u) * 2560;
    const auto base = uniform(align_u64(reinterpret_cast<uint64_t>(slices.combine_token_buffer.base),
                                        kReturnScaleStride));
    const auto out = uniform(reinterpret_cast<uint64_t>(y));
    const auto weights = uniform(reinterpret_cast<uint64_t>(slices.input_topk_weights_buffer.base));
    const auto indices = uniform(reinterpret_cast<uint64_t>(slices.input_topk_idx_buffer.base));
    // Replicate a valid lane for unused entries. All lanes then issue the
    // same loads with no masked register merge before the explicit wait.
    const uint32_t scale_offset = packed_return_scale_offset(5120, start / 64 + (lane < 40 ? lane : 0));
    const uint32_t dst = (start + restored_return_column<Pair32>(lane * 8)) * sizeof(hip_bfloat16);
    uint32_t offset[kStripes];
    #pragma unroll
    for (uint32_t j = 0; j < kStripes; ++j) {
        const uint32_t column = start + lane * 8 + j * 512;
        offset[j] = column + packed_return_payload_padding(column);
    }
    for (uint32_t token = sm * kTokensPerBlock + warp / 2; token < num_tokens;
         token += 64 * kTokensPerBlock) {
        const uint64_t row = static_cast<uint64_t>(token) * kTokenBytes;
        uint32_t weight;
        int32_t sign;
        // Only the sign of the int64 expert index is needed.
        const uint32_t route = token * kTopk + (lane < kTopk ? lane : 0);
        asm volatile("global_load_dword %0, %1, %2 offset:4"
                     : "=v"(sign) : "v"(route * 8), "s"(indices) : "memory");
        asm volatile("global_load_dword %0, %1, %2"
                     : "=v"(weight) : "v"(route * 4), "s"(weights) : "memory");

        uint64_t slot[kTopk];
        Payload data[kStripes][kTopk];
        float scales[kTopk];
        auto fetch = [&](uint32_t j) __attribute__((always_inline)) {
            #pragma unroll
            for (uint32_t k = 0; k < kTopk; ++k) {
                asm volatile("global_load_dwordx2 %0, %1, %2"
                             : "=v"(data[j][k]) : "v"(offset[j]), "s"(slot[k]) : "memory");
            }
        };

        #pragma unroll
        for (uint32_t k = 0; k < kTopk; ++k) {
            slot[k] = base + (static_cast<uint64_t>(token) * kTopk + k) * kV41PackedRowBytes;
            asm volatile("global_load_dword %0, %1, %2"
                         : "=v"(scales[k]) : "v"(scale_offset), "s"(slot[k]) : "memory");
        }
        #pragma unroll
        for (uint32_t j = 0; j < kPrefetch; ++j) fetch(j);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(%0)" :: "n"(kPrefetch * kTopk) : "memory");
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("" : "+v"(sign), "+v"(weight));
        const uint32_t mask = static_cast<uint32_t>(__ballot(sign >= 0)) & ((1u << kTopk) - 1);
        if (!mask) {
            // Retire the unused payload loads before recycling their registers.
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            const megamoe_vec4i_t zero{};
            #pragma unroll
            for (uint32_t j = 0; j < kStripes; ++j)
                asm volatile("global_store_dwordx4 %0, %1, %2 slc"
                             :: "v"(dst + j * 1024), "v"(zero), "s"(out + row) : "memory");
            continue;
        }
        #pragma unroll
        for (uint32_t k = 0; k < kTopk; ++k) {
            asm volatile("" : "+v"(scales[k]));
            const float w = __uint_as_float(__builtin_amdgcn_readlane(weight, k));
            scales[k] = (mask & (1u << k)) ? scales[k] * w : 0.0f;
        }
        #pragma unroll
        for (uint32_t j = 0; j < kStripes; ++j) {
            const uint32_t remaining = kStripes - 1 - j;
            const uint32_t pending = remaining < kPrefetch ? remaining : kPrefetch - 1;
            const uint32_t source = (j * 8 + lane / 8) * 4;
            float factors[kTopk];
            #pragma unroll
            for (uint32_t k = 0; k < kTopk; ++k)
                asm volatile("ds_bpermute_b32 %0, %1, %2"
                             : "=v"(factors[k]) : "v"(source), "v"(scales[k]) : "memory");
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(%0) lgkmcnt(0)" :: "n"(pending * kTopk) : "memory");
            __builtin_amdgcn_sched_barrier(0);
            if (j + kPrefetch < kStripes) fetch(j + kPrefetch);
            float acc[8] = {};
            #pragma unroll
            for (uint32_t k = 0; k < kTopk; ++k) {
                asm volatile("" : "+v"(factors[k]), "+v"(data[j][k]));
                accumulate_return_four(acc, data[j][k][0], factors[k]);
                accumulate_return_four(acc + 4, data[j][k][1], factors[k]);
            }
            megamoe_vec4i_t packed;
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++i)
                packed[i] = static_cast<int32_t>(pack_bf16x2_ht(acc[2 * i], acc[2 * i + 1]));
            const auto result = restore_return_pairs<Pair32>(packed, lane);
            asm volatile("global_store_dwordx4 %0, %1, %2 slc"
                         :: "v"(dst + j * 1024), "v"(result), "s"(out + row) : "memory");
        }
    }
}

template <int kOff>
__device__ __forceinline__ void megamoe_gload_nt_vec4_saddr(
    uint64_t sbase, uint32_t voff, megamoe_vec4i_t& dst) {
    if constexpr (kOff == 0) {
        asm volatile("global_load_dwordx4 %0, %1, %2 glc slc\n\t"
                     : "=v"(dst)
                     : "v"(voff), "s"(sbase));
    } else {
        asm volatile("global_load_dwordx4 %0, %1, %2 offset:%3 glc slc\n\t"
                     : "=v"(dst)
                     : "v"(voff), "s"(sbase), "i"(kOff));
    }
}

template <int kOff>
__device__ __forceinline__ void megamoe_gstore_vec4_saddr(
    uint64_t sbase, uint32_t voff, const megamoe_vec4i_t& val) {
    if constexpr (kOff == 0) {
        asm volatile("global_store_dwordx4 %0, %1, %2\n\t"
                     :
                     : "v"(voff), "v"(val), "s"(sbase));
    } else {
        asm volatile("global_store_dwordx4 %0, %1, %2 offset:%3\n\t"
                     :
                     : "v"(voff), "v"(val), "s"(sbase), "i"(kOff));
    }
}

template <uint32_t kChunks, int kMidIdx, uint32_t kStepBytes, uint32_t I = 0>
__device__ __forceinline__ void megamoe_gload_nt_token_unrolled(
    uint64_t sbase, uint32_t voff, megamoe_vec4i_t (&dst)[kChunks]) {
    constexpr int kOff =
        (static_cast<int>(I) - kMidIdx) * static_cast<int>(kStepBytes);
    megamoe_gload_nt_vec4_saddr<kOff>(sbase, voff, dst[I]);
    if constexpr (I + 1 < kChunks) {
        megamoe_gload_nt_token_unrolled<kChunks, kMidIdx, kStepBytes, I + 1>(
            sbase, voff, dst);
    }
}

template <uint32_t kChunks, int kMidIdx, uint32_t kStepBytes, uint32_t I = 0>
__device__ __forceinline__ void megamoe_gstore_token_unrolled(
    uint64_t sbase, uint32_t voff, const megamoe_vec4i_t (&val)[kChunks]) {
    constexpr int kOff =
        (static_cast<int>(I) - kMidIdx) * static_cast<int>(kStepBytes);
    megamoe_gstore_vec4_saddr<kOff>(sbase, voff, val[I]);
    if constexpr (I + 1 < kChunks) {
        megamoe_gstore_token_unrolled<kChunks, kMidIdx, kStepBytes, I + 1>(
            sbase, voff, val);
    }
}
#endif

constexpr bool l1_tile_has_gate_up_pairs(uint32_t columns, uint32_t math_waves) {
    return columns > 0 && math_waves > 0 && columns % (32 * math_waves) == 0;
}

// The unified pack is shared by all token-dependent L1 tiles. Its minimum
// layout unit is the LL 256-column tile with complete gate/up pairs on 8 waves.
constexpr bool unified_fp8_l1_uses_same_lane(uint32_t columns, uint32_t hidden) {
    return l1_tile_has_gate_up_pairs(columns, 8) && hidden > 0 && hidden % 64 == 0;
}

constexpr bool ht_l1_has_gate_up_pairs(uint32_t columns, uint32_t tile_n,
                                      uint32_t math_waves, bool tail_all_waves,
                                      uint32_t wide_tiles) {
    if (!l1_tile_has_gate_up_pairs(tile_n, math_waves)) return false;
    if (wide_tiles != 0) {
        const uint32_t wide_columns = wide_tiles * tile_n;
        return columns >= wide_columns && (columns - wide_columns) % 512 == 0;
    }
    const uint32_t tail = columns % tile_n;
    return tail == 0 || l1_tile_has_gate_up_pairs(tail, tail_all_waves ? math_waves : 8);
}

template <uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          uint32_t kBlockMTile = 128,
          uint32_t kBlockKTile = 64,
          uint32_t kNumSMs = 64,
          uint32_t kNumDispatchSMs = 8,
          uint32_t kNumTotalWarps = 16,
          uint32_t kNumMathWarps = 8,
          uint32_t kL1PipeStage = 2,
          uint32_t kL2PipeStage = 2,
          uint32_t kBlockNTile = 256,
          bool kIsInt8 = false,
          uint32_t kNumExpertsPerRank = 0,
          uint32_t kNumRanks = 0,
          bool kUseRingBuffer = false,
          uint32_t kL1BlockNTile = 0,
          uint32_t kNumMathWarpsL2Arg = 0,
          uint32_t kHTGroupSizeArg = 0,
          bool kL1TailAllWarps = false,
          uint32_t kL1WideTilesArg = 0,
          bool kAdjacentGateUp = false,
          bool kStaticFastMath = false, UnifiedPack kPack = UnifiedPack::W6>
__global__ __launch_bounds__(kNumTotalWarps * kWarpSize, 1)
void mega_moe_fp8_kernel_unified(
    hip_bfloat16* y,
    const char* l1_weights,
    const char* l2_weights,
    const float* l1_weights_scale,
    const float* l2_weights_scale,
    uint8_t* sym_buffer,                // IPC sym_buffer base (fine-grained, no L2 cache)
    uint8_t* local_buffer,              // Local buffer base (regular hipMalloc, with L2 cache)
    int** signal_buffers,
    int rank_idx,
    int num_experts_per_rank,
    int num_ranks,
    int num_tokens,
    int num_max_tokens_per_rank,
    float activation_clamp,
    bool fast_math,
    uint64_t* prof,
    HTCombineReturn combine_return)
{
#if !defined(__gfx938__)
    // MegaMoE device code is gfx938-only. Under multi-arch offload builds
    // the other targets compile this empty stub instead of the HCU
    // builtins used below.
    return;
#else
    // =====================================================================
    // Constants & identification
    // =====================================================================
    constexpr uint32_t kNumThreads       = kNumTotalWarps * kWarpSize;  // 1024
    constexpr uint32_t kNumEpilogueSMs   = kNumSMs - kNumDispatchSMs;
    constexpr uint32_t kWarpSizeLocal    = kWarpSize;

    static_assert(kNumMathWarps <= kNumTotalWarps, "kNumMathWarps must be <= kNumTotalWarps");
    static_assert(kNumMathWarpsL2Arg == 0 || kNumMathWarpsL2Arg <= kNumTotalWarps,
                  "L2 math warps must not exceed the launched warp count");
    static_assert(kNumDispatchSMs < kNumSMs, "kNumDispatchSMs must be < kNumSMs");
    // Only the 1024-thread launch (16 warps) is capped at 192 VGPRs; the
    // 768-thread layouts (V4.1 W12-P / L2-W12X) have a 256-VGPR budget and
    // must keep their historical register layout.  Passed to the HT GEMMs.
    constexpr bool kRegOptTileKernel = (kNumTotalWarps >= 16);
    // The per-phase tile/math-warp divisibility checks live below, after
    // kL1BlockN / kNumMathWarpsL2 are derived (they may differ between L1
    // and L2 under W12-P).

    // Topology: 0 = runtime fallback. When specialized (e.g. 48x8) every use
    // below folds to a constant expression: dispatch div/mod becomes
    // mul-by-magic, per-lane loop bounds fold, dead iterations are removed.
    const uint32_t epr = (kNumExpertsPerRank != 0)
        ? kNumExpertsPerRank : static_cast<uint32_t>(num_experts_per_rank);
    const uint32_t nr  = (kNumRanks != 0)
        ? kNumRanks : static_cast<uint32_t>(num_ranks);
    const uint32_t ne  = epr * nr;   // num_experts
    const uint32_t epl = (epr + kWarpSize - 1) / kWarpSize;   // experts per lane
    const uint32_t rpl = (nr + kWarpSize - 1) / kWarpSize;    // ranks per lane

    const uint32_t sm_idx     = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx   = thread_idx / kWarpSizeLocal;
    const uint32_t lane       = thread_idx % kWarpSizeLocal;

    // Phase profiling (runtime-gated by non-null prof): thread 0 of each block
    // records clock64() timestamps / accumulated cycles into prof[block*16+slot].
    // Slots:  0 t_init | dsp: 1 t_count 2 t_meta 3 t_bcast 4 t_pull_start
    //         5 t_pull_done 11 pull_tokens | epi: 1 t_crossrole 2 t_l1_done
    //         3 l1_wait_cyc 4 l1_gemm_cyc 5 l1_tiles |
    //         all: 6 l2_wait_cyc 7 l2_gemm_cyc 8 l2_fill_cyc 9 scatter_cyc
    //         10 l2_tiles 12 t_l2_done 13 t_barrier2 14 t_cleanup 15 t_end
#ifdef DG_MEGA_PROF
    constexpr uint32_t kProfSlots = 32;
#define DG_PROF_CLOCK() __builtin_amdgcn_s_memrealtime()
#define DG_PROF_TS(slot)                                                        \
    do { if (prof != nullptr && thread_idx == 0)                                \
        prof[sm_idx * kProfSlots + (slot)] = DG_PROF_CLOCK(); } while (0)
#define DG_PROF_ACC(acc)                                                        \
    do { if (prof != nullptr && thread_idx == 0)                                \
        acc += DG_PROF_CLOCK() - prof_t0; } while (0)
#define DG_PROF_T0() const uint64_t prof_t0 = (prof != nullptr) ? DG_PROF_CLOCK() : 0
#else
#define DG_PROF_CLOCK() 0ull
#define DG_PROF_TS(slot)  do {} while (0)
#define DG_PROF_ACC(acc)  do {} while (0)
#define DG_PROF_T0()
#endif

// Per-block progress markers (same convention as the LL split kernel):
// thread0 publishes a phase code per block; host reads it while spinning.
// Compiled in under DG_MEGA_HANG_PRINT or DG_MEGAMOE_DBUG.
#if DG_HANG_DIAG
#define DG_PHASE(code, detail)                                                  \
    do { if (thread_idx == 0) {                                                 \
        __hip_atomic_store(workspace.get_block_phase_ptr(sm_idx),               \
            static_cast<uint32_t>(code), __ATOMIC_RELAXED,                      \
            __HIP_MEMORY_SCOPE_AGENT);                                          \
        __hip_atomic_store(workspace.get_block_phase_detail_ptr(sm_idx),        \
            static_cast<uint32_t>(detail), __ATOMIC_RELAXED,                    \
            __HIP_MEMORY_SCOPE_AGENT);                                          \
    } } while (0)
#else
#define DG_PHASE(code, detail) do {} while (0)
#endif

    const bool is_dispatch_block = sm_idx < kNumDispatchSMs;
    const uint32_t dispatch_sm_idx = sm_idx;                          // 0..kNumDispatchSMs-1
    const uint32_t epilogue_sm_idx = sm_idx - kNumDispatchSMs;        // 0..kNumEpilogueSMs-1

    // In epilogue blocks, all warps participate in GEMM (math_warp_offset=0)
    const uint32_t math_warp_offset = 0;
    const uint32_t epilogue_warp_idx = warp_idx;  // 0..15

    // GEMM tile constants
    constexpr uint32_t BLOCK_M = kBlockMTile;
    constexpr uint32_t BLOCK_N = kBlockNTile;     // 256 or 512
    constexpr uint32_t BLOCK_K = kBlockKTile;
    constexpr bool kLLGemm = BLOCK_M <= 48;
    using Weight = UnifiedWeight<kPack, kNumExpertsPerRank>;
    static_assert(!Weight::paired || (kAdjacentGateUp && !kIsInt8 && BLOCK_M <= 128));
    constexpr uint32_t L1_SHAPE_N = 2 * kIntermediateHidden;
    constexpr uint32_t L1_SHAPE_K = kHidden;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t L2_SHAPE_K = kIntermediateHidden;
    // L1 tile width may differ from the L2 tile width: the W12-P L1 pass runs
    // 12 warps on a 768-column window (kNFragments = 768/(12*16) = 4, so every
    // wave keeps the proven acc[8][4] shape) while the L2 groupwise GEMM keeps
    // BLOCK_N.  kL1BlockNTile == 0 keeps both at BLOCK_N (production default).
    constexpr uint32_t kL1BlockN = (kL1BlockNTile != 0) ? kL1BlockNTile : kBlockNTile;
    // Math warps that run the trailing L1 block.  The default keeps the
    // historical 8 (a narrow tail leaves the other warps mirroring barriers
    // only); kL1TailAllWarps runs all kNumMathWarps with the non-uniform
    // fragment split in gemm_ht_tile_bm128_bk64_silu_quant, which removes the
    // 2x A-LDS-per-column cost that makes the tail slow under skew.
    constexpr uint32_t kL1TailWarps = kL1TailAllWarps ? kNumMathWarps : 8u;
    // L2 math warps: the phases may need different counts (W12-P runs all 12
    // warps in L1 and the proven 8 + 4 mirror warps in L2).
    constexpr uint32_t kNumMathWarpsL2 =
        (kNumMathWarpsL2Arg != 0) ? kNumMathWarpsL2Arg : kNumMathWarps;
    // L1 n-blocks are ceil'd so a 768-wide L1 pass can cover a 2*ih that it
    // does not divide (hy4: 4096 = 5x768 + 256).  The trailing block is
    // kL1TailN columns wide and runs on 8 math warps; kL1HasTail == false
    // keeps the old exact tiling (kNumL1BlockNs == L1_SHAPE_N / kL1BlockN and
    // kL1TailN == kL1BlockN).
    // Mixed L1 tiling (DG_MEGA_HT_L1W12_MIX): instead of 5x768 + one 256-wide
    // tail, cover 2*ih with 4x768 + 2x512 (hy4: 3072 + 1024 = 4096).  That
    // keeps the A-reread count at 6 (vs 8 for the all-512 baseline) while every
    // tile is full width: the narrow tiles are the exact standard BN512/8-warp
    // GEMM, so the 2x A-LDS-per-column and the 2-wave occupancy of the 256-wide
    // tail disappear.  4*768 = 3072 = 6*512 is a whole number of narrow tiles,
    // so each segment can keep its own tile_n * BLOCK_N column offset -- no
    // absolute-column parameter is needed.  Out cols 4*384 + 2*256 = 2048 = ih,
    // and groups 4*3 + 2*2 = 16 = ih/128.
    constexpr bool kL1Mixed = (kL1WideTilesArg != 0);
    constexpr uint32_t kNumWideL1Tiles = kL1WideTilesArg;
    constexpr uint32_t kNarrowL1BlockN = 512;
    constexpr uint32_t kNarrowL1TileBase =
        kNumWideL1Tiles * kL1BlockN / kNarrowL1BlockN;
    constexpr uint32_t kNumNarrowL1Tiles =
        (L1_SHAPE_N - kNumWideL1Tiles * kL1BlockN) / kNarrowL1BlockN;
    constexpr uint32_t kNumL1BlockNs = kL1Mixed
        ? (kNumWideL1Tiles + kNumNarrowL1Tiles)
        : ((L1_SHAPE_N + kL1BlockN - 1) / kL1BlockN);
    constexpr uint32_t kL1TailN = L1_SHAPE_N - (kNumL1BlockNs - 1) * kL1BlockN;
    constexpr bool kL1HasTail = !kL1Mixed && (kL1TailN != kL1BlockN);
    // Column tile index the epilogue uses for the tail block: it makes both
    // n_block_start (= kL1TailTileN * kL1TailN) and out_base
    // (= kL1TailTileN * kL1TailN / 2) land on the trailing columns.
    constexpr uint32_t kL1TailTileN =
        kL1HasTail ? ((kNumL1BlockNs - 1) * kL1BlockN / kL1TailN) : 0;
    // L2 n-blocks are ceil'd: a 768-wide L2 tile does not divide 5120
    // (6 x 768 + 512), so the last tile is shifted back to
    // L2_SHAPE_N - BLOCK_N and overlaps its predecessor.  Both tiles then
    // compute the shared columns from identical inputs, i.e. they write
    // identical bytes -- the duplicated scatter writes are benign.
    constexpr uint32_t kNumL2BlockNs =
        (L2_SHAPE_N + BLOCK_N - 1) / BLOCK_N;
    constexpr uint32_t kL2TailOverlap =
        kNumL2BlockNs * BLOCK_N - L2_SHAPE_N;  // 0 when it divides exactly

    // L2-W12X (BN768 + 12 math warps): exact coverage instead of the overlap
    // above.  Wide tiles ((n_blk < kNumL2WideTiles) x 768 cols) run all 12
    // warps.  If L2_SHAPE_N leaves a half-width remainder the last tile keeps
    // the BN512 / 8 math + 4 mirror layout (V4.1: 5120 = 6x768 + 512 -> six
    // wide tiles plus one 512-wide tail).  When it divides exactly there is no
    // tail at all (hy4 / minimax-m3.1: 6144 = 8x768) and kL2HasTail drops the
    // second GEMM/scatter body at compile time, so that shape carries a single
    // 12-wave body -- no duplicated live ranges to spill.
    // Same shape test as megamoe/patches/minimax_m31_support_20261104.patch.
    constexpr uint32_t kL2WideN = 768;
    constexpr bool kUseL2W12X =
        (BLOCK_N == kL2WideN) && (BLOCK_M == 128) && (BLOCK_K == 64) &&
        (kNumMathWarpsL2 == 12) && (kNumTotalWarps >= 12) &&
        (kL2TailOverlap == 0 ? (L2_SHAPE_N % kL2WideN == 0)
                             : (kL2TailOverlap == 256));
    // The short L1 tiles use the same N fragments as the full tile. All
    // launch waves must compute because the tails change the barrier count.
    constexpr bool kL1FullW12 = BLOCK_K == 64 &&
        kL1BlockN == 768 && kNumMathWarps == 12 && kNumTotalWarps == kNumMathWarps &&
        !kL1Mixed && !kL1HasTail;
    constexpr bool kL1ShortRows = !kIsInt8 && kL1FullW12 && (BLOCK_M == 64 || BLOCK_M == 128);
    static_assert(!kAdjacentGateUp || (!kIsInt8 &&
        ((kLLGemm && kL1PipeStage < 8) ||
         ((BLOCK_M == 64 || BLOCK_M == 128) &&
          ht_l1_has_gate_up_pairs(L1_SHAPE_N, kL1BlockN, kNumMathWarps,
                                  kL1TailAllWarps, kL1WideTilesArg)))),
        "Same-lane FP8 L1 needs complete gate/up fragment pairs in every math wave");
    constexpr bool kL2ShortRows = !kIsInt8 && kUseL2W12X &&
        kNumTotalWarps == 12;
    constexpr uint32_t kNumL2WideTiles = kUseL2W12X ? (L2_SHAPE_N / kL2WideN) : 0;
    constexpr uint32_t kL2TailN =
        L2_SHAPE_N - kNumL2WideTiles * kL2WideN;  // 512 (V4.1) or 0 (exact)
    constexpr bool kL2HasTail = kUseL2W12X && (kL2TailN != 0);
    static_assert(!kUseL2W12X || kL2TailN == 0 || kL2TailN == 512,
                  "L2-W12X allows no tail tile or exactly one 512-wide tail");

    // Fused L1 (BM=128/BK=64): the L1 GEMM epilogue performs SwiGLU +
    // group-wise quantization and writes l2_token/l2_sf directly --no
    // per-block L1 scratch, no separate SwiGLU/quant pass. Works for both
    // FP8 and INT8 (int8 uses i8 MMA + int32 rescale in the groupwise L2).
    // Both tile shapes use the fused L1 epilogue (SwiGLU + group-wise quant
    // inside the GEMM) and the group-wise L2 GEMM -- no scratch roundtrip.
    // LL instantiations (BM<=48) use the channelwise/groupwise GEMM family
    // selected by kLLGemm; HT instantiations use gemm_ht_tile.
    static_assert(kLLGemm || (BLOCK_M % 16 == 0 && BLOCK_M >= 64 && BLOCK_K == 64),
                  "unified HT requires BM divisible by 16, BM >= 64 and BK=64");
    static_assert(!kLLGemm || (BLOCK_N == 256 && BLOCK_K == 64),
                  "unified LL requires BN=256/BK=64");
    // Default to the SwiGLU output width of one L1 tile. An explicit
    // group can subdivide each tile or have a shorter final group.
    constexpr uint32_t kHTGroupSize =
        (kHTGroupSizeArg != 0) ? kHTGroupSizeArg : (kL1BlockN / 2);
    // HY4 S64 assigns one dynamic FP8 scale to each L1 tile, including
    // the 256-column gate/up tail. L2 consumes 5 x K384 + K128.
    constexpr bool kHy4W12 = kNumSMs == 64 && kNumRanks == 8 && kNumExpertsPerRank == 32 &&
        kNumTopk == 8 && kHidden == 6144 && kIntermediateHidden == 2048 &&
        !kUseRingBuffer && !kIsInt8 && kAdjacentGateUp && BLOCK_M == 128 && BLOCK_K == 64 &&
        kNumTotalWarps == 12 && kNumMathWarps == 12 && kL1BlockN == 768 &&
        kL1HasTail && kL1TailN == 256 && kL1TailWarps == 8 && kUseL2W12X && kHTGroupSize == 384;
    constexpr uint32_t kL2Groups = (L2_SHAPE_K + kHTGroupSize - 1) / kHTGroupSize;
    static_assert(!kHy4W12 || (kNumL1BlockNs == kL2Groups && kL2Groups == 6));
    static_assert(kL1BlockN % (kNumMathWarps * 16) == 0,
                  "L1 tile width must divide evenly by the L1 math-warp count * 16");
    static_assert(kBlockNTile % (kNumMathWarpsL2 * 16) == 0,
                  "L2 tile width must divide evenly by kNumMathWarpsL2 * 16");

    // Divisibility invariants: every tile/group count below is computed with
    // integer division and silently truncates if the shape does not tile
    // evenly -- fail at compile time instead.
    static_assert(!kL1HasTail || (kL1BlockN > kL1TailN),
                  "L1 tail must be narrower than the main tile");
    static_assert(!kL1HasTail || (kL1TailN % 16 == 0),
                  "L1 tail width must tile whole 16-column fragments");
    // The historical layout hands every one of its 8 warps an equal share; the
    // all-warp variant allows a non-uniform split instead.
    static_assert(!kL1HasTail || kL1TailAllWarps || (kL1TailN % (8 * 16) == 0),
                  "8-warp L1 tail must tile 8 math warps x 16 columns");
    // Every math warp that runs the tail must own at least one 16-column
    // fragment, otherwise the non-uniform split has nothing to give it.
    static_assert(!kL1HasTail || (kL1TailN / 16 >= kL1TailWarps),
                  "L1 tail must give every participating math warp a fragment");
    // kL1TailTileN is an integer division, so a tail that does not divide the
    // preceding columns would silently place the whole tail tile at the wrong
    // offset (2*ih = 4352: 5*768/512 truncates to 7 -> 3584 instead of 3840)
    // and quantize the wrong columns without any error.  Only exact placements
    // are allowed.
    static_assert(!kL1HasTail || ((kNumL1BlockNs - 1) * kL1BlockN) % kL1TailN == 0,
                  "L1 tail tile index must be exact (kL1TailTileN truncates otherwise)");
    // Mixed tiling must partition 2*ih exactly, with the wide prefix landing
    // on a whole narrow tile (otherwise the two segments' tile_n* BLOCK_N
    // column offsets would leave a hole or overlap).
    static_assert(!kL1Mixed ||
                  (kNumWideL1Tiles * kL1BlockN) % kNarrowL1BlockN == 0,
                  "mixed L1 tiling: wide prefix must be a whole number of narrow tiles");
    static_assert(!kL1Mixed ||
                  (kNumWideL1Tiles * kL1BlockN +
                   kNumNarrowL1Tiles * kNarrowL1BlockN) == L1_SHAPE_N,
                  "mixed L1 tiling must cover 2*ih exactly");
    static_assert(!kL1Mixed ||
                  (kNumWideL1Tiles * (kL1BlockN / 2) +
                   kNumNarrowL1Tiles * (kNarrowL1BlockN / 2)) == L2_SHAPE_K,
                  "mixed L1 tiling must emit exactly ih SwiGLU columns");
    static_assert(!kL1Mixed ||
                  ((kL1BlockN / 2) % kHTGroupSize == 0 &&
                   (kNarrowL1BlockN / 2) % kHTGroupSize == 0),
                  "mixed L1 tiling: both tile widths must emit whole quant groups");
    static_assert(L2_SHAPE_N >= BLOCK_N, "hidden must be at least one L2 tile wide");
    static_assert(kL2TailOverlap < BLOCK_N, "L2 tail overlap must stay below one tile");
    static_assert(L1_SHAPE_K % BLOCK_K == 0, "hidden must divide evenly by BLOCK_K");
    static_assert(L2_SHAPE_K % BLOCK_K == 0, "intermediate_hidden must divide evenly by BLOCK_K");
    static_assert(kHy4W12 || L2_SHAPE_K % kHTGroupSize == 0,
                  "intermediate_hidden must divide evenly by the L1 group size (BLOCK_N/2)");
    static_assert(kIntermediateHidden % kGroupQuantSize == 0,
                  "intermediate_hidden must divide evenly by kGroupQuantSize");
    static_assert(BLOCK_M % 16 == 0, "BLOCK_M must be a multiple of the 16-row MMA tile");
    static_assert(BLOCK_N % kWarpSizeLocal == 0,
                  "BLOCK_N must cover a whole number of lanes in the l2_token scatter");
    static_assert(kHidden % 16 == 0, "hidden must tile the 16-byte pull vector");
    static_assert((kHidden * sizeof(hip_bfloat16) / 16) % kWarpSizeLocal == 0,
                  "combine: bf16 hidden must cover a whole number of int4 per lane");

    // Token topology
    // kNumTokensPerWarp must be <=kWarpSize / kNumTopk to avoid skipping tokens.
    // With BLOCK_M=128 and kNumTopk=6, BLOCK_M/kNumTopk=21 > 64/6=10, causing gaps.
    // Use kWarpSize/kNumTopk=10 as the dispatch token step (independent of GEMM BLOCK_M).
    // LL keeps its per-BM step (BLOCK_M/kNumTopk) to match its dispatch cadence.
    constexpr uint32_t kNumTokensPerWarp =
        kLLGemm ? BLOCK_M / kNumTopk : kWarpSize / kNumTopk;
    constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;

    // =====================================================================
    // Workspace & sym buffer (same pattern as original kernel)
    // =====================================================================
    uint8_t* workspace_base = get_workspace_base(sym_buffer, nr);
    using WorkspaceT = HCUMegaMoeWorkspace<kNumExpertsPerRank, kNumRanks>;
    __shared__ __align__(16) uint8_t smem_workspace_storage[sizeof(WorkspaceT)];
    WorkspaceT& workspace = *reinterpret_cast<WorkspaceT*>(smem_workspace_storage);
    if (thread_idx == 0) {
        new (&workspace) WorkspaceT(workspace_base, local_buffer, nr,
                                    ne, num_max_tokens_per_rank, kNumTopk,
                                    kNumSMs, kUseRingBuffer);
    }

    __shared__ __align__(16) uint8_t smem_slices_storage[sizeof(BufferSlices)];
    __shared__ __align__(16) uint8_t smem_sym_storage[sizeof(SymBuffer)];
    BufferSlices& slices = *reinterpret_cast<BufferSlices*>(smem_slices_storage);
    SymBuffer& sym = *reinterpret_cast<SymBuffer*>(smem_sym_storage);
    if (thread_idx == 0) {
        slices = slice_sym_buffers(workspace_base, local_buffer, nr,
                                    ne, num_max_tokens_per_rank, kNumTopk,
                                    kHidden, kIntermediateHidden, kNumSMs,
                                    kUseRingBuffer);
        sym.peer_buffer_ptrs = get_peer_buffer_ptrs(sym_buffer);
        sym.rank_idx = rank_idx;
        sym.num_ranks = nr;
    }
    // Scatter address fast path: precompute per-rank peer_base deltas into LDS
    // so the per-16B-row scatter needs one ds_read instead of two uncached IPC
    // dereferences.  The runtime-fallback <0,0> instantiation (used when e.g.
    // EPLB-redundant num_experts/rank does not match any compiled e48/e16 row)
    // has no compile-time kNumRanks, so size its table by the global
    // MEGA_MAX_RANKS (covers every runtime nr <= kMaxRanks) instead
    // of a 1-slot array -- otherwise a runtime dst_rank overflows LDS and reads
    // a garbage delta, producing an invalid remote address / VMFault.
    // Initialized BEFORE the barrier below so sym + deltas become visible with
    // ONE syncthreads.  dst_rank is per-lane => LDS gather, not readlane.
    constexpr uint32_t kPeerDeltaSlots =
        kNumRanks > 0 ? kNumRanks : MEGA_MAX_RANKS;
    __shared__ __align__(8) int64_t smem_peer_delta[kPeerDeltaSlots];
    if (thread_idx < static_cast<uint32_t>(nr)) {
        const auto* peer_ptrs = get_peer_buffer_ptrs(sym_buffer);
        smem_peer_delta[thread_idx] =
            static_cast<int64_t>(reinterpret_cast<uintptr_t>(peer_ptrs[thread_idx])) -
            static_cast<int64_t>(reinterpret_cast<uintptr_t>(peer_ptrs[rank_idx]));
    }
    __syncthreads();  // workspace/slices/sym init AND smem_peer_delta visible
    DG_PHASE(1, rank_idx);
    auto sym_map_dst = [&](void* local_ptr, uint32_t dst_rank) -> void* {
        return static_cast<uint8_t*>(local_ptr) + smem_peer_delta[dst_rank];
    };


#if DG_HANG_DIAG
    // P1 probe: snapshot the peer pointer tables exactly as this kernel sees
    // them.  If a sender's peer_buffer_ptrs[dst] read resolves stale/wrong,
    // every remote write of that (src,dst) pair lands at a dead address.
    if (blockIdx.x == 0 && thread_idx == 0) {
        dg_hang_launch_seq += 1;
        volatile uint64_t* pbp =
            reinterpret_cast<volatile uint64_t*>(dg_hang_records + 800);
        volatile uint64_t* psp =
            reinterpret_cast<volatile uint64_t*>(dg_hang_records + 816);
        for (uint32_t i = 0; i < nr; ++i) {
            pbp[i] = reinterpret_cast<uint64_t>(sym.peer_buffer_ptrs[i]);
            psp[i] = reinterpret_cast<uint64_t>(signal_buffers[i]);
        }
        dg_hang_records[832] = 0x500E0000u | static_cast<uint32_t>(rank_idx);
        dg_hang_records[834] = dg_hang_launch_seq;
    }
#endif

    // =====================================================================
    // Shared memory layout
    //   LL: Dynamic [expert_count][smem_l2_out]; Static [math_amax]
    //       [l2_scale_table]
    //   HT: Dynamic: [expert_count(num_experts)]
    //       Static: [a_lds_ht(stages*BM*BK)] [silu_result] [warp_amax]
    // =====================================================================
    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    // A matrix LDS buffer for HT GEMM: stages × BLOCK_M × BLOCK_K.
    // BM256 uses a dedicated 2-stage pipeline (32KB); BM<=192 keeps 3.
    // BM128 and BM64: 4 stages fit (32KB) and buy one extra tile of
    // A-load slack; BM144/160 and the 16-warp (HT_LB=1024) variants have
    // no SMEM headroom, keep 3. Stub for LL instantiations (no a_lds).
    constexpr uint32_t kAStagesHT =
        kLLGemm ? 1u
        : (BLOCK_M >= 256) ? 2u
        : (((BLOCK_M == 128 || BLOCK_M == 64) && kNumTotalWarps <= 12)
               ? 4u : 3u);
    // Per-warp expert counts for the scheduler live in registers now
    // (MegaMoEScheduler::stored_expert_counts); no SMEM table needed.

    // BM256 unified scratch (8KB): the dispatch-phase expert_count table
    // (dispatch blocks only) aliases the L1 row-amax atomic-max table
    // ([BLOCK_M] entries = 1KB, epilogue blocks only) -- the two uses are
    // on disjoint blocks, so they cannot race.
    __shared__ uint32_t smem_count_amax[(BLOCK_M >= 256) ? 2048 : 1];

    // SiLU intermediate result buffer (static SMEM, epilogue blocks only)
    // Repurposed for: (a) L1 row-amax partials [kNumMathWarps * BLOCK_M] floats
    // (disjoint from a_lds_ht, saving 1 barrier/tile), and (b) per-tile L2
    // boundary-ratio table [BLOCK_M x (kL2Groups + 1)] floats (+1 stride avoids
    // LDS bank conflicts). BM256 reads boundary ratios straight from GMEM.
    constexpr uint32_t kL2ScaleTableFloats = BLOCK_M * (kL2Groups + 1);
    constexpr uint32_t kMathAmaxFloats = kNumMathWarps * BLOCK_M;
    constexpr uint32_t kSiluNeededElems =
        (kL2ScaleTableFloats > kMathAmaxFloats)
            ? (kL2ScaleTableFloats * 2) : (kMathAmaxFloats * 2);
    constexpr uint32_t kSiluResultElems =
        kLLGemm ? 16u :
        (BLOCK_M >= 256) ? 16u :
        ((kSiluNeededElems > 2 * kIntermediateHidden)
            ? kSiluNeededElems : 2 * kIntermediateHidden);
    // LL keeps fused group quantization. A separate BF16 staging pass
    // regressed the small-token LL tile even with vectorized writes.
    constexpr bool kFullRowScale = !kLLGemm && !kIsInt8 && kAdjacentGateUp &&
        kNumL1BlockNs < 63 && kHTGroupSizeArg == 0 && kL1FullW12 &&
        unified_ht_row_scale_geometry(BLOCK_M, BLOCK_K, kHidden, kIntermediateHidden,
            kL1BlockN, kNumMathWarps, kNumTotalWarps, BLOCK_N, kNumMathWarpsL2);
    constexpr bool kWideRowScale = kFullRowScale && kUseL2W12X;
    constexpr uint32_t kAPairBytes = 6u * BLOCK_M * BLOCK_K;
    // Reserve alignment space for the static objects, plus the full dynamic
    // expert table when it cannot alias the L1/L2 epilogue scratch.
    constexpr uint32_t kExpertCounterBytes = (kNumRanks ? kNumRanks : MEGA_MAX_RANKS) *
        (kNumExpertsPerRank ? kNumExpertsPerRank : kMaxExpertsPerRank) * sizeof(uint32_t);
    constexpr uint32_t kDynamicCounterBytes =
        kExpertCounterBytes <= kIntermediateHidden * 4u ? 0u :
        ((kExpertCounterBytes + 255u) & ~255u);
    constexpr size_t kPairLdsBytes = kAPairBytes + kSiluResultElems * sizeof(hip_bfloat16) +
        sizeof(WorkspaceT) + sizeof(BufferSlices) + sizeof(SymBuffer) +
        kPeerDeltaSlots * sizeof(int64_t) + BLOCK_M * sizeof(uint8_t*) +
        2048u + kDynamicCounterBytes;
    constexpr bool kPairAFits = DG_MEGAMOE_DBUG == 0 && kPairLdsBytes <= 64u * 1024u;
    constexpr bool kL1PairA128 = kPairAFits && (kL1ShortRows || kHy4W12) &&
        (BLOCK_M == 128 || kFullRowScale) &&
        L1_SHAPE_K % (2u * BLOCK_K) == 0 && kAStagesHT == 4;
    constexpr bool kL2PairA128 = kPairAFits && kL2ShortRows &&
        kHTGroupSize == 6u * BLOCK_K && (L2_SHAPE_K % kHTGroupSize == 0 || kHy4W12) && kAStagesHT == 4;
    constexpr uint32_t kALdsBytes = (kL1PairA128 || kL2PairA128)
        ? kAPairBytes : kAStagesHT * BLOCK_M * BLOCK_K;
    // The wave masks, 6-by-7 tile traversal and the reclaimed scale storage
    // below also fit the four-rank EPLB topology with 52 experts per rank.
    constexpr bool kS64HT = kNumSMs == 64 && kNumDispatchSMs == 4 &&
        kNumTotalWarps == 12 &&
        (kNumRanks == 8 || (kNumRanks == 4 && kNumExpertsPerRank == 52 && kNumTopk == 6)) &&
        (kNumTopk == 3 || kNumTopk == 6) && kHidden == 5120 && kIntermediateHidden == 2304 &&
        !kLLGemm && !kIsInt8 && kStaticFastMath &&
        kFullRowScale && kL1ShortRows && kUseL2W12X &&
        kL1PairA128 && kL2PairA128 && BLOCK_M == 128 && BLOCK_N == 768;
    __shared__ __align__(16) char a_lds_ht[kLLGemm ? 16 : kALdsBytes];
    constexpr uint32_t kL2TileNCheck = kUseL2W12X ? kL2WideN : BLOCK_N;
    constexpr uint32_t kL2WarpsCheck = kUseL2W12X ? 12u : kNumMathWarpsL2;
    constexpr bool kUniformReturnShape = !kIsInt8 &&
        supports_ht_packed_return(kHidden, kIntermediateHidden);
    constexpr bool kMmacReturnOrder = kUniformReturnShape &&
        use_mmac_return_order(kHidden, kIntermediateHidden);
    // Step5: coalesce the group-64 INT8 scatter in the retired A tile.
    // Keep the common 768-column wire format even when a peer uses BM64.
    constexpr bool kStep5PackedScatter = kNumSMs == 64 && kNumRanks == 8 &&
        kNumExpertsPerRank == 44 && kNumTopk == 8 && kHidden == 4096 &&
        kIntermediateHidden == 1536 && !kUseRingBuffer && kAdjacentGateUp &&
        kUniformReturnShape && DG_MEGAMOE_DBUG == 0 && BLOCK_M == 128 &&
        BLOCK_K == 64 && !kUseL2W12X && BLOCK_N == kNumMathWarpsL2 * 64 &&
        (BLOCK_N == 512 || BLOCK_N == 1024);
    constexpr bool kStagedReturn = kUniformReturnShape && !kWideRowScale && !kStep5PackedScatter;
    constexpr bool kLLPacked = kStagedReturn && kLLGemm && BLOCK_N == kLLPackedTileColumns;
    constexpr bool kHTDirectPacked = kStagedReturn && !kLLGemm && !kUseL2W12X &&
        BLOCK_M != 256 && BLOCK_N == kNumMathWarpsL2 * 64;
    constexpr bool kL2DirectScatterTile =
        !kStagedReturn && !kLLGemm && (DG_MEGAMOE_DBUG == 0) && (BLOCK_M == 128);
    constexpr bool kL2Bf16DirectScatter = kL2DirectScatterTile &&
        (kALdsBytes >= 16u * (kL2TileNCheck + 8u) * sizeof(hip_bfloat16)) &&
        (((kL2WarpsCheck * 64u) % (kL2TileNCheck / 8u)) == 0) &&
        (!kUseL2W12X || !kL2HasTail ||
         ((8u * 64u) % (kL2TailN / 8u) == 0 &&
          kALdsBytes >= 16u * (kL2TailN + 8u) * sizeof(hip_bfloat16)));
    using CombineLayout = Int8CombineLayoutHT<kHidden, kL2TileNCheck, kL2WarpsCheck, kALdsBytes>;
    constexpr bool kUseInt8Combine = kL2DirectScatterTile && CombineLayout::kSupported &&
        (kHidden + CombineLayout::kNumGroups * sizeof(float) <= kHidden * sizeof(hip_bfloat16)) &&
        (kUseL2W12X ? (!kL2HasTail || kL2TailN == 512u) : (L2_SHAPE_N % BLOCK_N == 0));
    // A packed INT8 band has its own LDS budget and can fit without a BF16 band.
    constexpr bool kL2DirectScatter = kL2Bf16DirectScatter || kUseInt8Combine;

    static_assert(!kS64HT || (kSiluResultElems * sizeof(hip_bfloat16) >=
                   BLOCK_M * (1 + 16) * sizeof(float) && kMmacReturnOrder),
                  "S64 requires one input and sixteen return scale slots per row");
    static_assert(!kS64HT || (kWideRowScale && kUseInt8Combine),
                  "S64 full-row mode requires a dynamic INT8 return");
    // Leave space in the BF16-sized slot for base alignment and one 64 B
    // scale line per tile. Both payload and sideband start on a 64 B boundary.
    constexpr bool kInterleavedReturnScales =
        (kStep5PackedScatter || (kWideRowScale && kL2ShortRows &&
         kL2WideN == kReturnTileColumns && (!kL2HasTail || kL2TailN == 512))) &&
        (kReturnScaleStride - 1 + kHidden +
         ((kHidden + kReturnTileColumns - 1) / kReturnTileColumns) * kReturnScaleStride <= 2 * kHidden);
    static_assert(!kHy4W12 || (kUseInt8Combine && !kInterleavedReturnScales),
                  "HY4 uses the existing group-64 INT8 payload with a trailing scale array");
    static_assert(!(kWideRowScale || kStep5PackedScatter) ||
                  (kUseInt8Combine && kInterleavedReturnScales));
    static_assert(!kStaticFastMath || kFullRowScale);
    static_assert(!kFullRowScale || kWideRowScale || kHTDirectPacked);
    auto return_row_base = [combine_return](const void* slot) {
        const auto ptr = reinterpret_cast<uint64_t>(slot);
        return (kInterleavedReturnScales ||
                (kStagedReturn && combine_return != HTCombineReturn::Bf16))
            ? align_u64(ptr, kReturnScaleStride) : ptr;
    };
    auto output_slot = [&](uint32_t token, uint32_t route) {
        if constexpr (kMmacReturnOrder) {
            if (combine_return != HTCombineReturn::Bf16)
                return combine_slot<true>(slices.combine_token_buffer, token, route);
        }
        return slices.combine_token_buffer.get_data_buffer(token, route);
    };
    constexpr uint32_t kFullRowSfStride = kS64HT ? 4u : kL2Groups;
    constexpr bool kCacheReturnAddress =
        kWideRowScale && kL2Groups >= 4 && kL2Groups % 2 == 0;
    auto get_cached_return_address = [&](uint32_t row) {
        // Dynamic full-row quantization uses scale slot 0. Slots 2 and 3 hold
        // the aligned return pointer published by L1.
        return reinterpret_cast<uint64_t*>(slices.l2_sf_buffer.get_data_buffer<float>(0) +
                                           static_cast<uint64_t>(row) * kFullRowSfStride + 2);
    };
    // Reuse the BF16 HT allocation for L1 tiles waiting for row quantization.
    // Full-row HT writes the return directly and leaves this allocation free.
    constexpr uint32_t kFullRowStageBlocks =
        (kS64HT &&
         (2u * kNumSMs * BLOCK_M * kIntermediateHidden <=
          kNumSMs * kHTL2ScratchBlockM * kHidden))
            ? (2u * kNumSMs) : kNumSMs;
    constexpr uint64_t kFullRowReady = 1ull << 63;
    static_assert(!kFullRowScale ||
                  (kFullRowStageBlocks * BLOCK_M * kIntermediateHidden <=
                   kNumSMs * kHTL2ScratchBlockM * kHidden));

    __shared__ __align__(16) hip_bfloat16 smem_silu_result[kSiluResultElems];
    static_assert(kLLGemm || (BLOCK_M >= 256) ||
                  (kSiluResultElems * sizeof(hip_bfloat16) >= kL2ScaleTableFloats * sizeof(float)),
                  "L2 boundary-ratio table must fit smem_silu_result");
    static_assert(kLLGemm || (BLOCK_M >= 256) ||
                  (kSiluResultElems * sizeof(hip_bfloat16) >= kMathAmaxFloats * sizeof(float)),
                  "L1 row-amax partials must fit smem_silu_result");

    // Pre-cached destination row pointers for HT L2 scatter (avoids 96x redundant
    // token_src_metadata reads and sym_map_dst math in l2_scatter_rows).
    __shared__ __align__(8) uint8_t* smem_dst_row_ptr[kLLGemm && !kStagedReturn ? 1 : BLOCK_M];

    // Per-expert token counters for the dispatch pull loop.  Live only
    // during the dispatch phase, so the table shares smem_silu_result
    // storage (dead until the L1 amax / L2 boundary-table phases) instead
    // of dynamic SMEM -- frees num_experts*4 bytes so NTW16 fits in 64KB.
    // BM256 uses smem_count_amax instead (sized for up to 2048 experts).
    // LL keeps the original dynamic-SMEM layout. Falls back to the dynamic
    // region if num_experts ever exceeds the static capacity (host mirrors
    // this predicate for smem_bytes).
    uint32_t* const smem_expert_count =
        kLLGemm ? reinterpret_cast<uint32_t*>(smem_buffer)
        : (BLOCK_M >= 256)
            ? ((ne <= 2048u)
                    ? smem_count_amax
                    : reinterpret_cast<uint32_t*>(smem_buffer))
            : ((ne * sizeof(uint32_t) <= sizeof(smem_silu_result))
                    ? reinterpret_cast<uint32_t*>(smem_silu_result)
                    : reinterpret_cast<uint32_t*>(smem_buffer));

    // LL-only dynamic scratch: L2 GEMM output staging [BLOCK_M, BLOCK_N] BF16.
    // Unused under HT instantiations.
    const uint32_t smem_expert_count_bytes = ne * sizeof(uint32_t);
    const uint32_t smem_expert_count_aligned = align_u32(smem_expert_count_bytes, 256);
    hip_bfloat16* const smem_l2_out = reinterpret_cast<hip_bfloat16*>(
        smem_buffer + smem_expert_count_aligned);

    // LL-only L2 boundary-ratio table ([BLOCK_M, kL2Groups] with stride +1 to
    // spread LDS banks) -- refilled per tile before the groupwise GEMM.
    // Stub under HT instantiations (HT reuses smem_silu_result instead).
    __shared__ float smem_l2_scale_table[
        kLLGemm ? kBlockMTile * (kIntermediateHidden / kGroupQuantSize + 1) : 1];

    // Row-amax partials for the fused L1 SwiGLU+quant epilogue (FP8 path).
    // For HT (BLOCK_M <= 192), amax lives in smem_silu_result (completely
    // disjoint from a_lds_ht, so no pre-amax LDS drain barrier is needed).
    // BM256 uses smem_count_amax as a [BLOCK_M] atomic-max table (1KB).
    // LL instantiations keep their dedicated storage table.
    constexpr bool kAmaxOnALds = false;
    __shared__ __align__(16) float smem_math_amax_storage[
        kLLGemm ? (kNumMathWarps * BLOCK_M) : 1];
    float* const smem_math_amax =
        kLLGemm ? smem_math_amax_storage
        : (BLOCK_M >= 256)
            ? reinterpret_cast<float*>(smem_count_amax)
            : reinterpret_cast<float*>(smem_silu_result);

    // Subset barrier state for HT GEMM (only kNumMathWarps warps participate)
    __shared__ uint32_t smem_bar_count;
    __shared__ uint32_t smem_bar_sense;
    __shared__ uint32_t smem_tile_id;
    __shared__ uint32_t smem_is_last_l1_tile;

    // Debug: count scatter writes per (token, topk) slot
    // Only for small token counts to avoid flooding
#if DG_MEGAMOE_DBUG
    __shared__ uint32_t smem_scatter_counts[128 * 6];  // max 128 tokens * 6 topk
    __shared__ uint32_t smem_scatter_zeros[128 * 6];   // count zero scatter values
#endif

    // =====================================================================
    // Zero SMEM and workspace
    // =====================================================================
    for (uint32_t i = thread_idx; i < ne; i += kNumThreads)
        smem_expert_count[i] = 0;

    // Zero scatter debug counts
#if DG_MEGAMOE_DBUG
    for (uint32_t i = thread_idx; i < 128u * kNumTopk; i += kNumThreads) {
        smem_scatter_counts[i] = 0;
        smem_scatter_zeros[i] = 0;
    }
    if (blockIdx.x == 0) {
        for (uint32_t i = thread_idx; i < 128u * kNumTopk; i += kNumThreads) {
            g_scatter_total[i] = 0;
            g_scatter_zero_total[i] = 0;
        }
    }
#endif
    __syncthreads();
    DG_PROF_TS(0);  // t_init

    // =====================================================================
    // Scheduler --epilogue blocks only (kNumEpilogueSMs stride for L1)
    // =====================================================================
    using Scheduler = MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumEpilogueSMs,    // kNumSMs: epilogue block stride
        kNumExpertsPerRank, kNumRanks, kL1BlockN>;
    Scheduler scheduler(workspace, epr, nr);
    if (!is_dispatch_block) {
        scheduler.block_idx = epilogue_sm_idx;
    }

    // L2 scheduler: ALL blocks participate (kNumSMs stride)
    // Dispatch blocks join L2 after completing dispatch.
    using L2Scheduler = MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumSMs,            // kNumSMs: ALL blocks for L2
        kNumExpertsPerRank, kNumRanks, kL1BlockN>;
    L2Scheduler l2_scheduler(workspace, epr, nr);
    l2_scheduler.block_idx = sm_idx;  // all blocks use their global SM index

    // =====================================================================
    // Use the unused tail of l2_sf, separately from the [scale,pad,address] rows.
    constexpr bool kReusePull = kS64HT;
    const auto pull_cache = [&]() -> uint32_t* {
        return slices.l2_sf_buffer.get_data_buffer<uint32_t>(0) +
            static_cast<uint64_t>(workspace.num_max_pool_blocks) * kMinCandidateBlockM * kFullRowSfStride;
    };
    // Only the ready-first generic scheduler otherwise uses quant_done.
    // Reset the reserved word before the initial grid rendezvous, including
    // empty ranks. It is valid even for an empty token batch (pool padding).
    if constexpr (kS64HT) {
        if (sm_idx == 0 && thread_idx == 0) *workspace.get_l2_quant_done_ptr(0) = 0;
    }
    if constexpr (kReusePull) {
        for (uint32_t i = sm_idx * kNumThreads + thread_idx; i < nr * num_max_tokens_per_rank;
             i += kNumSMs * kNumThreads)
            pull_cache()[i] = 0;
    }

    // ALL BLOCKS: Dispatch Stage 1 (count+meta push) + barrier + pull counts
    // Running metadata push & pull_send_count across all kNumSMs removes the
    // idle crossrole stall on epilogue SMs (~250-330us at 16K).
    // =====================================================================
    {
        auto read_topk_idx = [&](auto process) {
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumTotalWarps + warp_idx) * kNumTokensPerWarp;
                 i < static_cast<uint32_t>(num_tokens);
                 i += kNumSMs * kNumTotalWarps * kNumTokensPerWarp) {
                int expert_idx = -1;
                if (i + (lane / kNumTopk) < static_cast<uint32_t>(num_tokens) && lane < kNumActivateLanes) {
                    expert_idx = static_cast<int>(
                        *(slices.input_topk_idx_buffer.get_data_buffer<int64_t>(i) + lane));
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane, expert_idx);
                }
            }
        };

        // Until the peer barrier the zeroed receive table is local scratch.
        // Every routed row claims one slot. Publish the aggregate counts
        // once per expert instead of issuing system atomics from every CTA.
        auto* local_counts = reinterpret_cast<uint32_t*>(workspace.get_expert_recv_count_ptr(0, 0));
        if constexpr (!kS64HT) {
            // #Count tokens per expert
            read_topk_idx([&](uint32_t token_topk_idx, int expert_idx) {
                __hip_atomic_fetch_add(smem_expert_count + expert_idx, 1u,
                                       __ATOMIC_RELAXED, __memory_scope_work_group);
            });
            __syncthreads();  // replaced sync_dispatch("D#1")
            if (is_dispatch_block) {
                DG_PROF_TS(1);  // dsp: t_count_done
            }
            DG_PHASE(2, 0);

            // #Stake out per-expert SM offsets (skip empty experts on non-0 SMs)
            for (uint32_t i = thread_idx; i < ne; i += kNumThreads) {
                const uint32_t cnt = smem_expert_count[i];
                if (cnt != 0u || sm_idx == 0u) {
                    const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(cnt);
                    smem_expert_count[i] = static_cast<uint32_t>(
                        __hip_atomic_fetch_add(reinterpret_cast<volatile unsigned long long*>(
                            workspace.get_expert_send_count_ptr(i)), send_value,
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
                }
            }
            __syncthreads();  // replaced sync_dispatch("D#2")
        }

        // #Write source token-topk indices to remote ranks
        read_topk_idx([&](uint32_t token_topk_idx, int expert_idx) {
            const auto dst_rank_idx = expert_idx / epr;
            const auto dst_local_expert_idx = expert_idx % epr;
            uint32_t dst_slot;
            if constexpr (kS64HT) {
                dst_slot = __hip_atomic_fetch_add(
                    local_counts + expert_idx, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                dst_slot = __hip_atomic_fetch_add(
                    smem_expert_count + expert_idx, 1u, __ATOMIC_RELAXED, __memory_scope_work_group);
            }
            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                dst_local_expert_idx, sym.rank_idx, dst_slot);
            *static_cast<uint32_t*>(sym.map(const_cast<uint32_t*>(dst_ptr), dst_rank_idx)) = token_topk_idx;
        });

        // Drain this block's remote stores BEFORE all-SM grid_sync + rank_barrier.
        __syncthreads();
        __threadfence_system();
        grid_sync(workspace.template get_grid_sync_count_ptr<kSplitDispatchGridSyncIndex>(),
                  kNumSMs);
        __syncthreads();
        if (is_dispatch_block) {
            DG_PROF_TS(2);  // dsp: t_meta_done
        }
        DG_PHASE(3, 0);

        if (is_dispatch_block) {
            DG_PROF_TS(3);  // dsp: t_bcast_done
        }
        DG_PHASE(4, 0);

        if (sm_idx == 0) {
            if constexpr (kS64HT) {
                for (uint32_t e = thread_idx; e < ne; e += kNumThreads) {
                    const auto count = __hip_atomic_load(
                        local_counts + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    *workspace.get_expert_send_count_ptr(e) = (1ull << 32) | count;
                }
                __threadfence_system();
                __syncthreads();
            }
            rank_barrier(signal_buffers, rank_idx, nr, kSplitBeforePullBarrierTag);
        }
        grid_sync(workspace.template get_grid_sync_count_ptr<kSplitDispatchGridSyncIndex>(),
                  kNumSMs);
        __syncthreads();

        // Pull expert counts across all kNumSMs blocks.
        {
            const uint32_t total_send_entries = nr * epr;
            const uint32_t sm_chunk = ceil_div_u32(total_send_entries, kNumSMs);
            const uint32_t idx_start = sm_idx * sm_chunk;
            const uint32_t idx_end = constexpr_min(total_send_entries, idx_start + sm_chunk);
            for (uint32_t idx = idx_start + thread_idx;
                 idx < idx_end;
                 idx += kNumThreads) {
                const uint32_t src = idx / epr;
                const uint32_t e = idx % epr;
                const auto* src_send = reinterpret_cast<volatile const uint64_t*>(
                    sym.map(const_cast<uint64_t*>(workspace.get_expert_send_count_ptr(
                                static_cast<uint32_t>(sym.rank_idx) * epr + e)),
                            static_cast<int>(src)));
                uint64_t ent;
#if DG_HANG_DIAG
                const auto t0 = clock64();
                bool printed = false;
#endif
                while (true) {
                    ent = __hip_atomic_load(src_send, __ATOMIC_ACQUIRE,
                                            __HIP_MEMORY_SCOPE_SYSTEM);
                    if (static_cast<uint32_t>(ent >> 32) != 0)
                        break;
#if DG_HANG_DIAG
                    if (!printed && clock64() - t0 > DG_HANG_TIMEOUT_CYCLES) {
                        DG_HANG_PRINTF("MegaMoE pull send_count timeout: "
                                       "rank=%d src=%u local_e=%u hi=%u\n",
                                       rank_idx, src, e,
                                       static_cast<uint32_t>(ent >> 32));
                        DG_HANG_MARK(9, static_cast<int>(e),
                                     static_cast<int>(src),
                                     static_cast<int>(ent >> 32));
                        printed = true;
                    }
#endif
                    __builtin_amdgcn_s_sleep(1);
                }
                __hip_atomic_store(
                    reinterpret_cast<volatile uint64_t*>(
                        workspace.get_expert_recv_count_ptr(src, e)),
                    ent & 0xffffffffull, __ATOMIC_RELEASE,
                    __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_fetch_add(
                    reinterpret_cast<unsigned long long*>(
                        workspace.get_expert_recv_count_sum_ptr(e)),
                    (1ull << 32) | (ent & 0xffffffffull),
                    __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        __syncthreads();

        // Cross-role sync: all blocks finished pulling send_counts; split roles.
        grid_sync(workspace.template get_grid_sync_count_ptr<kSplitCrossRoleGridSyncIndex>(), kNumSMs);
        __syncthreads();
    }

    // =====================================================================
    // DISPATCH PULL (+ HT Cooperative All-SM Warmup Pull)
    // =====================================================================
    uint32_t first_stable_l1_block = 0;
    if (is_dispatch_block || !kLLGemm) {
        if (is_dispatch_block) {
            DG_PROF_TS(4);  // dsp: t_pull_start
            DG_PHASE(5, 0);
        } else {
            DG_PROF_TS(1);  // epi: t_crossrole_done
            DG_PHASE(10, 0);
        }

        // O2b (8-token work-conserving chunk pull) + O5 (explicit 2-buffer
        // software pipeline + 1 arrival atomic per chunk) + D3 producer.
        // Pull the first chunks without a shared cursor. On the 64-CU path
        // a shorter warmup lets the compute CTAs enter L1 while the dispatch
        // CTAs continue pulling the remaining chunks.
        scheduler.fetch_expert_recv_count();

        if constexpr (kS64HT && kUseRingBuffer) {
            // A pull-cache reader can outlive the GEMMs that release a slot.
            // Block b is its last writer iff b + slots >= blocks. Include the
            // padding at each expert boundary when computing this cutoff.
            const uint32_t blocks = scheduler.get_pool_block_offset(epr);
            const uint32_t slots = workspace.num_l1_pool_tokens / BLOCK_M;
            first_stable_l1_block = blocks > slots ? blocks - slots : 0u;
        }

        constexpr uint32_t kPullChunk = 8;
        constexpr uint32_t kWarmupChunks = kLLGemm ? 0u : (kS64HT ? kNumSMs : 128u);
        static_assert(BLOCK_M % kPullChunk == 0,
                      "BLOCK_M must be a multiple of kPullChunk");
        constexpr uint32_t kNumInt4 = kHidden / 16;
        constexpr uint32_t kChunksPerLane =
            (kNumInt4 + kWarpSizeLocal - 1) / kWarpSizeLocal;  // 5 for 5120
        using vec4i = megamoe_vec4i_t;

        constexpr uint32_t kStepBytes = kWarpSizeLocal * 16u;
        constexpr bool kUseGlobalPipe =
            (kNumInt4 == kChunksPerLane * kWarpSizeLocal) &&
            (kChunksPerLane <= 8) && (kStepBytes == 1024u);
        constexpr int kMidIdx = static_cast<int>(kChunksPerLane / 2);
        const uint32_t lane_voff =
            lane * 16u + static_cast<uint32_t>(kMidIdx) * kStepBytes;

        // Hoist constant IPC peer base pointers & local L1 buffer bases once
        // per warp (eliminates uncached IPC-header loads inside the pull loop).
        const uint64_t my_sym_base =
            reinterpret_cast<uint64_t>(sym.peer_buffer_ptrs[rank_idx]);
        const uint64_t tok_off_in_sym =
            reinterpret_cast<uint64_t>(slices.input_token_buffer.base) - my_sym_base;
        const uint64_t sf_off_in_sym =
            reinterpret_cast<uint64_t>(slices.input_sf_buffer.base) - my_sym_base;
        const uint32_t src_tok_stride = slices.input_token_buffer.data_layout.num_bytes;
        const uint32_t src_sf_stride  = slices.input_sf_buffer.data_layout.num_bytes;
        const uint64_t l1_tok_buf_base =
            reinterpret_cast<uint64_t>(slices.l1_token_buffer.base);
        const uint32_t l1_tok_stride = slices.l1_token_buffer.data_layout.num_bytes;
        const uint64_t l1_sf_buf_base =
            reinterpret_cast<uint64_t>(slices.l1_sf_buffer.base);
        const uint32_t l1_sf_stride = slices.l1_sf_buffer.data_layout.num_bytes;

        uint32_t peer_tok_lo = 0, peer_tok_hi = 0;
        uint32_t peer_sf_lo = 0, peer_sf_hi = 0;
        if (rpl == 1 && lane < nr) {
            const uint64_t pb = reinterpret_cast<uint64_t>(sym.peer_buffer_ptrs[lane]);
            const uint64_t pt = pb + tok_off_in_sym;
            const uint64_t ps = pb + sf_off_in_sym;
            peer_tok_lo = static_cast<uint32_t>(pt);
            peer_tok_hi = static_cast<uint32_t>(pt >> 32);
            peer_sf_lo  = static_cast<uint32_t>(ps);
            peer_sf_hi  = static_cast<uint32_t>(ps >> 32);
        }

        int      current_expert_idx = -1;
        uint32_t stored_rank_count[kMaxRanksPerLane] = {};
        uint32_t stored_rank_cum[kMaxRanksPerLane] = {};
        uint32_t expert_start_chunk = 0, expert_end_chunk = 0;
        uint32_t expert_tokens = 0;
        uint32_t expert_pool_block_offset = 0;

#ifdef DG_MEGA_PROF
        uint32_t prof_pull_tokens = 0;
#endif
        uint32_t warmup_c = warp_idx * kNumSMs + sm_idx;
        if constexpr (kS64HT) {
            // Dispatch CTAs pull from the shared cursor immediately. Give
            // each warmup chunk to exactly one wave of a compute CTA.
            constexpr uint32_t kWarmupCTAs = kNumSMs / 2;
            static_assert(kWarmupChunks <= kWarmupCTAs * kNumTotalWarps);
            warmup_c = is_dispatch_block || epilogue_sm_idx >= kWarmupCTAs
                ? kWarmupChunks : warp_idx * kWarmupCTAs + epilogue_sm_idx;
        }
        bool doing_warmup = (!kLLGemm && kWarmupChunks > 0u);
        while (true) {
            uint32_t chunk_idx = 0;
            if (doing_warmup) {
                if (warmup_c < kWarmupChunks) {
                    chunk_idx = warmup_c;
                    warmup_c += kNumTotalWarps * kNumSMs;
                } else {
                    doing_warmup = false;
                    if (!is_dispatch_block)
                        break;
                    if (lane == 0) {
                        chunk_idx = kWarmupChunks + __hip_atomic_fetch_add(
                            workspace.get_dispatch_chunk_cursor_ptr(), 1u,
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                    chunk_idx = broadcast_lane0(chunk_idx);
                }
            } else {
                if (lane == 0) {
                    chunk_idx = kWarmupChunks + __hip_atomic_fetch_add(
                        workspace.get_dispatch_chunk_cursor_ptr(), 1u,
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                chunk_idx = broadcast_lane0(chunk_idx);
            }

            int old_expert_idx = current_expert_idx;
            while (chunk_idx >= expert_end_chunk) {
                if (++current_expert_idx >= static_cast<int>(epr))
                    break;
                expert_pool_block_offset += ceil_div_u32(expert_tokens, BLOCK_M);
                expert_tokens = scheduler.get_num_tokens(current_expert_idx);
                expert_start_chunk = expert_end_chunk;
                expert_end_chunk += ceil_div_u32(expert_tokens, kPullChunk);
            }
            if (current_expert_idx >= static_cast<int>(epr))
                break;

            if (old_expert_idx != current_expert_idx) {
                #pragma unroll
                for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                    if (i >= rpl) break;
                    const uint32_t j = i * kWarpSize + lane;
                    // Shifted Rank-Major (B3): j=0 pulls local rank_idx first
                    // (zero cross-rank traffic), then staggers peers across ranks.
                    const uint32_t src_r = (j < nr)
                        ? ((j + static_cast<uint32_t>(rank_idx) < nr)
                               ? (j + static_cast<uint32_t>(rank_idx))
                               : (j + static_cast<uint32_t>(rank_idx) - nr))
                        : 0u;
                    stored_rank_count[i] = j < nr ?
                        static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(src_r, current_expert_idx)) : 0;
                }
                uint32_t carry = 0;
                #pragma unroll
                for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                    if (i >= rpl) { stored_rank_cum[i] = 0; break; }
                    const uint32_t c = stored_rank_count[i];
                    uint32_t incl = c;
                    #pragma unroll
                    for (uint32_t d = 1; d < kWarpSize; d <<= 1) {
                        const uint32_t v = shfl_sync(incl, lane >= d ? lane - d : lane);
                        if (lane >= d) incl += v;
                    }
                    stored_rank_cum[i] = carry + incl - c;
                    carry += shfl_sync(incl, kWarpSize - 1);
                }
            }

            const uint32_t chunk_in_expert = chunk_idx - expert_start_chunk;
            const uint32_t chunk_tok_start = chunk_in_expert * kPullChunk;
            const uint32_t chunk_len = constexpr_min(kPullChunk, expert_tokens - chunk_tok_start);
            // Stripe the source list in units of a complete pull chunk.
            // Rotate peers by expert to spread concurrent INT8 returns. The
            // destination and its arrival counter keep the original M order.
            uint32_t source_start = chunk_tok_start;
            if constexpr (kS64HT) {
                constexpr uint32_t stripes = kNumRanks;
                const uint32_t depth = expert_tokens / (kPullChunk * stripes);
                if (chunk_in_expert < depth * stripes) {
                    const uint32_t stripe = (chunk_in_expert + current_expert_idx) % stripes;
                    source_start = (stripe * depth + chunk_in_expert / stripes) * kPullChunk;
                }
            }
            const uint32_t m_blk_in_expert = chunk_tok_start / BLOCK_M;
            const uint32_t block_start_in_expert = m_blk_in_expert * BLOCK_M;
            const uint32_t chunk_start_in_block = chunk_tok_start - block_start_in_expert;
            const uint32_t valid_m = constexpr_min(BLOCK_M, expert_tokens - block_start_in_expert);
            const uint32_t pool_block_idx = expert_pool_block_offset + m_blk_in_expert;

            uint32_t ring_block_idx = pool_block_idx;
            uint32_t ring_gen = 0;
            if constexpr (kUseRingBuffer) {
                const uint32_t ring_blocks = workspace.num_l1_pool_tokens / BLOCK_M;
                ring_block_idx = pool_block_idx % ring_blocks;
                ring_gen = pool_block_idx / ring_blocks;
            }

#ifdef DG_MEGA_PROF
            prof_pull_tokens += (prof != nullptr && lane == 0) ? chunk_len : 0;
#endif

            auto wait_ring_gate = [&]() __attribute__((always_inline)) {
                if constexpr (kUseRingBuffer) {
                    if (ring_gen != 0) {
                        if (lane == 0) {
                            const uint32_t* empty_ptr =
                                workspace.get_l1_empty_count_ptr(ring_block_idx);
                            const uint32_t need_empty = ring_gen * kNumL1BlockNs;
#if DG_HANG_DIAG
                            const auto t_hang0 = clock64();
                            bool printed = false;
#endif
                            while (__hip_atomic_load(
                                       empty_ptr, __ATOMIC_ACQUIRE,
                                       __HIP_MEMORY_SCOPE_AGENT) < need_empty) {
#if DG_HANG_DIAG
                                if (!printed && clock64() - t_hang0 > DG_HANG_TIMEOUT_CYCLES) {
                                    DG_HANG_PRINTF("MegaMoE spin timeout [RingGate]: need>=%u got=%u blk=%d rb=%u\n",
                                           need_empty, *empty_ptr, (int)blockIdx.x, ring_block_idx);
                                    DG_HANG_MARK(5, need_empty, *empty_ptr, ring_block_idx);
                                    printed = true;
                                }
#endif
                                __builtin_amdgcn_s_sleep(1);
                            }
                        }
                        __syncwarp();
                    }
                }
            };

            auto find_rank_and_off = [&](uint32_t tok_in_exp, uint32_t& out_r,
                                         uint32_t& out_tok_r) __attribute__((always_inline)) {
                out_r = 0;
                out_tok_r = 0;
                #pragma unroll
                for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                    if (i >= rpl) break;
                    const bool pred = (i * kWarpSize + lane) < nr
                        && stored_rank_cum[i] <= tok_in_exp;
                    const uint64_t mask = __ballot(pred);
                    if (mask != 0) {
                        const uint32_t hi = kWarpSize - 1 - __builtin_clzll(mask);
                        const uint32_t logical_r = i * kWarpSize + hi;
                        out_r = (logical_r + static_cast<uint32_t>(rank_idx) < nr)
                            ? (logical_r + static_cast<uint32_t>(rank_idx))
                            : (logical_r + static_cast<uint32_t>(rank_idx) - nr);
                        out_tok_r = tok_in_exp - shfl_sync(stored_rank_cum[i], hi);
                    }
                }
            };

            if constexpr (kUseGlobalPipe) {
                const uint32_t pool_tok_base =
                    expert_pool_block_offset * BLOCK_M + chunk_tok_start;
                const uint32_t l1_tok_base = kUseRingBuffer
                    ? (ring_block_idx * BLOCK_M + chunk_start_in_block)
                    : pool_tok_base;

                // Resolve (rank, token_idx_in_rank) for all chunk_len <= 8 tokens
                // into lanes 0..chunk_len-1. Since rank assignment is monotonic,
                // chunks inside a single rank skip the per-token ballot loop.
                uint32_t r_first = 0, tok_first = 0, r_last = 0, tok_last = 0;
                find_rank_and_off(source_start, r_first, tok_first);
                if (chunk_len > 1) {
                    find_rank_and_off(source_start + chunk_len - 1, r_last, tok_last);
                } else {
                    r_last = r_first;
                    tok_last = tok_first;
                }
                uint32_t my_meta_r = r_first;
                uint32_t my_tok_in_rank = tok_first + lane;
                if (r_first != r_last) {
                    if (lane == chunk_len - 1) {
                        my_meta_r = r_last;
                        my_tok_in_rank = tok_last;
                    }
                    for (uint32_t t_i = 1; t_i + 1 < chunk_len; ++t_i) {
                        uint32_t rt = 0, tt = 0;
                        find_rank_and_off(source_start + t_i, rt, tt);
                        if (lane == t_i) {
                            my_meta_r = rt;
                            my_tok_in_rank = tt;
                        }
                    }
                }

                // Batch-load src_token_topk_idx for all <=8 tokens in parallel
                // (one vmcnt(0) per chunk instead of breaking the HSL pipeline
                // on every token).
                uint32_t my_src_tok_topk = 0;
                if (lane < chunk_len) {
                    const uint64_t idx_addr = reinterpret_cast<uint64_t>(
                        workspace.get_src_token_topk_idx_ptr(
                            current_expert_idx, my_meta_r, my_tok_in_rank));
                    asm volatile("global_load_dword %0, %1, off\n\t"
                                 : "=v"(my_src_tok_topk) : "v"(idx_addr));
                }
                asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                asm volatile("" : "+v"(my_src_tok_topk));
                const uint32_t my_meta_t = my_src_tok_topk / kNumTopk;
                const uint32_t my_meta_k = my_src_tok_topk % kNumTopk;

                // An in-flight or absent row falls back to the original remote address.
                const uint32_t key = my_meta_r * num_max_tokens_per_rank + my_meta_t;
                const bool stable_row = pool_block_idx >= first_stable_l1_block;
                uint32_t hit = 0;
                if constexpr (kReusePull) {
                    if (stable_row && lane < chunk_len && my_meta_r != rank_idx) {
                        hit = __hip_atomic_load(pull_cache()+key, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }

                uint64_t my_peer_tok = 0, my_peer_sf = 0;
                if (rpl == 1) {
                    const uint32_t src_lane = (lane < chunk_len) ? my_meta_r : 0u;
                    const uint32_t pt_lo = shfl_sync(peer_tok_lo, src_lane);
                    const uint32_t pt_hi = shfl_sync(peer_tok_hi, src_lane);
                    const uint32_t ps_lo = shfl_sync(peer_sf_lo, src_lane);
                    const uint32_t ps_hi = shfl_sync(peer_sf_hi, src_lane);
                    my_peer_tok = (static_cast<uint64_t>(pt_hi) << 32) | pt_lo;
                    my_peer_sf  = (static_cast<uint64_t>(ps_hi) << 32) | ps_lo;
                } else if (lane < chunk_len) {
                    my_peer_tok = reinterpret_cast<uint64_t>(
                        sym.map(slices.input_token_buffer.base, my_meta_r));
                    my_peer_sf = reinterpret_cast<uint64_t>(
                        sym.map(slices.input_sf_buffer.base, my_meta_r));
                }
                const uint64_t my_remote_tok = hit
                    ? l1_tok_buf_base + static_cast<uint64_t>(hit - 1) * l1_tok_stride
                    : my_peer_tok + static_cast<uint64_t>(my_meta_t) * src_tok_stride;
                const uint32_t my_remote_tok_lo = static_cast<uint32_t>(my_remote_tok);
                const uint32_t my_remote_tok_hi = static_cast<uint32_t>(my_remote_tok >> 32);
                const uint64_t my_remote_sf = hit
                    ? l1_sf_buf_base + static_cast<uint64_t>(hit - 1) * l1_sf_stride
                    : my_peer_sf + static_cast<uint64_t>(my_meta_t) * src_sf_stride;

                // Batch-prefetch all chunk_len scales before token 0 loads;
                // FIFO VMEM load completion guarantees my_sf_val is ready once L0 finishes.
                float my_sf_val = 0.0f;
                if (lane < chunk_len) {
                    asm volatile("global_load_dword %0, %1, off glc slc\n\t"
                                 : "=v"(my_sf_val) : "v"(my_remote_sf));
                }

                auto issue_load_fast = [&](uint32_t t_off, vec4i (&tmp)[kChunksPerLane]) __attribute__((always_inline)) {
                    const uint32_t lo = static_cast<uint32_t>(
                        __builtin_amdgcn_readlane(static_cast<int>(my_remote_tok_lo), static_cast<int>(t_off)));
                    const uint32_t hi = static_cast<uint32_t>(
                        __builtin_amdgcn_readlane(static_cast<int>(my_remote_tok_hi), static_cast<int>(t_off)));
                    const uint64_t sbase =
                        (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
                    megamoe_gload_nt_token_unrolled<kChunksPerLane, kMidIdx, kStepBytes>(
                        sbase, lane_voff, tmp);
                };
                auto issue_store_fast = [&](uint32_t t_off, const vec4i (&tmp)[kChunksPerLane]) __attribute__((always_inline)) {
                    constexpr uint32_t kStripe = kLLGemm ? Weight::ll_l1_rows : 1;
                    static_assert(kStripe == 1 || (!kReusePull && kUseGlobalPipe));
                    const uint32_t row = l1_tok_base + t_off;
                    const uint64_t dst_u64 = l1_tok_buf_base +
                        static_cast<uint64_t>(row & -kStripe) * l1_tok_stride + row % kStripe * 16u;
                    const uint32_t lo = static_cast<uint32_t>(
                        __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(dst_u64))));
                    const uint32_t hi = static_cast<uint32_t>(
                        __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(dst_u64 >> 32))));
                    const uint64_t sbase =
                        (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
                    if constexpr (kStripe > 1) {
                        #pragma unroll
                        for (int i = 0; i < kChunksPerLane; ++i)
                            megamoe_gstore_vec4_saddr<0>(sbase, (i * kStepBytes + lane * 16) * kStripe, tmp[i]);
                    } else {
                        megamoe_gstore_token_unrolled<kChunksPerLane, kMidIdx, kStepBytes>(
                            sbase, lane_voff, tmp);
                    }
                };

                vec4i tmp0[kChunksPerLane], tmp1[kChunksPerLane];
                issue_load_fast(0, tmp0);
                wait_ring_gate();

                uint32_t t = 0;
                for (; t + 2 < chunk_len; t += 2) {
                    issue_load_fast(t + 1, tmp1);
                    asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "n"(kChunksPerLane) : "memory");
                    issue_store_fast(t, tmp0);

                    issue_load_fast(t + 2, tmp0);
                    asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "n"(kChunksPerLane) : "memory");
                    issue_store_fast(t + 1, tmp1);
                }
                if (t + 1 < chunk_len) {
                    issue_load_fast(t + 1, tmp1);
                    asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "n"(kChunksPerLane) : "memory");
                    issue_store_fast(t, tmp0);
                    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                    issue_store_fast(t + 1, tmp1);
                } else {
                    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                    issue_store_fast(t, tmp0);
                }

                // Parallel coalesced store of scales + token metadata for all <=8 tokens.
                if (lane < chunk_len) {
                    const uint64_t l1_sf_addr =
                        l1_sf_buf_base + static_cast<uint64_t>(l1_tok_base + lane) * l1_sf_stride;
                    asm volatile("global_store_dword %0, %1, off\n\t"
                                 :: "v"(l1_sf_addr), "v"(my_sf_val));
                    auto* meta = workspace.get_token_src_metadata_ptr(pool_tok_base + lane);
                    meta->rank_idx  = my_meta_r;
                    meta->token_idx = my_meta_t;
                    meta->topk_idx  = my_meta_k;
                }
                asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                // All 64 lanes have retired their section of the same wave's 5 KiB store.
                if constexpr (kReusePull) {
                    if (stable_row && lane < chunk_len && my_meta_r != rank_idx && !hit)
                        __hip_atomic_store(pull_cache()+key, l1_tok_base+lane+1,
                                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            } else {
                auto issue_load = [&](uint32_t t_off, vec4i (&tmp)[kChunksPerLane],
                                      float& sf_val, uint32_t& l1_tok_idx,
                                      uint32_t& pool_tok_idx, uint32_t& meta_r,
                                      uint32_t& meta_t, uint32_t& meta_k) __attribute__((always_inline)) {
                    const uint32_t token_idx_in_expert = chunk_tok_start + t_off;
                    uint32_t current_rank_in_expert_idx = 0;
                    uint32_t token_idx_in_rank = 0;
                    find_rank_and_off(token_idx_in_expert, current_rank_in_expert_idx, token_idx_in_rank);
                    const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                        current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
                    meta_r = current_rank_in_expert_idx;
                    meta_t = src_token_topk_idx / kNumTopk;
                    meta_k = src_token_topk_idx % kNumTopk;
                    pool_tok_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
                    l1_tok_idx = kUseRingBuffer
                        ? (ring_block_idx * BLOCK_M + chunk_start_in_block + t_off)
                        : pool_tok_idx;

                    const uint8_t* remote_token_ptr = static_cast<const uint8_t*>(
                        sym.map(slices.input_token_buffer.get_data_buffer(meta_t), meta_r));
                    const float* remote_sf_ptr = static_cast<const float*>(
                        sym.map(slices.input_sf_buffer.get_data_buffer<float>(meta_t), meta_r));
                    sf_val = (lane == 0) ? __builtin_nontemporal_load(remote_sf_ptr) : 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0; i < kChunksPerLane; ++i) {
                        const uint32_t idx = lane + i * kWarpSizeLocal;
                        const auto* src = reinterpret_cast<const vec4i*>(remote_token_ptr) + idx;
                        if (idx < kNumInt4)
                            tmp[i] = __builtin_nontemporal_load(src);
                    }
                };

                auto issue_store = [&](const vec4i (&tmp)[kChunksPerLane],
                                       float sf_val, uint32_t l1_tok_idx,
                                       uint32_t pool_tok_idx, uint32_t meta_r,
                                       uint32_t meta_t, uint32_t meta_k) __attribute__((always_inline)) {
                    uint8_t* local_l1_ptr = slices.l1_token_buffer.get_data_buffer<uint8_t>(l1_tok_idx);
                    #pragma unroll
                    for (uint32_t i = 0; i < kChunksPerLane; ++i) {
                        const uint32_t idx = lane + i * kWarpSizeLocal;
                        auto* dst = reinterpret_cast<vec4i*>(local_l1_ptr) + idx;
                        if (idx < kNumInt4)
                            __builtin_nontemporal_store(tmp[i], dst);
                    }
                    if (lane == 0) {
                        __builtin_nontemporal_store(
                            sf_val, slices.l1_sf_buffer.get_data_buffer<float>(l1_tok_idx));
                        auto* meta = workspace.get_token_src_metadata_ptr(pool_tok_idx);
                        meta->rank_idx = meta_r;
                        meta->token_idx = meta_t;
                        meta->topk_idx = meta_k;
                    }
                };

                vec4i tmp0[kChunksPerLane], tmp1[kChunksPerLane];
                float sf0 = 0.0f, sf1 = 0.0f;
                uint32_t l1_0 = 0, l1_1 = 0, pool_0 = 0, pool_1 = 0;
                uint32_t r0 = 0, r1 = 0, t0 = 0, t1 = 0, k0 = 0, k1 = 0;

                issue_load(0, tmp0, sf0, l1_0, pool_0, r0, t0, k0);
                wait_ring_gate();

                uint32_t t = 0;
                for (; t + 2 < chunk_len; t += 2) {
                    issue_load(t + 1, tmp1, sf1, l1_1, pool_1, r1, t1, k1);
                    issue_store(tmp0, sf0, l1_0, pool_0, r0, t0, k0);
                    issue_load(t + 2, tmp0, sf0, l1_0, pool_0, r0, t0, k0);
                    issue_store(tmp1, sf1, l1_1, pool_1, r1, t1, k1);
                }
                if (t + 1 < chunk_len) {
                    issue_load(t + 1, tmp1, sf1, l1_1, pool_1, r1, t1, k1);
                    issue_store(tmp0, sf0, l1_0, pool_0, r0, t0, k0);
                    issue_store(tmp1, sf1, l1_1, pool_1, r1, t1, k1);
                } else {
                    issue_store(tmp0, sf0, l1_0, pool_0, r0, t0, k0);
                }
            }

            if (lane == 0) {
                if constexpr (kUseRingBuffer) {
                    const bool is_last_chunk = (chunk_start_in_block + chunk_len == valid_m);
                    const uint32_t delta = chunk_len + (is_last_chunk ? (BLOCK_M - valid_m) : 0u);
                    __hip_atomic_fetch_add(
                        workspace.get_l1_full_count_ptr(ring_block_idx),
                        delta, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                } else {
                    __hip_atomic_fetch_add(
                        workspace.get_l1_arrival_count_ptr(pool_block_idx),
                        chunk_len, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }

        // __syncthreads();  // all dispatch warps done -- redundant, 635 syncs before L2 GEMM
        // Dispatch blocks fall through to L2 section
        if (is_dispatch_block) {
            DG_PROF_TS(5);  // dsp: t_pull_done
            DG_PHASE(6, 0);
#ifdef DG_MEGA_PROF
            if (prof != nullptr && thread_idx == 0)
                prof[sm_idx * kProfSlots + 11] = prof_pull_tokens;
#endif
        }
    }
    // =====================================================================
    // EPILOGUE BLOCKS: L1 GEMM
    // =====================================================================
    if (!is_dispatch_block) {
        if constexpr (kLLGemm) {
            DG_PROF_TS(1);  // epi: t_crossrole_done
            DG_PHASE(10, 0);
        }

        // Subset barrier state is only used by BM256 HT GEMM.
        if constexpr (!kLLGemm && BLOCK_M == 256) {
            if (thread_idx == 0) {
                smem_bar_count = 0;
                smem_bar_sense = 0;
            }
            __syncthreads();
        }

#ifdef DG_MEGA_PROF
        uint64_t prof_l1_wait = 0, prof_l1_gemm = 0;
        uint32_t prof_l1_tiles = 0;
#endif

        // L1 GEMM only (epilogue blocks). Dynamic work-stealing for HT.
        auto run_l1_tile = [&](uint32_t expert_idx,
                               uint32_t num_k_blocks,
                               uint32_t m_blk, uint32_t n_blk) {
            const uint32_t valid_m = scheduler.get_valid_m();
            const uint32_t pool_block_idx = broadcast_lane0(
                scheduler.get_current_pool_block_offset() + m_blk);
            const uint32_t m_idx = broadcast_lane0(pool_block_idx * BLOCK_M);
            const uint32_t stage_row = kFullRowScale
                ? (pool_block_idx % kFullRowStageBlocks) * BLOCK_M : 0u;

            // Ring-buffer mapping: the L1 staging read uses the physical slot
            // (ring_block_idx * BLOCK_M); L2 writes and metadata keep the full
            // pool index (m_idx / pool_block_idx).
            uint32_t ring_block_idx = pool_block_idx;
            uint32_t ring_gen = 0;
            uint32_t l1_m_idx = m_idx;
            if constexpr (kUseRingBuffer) {
                const uint32_t ring_blocks =
                    workspace.num_l1_pool_tokens / BLOCK_M;
                ring_block_idx = broadcast_lane0(pool_block_idx % ring_blocks);
                ring_gen = broadcast_lane0(pool_block_idx / ring_blocks);
                l1_m_idx = ring_block_idx * BLOCK_M;
            }

            // ============ L1 GEMM ============
#ifdef DG_MEGA_PROF
            const uint64_t prof_t0 = (prof != nullptr) ? DG_PROF_CLOCK() : 0;
#endif
            if (epilogue_warp_idx == 0 && lane == 0) {
                if constexpr (kUseRingBuffer) {
                    if (valid_m != 0) {
                        const uint32_t* full_ptr =
                            workspace.get_l1_full_count_ptr(ring_block_idx);
                        const uint32_t expected_full = (ring_gen + 1) * BLOCK_M;
#if DG_HANG_DIAG
                        const auto t0 = clock64();
                        bool printed = false;
#endif
                        while (__hip_atomic_load(
                                   full_ptr, __ATOMIC_ACQUIRE,
                                   __HIP_MEMORY_SCOPE_AGENT) < expected_full) {
#if DG_HANG_DIAG
                            if (!printed && clock64() - t0 > DG_HANG_TIMEOUT_CYCLES) {
                                DG_HANG_PRINTF("MegaMoE spin timeout [L1wait-ring]: full>=%u got=%u blk=%d rb=%u\n",
                                       expected_full, *full_ptr, (int)blockIdx.x, ring_block_idx);
                                DG_HANG_MARK(5, expected_full, *full_ptr, ring_block_idx);
                                printed = true;
                            }
#endif
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                } else {
                    volatile const uint32_t* vptr = workspace.get_l1_arrival_count_ptr(pool_block_idx);
                    const uint32_t expected = valid_m;
#if DG_HANG_DIAG
                    const auto t0 = clock64();
                    bool printed = false;
#endif
                    while (__hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                              __HIP_MEMORY_SCOPE_AGENT) != expected) {
#if DG_HANG_DIAG
                        if (!printed && clock64() - t0 > DG_HANG_TIMEOUT_CYCLES) {
                            DG_HANG_PRINTF("MegaMoE spin timeout [L1wait]: exp=%u got=%u blk=%d pb=%u\n",
                                   expected, *vptr, (int)blockIdx.x, pool_block_idx);
                            DG_HANG_MARK(5, expected, *vptr, pool_block_idx);
                            printed = true;
                        }
#endif
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
                if constexpr (kFullRowScale) {
                    if (pool_block_idx >= kFullRowStageBlocks) {
                        // All tickets for the preceding owner were issued before
                        // this owner's M group. The ready bit releases the old
                        // BF16 slot once those writes and reads have completed.
                        const auto* previous = workspace.get_l2_arrival_mask_ptr(
                            pool_block_idx - kFullRowStageBlocks);
                        while ((__hip_atomic_load(previous, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_AGENT) & kFullRowReady) == 0) {
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                }
            }
            __syncthreads();
            DG_PROF_ACC(prof_l1_wait);

            if constexpr (kS64HT) {
                prime_ht_a<kHidden>(
                    slices.l1_token_buffer.get_data_buffer(l1_m_idx), a_lds_ht, valid_m, warp_idx);
            }
            DG_PHASE(11, pool_block_idx);

            if (valid_m == 0) {
                if constexpr (kUseRingBuffer) {
                    if (epilogue_warp_idx == 0 && lane == 0) {
                        __hip_atomic_fetch_add(
                            workspace.get_l1_empty_count_ptr(ring_block_idx), 1u,
                            __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
                __syncthreads();
                return;
            }
#ifdef DG_MEGA_PROF
            const uint64_t prof_t1 = (prof != nullptr) ? DG_PROF_CLOCK() : 0;
#endif

            // L1 GEMM setup. The fused epilogue performs SwiGLU + group-wise
            // quant and writes l2_token/l2_sf directly -- no per-block L1
            // scratch buffer.
            const char* matrixA = reinterpret_cast<const char*>(
                slices.l1_token_buffer.get_data_buffer(l1_m_idx));
            const float* matrixA_scale = slices.l1_sf_buffer.get_data_buffer<float>(l1_m_idx);

            if constexpr (kLLGemm) {
                // LL channelwise GEMM.
                const auto matrixB = Weight::template make<L1_SHAPE_N, L1_SHAPE_K>(
                    l1_weights, expert_idx, epr);
                const float* matrixB_scale = l1_weights_scale + expert_idx * L1_SHAPE_N;

                // L1PS >= 8 encodes the warp-K variant (masked-GEMM style
                // warp_k=2 split); the inner pipeline depth is L1PS - 8.
                constexpr bool kL1WarpK = (kL1PipeStage >= 8);
                static_assert(!Weight::paired || !kL1WarpK, "Warp-K only accepts W6 weights");
                constexpr int kL1PipeEff = kL1WarpK ? (kL1PipeStage - 8) : kL1PipeStage;
                if (epilogue_warp_idx < kNumMathWarps) {
                    // Fused: GEMM epilogue does SwiGLU + group-wise quant (FP8/INT8)
                    // and writes l2_token/l2_sf directly from accumulators — no SMEM
                    // or global roundtrip. Contains exactly one s_barrier (mirrored
                    // below by non-math warps); the warp-K variant contains four.
                    if constexpr (kL1WarpK) {
                        gemm_channelwise_tile_silu_quant_wk<L1_SHAPE_N, L1_SHAPE_K,
                                               BLOCK_M, BLOCK_N, BLOCK_K,
                                               16, kNumMathWarps, kL1PipeEff, 2, kIsInt8>(
                            matrixA, matrixB.data + n_blk * BLOCK_N * 64, matrixA_scale, matrixB_scale + n_blk * BLOCK_N,
                            0, valid_m,
                            scheduler.get_num_tokens(expert_idx),
                            math_warp_offset,
                            slices.l2_token_buffer.get_data_buffer<uint8_t>(0),
                            slices.l2_sf_buffer.get_data_buffer<float>(0),
                            m_idx, n_blk,
                            kIntermediateHidden / kGroupQuantSize,
                            kIntermediateHidden,
                            smem_math_amax,
                            reinterpret_cast<float*>(smem_l2_out),
                            activation_clamp, fast_math);
                    } else {
                        gemm_channelwise_tile_silu_quant<L1_SHAPE_N, L1_SHAPE_K,
                                               BLOCK_M, BLOCK_N, BLOCK_K,
                                               16, kNumMathWarps, kL1PipeStage, kIsInt8, kAdjacentGateUp>(
                            matrixA, matrixB, matrixA_scale, matrixB_scale,
                            0, valid_m,
                            scheduler.get_num_tokens(expert_idx),
                            math_warp_offset,
                            slices.l2_token_buffer.get_data_buffer<uint8_t>(0),
                            slices.l2_sf_buffer.get_data_buffer<float>(0),
                            m_idx, n_blk,
                            kIntermediateHidden / kGroupQuantSize,
                            kIntermediateHidden,
                            smem_math_amax,
                            activation_clamp, fast_math,
                            reinterpret_cast<hip_bfloat16*>(
                                slices.l2_output_buffer.get_data_buffer(0)));
                    }
                } else {
                    // Mirror the fused GEMM's s_barrier; the warp-K variant has
                    // kL1WkBarriers total (2*(N_REPEAT/2) reduction + 1 amax).
                    asm volatile("s_barrier\n\t" ::: "memory");
                    if constexpr (kL1WarpK) {
                        constexpr int kL1WkBarriers =
                            BLOCK_N / ((kNumMathWarps / 2) * 16);
                        #pragma unroll
                        for (int b = 1; b < kL1WkBarriers; ++b) {
                            asm volatile("s_barrier\n\t" ::: "memory");
                        }
                    }
                }
            } else {
                // HT channelwise GEMM.
                const auto matrixB = Weight::template make<L1_SHAPE_N, L1_SHAPE_K>(
                    l1_weights, broadcast_lane0(expert_idx), epr);
                const float* matrixB_scale = l1_weights_scale +
                    broadcast_lane0(expert_idx * L1_SHAPE_N);

#if DG_MEGAMOE_DBUG
                if (epilogue_warp_idx == 0 && lane == 0 && sm_idx == kNumDispatchSMs) {
                    DG_DBUG_PRINTF("L1HT blk=%d exp=%u m_idx=%u n_blk=%u valid_m=%u A=%p B=%p M=%u\n",
                        (int)blockIdx.x, expert_idx, m_idx, n_blk, valid_m,
                        (void*)matrixA, (void*)matrixB.data,
                        scheduler.get_num_tokens(expert_idx));
                }
#endif

                // L1 tile role: the trailing block (only when 2*ih does not
                // divide by the L1 tile width) is kL1TailN wide and runs on 8
                // math warps, the other kNumMathWarps-8 warps mirror its
                // s_barriers.  Both variants carry the same barrier count
                // (kL1GemmStageBars + kEpiRounds + kAmaxOnALds, where
                // kAmaxOnALds is true for both via kAStagesHT == 4), so the
                // mirror loop below stays untouched.
                const bool l1_tail = kL1HasTail && (n_blk == kNumL1BlockNs - 1);
                // Mixed tiling runs the narrow 512-wide tiles with the standard
                // 8-warp GEMM; the remaining warps only mirror its barriers.
                const uint32_t l1_math_warps = kL1Mixed
                    ? ((n_blk < kNumWideL1Tiles) ? kNumMathWarps : 8u)
                    : (l1_tail ? kL1TailWarps : kNumMathWarps);
                if (epilogue_warp_idx < l1_math_warps) {
                    constexpr int kL1Groups = kL2Groups;
                    if constexpr (BLOCK_M == 256) {
                        // Dedicated BM256 path: 8 math warps, each covering
                        // all 256 rows x 32 cols (acc[16][2]).
                        gemm_ht_tile_bm256_bk64_silu_quant<L1_SHAPE_N, L1_SHAPE_K,
                                 BLOCK_N, BLOCK_K, kIsInt8>(
                            matrixA, matrixB.data, 0,
                            matrixA_scale, matrixB_scale,
                            0, n_blk, valid_m,
                            scheduler.get_num_tokens(expert_idx),
                            math_warp_offset,
                            slices.l2_token_buffer.get_data_buffer<uint8_t>(0),
                            slices.l2_sf_buffer.get_data_buffer<float>(0),
                            m_idx, kL1Groups, kIntermediateHidden,
                            smem_math_amax, a_lds_ht,
                            &smem_bar_count, &smem_bar_sense,
                            activation_clamp, fast_math);
                    } else {
                        // BK64 family: BM128 (and BM64-V2, 4 M-subtiles).
                        if constexpr (kL1Mixed) {
                            if (n_blk < kNumWideL1Tiles) {
                                // Wide 768-column tile on all 12 math warps;
                                // tile_n = n_blk gives columns n_blk*768.
                                gemm_ht_tile_bm128_bk64_silu_quant<L1_SHAPE_N, L1_SHAPE_K,
                                         BLOCK_M, kL1BlockN, BLOCK_K,
                                         kNumMathWarps, kIsInt8, true, kAStagesHT, kHTGroupSize,
                                         false, kRegOptTileKernel, false, kAdjacentGateUp>(
                                    matrixA, matrixB, 0,
                                    matrixA_scale, matrixB_scale,
                                    0, n_blk, valid_m,
                                    scheduler.get_num_tokens(expert_idx),
                                    math_warp_offset,
                                    slices.l2_token_buffer.get_data_buffer<uint8_t>(0),
                                    slices.l2_sf_buffer.get_data_buffer<float>(0),
                                    m_idx, kL1Groups, kIntermediateHidden,
                                    smem_math_amax, a_lds_ht,
                                    &smem_bar_count, &smem_bar_sense,
                                    activation_clamp, fast_math);
                            } else {
                                // Narrow 512-column tile on 8 math warps.  The
                                // wide prefix is exactly kNarrowL1TileBase
                                // narrow tiles, so this tile_n lands on the
                                // trailing columns without an absolute offset.
                                gemm_ht_tile_bm128_bk64_silu_quant<L1_SHAPE_N, L1_SHAPE_K,
                                         BLOCK_M, kNarrowL1BlockN, BLOCK_K,
                                         8, kIsInt8, true, kAStagesHT, kHTGroupSize,
                                         true, kRegOptTileKernel, false, kAdjacentGateUp>(
                                    matrixA, matrixB, 0,
                                    matrixA_scale, matrixB_scale,
                                    0, n_blk, valid_m,
                                    scheduler.get_num_tokens(expert_idx),
                                    math_warp_offset,
                                    slices.l2_token_buffer.get_data_buffer<uint8_t>(0),
                                    slices.l2_sf_buffer.get_data_buffer<float>(0),
                                    m_idx, kL1Groups, kIntermediateHidden,
                                    smem_math_amax, a_lds_ht,
                                    &smem_bar_count, &smem_bar_sense,
                                    activation_clamp, fast_math,
                                    static_cast<int32_t>(kNumWideL1Tiles * kL1BlockN +
                                        (n_blk - kNumWideL1Tiles) * kNarrowL1BlockN));
                            }
                        } else if constexpr (kHy4W12) {
                            // The tail uses eight math waves and the original K64
                            // pipeline. Only the full-width 12-wave tile can pair
                            // K loads without changing the mirror barrier count.
                            auto compute = [&](auto rows_tag, auto min_rows_tag) {
                                constexpr int rows = decltype(rows_tag)::value;
                                auto tile = [&](auto tail_tag) {
                                    constexpr bool tail = decltype(tail_tag)::value;
                                    gemm_ht_tile_bm128_bk64_silu_quant<L1_SHAPE_N, L1_SHAPE_K,
                                             rows, tail ? kL1TailN : kL1BlockN, BLOCK_K,
                                             tail ? kL1TailWarps : kNumMathWarps,
                                             kIsInt8, true, kAStagesHT, kHTGroupSize,
                                             false, kRegOptTileKernel, !tail && kL1PairA128 && rows >= 64,
                                             kAdjacentGateUp, false, decltype(min_rows_tag)::value>(
                                        matrixA, matrixB, 0,
                                        matrixA_scale, matrixB_scale,
                                        0, tail ? kL1TailTileN : n_blk, valid_m,
                                        scheduler.get_num_tokens(expert_idx),
                                        math_warp_offset,
                                        slices.l2_token_buffer.get_data_buffer<uint8_t>(0),
                                        slices.l2_sf_buffer.get_data_buffer<float>(0),
                                        m_idx, kL1Groups, kIntermediateHidden,
                                        smem_math_amax, a_lds_ht,
                                        &smem_bar_count, &smem_bar_sense,
                                        activation_clamp, fast_math);
                                };
                                if (l1_tail) tile(std::true_type{});
                                else tile(std::false_type{});
                            };
                            // Specialize the common small remainder. More M variants
                            // raise VGPR pressure in the shared kernel.
                            if (valid_m <= 32)
                                compute(std::integral_constant<int, 32>{}, std::integral_constant<int, 0>{});
                            else
                                compute(std::integral_constant<int, BLOCK_M>{}, std::integral_constant<int, 33>{});
                        } else if constexpr (kL1HasTail) {
                            if (l1_tail) {
                                // Trailing kL1TailN-wide block on kL1TailWarps
                                // maths warps.  kL1TailTileN keeps both the B
                                // column offset (tile_n * kL1TailN) and the
                                // epilogue's out_base on the trailing columns.
                                gemm_ht_tile_bm128_bk64_silu_quant<L1_SHAPE_N, L1_SHAPE_K,
                                         BLOCK_M, kL1TailN, BLOCK_K,
                                         (kL1TailAllWarps
                                              ? static_cast<int>(kNumMathWarps)
                                              : 8),
                                         kIsInt8, true, kAStagesHT, kHTGroupSize,
                                         false, kRegOptTileKernel, false, kAdjacentGateUp>(
                                    matrixA, matrixB, 0,
                                    matrixA_scale, matrixB_scale,
                                    0, kL1TailTileN, valid_m,
                                    scheduler.get_num_tokens(expert_idx),
                                    math_warp_offset,
                                    slices.l2_token_buffer.get_data_buffer<uint8_t>(0),
                                    slices.l2_sf_buffer.get_data_buffer<float>(0),
                                    m_idx, kL1Groups, kIntermediateHidden,
                                    smem_math_amax, a_lds_ht,
                                    &smem_bar_count, &smem_bar_sense,
                                    activation_clamp, fast_math);
                            } else {
                                gemm_ht_tile_bm128_bk64_silu_quant<L1_SHAPE_N, L1_SHAPE_K,
                                         BLOCK_M, kL1BlockN, BLOCK_K,
                                         kNumMathWarps, kIsInt8, true, kAStagesHT, kHTGroupSize,
                                         false, kRegOptTileKernel, false, kAdjacentGateUp>(
                                    matrixA, matrixB, 0,
                                    matrixA_scale, matrixB_scale,
                                    0, n_blk, valid_m,
                                    scheduler.get_num_tokens(expert_idx),
                                    math_warp_offset,
                                    slices.l2_token_buffer.get_data_buffer<uint8_t>(0),
                                    slices.l2_sf_buffer.get_data_buffer<float>(0),
                                    m_idx, kL1Groups, kIntermediateHidden,
                                    smem_math_amax, a_lds_ht,
                                    &smem_bar_count, &smem_bar_sense,
                                    activation_clamp, fast_math);
                            }
                        } else {
                            auto compute = [&](auto rows_tag, auto min_rows_tag) {
                                constexpr bool kStageBF16 = kFullRowScale;
                                gemm_ht_tile_bm128_bk64_silu_quant<L1_SHAPE_N, L1_SHAPE_K,
                                         decltype(rows_tag)::value, kL1BlockN, BLOCK_K,
                                         kNumMathWarps, kIsInt8, true, kAStagesHT, kHTGroupSize,
                                         false, kRegOptTileKernel,
                                         kL1PairA128 && (decltype(rows_tag)::value == 128 ||
                                             (kStageBF16 && (kS64HT || decltype(rows_tag)::value >= 64))),
                                         kAdjacentGateUp, false,
                                         decltype(min_rows_tag)::value,
                                         kStageBF16, kStaticFastMath, kS64HT>(
                                    matrixA, matrixB, 0,
                                    matrixA_scale, matrixB_scale,
                                    0, n_blk, valid_m,
                                    kS64HT ? valid_m : scheduler.get_num_tokens(expert_idx),
                                    math_warp_offset,
                                    kStageBF16
                                        ? slices.l2_output_buffer.get_data_buffer<uint8_t>(0)
                                        : slices.l2_token_buffer.get_data_buffer<uint8_t>(0),
                                    slices.l2_sf_buffer.get_data_buffer<float>(0),
                                    kStageBF16 ? stage_row : m_idx, kL1Groups, kIntermediateHidden,
                                    smem_math_amax, a_lds_ht,
                                    &smem_bar_count, &smem_bar_sense,
                                    activation_clamp, fast_math);
                            };
                            // Select the full-width FP8 row tiles before the
                            // generic BM128/BK64 fallback.
                            if constexpr (kL1ShortRows) {
                                if (valid_m <= 32)
                                    compute(std::integral_constant<int, 32>{}, std::integral_constant<int, 0>{});
                                else if constexpr (BLOCK_M == 64)
                                    compute(std::integral_constant<int, 64>{}, std::integral_constant<int, 33>{});
                                else {
                                    if (kS64HT && valid_m <= 48)
                                        compute(std::integral_constant<int, 48>{}, std::integral_constant<int, 33>{});
                                    else if (valid_m <= 64)
                                        compute(std::integral_constant<int, 64>{}, std::integral_constant<int, kS64HT ? 49 : 33>{});
                                    else if (kS64HT && valid_m <= 80)
                                        compute(std::integral_constant<int, 80>{}, std::integral_constant<int, 65>{});
                                    else if (valid_m <= 96)
                                        compute(std::integral_constant<int, 96>{}, std::integral_constant<int, kS64HT ? 81 : 65>{});
                                    else if (valid_m <= 112)
                                        compute(std::integral_constant<int, 112>{}, std::integral_constant<int, 97>{});
                                    else
                                        compute(std::integral_constant<int, 128>{}, std::integral_constant<int, 113>{});
                                }
                            } else if constexpr (BLOCK_M == 128 && BLOCK_K == 64) {
                                if (valid_m <= 64)
                                    compute(std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
                                else
                                    compute(std::integral_constant<int, BLOCK_M>{}, std::integral_constant<int, 0>{});
                            } else {
                                compute(std::integral_constant<int, BLOCK_M>{}, std::integral_constant<int, 0>{});
                            }
                        }
                    }
#ifdef DG_MEGA_W12P_DBG
                    // Compare the L1 intermediate between the baseline and
                    // W12-P runs: first 8 fp8 bytes + this tile's group scale.
                    if (sm_idx == 0 && m_idx == 0 &&
                        epilogue_warp_idx == 0 && lane == 0) {
                        const uint8_t* lt =
                            slices.l2_token_buffer.get_data_buffer<uint8_t>(0);
                        const float* sfb =
                            slices.l2_sf_buffer.get_data_buffer<float>(0);
                        const int c0 = n_blk * (kL1BlockN / 2);
                        printf("[W12PDBG] exp=%u n_blk=%u nb=%u g=%u valid_m=%u "
                               "col%u..%u=%d,%d,%d,%d,%d,%d,%d,%d sf=%.7g | "
                               "sfrow=%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g\n",
                               expert_idx, n_blk, kNumL1BlockNs, kL2Groups,
                               valid_m, c0, c0 + 7,
                               (int)lt[c0 + 0], (int)lt[c0 + 1],
                               (int)lt[c0 + 2], (int)lt[c0 + 3],
                               (int)lt[c0 + 4], (int)lt[c0 + 5],
                               (int)lt[c0 + 6], (int)lt[c0 + 7],
                               sfb[n_blk],
                               sfb[0], sfb[1], sfb[2], sfb[3], sfb[4],
                               sfb[5], sfb[6], sfb[7], sfb[8]);
                    }
#endif
                } else {
                    // The GEMM uses the all-wave hardware s_barrier; non-math
                    // warps must execute the same number of barrier calls.
                    // K / BLOCK_K barriers per call (one per half-iteration,
                    // epilogue drains included).  The fused variant adds one
                    // more (row-amax reduction).
                    constexpr int kL1GemmStageBars = L1_SHAPE_K / BLOCK_K;
                    constexpr int kMirrorTileFrags = kL1Mixed
                        ? (kNarrowL1BlockN / (8 * 16))
                        : (kL1HasTail ? (kL1TailN / (8 * 16))
                                      : (kL1BlockN / (kNumMathWarps * 16)));
                    constexpr bool kMirrorHalfWave = ((kMirrorTileFrags % 2) == 0);
                    constexpr int kEpiRounds = (BLOCK_M / 16 <= 4) ? 1
                        : (kMirrorHalfWave
                              ? ((kRegOptTileKernel && (kRegOptMask & 2)) ? 2 : 1)
                              : ((kRegOptTileKernel && (kRegOptMask & 2)) ? 4 : 2));
                    constexpr int kL1BarriersPerCall = kL1GemmStageBars + kEpiRounds;
                    for (int i = 0; i < kL1BarriersPerCall; ++i)
                        asm volatile("s_barrier\n\t" ::: "memory");
                }
            }  // kLLGemm L1 family

            // Signal L1 arrival (store-release, agent scope).
            // s_barrier only synchronizes wave arrival -- it does NOT drain
            // outstanding VMEM -- so the per-thread fence (each warp flushes
            // its own l2_token/l2_sf stores) must come BEFORE the barrier,
            // otherwise the L2 consumer on another SM can pass the mask wait
            // while the last tiles' stores are still in flight and read a
            // half-written intermediate (observed as a scale-group-0-only
            // result: deterministic at 4096/8192, invisible when debug prints
            // slowed the producer down).
            if constexpr (kS64HT)
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            else
                __threadfence();
            __syncthreads();
#ifdef DG_MEGA_PROF
            if (prof != nullptr && thread_idx == 0) {
                prof_l1_gemm += DG_PROF_CLOCK() - prof_t1;
                ++prof_l1_tiles;
            }
#endif
            if (epilogue_warp_idx == 0 && lane == 0) {
                auto* arrivals = workspace.get_l2_arrival_mask_ptr(pool_block_idx);
                if constexpr (kFullRowScale) {
                    constexpr uint64_t kTileMask = kNumL1BlockNs >= 64
                        ? ~0ull : ((1ull << kNumL1BlockNs) - 1ull);
                    static_assert(!kFullRowScale || kNumL1BlockNs < 63);
                    const uint64_t tile_bit = 1ull << n_blk;
                    const uint64_t previous = __hip_atomic_fetch_or(
                        arrivals, tile_bit, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    // Track last N-tile completion separately from smem_tile_id.
                    smem_is_last_l1_tile = ((previous | tile_bit) == kTileMask);
                } else {
                    __hip_atomic_fetch_or(arrivals, 1ull << n_blk,
                                          __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
                if constexpr (kUseRingBuffer) {
                    // The final generation has no producer waiting for this slot.
                    if (!kS64HT || pool_block_idx < first_stable_l1_block) {
                        __hip_atomic_fetch_add(
                            workspace.get_l1_empty_count_ptr(ring_block_idx), 1u,
                            __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
            if constexpr (kFullRowScale) {
                constexpr uint32_t kQuantLanes = 32;
                static_assert(kNumThreads % kQuantLanes == 0);
                __syncthreads();
                if (smem_is_last_l1_tile != 0) {
                    if constexpr (kCacheReturnAddress) {
                        for (uint32_t row = thread_idx; row < valid_m; row += kNumThreads) {
                            const auto& meta = *workspace.get_token_src_metadata_ptr(m_idx + row);
                            void* dst = combine_slot<kMmacReturnOrder>(
                                slices.combine_token_buffer, meta.token_idx, meta.topk_idx);
                            *get_cached_return_address(m_idx + row) =
                                return_row_base(sym_map_dst(dst, meta.rank_idx));
                        }
                    }
                    decode_pair32::quantize_decode_l1_rows<
                        kIntermediateHidden, kNumThreads / kQuantLanes, 3, kFullRowSfStride,
                        kQuantLanes, false, kStaticFastMath && !Weight::paired, kS64HT>(
                        slices.l2_output_buffer.get_data_buffer<uint16_t>(0) +
                            static_cast<uint64_t>(stage_row) * kIntermediateHidden,
                        slices.l2_token_buffer.get_data_buffer<uint8_t>(m_idx),
                        slices.l2_sf_buffer.get_data_buffer<float>(0) +
                            static_cast<uint64_t>(m_idx) * kFullRowSfStride, valid_m);
                    if constexpr (kS64HT) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                    else __threadfence();
                    __syncthreads();
                    if (thread_idx == 0) {
                        __hip_atomic_fetch_or(workspace.get_l2_arrival_mask_ptr(pool_block_idx),
                                              kFullRowReady, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
                if constexpr (!kS64HT) __syncthreads();
            }
        };
        if constexpr (kLLGemm) {
            scheduler.for_each_l1_block(run_l1_tile);
        } else if constexpr (kS64HT || kHy4W12) {
            // HY4 fits in a single page of the same expert prefix scheduler.
            scheduler.template for_each_l1_block_s64<kFullRowStageBlocks>(
                workspace.get_l1_tile_cursor_ptr(), &smem_tile_id, run_l1_tile, true);
        } else {
            scheduler.for_each_l1_block_dynamic(
                workspace.get_l1_tile_cursor_ptr(), &smem_tile_id, run_l1_tile, true);
        }
        __syncthreads();  // L1 done for this epilogue block
        if constexpr (kS64HT) {
            // Exactly one release per epilogue block, including those with
            // no L1 work. Each RMW joins its predecessor's publication.
            if (thread_idx == 0)
                __hip_atomic_fetch_add(workspace.get_l2_quant_done_ptr(0), 1,
                                       __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        DG_PROF_TS(2);  // epi: t_l1_done
        DG_PHASE(12, 0);
#ifdef DG_MEGA_PROF
        if (prof != nullptr && thread_idx == 0) {
            prof[sm_idx * kProfSlots + 3] = prof_l1_wait;
            prof[sm_idx * kProfSlots + 4] = prof_l1_gemm;
            prof[sm_idx * kProfSlots + 5] = prof_l1_tiles;
        }
#endif
    }

    // =====================================================================
    // ALL BLOCKS: L2 GEMM (epilogue + dispatch blocks)
    // Epilogue blocks finished L1, dispatch blocks finished dispatch.
    // Both participate in L2 using kNumSMs stride.
    // =====================================================================
    {
        // Both dispatch and epilogue blocks already fetched recv counts into
        // `scheduler` (dispatch at L809, epilogue via for_each_l1_block) —
        // copy its per-lane register cache directly (zero memory traffic).
        l2_scheduler.copy_expert_counts_from(scheduler);

        // Subset barrier state is only used by BM256 HT GEMM.
        if constexpr (!kLLGemm && BLOCK_M == 256) {
            if (thread_idx == 0) {
                smem_bar_count = 0;
                smem_bar_sense = 0;
            }
            __syncthreads();
        }

#ifdef DG_MEGA_PROF
        uint64_t prof_l2_wait = 0, prof_l2_gemm = 0, prof_l2_fill = 0, prof_scatter = 0;
        uint32_t prof_l2_tiles = 0;
#endif

        // Scatter rows of one [BLOCK_M x BLOCK_N] tile slice from the
        // l2_output scratch to the remote combine buffer.  All epilogue warps
        // drive the loop after the GEMM (sequential, as before).
        // The chunk grid is flat ((row, chunk) pairs handed out lane-major) so
        // any tile width works: 32 lanes/row for BN256, 64 for BN512, 96 for
        // BN768.  dst_col_base is the tile's ABSOLUTE column in the output
        // row, which keeps the destination index correct when the last tile is
        // shifted back to overlap its predecessor.
        // Tall M tiles write compact scratch so their BF16 staging fits
        // even though the workspace reserves only 128 full-width rows.
        constexpr bool kCompactL2Output = BLOCK_M == 256 ||
            (kStagedReturn && BLOCK_M > kHTL2ScratchBlockM && !kUseL2W12X);
        constexpr uint32_t kL2ScatterSrcStride = kCompactL2Output ? BLOCK_N : L2_SHAPE_N;
        static_assert(!kStagedReturn || kLLGemm ||
                      BLOCK_M * kL2ScatterSrcStride <= kHTL2ScratchBlockM * L2_SHAPE_N);
        auto l2_scatter_rows = [&](auto chunks_per_row_tag,
                                   const hip_bfloat16* scratch,
                                   const uint32_t m_base,
                                   const uint32_t vm,
                                   const uint32_t src_row_stride,
                                   const uint32_t src_col_off,
                                   const uint32_t dst_col_base,
                                   const uint32_t warp_first,
                                   const uint32_t warp_step) {
            constexpr uint32_t kColsPerLaneI4 = 8;  // 8 bf16 = 16 bytes = int4
            // Compile-time chunk count so the row/column split stays shifts:
            // 64 chunks/row = 512 columns (1 KB per warp, one destination),
            // 32 = 256 columns (512 B per row, two rows per warp).
            constexpr uint32_t kChunksPerRow = decltype(chunks_per_row_tag)::value;
            static_assert(kChunksPerRow * kColsPerLaneI4 <= BLOCK_N,
                          "int4 scatter segment must fit inside the tile row");
            const uint32_t num_chunks = vm * kChunksPerRow;
            for (uint32_t i = warp_first * kWarpSizeLocal + lane;
                 i < num_chunks;
                 i += warp_step * kWarpSizeLocal) {
                const uint32_t my_row = i / kChunksPerRow;
                const uint32_t my_col_lane = i % kChunksPerRow;
                {
                    using vec4i = __attribute__((__vector_size__(16))) int32_t;
                    const auto* gmem_ptr = reinterpret_cast<const vec4i*>(
                        scratch + my_row * src_row_stride + src_col_off
                        + my_col_lane * kColsPerLaneI4);
                    vec4i packed = *gmem_ptr;

                    auto* dst = reinterpret_cast<vec4i*>(smem_dst_row_ptr[my_row]);
                    dst[dst_col_base / kColsPerLaneI4 + my_col_lane] = packed;

#if DG_MEGAMOE_DBUG
                    const auto& meta = *workspace.get_token_src_metadata_ptr(m_base + my_row);
                    const uint32_t dst_token_idx = meta.token_idx;
                    const uint32_t dst_topk_idx = meta.topk_idx;
                    if (my_col_lane == 0 && dst_token_idx < 128u && dst_topk_idx < kNumTopk) {
                        atomicAdd(&smem_scatter_counts[dst_token_idx * kNumTopk + dst_topk_idx], 1u);
                        atomicAdd(&g_scatter_total[dst_token_idx * kNumTopk + dst_topk_idx], 1u);
                        if (packed[0] == 0 && packed[1] == 0 && packed[2] == 0 && packed[3] == 0) {
                            atomicAdd(&smem_scatter_zeros[dst_token_idx * kNumTopk + dst_topk_idx], 1u);
                            atomicAdd(&g_scatter_zero_total[dst_token_idx * kNumTopk + dst_topk_idx], 1u);
                        }
                    }
#endif
                }
            }
        };

        // L2 GEMM: SiLU+quant + L2 GEMM + scatter (dynamic work-stealing for HT)
        bool l1_published = false;
        auto run_l2_tile = [&](uint32_t expert_idx,
                               uint32_t num_k_blocks,
                               uint32_t m_blk, uint32_t n_blk) {
            const uint32_t valid_m = l2_scheduler.get_valid_m();
            const uint32_t pool_block_idx = broadcast_lane0(
                l2_scheduler.get_current_pool_block_offset() + m_blk);
            const uint32_t m_idx = broadcast_lane0(pool_block_idx * BLOCK_M);
            // Absolute column base of this L2 tile.  When BLOCK_N does not
            // divide L2_SHAPE_N the last tile is shifted back to
            // L2_SHAPE_N - BLOCK_N and overlaps its predecessor (identical
            // inputs -> identical outputs, so the duplicate writes in the
            // overlap are benign).
            // Absolute column base of this L2 tile.
            //   L2-W12X: wide tiles at n_blk*768, the single tail tile at
            //            6*768 = 4608 with width 512 (exact coverage).
            //   otherwise: ceil'd tiles with the last one shifted back to
            //            L2_SHAPE_N - BLOCK_N (overlaps its predecessor;
            //            identical inputs -> identical duplicate bytes).
            [[maybe_unused]] const uint32_t n_col_base = kUseL2W12X
                ? ((n_blk < kNumL2WideTiles) ? (n_blk * kL2WideN)
                                             : (kNumL2WideTiles * kL2WideN))
                : ((kL2TailOverlap != 0 &&
                    n_blk * BLOCK_N > L2_SHAPE_N - BLOCK_N)
                       ? (L2_SHAPE_N - BLOCK_N)
                       : n_blk * BLOCK_N);
            const bool l2_wide_tile = kUseL2W12X && (n_blk < kNumL2WideTiles);

            // ============ L2 GEMM ============
            // l2_token/l2_sf were written by the fused L1 epilogues; blocks
            // only wait for the pool's L1 arrival mask.
#ifdef DG_MEGA_PROF
            const uint64_t prof_t0 = (prof != nullptr) ? DG_PROF_CLOCK() : 0;
#endif
            if (!kS64HT || !l1_published) {
                if constexpr (kS64HT) {
                    if (thread_idx == 64u) {
                        smem_is_last_l1_tile = static_cast<uint32_t>(
                            __hip_atomic_load(workspace.get_l2_quant_done_ptr(0), __ATOMIC_ACQUIRE,
                                              __HIP_MEMORY_SCOPE_AGENT)) == kNumEpilogueSMs;
                    }
                    if (epilogue_warp_idx == 0 && lane == 0) {
                        volatile const uint64_t* vptr = workspace.get_l2_arrival_mask_ptr(pool_block_idx);
                        constexpr uint64_t tile_mask = (kNumL1BlockNs >= 64) ?
                            ~0ull : ((1ull << kNumL1BlockNs) - 1ull);
                        const uint64_t expected = tile_mask |
                            (kFullRowScale ? kFullRowReady : 0ull);
#if DG_HANG_DIAG
                        const auto t0 = clock64();
                        bool printed = false;
#endif
                        while (__hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                                  __HIP_MEMORY_SCOPE_AGENT) != expected) {
#if DG_HANG_DIAG
                            if (!printed && clock64() - t0 > DG_HANG_TIMEOUT_CYCLES) {
                                DG_HANG_PRINTF("MegaMoE spin timeout [L2wait]: exp=%llu got=%llu blk=%d pb=%u\n",
                                       (unsigned long long)expected, (unsigned long long)*vptr,
                                       (int)blockIdx.x, pool_block_idx);
                                DG_HANG_MARK(6, (uint32_t)expected, (uint32_t)*vptr, pool_block_idx);
                                printed = true;
                            }
#endif
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                } else {
                    if (epilogue_warp_idx == 0 && lane == 0) {
                        volatile const uint64_t* vptr = workspace.get_l2_arrival_mask_ptr(pool_block_idx);
                        constexpr uint64_t tile_mask = (kNumL1BlockNs >= 64) ?
                            ~0ull : ((1ull << kNumL1BlockNs) - 1ull);
                        const uint64_t expected = tile_mask |
                            (kFullRowScale ? kFullRowReady : 0ull);
#if DG_HANG_DIAG
                        const auto t0 = clock64();
                        bool printed = false;
#endif
                        while (__hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                                  __HIP_MEMORY_SCOPE_AGENT) != expected) {
#if DG_HANG_DIAG
                            if (!printed && clock64() - t0 > DG_HANG_TIMEOUT_CYCLES) {
                                DG_HANG_PRINTF("MegaMoE spin timeout [L2wait]: exp=%llu got=%llu blk=%d pb=%u\n",
                                       (unsigned long long)expected, (unsigned long long)*vptr,
                                       (int)blockIdx.x, pool_block_idx);
                                DG_HANG_MARK(6, (uint32_t)expected, (uint32_t)*vptr, pool_block_idx);
                                printed = true;
                            }
#endif
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                }
                if constexpr (kS64HT) {
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                } else {
                    __syncthreads();
                }
                if constexpr (kS64HT)
                    l1_published = broadcast_lane0(smem_is_last_l1_tile) != 0;
            }
            DG_PROF_ACC(prof_l2_wait);

            if constexpr (kS64HT) {
                if (l2_wide_tile)
                    prime_ht_a<kIntermediateHidden>(
                        slices.l2_token_buffer.get_data_buffer(m_idx), a_lds_ht, valid_m, warp_idx);
            }
            DG_PHASE(20, pool_block_idx);

            if (valid_m == 0) {
                __syncthreads();
                return;
            }
#ifdef DG_MEGA_PROF
            const uint64_t prof_t1 = (prof != nullptr) ? DG_PROF_CLOCK() : 0;
#endif

            // Pre-fill this tile's [BLOCK_M, kL2Groups] boundary-ratio
            // table into SMEM: r_g = s_{g-1}/s_g for g >= 1, with slot 0
            // holding s_last = s_{G-1} for the epilogue.  The groupwise L2
            // GEMM then needs one LDS read per row per boundary -- no frcp,
            // no persistent scale registers, no GMEM loads.  Invalid rows
            // are padded with 1.0f so ratios are 1.
            // HT scale table overlays smem_silu_result (dead under LL).
            float* const smem_l2_scale =
                reinterpret_cast<float*>(&smem_silu_result[0]);
            if constexpr (kLLGemm) {
                // LL layout: dedicated table with stride kL2Groups+1 to
                // spread LDS banks.
                const float* matrixA_scale_ll =
                    slices.l2_sf_buffer.get_data_buffer<float>(m_idx);
                constexpr uint32_t kL2ScaleStride = kL2Groups + 1;
                for (uint32_t i = thread_idx; i < BLOCK_M * kL2Groups;
                     i += kNumThreads) {
                    const uint32_t row = i / kL2Groups;
                    const uint32_t g = i % kL2Groups;
                    float v = 1.0f;
                    if (row < valid_m) {
                        const float s_g = matrixA_scale_ll[row * kL2Groups + g];
                        v = (g == 0)
                            ? matrixA_scale_ll[row * kL2Groups + (kL2Groups - 1)]
                            : matrixA_scale_ll[row * kL2Groups + g - 1]
                                * __frcp_rn(s_g);
                    }
                    smem_l2_scale_table[row * kL2ScaleStride + g] = v;
                }
                if constexpr (kStagedReturn) {
                    if (combine_return != HTCombineReturn::Bf16) {
                        for (uint32_t r = thread_idx; r < valid_m; r += kNumThreads) {
                            const auto& meta = *workspace.get_token_src_metadata_ptr(m_idx + r);
                            void* dst = output_slot(meta.token_idx, meta.topk_idx);
                            smem_dst_row_ptr[r] = reinterpret_cast<uint8_t*>(
                                return_row_base(sym_map_dst(dst, meta.rank_idx)));
                        }
                    }
                }
                __syncthreads();
            } else if constexpr (BLOCK_M < 256) {
                // HT layout: [BLOCK_M x (kL2Groups + 1)] padded table reusing
                // smem_silu_result storage (+1 stride avoids LDS bank conflicts).
                constexpr uint32_t kL2ScaleStrideHT = kL2Groups + 1;
                if constexpr (kS64HT && kCacheReturnAddress) {
                    using vec4u = uint32_t __attribute__((vector_size(16)));
                    const float* scales = slices.l2_sf_buffer.get_data_buffer<float>(0) +
                                          static_cast<uint64_t>(m_idx) * kFullRowSfStride;
                    for (uint32_t row = thread_idx; row < valid_m; row += kNumThreads) {
                        vec4u packed;
                        const uint64_t saddr = reinterpret_cast<uint64_t>(scales + row * kFullRowSfStride);
                        asm volatile("global_load_dwordx4 %0, %1, off\n\t"
                                     : "=v"(packed) : "v"(saddr));
                        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                        asm volatile("" : "+v"(packed));
                        // Normalize once for all row counts. The S64 packed writer
                        // uses this row scale directly for the per-group peak.
                        smem_l2_scale[row] =
                            __uint_as_float(packed[0]) * (1.0f / 127.0f);
                        const uint64_t dst_addr = (static_cast<uint64_t>(packed[3]) << 32) | packed[2];
                        smem_dst_row_ptr[row] = reinterpret_cast<uint8_t*>(dst_addr);
                    }
                } else {
                    if constexpr (kFullRowScale) {
                        const float* scales = slices.l2_sf_buffer.get_data_buffer<float>(0) +
                                              static_cast<uint64_t>(m_idx) * kFullRowSfStride;
                        for (uint32_t row = thread_idx; row < valid_m; row += kNumThreads)
                            smem_l2_scale[row * kL2ScaleStrideHT] = scales[row * kFullRowSfStride];
                    } else {
                        const float* sf_row_base =
                            slices.l2_sf_buffer.get_data_buffer<float>(0) +
                            static_cast<int64_t>(m_idx) * kL2Groups;
                        for (uint32_t i = thread_idx; i < BLOCK_M * kL2Groups;
                             i += kNumThreads) {
                            const uint32_t row = i / kL2Groups;
                            const uint32_t g = i % kL2Groups;
                            float v = 1.0f;
                            if (row < valid_m) {
                                const float* srow = sf_row_base + row * kL2Groups;
                                v = (g == 0) ? srow[kL2Groups - 1]
                                             : srow[g - 1] * __frcp_rn(srow[g]);
                            }
                            smem_l2_scale[row * kL2ScaleStrideHT + g] = v;
                        }
                    }
                    // Pre-cache destination row pointers for l2_scatter_rows before
                    // the existing barrier (zero extra barriers).
                    for (uint32_t r = thread_idx; r < valid_m; r += kNumThreads) {
                        if constexpr (kCacheReturnAddress) {
                            smem_dst_row_ptr[r] = reinterpret_cast<uint8_t*>(*get_cached_return_address(m_idx + r));
                        } else {
                            const auto& meta = *workspace.get_token_src_metadata_ptr(m_idx + r);
                            void* dst_ptr = output_slot(meta.token_idx, meta.topk_idx);
                            smem_dst_row_ptr[r] = reinterpret_cast<uint8_t*>(return_row_base(sym_map_dst(dst_ptr, meta.rank_idx)));
                        }
                    }
                }
                if constexpr (!kS64HT) __syncthreads();
#ifdef DG_MEGA_W12P_DBG
                if (n_blk == 0 && thread_idx == 0 && sm_idx == 0 && m_idx == 0) {
                    printf("[W12PL2] exp=%u g=%u vm=%u "
                           "r=%.7g,%.7g,%.7g,%.7g,%.7g,%.7g "
                           "raw=%.7g,%.7g,%.7g,%.7g,%.7g,%.7g\n",
                           expert_idx, kL2Groups, valid_m,
                           smem_l2_scale[0], smem_l2_scale[1], smem_l2_scale[2],
                           smem_l2_scale[3], smem_l2_scale[4], smem_l2_scale[5],
                           sf_src[0], sf_src[1], sf_src[2],
                           sf_src[3], sf_src[4], sf_src[5]);
                }
#endif
            }
#ifdef DG_MEGA_PROF
            if (prof != nullptr && thread_idx == 0)
                prof_l2_fill += DG_PROF_CLOCK() - prof_t1;
            const uint64_t prof_t2 = (prof != nullptr) ? DG_PROF_CLOCK() : 0;
#endif

            // L2 GEMM setup
            const char* matrixA = reinterpret_cast<const char*>(
                slices.l2_token_buffer.get_data_buffer(m_idx));
            // Per-block scratch: HT GEMM writes this tile then scatter
            // consumes it before the next tile, so a block-private slot
            // suffices.  Unused under LL (stages output in smem_l2_out).
            hip_bfloat16* const l2_output = reinterpret_cast<hip_bfloat16*>(
                slices.l2_output_buffer.get_data_buffer(sm_idx));

            if constexpr (kLLGemm) {
                // ---- LL GEMM: groupwise tile over raw 3D weights, output
                // staged in SMEM (smem_l2_out) ----
                const auto matrixB = Weight::template make<L2_SHAPE_N, L2_SHAPE_K>(
                    l2_weights, expert_idx, epr);
                const float* matrixB_scale = l2_weights_scale + expert_idx * L2_SHAPE_N;
                if (epilogue_warp_idx < kNumMathWarps) {
                    gemm_groupwise_tile<L2_SHAPE_N, L2_SHAPE_K, kGroupQuantSize,
                                         BLOCK_M, BLOCK_N, BLOCK_K,
                                         16, kNumMathWarps, kL2PipeStage, kIsInt8, kLLPacked>(
                        matrixA, matrixB, matrixB_scale,
                        0, n_blk, valid_m, smem_l2_out,
                        l2_scheduler.get_num_tokens(expert_idx),
                        math_warp_offset,
                        BLOCK_N,
                        smem_l2_scale_table, combine_return == HTCombineReturn::Bf16
                            ? nullptr : reinterpret_cast<float*>(smem_l2_out));
                }
            } else {
                // HT groupwise GEMM with direct global output.
                const auto matrixB = Weight::template make<L2_SHAPE_N, L2_SHAPE_K>(
                    l2_weights, broadcast_lane0(expert_idx), epr);
                // A scales: per-token group-wise [kL2Groups] floats written by
                // the fused L1 epilogue.
                const float* matrixA_scale =
                    slices.l2_sf_buffer.get_data_buffer<float>(0) +
                    m_idx * kL2Groups;
                const float* matrixB_scale = l2_weights_scale +
                    broadcast_lane0(expert_idx * L2_SHAPE_N);

#if DG_MEGAMOE_DBUG
                if (epilogue_warp_idx == 0 && lane == 0 && sm_idx == 0) {
                    DG_DBUG_PRINTF("L2HT blk=%d exp=%u m_idx=%u n_blk=%u valid_m=%u A=%p B=%p C=%p M=%u\n",
                        (int)blockIdx.x, expert_idx, m_idx, n_blk, valid_m,
                        (void*)matrixA, (void*)matrixB.data, (void*)l2_output,
                        l2_scheduler.get_num_tokens(expert_idx));
                }
#endif

                // L2-W12X keeps its historical split (wide tiles 12 math
                // warps, the narrow tail 8 math + 4 mirror).  Every other
                // layout must enter the L2 GEMM with exactly the warp count
                // the GEMM is instantiated for: hardcoding 8 here left warps
                // 8..15 out of a 16-warp L2 tile, so their output columns
                // were never computed (silently wrong results).
                constexpr bool kL2TailProducerEligible =
                    kFullRowScale && kL2PairA128 &&
                    kUseL2W12X && kL2HasTail && kL2TailN == 512 && kNumTotalWarps == 12;
                const int l2_math_warps = kUseL2W12X
                    ? (l2_wide_tile ? 12 : 8)
                    : static_cast<int>(kNumMathWarpsL2);
                if (epilogue_warp_idx < l2_math_warps) {
                    if constexpr (BLOCK_M == 256) {
                        // Dedicated BM256 path: compact [256x256] tile output,
                        // boundary ratios read straight from l2_sf in GMEM.
                        gemm_ht_tile_bm256_bk64_groupwise<L2_SHAPE_N, L2_SHAPE_K,
                                 kHTGroupSize, BLOCK_N, BLOCK_K, kIsInt8>(
                            matrixA, matrixB.data, 0,
                            matrixA_scale, matrixB_scale,
                            0, n_blk, valid_m, l2_output,
                            l2_scheduler.get_num_tokens(expert_idx),
                            math_warp_offset,
                            256,
                            a_lds_ht,
                            &smem_bar_count, &smem_bar_sense);
                    } else if constexpr (kUseL2W12X) {
                        // L2-W12X: 768-wide tiles with 12 math warps, plus the
                        // single 512-wide tail tile on the proven 8-warp layout.
                        // Dynamic BM64-V2 short-tile fast path when valid_m <= 64.
                        constexpr int kALdsCap = kALdsBytes;
                        const uint32_t dst_ptr_lds = kL2DirectScatter
                            ? static_cast<uint32_t>(reinterpret_cast<size_t>(smem_dst_row_ptr))
                            : 0u;
                        if constexpr (kL2ShortRows) {
                            auto compute_short_l2 = [&](auto row_tag, auto n_tag, auto waves_tag) {
                                // S64 writes the payload directly. Use the remaining
                                // scale scratch to assemble one cache line per row.
                                constexpr bool kExternalAProducer = kL2TailProducerEligible &&
                                    decltype(n_tag)::value == 512 && (kS64HT || decltype(row_tag)::value >= 64);
                                constexpr bool kWideDynamicReturn =
                                    kFullRowScale && kL2PairA128 &&
                                    (decltype(n_tag)::value == 768 || (kS64HT && kExternalAProducer)) &&
                                    (kS64HT || decltype(row_tag)::value >= 96) &&
                                    kALdsCap >= 64 * decltype(n_tag)::value &&
                                    kSiluResultElems * sizeof(hip_bfloat16) >=
                                        (kL2ScaleTableFloats + 64 * 20) * sizeof(float);
                                static_assert(!kS64HT || kWideDynamicReturn);
                                // The pointers already address this M tile and tile_m
                                // below is zero. The optimized scatter uses the local bound.
                                const uint32_t row_bound = kFullRowScale
                                    ? valid_m : l2_scheduler.get_num_tokens(expert_idx);
                                gemm_ht_tile_bm128_bk64_groupwise<L2_SHAPE_N, L2_SHAPE_K,
                                         kHTGroupSize, decltype(row_tag)::value, decltype(n_tag)::value,
                                         BLOCK_K, decltype(waves_tag)::value, kIsInt8, true,
                                         kAStagesHT, kRegOptTileKernel, kL2DirectScatter,
                                         kALdsCap, kUseInt8Combine,
                                         decltype(n_tag)::value == 768 || (kS64HT && kExternalAProducer),
                                         kExternalAProducer || (kL2PairA128 && decltype(n_tag)::value == 768 &&
                                             (decltype(row_tag)::value == 128 || kS64HT ||
                                              (kFullRowScale && decltype(row_tag)::value >= 64))),
                                         false, kFullRowScale, false, kWideDynamicReturn,
                                         kInterleavedReturnScales ? kReturnTileColumns : 0,
                                         kExternalAProducer, kS64HT>(
                                    matrixA, matrixB, 0, matrixA_scale, matrixB_scale,
                                    0, n_blk, valid_m, l2_output, row_bound,
                                    math_warp_offset, L2_SHAPE_N, smem_l2_scale, a_lds_ht,
                                    &smem_bar_count, &smem_bar_sense, static_cast<int32_t>(n_col_base),
                                    smem_dst_row_ptr, dst_ptr_lds,
                                    kWideDynamicReturn ? smem_l2_scale +
                                        (kS64HT ? BLOCK_M : kL2ScaleTableFloats) : nullptr,
                                    combine_return, 0.0f, workspace.get_l2_tile_cursor_ptr(), &smem_tile_id);
                            };
                            auto dispatch_short_l2 = [&](auto n_tag, auto waves_tag) {
                                if (valid_m <= 32) compute_short_l2(std::integral_constant<int, 32>{}, n_tag, waves_tag);
                                else if (kS64HT && valid_m <= 48)
                                    compute_short_l2(std::integral_constant<int, 48>{}, n_tag, waves_tag);
                                else if (valid_m <= 64) compute_short_l2(std::integral_constant<int, 64>{}, n_tag, waves_tag);
                                else if (kS64HT && valid_m <= 80) compute_short_l2(std::integral_constant<int, 80>{}, n_tag, waves_tag);
                                else if (valid_m <= 96) compute_short_l2(std::integral_constant<int, 96>{}, n_tag, waves_tag);
                                else if (valid_m <= 112)
                                    compute_short_l2(std::integral_constant<int, 112>{}, n_tag, waves_tag);
                                else compute_short_l2(std::integral_constant<int, 128>{}, n_tag, waves_tag);
                            };
                            if (l2_wide_tile)
                                dispatch_short_l2(std::integral_constant<int, 768>{},
                                                  std::integral_constant<int, 12>{});
                            else
                                dispatch_short_l2(std::integral_constant<int, 512>{},
                                                  std::integral_constant<int, 8>{});
                        } else if (l2_wide_tile || !kL2HasTail) {
                            if (BLOCK_M == 128 && valid_m <= 64) {
                                gemm_ht_tile_bm128_bk64_groupwise<L2_SHAPE_N, L2_SHAPE_K,
                                         kHTGroupSize, 64, kL2WideN, BLOCK_K,
                                         12, kIsInt8, true, kAStagesHT, kRegOptTileKernel,
                                         kL2DirectScatter, kALdsCap, kUseInt8Combine>(
                                    matrixA, matrixB, 0,
                                    matrixA_scale, matrixB_scale,
                                    0, n_blk, valid_m, l2_output,
                                    l2_scheduler.get_num_tokens(expert_idx),
                                    math_warp_offset,
                                    L2_SHAPE_N,
                                    smem_l2_scale,
                                    a_lds_ht,
                                    &smem_bar_count, &smem_bar_sense,
                                    static_cast<int32_t>(n_col_base),
                                    smem_dst_row_ptr, dst_ptr_lds);
                            } else {
                                gemm_ht_tile_bm128_bk64_groupwise<L2_SHAPE_N, L2_SHAPE_K,
                                         kHTGroupSize, BLOCK_M, kL2WideN, BLOCK_K,
                                         12, kIsInt8, true, kAStagesHT, kRegOptTileKernel,
                                         kL2DirectScatter, kALdsCap, kUseInt8Combine>(
                                    matrixA, matrixB, 0,
                                    matrixA_scale, matrixB_scale,
                                    0, n_blk, valid_m, l2_output,
                                    l2_scheduler.get_num_tokens(expert_idx),
                                    math_warp_offset,
                                    L2_SHAPE_N,
                                    smem_l2_scale,
                                    a_lds_ht,
                                    &smem_bar_count, &smem_bar_sense,
                                    static_cast<int32_t>(n_col_base),
                                    smem_dst_row_ptr, dst_ptr_lds);
                            }
                        } else if constexpr (kL2HasTail) {
                            if (BLOCK_M == 128 && valid_m <= 64) {
                                gemm_ht_tile_bm128_bk64_groupwise<L2_SHAPE_N, L2_SHAPE_K,
                                         kHTGroupSize, 64, kL2TailN, BLOCK_K,
                                         8, kIsInt8, true, kAStagesHT, kRegOptTileKernel,
                                         kL2DirectScatter, kALdsCap, kUseInt8Combine>(
                                    matrixA, matrixB, 0,
                                    matrixA_scale, matrixB_scale,
                                    0, n_blk, valid_m, l2_output,
                                    l2_scheduler.get_num_tokens(expert_idx),
                                    math_warp_offset,
                                    L2_SHAPE_N,
                                    smem_l2_scale,
                                    a_lds_ht,
                                    &smem_bar_count, &smem_bar_sense,
                                    static_cast<int32_t>(n_col_base),
                                    smem_dst_row_ptr, dst_ptr_lds);
                            } else {
                                gemm_ht_tile_bm128_bk64_groupwise<L2_SHAPE_N, L2_SHAPE_K,
                                         kHTGroupSize, BLOCK_M, kL2TailN, BLOCK_K,
                                         8, kIsInt8, true, kAStagesHT, kRegOptTileKernel,
                                         kL2DirectScatter, kALdsCap, kUseInt8Combine>(
                                    matrixA, matrixB, 0,
                                    matrixA_scale, matrixB_scale,
                                    0, n_blk, valid_m, l2_output,
                                    l2_scheduler.get_num_tokens(expert_idx),
                                    math_warp_offset,
                                    L2_SHAPE_N,
                                    smem_l2_scale,
                                    a_lds_ht,
                                    &smem_bar_count, &smem_bar_sense,
                                    static_cast<int32_t>(n_col_base),
                                    smem_dst_row_ptr, dst_ptr_lds);
                            }
                        }
                    } else {
                        // BK64 family: BM128 (and BM64-V2, 4 M-subtiles).
                        const uint32_t dst_ptr_lds = kL2DirectScatter
                            ? static_cast<uint32_t>(reinterpret_cast<size_t>(smem_dst_row_ptr))
                            : 0u;
                        gemm_ht_tile_bm128_bk64_groupwise<L2_SHAPE_N, L2_SHAPE_K,
                                 kHTGroupSize, BLOCK_M, BLOCK_N, BLOCK_K,
                                 kNumMathWarpsL2, kIsInt8, true, kAStagesHT, kRegOptTileKernel,
                                 kL2DirectScatter, kALdsBytes, kUseInt8Combine,
                                 false, false, false, kFullRowScale, false, false,
                                 kStep5PackedScatter ? kReturnTileColumns : 0>(
                            matrixA, matrixB, 0,
                            matrixA_scale, matrixB_scale,
                            0, n_blk, valid_m, l2_output,
                            l2_scheduler.get_num_tokens(expert_idx),
                            math_warp_offset,
                            kL2ScatterSrcStride,
                            smem_l2_scale,
                            a_lds_ht,
                            &smem_bar_count, &smem_bar_sense,
                            static_cast<int32_t>(n_col_base),
                            smem_dst_row_ptr, dst_ptr_lds, nullptr,
                            kHTDirectPacked ? combine_return : HTCombineReturn::Bf16);
                    }
                } else {
                    // Same s_barrier mirror for the L2 GEMM stage barriers.
                    const int l2_epi_subtiles = kL2ShortRows
                        ? (valid_m <= 32 ? 2 : (kS64HT && valid_m <= 48) ? 3 : valid_m <= 64 ? 4 : (kS64HT && valid_m <= 80) ? 5 : valid_m <= 96 ? 6 :
                           valid_m <= 112 ? 7 : 8)
                        : ((kUseL2W12X && BLOCK_M == 128 && valid_m <= 64) ? 4 : (BLOCK_M / 16));
                    const bool l2_tail_band64 = kS64HT && !l2_wide_tile && kL2TailProducerEligible;
                    // Keep producer and consumer counts identical for the wide tail band.
                    constexpr int kCombineMSubtiles = CombineLayout::kBandRows / 16;
                    const int l2_epi_bars = l2_tail_band64
                        ? 1
                        : (kUseInt8Combine
                            ? 2 * ((l2_epi_subtiles + kCombineMSubtiles - 1) / kCombineMSubtiles)
                            : 2 * l2_epi_subtiles);
                    const int l2_gemm_stage_bars = L2_SHAPE_K / BLOCK_K +
                        (kL2DirectScatter ? l2_epi_bars : 0);
                    if (kL2TailProducerEligible && !l2_wide_tile && (kS64HT || l2_epi_subtiles >= 4)) {
                        constexpr uint32_t kKPair = 128;
                        constexpr uint32_t kRowsPerMatrixLoad = 16;
                        const uint32_t stage_bytes = l2_epi_subtiles * kRowsPerMatrixLoad * kKPair;
                        const uint32_t low_row = (epilogue_warp_idx - 8) * kRowsPerMatrixLoad;
                        const uint32_t high_row = low_row + 4 * kRowsPerMatrixLoad;
                        auto issue_a = [&](uint32_t row, uint32_t pair) {
                            if (row < valid_m) {
                                const auto addr = reinterpret_cast<uint64_t>(matrixA) +
                                                  static_cast<uint64_t>(row) * L2_SHAPE_K + pair * kKPair;
                                const auto desc = make_matrix_resource_uniform_ht(addr, L2_SHAPE_K);
                                const uint32_t soff = (static_cast<uint32_t>(reinterpret_cast<size_t>(a_lds_ht)) +
                                                       (kS64HT ? pair % 3 : (pair & 1)) * stage_bytes + row * kKPair) | 0x80000000u;
                                asm volatile("matrix_load_128x16_b8 %0, %1, moffset:0 t lds"
                                             :: "s"(desc), "s"(soff) : "memory");
                            }
                        };
                        if constexpr (kS64HT) {
                            auto load_pair = [&](uint32_t p) {
                                issue_a(low_row, p);
                                issue_a(high_row, p);
                            };
                            constexpr uint32_t pairs = L2_SHAPE_K / kKPair;
                            load_pair(0);
                            #pragma unroll
                            for (uint32_t p = 1; p < pairs; ++p) {
                                load_pair(p);
                                if (high_row < valid_m) wait_vmcnt_all_barrier_ht<2>();
                                else if (low_row < valid_m) wait_vmcnt_all_barrier_ht<1>();
                                else wait_vmcnt_all_barrier_ht<0>();
                            }
                            wait_vmcnt_all_barrier_ht<0>();
                        } else {
                            for (uint32_t pair = 0; pair < L2_SHAPE_K / kKPair; ++pair) {
                                issue_a(low_row, pair);
                                issue_a(high_row, pair);
                                wait_vmcnt_all_barrier_ht<0>();
                            }
                        }
                        for (int i = 0; i < l2_epi_bars; ++i)
                            asm volatile("s_barrier\n\t" ::: "memory");
                    } else {
                        for (int i = 0; i < l2_gemm_stage_bars; ++i)
                            asm volatile("s_barrier\n\t" ::: "memory");
                    }
                }
                if constexpr (BLOCK_M >= 256) {
                    for (uint32_t r = thread_idx; r < valid_m; r += kNumThreads) {
                        const auto& meta = *workspace.get_token_src_metadata_ptr(m_idx + r);
                        void* dst_ptr = output_slot(meta.token_idx, meta.topk_idx);
                        smem_dst_row_ptr[r] = reinterpret_cast<uint8_t*>(
                            return_row_base(sym_map_dst(dst_ptr, meta.rank_idx)));
                    }
                }
            }  // kLLGemm L2 family

            if constexpr (!kS64HT) __syncthreads();
#ifdef DG_MEGA_PROF
            if (prof != nullptr && thread_idx == 0)
                prof_l2_gemm += DG_PROF_CLOCK() - prof_t2;
            const uint64_t prof_t3 = (prof != nullptr) ? DG_PROF_CLOCK() : 0;
#endif

            // L2 epilogue: scatter to the group-wide wire format. The compact
            // tiles keep their GEMM and quantize the staged BF16 result here.
            if constexpr (kStagedReturn) {
                if (combine_return != HTCombineReturn::Bf16) {
                    if constexpr (kLLPacked) {
                        scatter_ll_l2_returns<kMmacReturnOrder, Weight::paired>(reinterpret_cast<const float*>(smem_l2_out), n_col_base,
                                              smem_dst_row_ptr, valid_m, kHidden);
                    } else if constexpr (!kHTDirectPacked) {
                        const uint32_t columns = kUseL2W12X
                            ? (l2_wide_tile || !kL2HasTail ? kL2WideN : kL2TailN)
                            : BLOCK_N;
                        const auto* tile = kLLGemm ? smem_l2_out :
                            l2_output + (kCompactL2Output ? 0u : n_col_base);
                        const uint32_t stride = kLLGemm ? BLOCK_N : kL2ScatterSrcStride;
                        scatter_staged_l2_returns<kMmacReturnOrder, Weight::paired>(
                            tile, stride, columns, n_col_base, smem_dst_row_ptr,
                            valid_m, kHidden);
                    }
#ifdef DG_MEGA_PROF
                    if (prof != nullptr && thread_idx == 0) {
                        prof_scatter += DG_PROF_CLOCK() - prof_t3;
                        ++prof_l2_tiles;
                    }
#endif
                    return;
                }
            }
            if constexpr (kLLGemm) {
                // LL: rolled int2 scatter from the SMEM tile (smem_l2_out).
                constexpr uint32_t kColsPerLane = BLOCK_N / kWarpSizeLocal;
                constexpr uint32_t kScatterVecBytes = kColsPerLane * sizeof(hip_bfloat16);
                static_assert(kScatterVecBytes == sizeof(int2), "kColsPerLane must give int2-sized scatter");

                for (uint32_t row_in_block = epilogue_warp_idx;
                     row_in_block < valid_m;
                     row_in_block += kNumTotalWarps) {
                    const auto* smem_ptr = reinterpret_cast<const int2*>(
                        smem_l2_out + row_in_block * BLOCK_N + lane * kColsPerLane);
                    int2 packed = smem_ptr[0];

                    const auto& meta = *workspace.get_token_src_metadata_ptr(m_idx + row_in_block);
                    const uint32_t dst_rank_idx = meta.rank_idx;
                    const uint32_t dst_token_idx = meta.token_idx;
                    const uint32_t dst_topk_idx = meta.topk_idx;

                    void* dst_ptr = slices.combine_token_buffer.get_data_buffer(dst_token_idx, dst_topk_idx);
                    auto* dst = reinterpret_cast<int2*>(sym_map_dst(dst_ptr, dst_rank_idx));
                    dst[n_blk * kWarpSizeLocal + lane] = packed;
                }
            } else if constexpr (!kL2DirectScatter) {
                // HT: int4 scatter from l2_output_buffer (GMEM).
                // L2-W12X wide tiles are covered by two contiguous segments --
                // [0,512) at 64 lanes/row and [512,768) at 32 lanes/row -- so
                // the remote write pattern is the same 1KB/512B per-destination
                // burst BN512 had (no 96-lane flat grid, no divide by 96).
                // Every other tile keeps the single full-width segment.
                if constexpr (kUseL2W12X) {
                    if (l2_wide_tile || !kL2HasTail) {
                        l2_scatter_rows(std::integral_constant<uint32_t, kL2WideN / 8>{},
                                        l2_output, m_idx, valid_m,
                                        kL2ScatterSrcStride,
                                        n_col_base, n_col_base,
                                        epilogue_warp_idx, kNumTotalWarps);
                    }
                    if constexpr (kL2HasTail) {
                        // The narrow tail tile is kL2TailN columns wide.
                        if (!l2_wide_tile) {
                            l2_scatter_rows(std::integral_constant<uint32_t, kL2TailN / 8>{},
                                            l2_output, m_idx, valid_m,
                                            kL2ScatterSrcStride,
                                            n_col_base, n_col_base,
                                            epilogue_warp_idx, kNumTotalWarps);
                        }
                    }
                } else {
                    l2_scatter_rows(std::integral_constant<uint32_t, BLOCK_N / 8>{},
                                    l2_output, m_idx, valid_m,
                                    kL2ScatterSrcStride,
                                    kCompactL2Output ? 0u : n_col_base, n_col_base,
                                    epilogue_warp_idx, kNumTotalWarps);
                }
            }
            // __syncwarp();  -- redundant, 884 syncs after L2 loop
#ifdef DG_MEGA_PROF
            if (prof != nullptr && thread_idx == 0) {
                prof_scatter += DG_PROF_CLOCK() - prof_t3;
                ++prof_l2_tiles;
            }
#endif
        };
        if constexpr (kLLGemm) {
            l2_scheduler.for_each_l2_block(run_l2_tile);
        } else if constexpr (kS64HT) {
            l2_scheduler.for_each_l2_block_s64(
                workspace.get_l2_tile_cursor_ptr(), &smem_tile_id, run_l2_tile);
        } else {
            l2_scheduler.for_each_l2_block_dynamic(
                workspace.get_l2_tile_cursor_ptr(), &smem_tile_id, run_l2_tile);
        }

        __syncthreads();  // all blocks done with L2
        DG_PROF_TS(12);  // t_l2_done
        DG_PHASE(21, 0);
#ifdef DG_MEGA_PROF
        if (prof != nullptr && thread_idx == 0) {
            prof[sm_idx * kProfSlots + 6]  = prof_l2_wait;
            prof[sm_idx * kProfSlots + 7]  = prof_l2_gemm;
            prof[sm_idx * kProfSlots + 8]  = prof_l2_fill;
            prof[sm_idx * kProfSlots + 10] = prof_l2_tiles;
        }
        if (prof != nullptr && thread_idx == 0) {
            prof[sm_idx * kProfSlots + 9] = prof_scatter;
        }
#endif
    }

#if DG_MEGAMOE_DBUG
    // Print scatter counts for first block --shows which (token, topk) slots
    // were written and how many N-blocks contributed to each.
    if (sm_idx == 0 && thread_idx == 0) {
        for (uint32_t t = 0; t < num_tokens && t < 128u; ++t) {
            for (uint32_t k = 0; k < kNumTopk; ++k) {
                const uint32_t c = smem_scatter_counts[t * kNumTopk + k];
                const uint32_t z = smem_scatter_zeros[t * kNumTopk + k];
                if (c == 0) {
                    DG_DBUG_PRINTF("SCATTER_MISS tok=%u k=%u cnt=0\n", t, k);
                } else if (c != kNumL2BlockNs) {
                    DG_DBUG_PRINTF("SCATTER_PARTIAL tok=%u k=%u cnt=%u zeros=%u exp=%u\n",
                                   t, k, c, z, kNumL2BlockNs);
                } else if (z > 0) {
                    DG_DBUG_PRINTF("SCATTER_ZEROS tok=%u k=%u cnt=%u zeros=%u\n",
                                   t, k, c, z);
                }
            }
        }
    }
    __syncthreads();

    // Print GLOBAL scatter counts (across ALL blocks) --only from block 0
    if (sm_idx == 0 && thread_idx == 0) {
        for (uint32_t t = 0; t < num_tokens && t < 128u; ++t) {
            for (uint32_t k = 0; k < kNumTopk; ++k) {
                const uint32_t gt = g_scatter_total[t * kNumTopk + k];
                const uint32_t gz = g_scatter_zero_total[t * kNumTopk + k];
                if (gt != kNumL2BlockNs) {
                    DG_DBUG_PRINTF("GSCATTER tok=%u k=%u total=%u zeros=%u exp=%u\n",
                                   t, k, gt, gz, kNumL2BlockNs);
                }
            }
        }
    }
    __syncthreads();
#endif

    // =====================================================================
    // ALL BLOCKS: grid_sync ->cleanup ->rank_barrier ->combine
    // =====================================================================
    // Grid sync: ensure ALL blocks on this rank finished
    grid_sync(
        workspace.template get_grid_sync_count_ptr<kSplitCombineGridSyncIndex>(), kNumSMs);

    // NOTE: no pre-cleanup rank_barrier -- cleanup only touches counters whose
    // remote writes are already gated by fetch_expert_recv_count (marker==32
    // implies every rank's contributions landed), and remote scatter writes
    // for combine are ordered by the post-cleanup rank_barrier below.
    __syncthreads();
    DG_PROF_TS(13);  // t_combine_barrier_done
    DG_PHASE(30, 0);

    // Cleanup workspace
    {
        const uint32_t max_cleanup_iters = ceil_div_u32(
            epr, kNumSMs);
        uint32_t cleanup_pool_block_offset = 0;
        {
            // Pass 1: read recv_sum -> clear recv_count rows + per-pool-block
            // l1/l2 counters. recv_sum itself is NOT zeroed here: warps read it
            // concurrently, so a warp0 store could make later warps see 0 and
            // skip clearing (only bites when an expert receives >1024 tokens).
            for (uint32_t iter = 0, i = sm_idx; iter < max_cleanup_iters; ++iter, i += kNumSMs) {
                if (i < epr) {
                    const auto num_recv_tokens = static_cast<uint32_t>(
                        *workspace.get_expert_recv_count_sum_ptr(i));
                    const auto num_recv_m_blocks = ceil_div_u32(num_recv_tokens, BLOCK_M);
                    cleanup_pool_block_offset = scheduler.get_pool_block_offset(i);

                    for (uint32_t j = thread_idx; j < nr; j += kNumThreads)
                        *workspace.get_expert_recv_count_ptr(j, i) = 0;

                    for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumThreads) {
                        const uint32_t pb = cleanup_pool_block_offset + j;
                        if constexpr (!kUseRingBuffer)
                            *workspace.get_l1_arrival_count_ptr(pb) = 0;
                        *workspace.get_l2_arrival_mask_ptr(pb) = 0;
                    }
                }
            }
            if constexpr (kUseRingBuffer) {
                // Ring sync arrays (l1_full_count + l1_empty_count) are
                // slot-indexed: shard zeroing across all kNumSMs.
                const uint32_t ring_words =
                    align_u32(workspace.num_l1_pool_blocks, 2u) * 2;
                for (uint32_t j = sm_idx * kNumThreads + thread_idx;
                     j < ring_words;
                     j += kNumSMs * kNumThreads)
                    *workspace.get_l1_arrival_count_ptr(j) = 0;
            }
            // Pass 2: now that every warp has consumed recv_sum, zero it.
            __syncthreads();
            for (uint32_t iter = 0, i = sm_idx; iter < max_cleanup_iters; ++iter, i += kNumSMs) {
                if (i < epr && warp_idx == 0) {
                    *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                }
            }
            if (sm_idx == 0 && thread_idx == 0) {
                *workspace.get_dispatch_chunk_cursor_ptr() = 0u;
                *workspace.get_l1_tile_cursor_ptr() = 0u;
                *workspace.get_l2_tile_cursor_ptr() = 0u;
                if constexpr (kS64HT) *workspace.get_l2_quant_done_ptr(0) = 0;
            }
        }
    }
    __syncthreads();
    DG_PROF_TS(14);  // t_cleanup_done
    DG_PHASE(31, 0);

    // Post-cleanup cross-rank barrier: prevents an early exit (e.g. 0 local
    // tokens -> empty combine) from relaunching into a peer's still-running
    // cleanup, which would erase freshly written recv counts and deadlock.
    // The pre-cleanup grid_sync above already implies all blocks finished
    // their remote-write work; cleanup counters are rank-local only, so the
    // barrier needs no additional all-block sync before it.
    // One rank_barrier per rank: only sm0 signals/waits (see dispatch-side
    // note -- all-blocks rank_barrier is a 36x-stronger barrier).
    if (sm_idx == 0) {
        rank_barrier(signal_buffers, rank_idx, nr, kSplitAfterCleanupBarrierTag);
    }
    // Hold all blocks until sm0's cross-rank barrier completes.
    grid_sync(workspace.template get_grid_sync_count_ptr<kSplitCombineGridSyncIndex>(),
              kNumSMs);
    __syncthreads();
    // Clear send_count only AFTER the post-cleanup barrier: peers remote-read
    // it between the before-pull barrier and this barrier, so zeroing earlier
    // could hand a straggler's pull empty rows and deadlock its fetch_recv.
    if (sm_idx == 0) {
        for (uint32_t i = thread_idx; i < ne; i += kNumThreads)
            *workspace.get_expert_send_count_ptr(i) = 0;
        __syncthreads();
    }
    DG_PHASE(32, 0);

    if constexpr (kStagedReturn) {
        if (combine_return != HTCombineReturn::Bf16) {
            if constexpr (kLLPacked) {
                combine_ll_l2_returns<kHidden, kNumTopk, kMmacReturnOrder, Weight::paired>(y, &slices, num_tokens);
            } else {
                combine_staged_l2_returns<kMmacReturnOrder, Weight::paired>(y, &slices, num_tokens, kHidden, kNumTopk);
            }
            DG_PROF_TS(15);
            DG_PHASE(50, 0);
            return;
        }
    }

    if constexpr (kS64HT) {
        combine_s64_l2_returns<kNumTopk, Weight::paired>(y, slices, num_tokens,
                                         sm_idx, warp_idx, lane);
        DG_PROF_TS(15);
        DG_PHASE(50, 0);
        return;
    }

    // Combine: y[token] = sum_k(topk_weights[k] * combine[k, token, :])
    // Explicit global_load_dwordx4 + vmcnt(kNumTopk) 2-stage ping-pong
    // pipeline eliminates flat_load + vmcnt(0) stalls and streams y via
    // nontemporal stores to avoid L2 write-allocate traffic.
    {
        // Two waves own disjoint half rows and each lane consumes eight bytes.
        constexpr bool kSplitPackedCombine = kInterleavedReturnScales &&
            kHidden % (2 * 64 * 8) == 0 && kHidden / (2 * 64) <= kWarpSizeLocal &&
            kNumTotalWarps % 2 == 0;
        constexpr uint32_t kWavesPerToken = kSplitPackedCombine ? 2 : 1;
        constexpr uint32_t kCombineColumns = kHidden / kWavesPerToken;
        constexpr uint32_t kNumHiddenBytes = kCombineColumns * sizeof(hip_bfloat16);
        constexpr uint32_t kNumChunkUint4 = kNumHiddenBytes / 16;
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / kWarpSizeLocal;
        constexpr uint32_t kNumBF16PerUint4 = 16 / sizeof(hip_bfloat16);
        using vec4i = __attribute__((__vector_size__(16))) int32_t;

        auto gload_vec4 = [](uint64_t addr, vec4i& dst) __attribute__((always_inline)) {
            asm volatile("global_load_dwordx4 %0, %1, off\n\t"
                         : "=v"(dst)
                         : "v"(addr));
        };
        auto gstore_nt_vec4 = [](uint64_t addr, const vec4i& val) __attribute__((always_inline)) {
            asm volatile("global_store_dwordx4 %0, %1, off slc\n\t"
                         :
                         : "v"(addr), "v"(val));
        };

        constexpr uint32_t kTokensPerBlock = kNumTotalWarps / kWavesPerToken;
        constexpr uint32_t kPackedVecBytes = kSplitPackedCombine ? 8 : 16;
        const uint32_t combine_col = (warp_idx % kWavesPerToken) * kCombineColumns;
        for (int token_idx = sm_idx * kTokensPerBlock + warp_idx / kWavesPerToken;
             token_idx < num_tokens;
             token_idx += kNumSMs * kTokensPerBlock) {

            const uint64_t dst_addr0 =
                reinterpret_cast<uint64_t>(y + static_cast<int64_t>(token_idx) * kHidden + combine_col) +
                static_cast<uint64_t>(lane) * 16ull;
            constexpr uint64_t kStepBytes = static_cast<uint64_t>(kWarpSizeLocal) * 16ull;

            // A negative top-k id means the token was never dispatched to that
            // slot, so combine_token_buffer[token][k] still holds bytes from an
            // earlier launch (or is uninitialized): the slot must contribute
            // nothing, and its bytes must not even reach an FMA because a stale
            // NaN would survive the zero weight.
            //
            // Build the slot-validity bitmask in one warp-uniform pass; it is
            // reused for the all-unrouted early-out and for the weight/address
            // selects below, so topk_idx is compared exactly once per slot.
            const int64_t* topk_idx_in =
                slices.input_topk_idx_buffer.get_data_buffer<int64_t>(token_idx);
            uint32_t valid_mask = 0u;
            #pragma unroll
            for (uint32_t k = 0; k < kNumTopk; ++k)
                valid_mask |= static_cast<uint32_t>(topk_idx_in[k] >= 0) << k;

            // Fully unrouted token (the common case for graph-padded batches):
            // the weighted sum is exactly zero, so stream zeros and skip the
            // load pipeline altogether instead of reading kNumTopk dead slots.
            if (valid_mask == 0u) {
                const vec4i zero_vec = {0, 0, 0, 0};
                #pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++j) {
                    gstore_nt_vec4(dst_addr0 + static_cast<uint64_t>(j) * kStepBytes, zero_vec);
                }
                continue;
            }

            // Hoist per-token weights and base byte addresses. The load width
            // stays kNumTopk so the ping-pong keeps its compile-time vmcnt
            // immediate and its memory-level parallelism; unrouted slots take
            // weight 0 and borrow the lowest routed slot's address, which is
            // guaranteed to hold real, finite data. ctz is a single scalar op,
            // replacing the serial first-valid search.
            const uint32_t fallback_k = __builtin_ctz(valid_mask);
            const float* weights_in =
                slices.input_topk_weights_buffer.get_data_buffer<float>(token_idx);
            const uint64_t fallback_addr = return_row_base(
                output_slot(token_idx, fallback_k)) +
                static_cast<uint64_t>(lane) * kPackedVecBytes;
            float weights[kNumTopk];
            uint64_t src_addr[kNumTopk];
            #pragma unroll
            for (uint32_t k = 0; k < kNumTopk; ++k) {
                const bool is_valid = ((valid_mask >> k) & 1u) != 0u;
                weights[k] = is_valid ? weights_in[k] : 0.0f;
                // k is a compile-time constant here, so the routed address stays
                // a strength-reduced offset and the select costs two cndmasks.
                src_addr[k] = is_valid
                    ? return_row_base(
                          output_slot(token_idx, k)) +
                          static_cast<uint64_t>(lane) * kPackedVecBytes
                    : fallback_addr;
            }

            if constexpr (kUseInt8Combine) {
                using vec2i = __attribute__((__vector_size__(8))) int32_t;
                using ReturnVec = std::conditional_t<kSplitPackedCombine, vec2i, vec4i>;
                constexpr uint32_t kNumI8Vec4PerLane = kCombineColumns / (kPackedVecBytes * kWarpSizeLocal);
                constexpr uint32_t kNumCombineGroups = kCombineColumns / 64u;
                constexpr uint32_t kGroupsPerChunk = kWarpSizeLocal * kPackedVecBytes / 64u;
                static_assert(kNumCombineGroups <= 128u,
                              "INT8 combine supports up to 128 groups (8192 hidden)");
                constexpr uint64_t kI8StepBytes = kWarpSizeLocal * kPackedVecBytes;
                constexpr uint64_t kDstStepBytes = 2 * kI8StepBytes;
                const uint64_t i8_dst_addr0 = dst_addr0 +
                    static_cast<uint64_t>(lane) * (2 * kPackedVecBytes - 16);
                auto scale_offset = [](uint32_t group) {
                    if constexpr (kInterleavedReturnScales) {
                        return packed_return_scale_offset(kHidden, group);
                    } else {
                        return kHidden + group * static_cast<uint32_t>(sizeof(float));
                    }
                };
                float sf_lo[kNumTopk];
                float sf_hi[kNumTopk];
                const uint8_t* fallback_row_base = static_cast<const uint8_t*>(
                    output_slot(token_idx, fallback_k));
                #pragma unroll
                for (uint32_t k = 0; k < kNumTopk; ++k) {
                    const bool is_valid = ((valid_mask >> k) & 1u) != 0u;
                    const uint64_t row_base = is_valid
                        ? return_row_base(
                              output_slot(token_idx, k))
                        : return_row_base(fallback_row_base);
                    const auto low_addr = row_base + scale_offset(combine_col / 64 + lane);
                    if (!kSplitPackedCombine || lane < kNumCombineGroups)
                        asm volatile("global_load_dword %0, %1, off\n\t"
                                     : "=v"(sf_lo[k])
                                     : "v"(low_addr));
                    if constexpr (kNumCombineGroups > kWarpSizeLocal) {
                        if (lane < kNumCombineGroups - kWarpSizeLocal) {
                            asm volatile("global_load_dword %0, %1, off\n\t"
                                         : "=v"(sf_hi[k])
                                         : "v"(row_base + scale_offset(kWarpSizeLocal + lane)));
                        }
                    }
                }

                auto issue_i8_loads = [&](uint32_t j_idx, ReturnVec (&buf)[kNumTopk]) __attribute__((always_inline)) {
                    uint64_t off = combine_col + static_cast<uint64_t>(j_idx) * kI8StepBytes;
                    if constexpr (kInterleavedReturnScales) {
                        const uint32_t column = static_cast<uint32_t>(off) + lane * kPackedVecBytes;
                        off += packed_return_payload_padding(column);
                    }
                    #pragma unroll
                    for (uint32_t k = 0; k < kNumTopk; ++k) {
                        if constexpr (kSplitPackedCombine)
                            asm volatile("global_load_dwordx2 %0, %1, off\n\t"
                                         : "=v"(buf[k]) : "v"(src_addr[k] + off));
                        else
                            gload_vec4(src_addr[k] + off, buf[k]);
                    }
                };
                auto accum_and_store_i8 = [&](uint32_t j_idx, const ReturnVec (&buf)[kNumTopk]) __attribute__((always_inline)) {
                    float acc[kPackedVecBytes] = {};
                    const uint32_t group_in_wave = j_idx * kGroupsPerChunk + lane / (64 / kPackedVecBytes);
                    const bool high_bank = kNumCombineGroups > kWarpSizeLocal && group_in_wave >= kWarpSizeLocal;
                    const int src_sf_lane = group_in_wave % kWarpSizeLocal;
                    #pragma unroll
                    for (uint32_t k = 0; k < kNumTopk; ++k) {
                        const float sf_src = high_bank ? sf_hi[k] : sf_lo[k];
                        const float eff_s = weights[k] * shfl_sync(sf_src, src_sf_lane);
                        #pragma unroll
                        for (uint32_t w = 0; w < kPackedVecBytes / 4; ++w) {
                            const int32_t word = buf[k][w];
                            if constexpr (kWideRowScale) {
                                accumulate_return_four(acc + w * 4, word, eff_s);
                            } else {
                                const int32_t q0 = static_cast<int8_t>(word);
                                const int32_t q1 = static_cast<int8_t>(word >> 8);
                                const int32_t q2 = static_cast<int8_t>(word >> 16);
                                const int32_t q3 = word >> 24;
                                if constexpr (kStep5PackedScatter) {
                                    // Match the staged reader's single rounding per routed slot.
                                    acc[w * 4 + 0] = fmaf(eff_s, static_cast<float>(q0), acc[w * 4 + 0]);
                                    acc[w * 4 + 1] = fmaf(eff_s, static_cast<float>(q1), acc[w * 4 + 1]);
                                    acc[w * 4 + 2] = fmaf(eff_s, static_cast<float>(q2), acc[w * 4 + 2]);
                                    acc[w * 4 + 3] = fmaf(eff_s, static_cast<float>(q3), acc[w * 4 + 3]);
                                } else {
                                    acc[w * 4 + 0] += eff_s * static_cast<float>(q0);
                                    acc[w * 4 + 1] += eff_s * static_cast<float>(q1);
                                    acc[w * 4 + 2] += eff_s * static_cast<float>(q2);
                                    acc[w * 4 + 3] += eff_s * static_cast<float>(q3);
                                }
                            }
                        }
                    }
                    vec4i out0, out1;
                    #pragma unroll
                    for (uint32_t l = 0; l < 4; ++l) {
                        out0[l] = static_cast<int32_t>(
                            pack_bf16x2_ht(acc[l * 2], acc[l * 2 + 1]));
                        if constexpr (!kSplitPackedCombine)
                            out1[l] = static_cast<int32_t>(
                                pack_bf16x2_ht(acc[8 + l * 2], acc[8 + l * 2 + 1]));
                    }
                    const uint64_t out_base =
                        i8_dst_addr0 + static_cast<uint64_t>(j_idx) * kDstStepBytes;
                    if constexpr (kMmacReturnOrder && kInterleavedReturnScales) {
                        static_assert(kSplitPackedCombine);
                        const uint64_t lane_base = out_base - lane * 16u;
                        gstore_nt_vec4(lane_base + 2u * restored_return_column<Weight::paired>(lane * 8u),
                                       restore_return_pairs<Weight::paired>(out0, lane));
                    } else {
                        gstore_nt_vec4(out_base, out0);
                        if constexpr (!kSplitPackedCombine) gstore_nt_vec4(out_base + 16ull, out1);
                    }
                };

                if constexpr (kNumTopk >= 8) {
                    // Retire a complete payload batch before decoding high-TopK INT8.
                    for (uint32_t j = 0; j < kNumI8Vec4PerLane; ++j) {
                        ReturnVec buf[kNumTopk];
                        issue_i8_loads(j, buf);
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                        __builtin_amdgcn_sched_barrier(0);
                        accum_and_store_i8(j, buf);
                    }
                } else {
                    ReturnVec buf0[kNumTopk], buf1[kNumTopk];
                    issue_i8_loads(0, buf0);

                    uint32_t j = 0;
                    for (; j + 2 < kNumI8Vec4PerLane; j += 2) {
                        issue_i8_loads(j + 1, buf1);
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "n"(kNumTopk) : "memory");
                        accum_and_store_i8(j, buf0);

                        issue_i8_loads(j + 2, buf0);
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "n"(kNumTopk) : "memory");
                        accum_and_store_i8(j + 1, buf1);
                    }
                    if (j + 1 < kNumI8Vec4PerLane) {
                        issue_i8_loads(j + 1, buf1);
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "n"(kNumTopk) : "memory");
                        accum_and_store_i8(j, buf0);
                        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                        accum_and_store_i8(j + 1, buf1);
                    } else {
                        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                        accum_and_store_i8(j, buf0);
                    }
                }
            } else {
                auto issue_loads = [&](uint32_t j_idx, vec4i (&buf)[kNumTopk]) __attribute__((always_inline)) {
                    const uint64_t off = static_cast<uint64_t>(j_idx) * kStepBytes;
                    #pragma unroll
                    for (uint32_t k = 0; k < kNumTopk; ++k) {
                        gload_vec4(src_addr[k] + off, buf[k]);
                    }
                };
                auto accum_and_store = [&](uint32_t j_idx, const vec4i (&buf)[kNumTopk]) __attribute__((always_inline)) {
                    float acc[kNumBF16PerUint4] = {};
                    #pragma unroll
                    for (uint32_t k = 0; k < kNumTopk; ++k) {
                        const float weight = weights[k];
                        const auto* bf16_vals = reinterpret_cast<const hip_bfloat16*>(&buf[k]);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumBF16PerUint4; ++l) {
                            acc[l] += weight * static_cast<float>(bf16_vals[l]);
                        }
                    }
                    vec4i out;
                    #pragma unroll
                    for (uint32_t l = 0; l < 4; ++l) {
                        out[l] = static_cast<int32_t>(
                            pack_bf16x2_ht(acc[l * 2], acc[l * 2 + 1]));
                    }
                    gstore_nt_vec4(dst_addr0 + static_cast<uint64_t>(j_idx) * kStepBytes, out);
                };

                vec4i buf0[kNumTopk], buf1[kNumTopk];
                issue_loads(0, buf0);

                uint32_t j = 0;
                for (; j + 2 < kNumUint4PerLane; j += 2) {
                    issue_loads(j + 1, buf1);
                    asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "n"(kNumTopk) : "memory");
                    accum_and_store(j, buf0);

                    issue_loads(j + 2, buf0);
                    asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "n"(kNumTopk) : "memory");
                    accum_and_store(j + 1, buf1);
                }
                if (j + 1 < kNumUint4PerLane) {
                    issue_loads(j + 1, buf1);
                    asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "n"(kNumTopk) : "memory");
                    accum_and_store(j, buf0);
                    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                    accum_and_store(j + 1, buf1);
                } else {
                    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                    accum_and_store(j, buf0);
                }
            }
        }
    }
    DG_PROF_TS(15);  // t_end
    DG_PHASE(50, 0);

#undef DG_PROF_CLOCK
#undef DG_PROF_TS
#undef DG_PROF_ACC
#undef DG_PROF_T0
#undef DG_PHASE
#endif // !defined(__gfx938__)
}

} // namespace deep_gemm::mega::hcu
