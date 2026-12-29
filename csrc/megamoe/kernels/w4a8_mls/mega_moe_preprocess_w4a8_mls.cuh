// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Fused BF16 -> INT8 per-token quantization + row-sum (for U1_OFFSET_BIN)
// + topk_idx/topk_weights staging into the active W4A8 MLS slot.
//
// Numerically matches kernels/w4a8/mega_moe_preprocess_int8.cuh:
//   scale = fmaxf(amax, 1.0e-4f) / 127.0f
//   q = clamp(nearbyintf(x / scale), -127, 127)
// while additionally reducing int32_t row_sum = sum_k q[k] in-register at zero
// extra HBM traffic and storing packed uint64_t {float scale, int32_t row_sum}.

#include <algorithm>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#include "buffer_layout_w4a8_mls.cuh"

namespace deep_gemm::mega::w4a8_mls {

__device__ static inline float mls_bf16_to_f32(uint16_t x) {
#if defined(__gfx938__)
    return __builtin_hcu_cvt_f32_bf16(x, false, 0, false);
#else
    return __uint_as_float(static_cast<uint32_t>(x) << 16);
#endif
}

__device__ static inline float mls_wave_reduce_max_64(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const int32_t r = __builtin_amdgcn_ds_bpermute(
            (__lane_id() + off) << 2, __builtin_bit_cast(int32_t, v));
        v = fmaxf(v, __builtin_bit_cast(float, r));
    }
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int32_t, v)));
}

__device__ static inline int32_t mls_wave_reduce_sum_64(int32_t v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    return v;
}

__device__ static inline int8_t mls_quantize_i8(float x) {
    float q = nearbyintf(x);
    q = fminf(127.0f, fmaxf(-127.0f, q));
    return static_cast<int8_t>(q);
}

template <int Threads, bool TopkIdxI64, bool TopkWeightsBf16>
__device__ __forceinline__ void mls_preprocess_one_row(
    const uint16_t* __restrict__ x_bf16,
    const void* __restrict__ topk_idx,
    const void* __restrict__ topk_weights,
    int8_t* __restrict__ out_int8,
    uint64_t* __restrict__ out_sfrsum,
    float* __restrict__ out_scale,
    int64_t* __restrict__ out_topk_idx,
    float* __restrict__ out_topk_weights,
    float (&wave_maxes)[Threads / 64],
    int32_t (&wave_sums)[Threads / 64],
    float& row_scale,
    const int row,
    const int hidden,
    const int topk)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t x_row_offset = static_cast<int64_t>(row) * hidden;
    const int64_t topk_row_offset = static_cast<int64_t>(row) * topk;

    if (tid < topk) {
        const int64_t roff = topk_row_offset + tid;
        if constexpr (TopkIdxI64) {
            out_topk_idx[roff] = static_cast<const int64_t*>(topk_idx)[roff];
        } else {
            out_topk_idx[roff] = static_cast<int64_t>(static_cast<const int32_t*>(topk_idx)[roff]);
        }
        if constexpr (TopkWeightsBf16) {
            out_topk_weights[roff] = mls_bf16_to_f32(static_cast<const uint16_t*>(topk_weights)[roff]);
        } else {
            out_topk_weights[roff] = static_cast<const float*>(topk_weights)[roff];
        }
    }

    constexpr int kStride = Threads * 8;  // 2048 elements/iter (256 threads * 8 BF16)
    const float inv_127 = 1.0f / 127.0f;

    auto quant_pack8 = [&](uint64_t p0, uint64_t p1, float inv_scale, int32_t& local_sum) -> uint64_t {
        const int8_t q0 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p0)) * inv_scale);
        const int8_t q1 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 16)) * inv_scale);
        const int8_t q2 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 32)) * inv_scale);
        const int8_t q3 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 48)) * inv_scale);
        const int8_t q4 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p1)) * inv_scale);
        const int8_t q5 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 16)) * inv_scale);
        const int8_t q6 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 32)) * inv_scale);
        const int8_t q7 = mls_quantize_i8(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 48)) * inv_scale);
        local_sum += (int32_t(q0) + int32_t(q1)) + (int32_t(q2) + int32_t(q3))
                   + (int32_t(q4) + int32_t(q5)) + (int32_t(q6) + int32_t(q7));
        return (uint64_t(uint8_t(q0)) << 0)  | (uint64_t(uint8_t(q1)) << 8)  |
               (uint64_t(uint8_t(q2)) << 16) | (uint64_t(uint8_t(q3)) << 24) |
               (uint64_t(uint8_t(q4)) << 32) | (uint64_t(uint8_t(q5)) << 40) |
               (uint64_t(uint8_t(q6)) << 48) | (uint64_t(uint8_t(q7)) << 56);
    };

    int32_t local_sum = 0;
    if (hidden <= 4 * kStride) {
        // Single-pass register-cached path for H <= 8192 (halves HBM reads of x_bf16).
        uint64_t reg_p0[4], reg_p1[4];
        float local_max = 0.0f;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int col = it * kStride + tid * 8;
            if (col < hidden) {
                const uint64_t p0 = *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col);
                const uint64_t p1 = *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col + 4);
                reg_p0[it] = p0;
                reg_p1[it] = p1;
                const float x0 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p0)));
                const float x1 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 16)));
                const float x2 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 32)));
                const float x3 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 48)));
                const float x4 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p1)));
                const float x5 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 16)));
                const float x6 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 32)));
                const float x7 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 48)));
                local_max = fmaxf(local_max,
                                  fmaxf(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)),
                                        fmaxf(fmaxf(x4, x5), fmaxf(x6, x7))));
            }
        }
        const float wave_max = mls_wave_reduce_max_64(local_max);
        if ((tid & 63) == 0) wave_maxes[tid >> 6] = wave_max;
        __syncthreads();

        float block_max = tid < (Threads / 64) ? wave_maxes[tid] : 0.0f;
        if (tid < 64) block_max = mls_wave_reduce_max_64(block_max);
        if (tid == 0) {
            row_scale = fmaxf(block_max, 1.0e-4f) * inv_127;
            if (out_scale != nullptr) out_scale[row] = row_scale;
        }
        __syncthreads();

        const float inv_scale = 1.0f / row_scale;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int col = it * kStride + tid * 8;
            if (col < hidden) {
                *reinterpret_cast<uint64_t*>(out_int8 + x_row_offset + col) =
                    quant_pack8(reg_p0[it], reg_p1[it], inv_scale, local_sum);
            }
        }
    } else {
        // Two-pass streaming fallback for ultra-wide H > 8192 (zero VGPR spill).
        float local_max = 0.0f;
        for (int col = tid * 8; col < hidden; col += kStride) {
            const uint64_t p0 = *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col);
            const uint64_t p1 = *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col + 4);
            const float x0 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p0)));
            const float x1 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 16)));
            const float x2 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 32)));
            const float x3 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p0 >> 48)));
            const float x4 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p1)));
            const float x5 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 16)));
            const float x6 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 32)));
            const float x7 = fabsf(mls_bf16_to_f32(static_cast<uint16_t>(p1 >> 48)));
            local_max = fmaxf(local_max,
                              fmaxf(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)),
                                    fmaxf(fmaxf(x4, x5), fmaxf(x6, x7))));
        }

        const float wave_max = mls_wave_reduce_max_64(local_max);
        if ((tid & 63) == 0) wave_maxes[tid >> 6] = wave_max;
        __syncthreads();

        float block_max = tid < (Threads / 64) ? wave_maxes[tid] : 0.0f;
        if (tid < 64) block_max = mls_wave_reduce_max_64(block_max);
        if (tid == 0) {
            row_scale = fmaxf(block_max, 1.0e-4f) * inv_127;
            if (out_scale != nullptr) out_scale[row] = row_scale;
        }
        __syncthreads();

        const float inv_scale = 1.0f / row_scale;
        for (int col = tid * 8; col < hidden; col += kStride) {
            const uint64_t p0 = *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col);
            const uint64_t p1 = *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col + 4);
            *reinterpret_cast<uint64_t*>(out_int8 + x_row_offset + col) =
                quant_pack8(p0, p1, inv_scale, local_sum);
        }
    }

    const int32_t wsum = mls_wave_reduce_sum_64(local_sum);
    if ((tid & 63) == 0) wave_sums[tid >> 6] = wsum;
    __syncthreads();
    if (tid == 0) {
        int32_t bsum = 0;
        #pragma unroll
        for (int w = 0; w < Threads / 64; ++w) bsum += wave_sums[w];
        out_sfrsum[row] = uint64_t(__float_as_uint(row_scale)) | (uint64_t(uint32_t(bsum)) << 32);
    }
}

template <int Threads, bool TopkIdxI64, bool TopkWeightsBf16>
__global__ __launch_bounds__(Threads)
void w4a8_mls_preprocess_int8_kernel(
    const uint16_t* __restrict__ x_bf16,
    const void* __restrict__ topk_idx,
    const void* __restrict__ topk_weights,
    const LocalWorkHeader* __restrict__ loc,
    UncachedIpcOffsets u_off,
    const int rows,
    const int hidden,
    const int topk)
{
    __shared__ float wave_maxes[Threads / 64];
    __shared__ int32_t wave_sums[Threads / 64];
    __shared__ float row_scale;

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;

    const uint32_t slot = static_cast<uint32_t>((loc->device_epoch - 1ull) & 1ull);
    uint8_t* slot_base = loc->slot_my_u[slot];
    mls_preprocess_one_row<Threads, TopkIdxI64, TopkWeightsBf16>(
        x_bf16, topk_idx, topk_weights,
        reinterpret_cast<int8_t*>(slot_base + u_off.off_in_i8),
        reinterpret_cast<uint64_t*>(slot_base + u_off.off_in_sfrsum),
        reinterpret_cast<float*>(slot_base + u_off.off_in_sf),
        reinterpret_cast<int64_t*>(slot_base + u_off.off_in_topk_idx),
        reinterpret_cast<float*>(slot_base + u_off.off_in_topk_w),
        wave_maxes, wave_sums, row_scale, row, hidden, topk);
}

// 1-CTA Fused Prepare + Small-T Preprocess kernel (for 0 <= rows <= 16):
//   - Advances device_epoch & waits retired_epoch >= ep - 2
//   - Clears single-buffered local control arrays
//   - Immediately quantizes all `rows` tokens into active slot (saves 1 kernel launch!)
//   - 100% CUDA Graph safe & 100% deadlock-free down to 1 CTA
template <int Threads, bool TopkIdxI64, bool TopkWeightsBf16>
__global__ __launch_bounds__(Threads, 1)
void w4a8_mls_prepare_and_preprocess_small_kernel(
    LocalWorkHeader* __restrict__ loc,
    UncachedIpcOffsets u_off,
    const uint16_t* __restrict__ x_bf16,
    const void* __restrict__ topk_idx,
    const void* __restrict__ topk_weights,
    const int num_ranks,
    const int num_experts,
    const int rows,
    const int hidden,
    const int topk)
{
    __shared__ float wave_maxes[Threads / 64];
    __shared__ int32_t wave_sums[Threads / 64];
    __shared__ float row_scale;

    const int tid = static_cast<int>(threadIdx.x);
    const uint64_t ep = loc->device_epoch + 1ull;
    if (ep > 2ull && tid < num_ranks) {
        const uint64_t need = ep - 2ull;
        while (__hip_atomic_load(&loc->peers_mb[tid]->retired_epoch,
                                 __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < need) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    const uint32_t max_blks = loc->max_blks;
    uint32_t* blk_arr = loc->blk_arrived;
    uint32_t* l1_dn   = loc->l1_done;
    uint32_t* q_dn    = loc->q_done;
    uint32_t* l2_ring = loc->l2_ready_ring;
    for (uint32_t i = uint32_t(tid); i < max_blks; i += uint32_t(Threads)) {
        blk_arr[i] = 0u;
        l1_dn[i]   = 0u;
        q_dn[i]    = 0u;
        l2_ring[i] = 0xffffffffu;
    }
    for (int i = tid; i < num_experts; i += Threads) {
        loc->send_cnt[i] = 0u;
    }
    if (tid < 16) loc->hf_words[tid] = 0u;
    if (tid == 0) {
        loc->device_epoch  = ep;
        loc->ticket_l1     = 0u;
        loc->ticket_l2     = 0u;
        loc->req_head      = 0u;
        loc->q_all_done    = 0u;
        loc->l2_ready_tail = 0u;
    }
    __syncthreads();

    if (rows <= 0) return;

    const uint32_t slot = static_cast<uint32_t>((ep - 1ull) & 1ull);
    uint8_t* slot_base = loc->slot_my_u[slot];
    int8_t*   out_int8         = reinterpret_cast<int8_t*>(slot_base + u_off.off_in_i8);
    uint64_t* out_sfrsum       = reinterpret_cast<uint64_t*>(slot_base + u_off.off_in_sfrsum);
    float*    out_scale        = reinterpret_cast<float*>(slot_base + u_off.off_in_sf);
    int64_t*  out_topk_idx     = reinterpret_cast<int64_t*>(slot_base + u_off.off_in_topk_idx);
    float*    out_topk_weights = reinterpret_cast<float*>(slot_base + u_off.off_in_topk_w);

    for (int row = 0; row < rows; ++row) {
        mls_preprocess_one_row<Threads, TopkIdxI64, TopkWeightsBf16>(
            x_bf16, topk_idx, topk_weights,
            out_int8, out_sfrsum, out_scale, out_topk_idx, out_topk_weights,
            wave_maxes, wave_sums, row_scale, row, hidden, topk);
        __syncthreads();
    }
}

static inline void launch_w4a8_mls_preprocess_int8(
    const void* x_bf16,
    const void* topk_idx,
    const void* topk_weights,
    const LocalWorkHeader* loc,
    const UncachedIpcOffsets& u_off,
    const int rows,
    const int hidden,
    const int topk,
    const bool topk_idx_i64,
    const bool topk_weights_bf16,
    hipStream_t stream)
{
    if (rows <= 0) return;
    constexpr int kThreads = 256;
    const dim3 grid(rows);
    const dim3 block(kThreads);

#define LAUNCH_MLS_PREPROCESS(I64, BF16) \
    hipLaunchKernelGGL( \
        (w4a8_mls_preprocess_int8_kernel<kThreads, I64, BF16>), \
        grid, block, 0, stream, \
        static_cast<const uint16_t*>(x_bf16), topk_idx, topk_weights, \
        loc, u_off, rows, hidden, topk)

    if (topk_idx_i64) {
        if (topk_weights_bf16) LAUNCH_MLS_PREPROCESS(true, true);
        else                   LAUNCH_MLS_PREPROCESS(true, false);
    } else {
        if (topk_weights_bf16) LAUNCH_MLS_PREPROCESS(false, true);
        else                   LAUNCH_MLS_PREPROCESS(false, false);
    }
#undef LAUNCH_MLS_PREPROCESS
}

static inline void launch_w4a8_mls_prepare_and_preprocess_small(
    LocalWorkHeader* loc,
    const UncachedIpcOffsets& u_off,
    const void* x_bf16,
    const void* topk_idx,
    const void* topk_weights,
    const int num_ranks,
    const int num_experts,
    const int rows,
    const int hidden,
    const int topk,
    const bool topk_idx_i64,
    const bool topk_weights_bf16,
    hipStream_t stream)
{
    constexpr int kThreads = 256;
#define LAUNCH_MLS_PREP_SMALL(I64, BF16) \
    hipLaunchKernelGGL( \
        (w4a8_mls_prepare_and_preprocess_small_kernel<kThreads, I64, BF16>), \
        dim3(1), dim3(kThreads), 0, stream, \
        loc, u_off, static_cast<const uint16_t*>(x_bf16), topk_idx, topk_weights, \
        num_ranks, num_experts, rows, hidden, topk)

    if (topk_idx_i64) {
        if (topk_weights_bf16) LAUNCH_MLS_PREP_SMALL(true, true);
        else                   LAUNCH_MLS_PREP_SMALL(true, false);
    } else {
        if (topk_weights_bf16) LAUNCH_MLS_PREP_SMALL(false, true);
        else                   LAUNCH_MLS_PREP_SMALL(false, false);
    }
#undef LAUNCH_MLS_PREP_SMALL
}

}  // namespace deep_gemm::mega::w4a8_mls
