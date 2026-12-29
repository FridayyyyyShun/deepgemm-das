// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// BF16 MQA logits kernels (BM in {32, 64}, BN = 256) for FP32 output.

#pragma once
#include "mqa_logits/common/dispatch_config.hpp"
#include "mqa_logits/common/types.hpp"
#include "mqa_logits/common/window.hpp"
#include "mqa_logits/common/epilogue.hpp"
#include <type_traits>

namespace deepgemm::mqa::bf16 {
using common::F2;
using common::F4;
using common::I4;
using common::tail_rows;
using common::TileWindow;

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
using B4 = short __attribute__((ext_vector_type(4)));

// Rebase the descriptor at each tile to bound 32-bit byte offsets.
__device__ __forceinline__ I4 make_kv_resource(const void *tile) {
    const uint64_t address = reinterpret_cast<uint64_t>(tile);
    return {static_cast<int>(__builtin_hcu_readfirstlane(static_cast<uint32_t>(address))),
            static_cast<int>(__builtin_hcu_readfirstlane(static_cast<uint32_t>(address >> 32))),
            -1, 0x00020000};
}

__device__ __forceinline__ I4 load_kv4(I4 resource, int byte_offset) {
#if defined(__gfx936__)
    // Neighboring M tiles reuse K, so use the default cache policy on gfx936.
    constexpr bool slc = false;
#else
    constexpr bool slc = true;
#endif
    return __builtin_hcu_buffer_load_dwordx4(resource, 0, byte_offset, false, slc);
}

__device__ __forceinline__ void mmac_bf16(const B4 &a, const B4 &b, F4 &c) {
#if defined(__gfx936__) || defined(__gfx938__)
    c = __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, c);
#endif
}

__device__ __forceinline__ F4 mmac_first(const B4 &a, const B4 &b, const F4 &zero) {
    F4 result = zero;
#if defined(__gfx936__) || defined(__gfx938__)
    result = __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, zero);
#endif
    return result;
}

// In-place 2-sweep ReLU + packed FMA over K tiles of 4 floats.
template <bool IsMX, int K>
__device__ __forceinline__ void bf16_relu_fma_ip(F4 (&dot)[K], const F2 &w2, F4 *accum) {
#pragma unroll
    for (int t = 0; t < K; ++t) {
#pragma unroll
        for (int e = 0; e < 4; ++e)
            dot[t][e] = common::mmac_relu<IsMX>(dot[t][e]);
    }
    __builtin_hcu_sched_barrier(0);
#pragma unroll
    for (int t = 0; t < K; ++t) {
        accum[t].xy = __builtin_hcu_pk_fma_f32(dot[t].xy, w2, accum[t].xy);
        accum[t].zw = __builtin_hcu_pk_fma_f32(dot[t].zw, w2, accum[t].zw);
    }
}

// Bijective 2D reverse-M tile swizzle for BN=256: launches heavier causal rows
// first and improves L2 locality across adjacent M/N blocks.
__device__ __forceinline__ void swizzle_2d(int bm, int &row_begin, int &col_begin) {
    const int gm = int(gridDim.y);
    const int gn = int(gridDim.x);
    const int kGroupM = (gn <= 64) ? 16 : 4;
    const int by = int(blockIdx.y);
    const int gs = by & -kGroupM;
    const int group_m = min(kGroupM, gm - gs);
    const int t = (by - gs) * gn + int(blockIdx.x);
    if (group_m == kGroupM) {
        const int shift = (gn <= 64) ? 4 : 2;
        row_begin = (gm - 1 - (gs + (t & (kGroupM - 1)))) * bm;
        col_begin = (t >> shift) * 256;
        return;
    }
    row_begin = (gm - 1 - (gs + (t % group_m))) * bm;
    col_begin = (t / group_m) * 256;
}

// Double-buffered, branch-free BF16 MQA kernel (4 waves, BN=256, 16 KiB LDS, Occ=4):
// - D=128: BM=32, HeadBatch=1 (8 KiB/stage)
// - D=64 : BM=32, HeadBatch=2 (8 KiB/stage) or BM=64, HeadBatch=1 (H==1)
// - D=32 : BM=32, HeadBatch=4 (8 KiB/stage) or BM=64, HeadBatch={1,2} (H<=2)
template <int HeadDim, int BM, int HeadBatch, bool EvenM, bool EvenN>
__global__ __launch_bounds__(256) void tiled_opt(MqaBf16Params p) {
    static_assert(HeadDim == 32 || HeadDim == 64 || HeadDim == 128);
    static_assert(BM == 32 || BM == 64);
    static_assert(HeadBatch == 1 || HeadBatch == 2 || HeadBatch == 4);
    constexpr int BN = 256, WN = 64, NT = 4, MT = BM / 16;
    constexpr int Frags = HeadDim / 32;
    constexpr int ChunksPerRow = HeadDim / 8;
    constexpr int StageChunks = BM * HeadBatch * ChunksPerRow;
    constexpr int Copies = (StageChunks + 255) / 256;
    constexpr int StageBytes = StageChunks * 16;
    constexpr int OutputBytes = 4 * 16 * WN * 4;
    static_assert(StageChunks == 256 || StageChunks == 512, "full 256-thread utilization");
    static_assert(2 * StageBytes <= OutputBytes, "double-buffered Q fits in 16 KiB LDS");

    __shared__ __align__(16) uint8_t shared[OutputBytes];

    const int seq_len = int(p.seq_len);
    const int seq_len_kv = int(p.seq_len_kv);
    const int Heads = __builtin_hcu_readfirstlane(int(p.num_heads));
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_hcu_readfirstlane(tid >> 6);
    int row_begin, col_begin;
    swizzle_2d(BM, row_begin, col_begin);

    const int valid_m = EvenM ? BM : tail_rows<BM>(int64_t(seq_len) - row_begin);
    const int valid_n = EvenN ? BN : tail_rows<BN>(int64_t(seq_len_kv) - col_begin);
    common::RowWindow cached_window;
    const TileWindow tile =
        common::load_tile_window(p, row_begin, col_begin, valid_m, valid_n, lane, cached_window);
    const bool tile_full = tile.full;
    if (!tile.any)
        return;

    const I4 kv_resource = make_kv_resource(
        reinterpret_cast<const uint16_t *>(p.kv) + int64_t(col_begin) * HeadDim);
    B4 kr[NT][Frags * 2];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int col = col_begin + wave * WN + t * 16 + (lane % 4 * 4 + lane % 16 / 4);
#pragma unroll
        for (int d = 0; d < Frags; ++d) {
            I4 value = {};
            if (EvenN || col < seq_len_kv)
                value = load_kv4(kv_resource, (col - col_begin) * (HeadDim * 2) +
                                                  (lane / 16) * (Frags * 16) + d * 16);
            __builtin_memcpy(&kr[t][d * 2], &value, 8);
            __builtin_memcpy(&kr[t][d * 2 + 1], reinterpret_cast<const char *>(&value) + 8, 8);
        }
    }

    auto q_slot = [](int l, int frag) { return l ^ (2 * frag + ((l / 16) & 1)); };
    constexpr int SubHeadI4 = MT * Frags * 64;
    const uint16_t *q_block =
        reinterpret_cast<const uint16_t *>(p.q) + int64_t(row_begin) * Heads * HeadDim;

    int q_src[Copies], q_dst[Copies];
#pragma unroll
    for (int c = 0; c < Copies; ++c) {
        const int i = tid + c * 256;
        constexpr int RowChunks = HeadBatch * ChunksPerRow;
        const int row = i / RowChunks;
        const int rc = i % RowChunks;
        const int sub = rc / ChunksPerRow;
        const int chunk = rc % ChunksPerRow;
        const int src_row = EvenM ? row : min(row, valid_m - 1);
        const int frag = chunk % Frags;
        const int qlane = (chunk / Frags) * 16 + (row % 16);
        q_src[c] = (src_row * Heads + sub) * HeadDim * 2 + chunk * 16;
        q_dst[c] = sub * SubHeadI4 + ((row / 16) * Frags + frag) * 64 + q_slot(qlane, frag);
    }

    using WVal = std::conditional_t<HeadBatch == 4, F4,
                                    std::conditional_t<HeadBatch == 2, F2, float>>;
    const int w_row = EvenM ? (BM == 64 ? lane : min(lane, 31)) : min(lane, valid_m - 1);
    const float *w_block = p.weights + int64_t(row_begin) * p.stride_weights;
    const uint32_t w_src = uint32_t(w_row) * uint32_t(p.stride_weights) * 4u;
    auto load_w = [&](int head) -> WVal {
        const I4 wr = make_kv_resource(w_block + head);
        if constexpr (HeadBatch == 4)
            return __builtin_bit_cast(F4, __builtin_hcu_buffer_load_dwordx4(wr, 0, w_src, false, false));
        else if constexpr (HeadBatch == 2)
            return __builtin_bit_cast(F2, __builtin_hcu_buffer_load_dwordx2(wr, 0, w_src, false, false));
        else
            return __builtin_bit_cast(float, __builtin_hcu_buffer_load_dword(wr, 0, w_src, false, false));
    };
    auto load_q = [&](int head, I4 (&buf)[Copies]) {
        const I4 qr = make_kv_resource(q_block + int64_t(head) * HeadDim);
#pragma unroll
        for (int c = 0; c < Copies; ++c)
            buf[c] = __builtin_bit_cast(I4, __builtin_hcu_buffer_load_dwordx4(qr, 0, q_src[c], false, false));
    };
    auto store_q = [&](int st, const I4 (&buf)[Copies]) {
        I4 *dst = reinterpret_cast<I4 *>(shared + st * StageBytes);
#pragma unroll
        for (int c = 0; c < Copies; ++c)
            dst[q_dst[c]] = buf[c];
    };

    I4 init_q[Copies];
    load_q(0, init_q);
    WVal cur_w = load_w(0);
    store_q(0, init_q);
    F4 accum[MT][NT] = {};
    constexpr F4 zero = {0.f, 0.f, 0.f, 0.f};
    __syncthreads();

    F4 dot[NT];
    F2 pend_w2 = {0.f, 0.f};
    auto run_step = [&](auto stage_tag, auto first_tag, int head) {
        constexpr int Stage = decltype(stage_tag)::value;
        constexpr bool IsFirst = decltype(first_tag)::value;
        const int next_head = (head + HeadBatch < Heads) ? (head + HeadBatch) : head;
        I4 next_q[Copies];
        load_q(next_head, next_q);
        const I4 *st_ptr = reinterpret_cast<const I4 *>(shared + Stage * StageBytes);

#pragma unroll
        for (int sub = 0; sub < HeadBatch; ++sub) {
            float w_lane;
            if constexpr (HeadBatch == 1)
                w_lane = cur_w;
            else
                w_lane = cur_w[sub];
            const I4 *sub_ptr = st_ptr + sub * SubHeadI4;
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                I4 q_cur[Frags];
#pragma unroll
                for (int f = 0; f < Frags; ++f)
                    q_cur[f] = sub_ptr[(r * Frags + f) * 64 + q_slot(lane, f)];
                const float wr = __builtin_bit_cast(
                    float, __builtin_amdgcn_ds_bpermute(
                               (r * 16 + (lane & 15)) * 4, __builtin_bit_cast(int, w_lane)));
                if (sub == HeadBatch - 1 && r == MT - 1) {
                    store_q(Stage ^ 1, next_q);
                    cur_w = load_w(next_head);
                }
                if (!(IsFirst && sub == 0 && r == 0)) {
                    const int prev_r = (r == 0) ? (MT - 1) : (r - 1);
                    bf16_relu_fma_ip<false>(dot, pend_w2, accum[prev_r]);
                    __builtin_hcu_sched_barrier(0);
                }
                pend_w2 = F2{wr, wr};
                __builtin_hcu_sched_barrier(0);
#pragma unroll
                for (int f = 0; f < Frags; ++f) {
                    B4 q0, q1;
                    __builtin_memcpy(&q0, &q_cur[f], 8);
                    __builtin_memcpy(&q1, reinterpret_cast<const char *>(&q_cur[f]) + 8, 8);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (f == 0)
                            dot[t] = mmac_first(q0, kr[t][0], zero);
                        else
                            mmac_bf16(q0, kr[t][f * 2], dot[t]);
                    }
                    __builtin_hcu_sched_barrier(0);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        mmac_bf16(q1, kr[t][f * 2 + 1], dot[t]);
                    __builtin_hcu_sched_barrier(0);
                }
            }
        }
        __syncthreads();
    };

    run_step(std::integral_constant<int, 0>{}, std::integral_constant<bool, true>{}, 0);
    if (HeadBatch < Heads)
        run_step(std::integral_constant<int, 1>{}, std::integral_constant<bool, false>{}, HeadBatch);
#pragma unroll 1
    for (int h = 2 * HeadBatch; h < Heads; h += 2 * HeadBatch) {
        run_step(std::integral_constant<int, 0>{}, std::integral_constant<bool, false>{}, h);
        if (h + HeadBatch < Heads)
            run_step(std::integral_constant<int, 1>{}, std::integral_constant<bool, false>{}, h + HeadBatch);
    }
    bf16_relu_fma_ip<false>(dot, pend_w2, accum[MT - 1]);

    constexpr int Slots = WN / 4;
    auto swizzle = [](int row) { return row & (Slots - 1); };
    using LdsF4 = F4 __attribute__((address_space(3)));
    const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(shared));
    auto *output = reinterpret_cast<LdsF4 *>(uintptr_t(lds_base)) + wave * 16 * Slots;
    auto write_output = [&](auto aligned_full_tag, int start) {
        constexpr bool AlignedFull = decltype(aligned_full_tag)::value;
        constexpr int RowsPerPacket = 64 / Slots;
        const int producer_row = lane & 15;
        const int consumer_group = lane / Slots;
        const int out_col = col_begin + wave * WN + 4 * (lane % Slots);
        const int64_t stride = p.stride_logits;
        const int64_t base = (int64_t(row_begin) + consumer_group) * stride + out_col - start;
#pragma unroll
        for (int r = 0; r < MT; ++r) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
                output[producer_row * Slots + ((t * 4 + (lane >> 4)) ^ swizzle(producer_row))] =
                    accum[r][t];
            __builtin_hcu_sched_barrier(0);
            __builtin_hcu_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_hcu_sched_barrier(0);
#pragma unroll
            for (int packet = 0; packet < NT; ++packet) {
                const int consumer_row = packet * RowsPerPacket + consumer_group;
                const F4 result =
                    output[consumer_row * Slots + ((lane % Slots) ^ swizzle(consumer_row))];
                if constexpr (AlignedFull) {
                    auto *dst = __builtin_assume_aligned(
                        p.logits + base + (r * 16 + packet * RowsPerPacket) * stride, 16);
                    __builtin_memcpy(dst, &result, sizeof(result));
                } else if (EvenM || row_begin + r * 16 + packet * RowsPerPacket < seq_len) {
                    const int out_row = row_begin + r * 16 + consumer_row;
                    const auto bounds = common::shuffle_row_window(
                        cached_window, r * 16 + consumer_row, tile_full);
                    if ((EvenM || out_row < seq_len) && (EvenN || out_col < seq_len_kv))
                        common::store_logits4(p, out_row, out_col, result, bounds, tile_full);
                }
            }
            __builtin_hcu_sched_barrier(0);
            __builtin_hcu_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_hcu_sched_barrier(0);
        }
    };

    if constexpr (EvenM && EvenN) {
        const int start = __builtin_hcu_readfirstlane(cached_window.start);
        const bool aligned_start = (start & 3) == 0 &&
            __ballot(lane < BM && cached_window.start != start) == 0;
        if (tile_full && aligned_start) {
            write_output(std::true_type{}, start);
            return;
        }
    }
    write_output(std::false_type{}, 0);
}

#endif
} // namespace deepgemm::mqa::bf16
