// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "mqa_logits/common/types.hpp"
#include "mqa_logits/common/window.hpp"
#include "mqa_logits/common/epilogue.hpp"
#include "mqa_logits/common/params.hpp"
#include <type_traits>

namespace deepgemm::mqa::int8 {
using common::F4;
using common::I2;
using common::I4;
using common::tail_rows;
using common::TileWindow;

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
using F2 = float __attribute__((ext_vector_type(2)));

template <class Vector, class Scalar>
__device__ __forceinline__ Vector load_aligned4(const Scalar *src) {
    Vector value;
    const auto *aligned = static_cast<const Scalar *>(__builtin_assume_aligned(src, 4));
    __builtin_memcpy(&value, aligned, sizeof(value));
    return value;
}

__device__ __forceinline__ I4 make_kv_resource(const void *tile) {
    const uint64_t address = reinterpret_cast<uint64_t>(tile);
    return {static_cast<int>(__builtin_hcu_readfirstlane(static_cast<uint32_t>(address))),
            static_cast<int>(__builtin_hcu_readfirstlane(static_cast<uint32_t>(address >> 32))),
            -1, 0x00020000};
}

__device__ __forceinline__ void mmac_i8(const I2 &a, const I2 &b, I4 &c) {
#if defined(__gfx936__) || defined(__gfx938__)
    c = __builtin_hcu_mmac_i32_16x16x32_i8(a, b, c);
#endif
}

// For signed INT8 and D<=128, every partial dot is in [-2^21, 2^21].
// Adding its integer value to these bits keeps the FP32 exponent unchanged,
// so bit_cast<float>(biased_dot) - 1.5*2^23 is exact. Clamp before subtracting.
constexpr int kDotBias = 0x4b400000;
constexpr float kDotBiasValue = 12582912.0f;
static_assert(128 * 128 * 128 < (1 << 22));

__device__ __forceinline__ I4 dot_init() {
    return I4{kDotBias, kDotBias, kDotBias, kDotBias};
}

__device__ __forceinline__ F4 pk_mul4(F4 a, F4 b) {
    F4 result;
    result.xy = __builtin_hcu_pk_mul_f32(a.xy, b.xy);
    result.zw = __builtin_hcu_pk_mul_f32(a.zw, b.zw);
    return result;
}

// Bijective 2D reverse-M tile swizzle: launches heavier causal rows first for small shapes.
__device__ __forceinline__ void swizzle_2d(int bm, int &row_begin, int &col_begin) {
    const int gm = int(gridDim.y);
    const int gn = int(gridDim.x);
    const int kGroupM = (gn <= 64) ? 16 : 4;
    const int by = int(blockIdx.y);
    const int group = by / kGroupM;
    const int gs = group * kGroupM;
    const int group_m = min(kGroupM, gm - gs);
    const int t = (by - gs) * gn + int(blockIdx.x);
    row_begin = (gm - 1 - (gs + (t % group_m))) * bm;
    col_begin = (t / group_m) * 256;
}

// 3-sweep hazard-free in-place ReLU + debias + weighted FMA across all NT=4 tiles.
template <int NT, bool FreeRelu>
__device__ __forceinline__ void relu_weighted_sum_4tiles(
    I4 (&dot)[NT], float w, const F2 &neg_bias, F4 (&accum)[NT]) {
    F2 weight = {w, w};
    // Pin packed F2{w, w} into a contiguous VGPR pair before the 4-tile pk_fma
    // sweep; sched_barrier cannot prevent constant/pair splitting (-0.6%..-1.0%).
    asm("" : "+v"(weight));
    F4 df[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int e = 0; e < 4; ++e)
            dot[t][e] = max(dot[t][e], kDotBias);
        df[t] = __builtin_bit_cast(F4, dot[t]);
    }
    if constexpr (!FreeRelu)
        __builtin_hcu_sched_barrier(0);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        df[t].xy = __builtin_hcu_pk_add_f32(df[t].xy, neg_bias);
        df[t].zw = __builtin_hcu_pk_add_f32(df[t].zw, neg_bias);
    }
    if constexpr (!FreeRelu)
        __builtin_hcu_sched_barrier(0);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        accum[t].xy = __builtin_hcu_pk_fma_f32(df[t].xy, weight, accum[t].xy);
        accum[t].zw = __builtin_hcu_pk_fma_f32(df[t].zw, weight, accum[t].zw);
    }
}

// INT8 MQA logits kernel (BM in {32, 64}, BN = 256, 16 KiB LDS, Occ = 4 blk/CU):
// - 8 KiB/stage double-buffered Q with multi-head batching (HB=1/2/4)
// - Hazard-free 3-sweep ReLU + debias + FMA with resident bias VGPRs
// - Overlapped store_q before last row + per-sub/barrier deferred last-row ReLU+FMA
template <int HeadDim, int BM, int HeadBatch, bool UseSwiz2D, bool EvenM, bool EvenN>
__global__ __launch_bounds__(256) void tiled_opt(MqaInt8Params p) {
    static_assert(HeadDim == 32 || HeadDim == 64 || HeadDim == 128);
    static_assert(BM == 32 || BM == 64);
    static_assert(HeadBatch == 1 || HeadBatch == 2 || HeadBatch == 4);
    constexpr int BN = 256, WN = 64, NT = 4, MT = BM / 16;
    constexpr bool IsD32 = (HeadDim == 32);
    constexpr bool IsBatchedD32 = (IsD32 && HeadBatch >= 4);
    constexpr bool FreeRelu = (HeadDim == 128);
    using KPacket = std::conditional_t<IsD32, I2, I4>;
    using LoadPacket = std::conditional_t<IsD32 && !IsBatchedD32, I2, I4>;
    constexpr int KPacketBytes = int(sizeof(KPacket));
    constexpr int LoadBytes = int(sizeof(LoadPacket));
    constexpr int Halves = IsD32 ? 1 : HeadDim / 64;
    constexpr int DSteps = HeadDim / 32;
    constexpr int SubHeadBytes = BM * HeadDim;
    constexpr int StageBytes = HeadBatch * SubHeadBytes;
    constexpr int TileStageBytes = 64 * KPacketBytes;
    constexpr int OutputBytes = 4 * 16 * WN * 4;
    static_assert(2 * StageBytes <= OutputBytes, "two stages fit in 16 KiB output scratch");

    __shared__ __align__(16) int8_t shared[OutputBytes];

    const int seq_len = int(p.seq_len);
    const int seq_len_kv = int(p.seq_len_kv);
    const int Heads = __builtin_hcu_readfirstlane(int(p.num_heads));
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_hcu_readfirstlane(tid >> 6);
    int row_begin, col_begin;
    if constexpr (UseSwiz2D) {
        swizzle_2d(BM, row_begin, col_begin);
    } else {
        row_begin = int(blockIdx.y) * BM;
        col_begin = int((blockIdx.x + blockIdx.y) % gridDim.x) * BN;
    }

    const int valid_m = EvenM ? BM : tail_rows<BM>(int64_t(seq_len) - row_begin);
    const int valid_n = EvenN ? BN : tail_rows<BN>(int64_t(seq_len_kv) - col_begin);
    common::RowWindow cached_window;
    const TileWindow tile =
        common::load_tile_window(p, row_begin, col_begin, valid_m, valid_n, lane, cached_window);
    const bool tile_full = tile.full;
    if (!tile.any)
        return;

    const I4 kv_resource = make_kv_resource(p.kv + int64_t(col_begin) * HeadDim);
    const int key = (lane % 4) * 4 + (lane % 16) / 4;
    KPacket kr[NT][Halves];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int col = col_begin + wave * WN + t * 16 + key;
#pragma unroll
        for (int half = 0; half < Halves; ++half) {
            kr[t][half] = KPacket{};
            if (EvenN || col < seq_len_kv) {
                const int off = (col - col_begin) * HeadDim +
                                (lane / 16) * (Halves * KPacketBytes) + half * KPacketBytes;
                if constexpr (IsD32)
                    kr[t][half] = __builtin_bit_cast(
                        I2, __builtin_hcu_buffer_load_dwordx2(kv_resource, 0, off, false, true));
                else
                    kr[t][half] = __builtin_bit_cast(
                        I4, __builtin_hcu_buffer_load_dwordx4(kv_resource, 0, off, false, true));
            }
        }
    }

    constexpr int Slots = WN / 4;
    const int out_col = col_begin + wave * WN + 4 * (lane % Slots);
    F4 scale = {0.f, 0.f, 0.f, 0.f};
    if (EvenN || out_col + 3 < seq_len_kv)
        scale = load_aligned4<F4>(p.kv_sf + out_col);
    else {
#pragma unroll
        for (int e = 0; e < 4; ++e)
            if (out_col + e < seq_len_kv)
                scale[e] = p.kv_sf[out_col + e];
    }

    F4 accum[MT][NT] = {};
    constexpr int RowLoadChunks = (HeadBatch * HeadDim) / LoadBytes;
    constexpr int Copies = (BM * RowLoadChunks + 255) / 256;
    const int8_t *q_block =
        reinterpret_cast<const int8_t *>(p.q) + int64_t(row_begin) * Heads * HeadDim;
    auto q_slot = [](int l, int half) { return l ^ (2 * (l / 16) + half); };

    int q_src[Copies], q_dst0[Copies], q_dst1[Copies];
#pragma unroll
    for (int c = 0; c < Copies; ++c) {
        const int i = tid + c * 256;
        const int r = i / RowLoadChunks;
        const int ch = i % RowLoadChunks;
        const int src_row = EvenM ? r : min(r, valid_m - 1);
        q_src[c] = src_row * Heads * HeadDim + ch * LoadBytes;
        if constexpr (IsBatchedD32) {
            const int sub = ch / 2;
            const int pair = ch % 2;
            const int g0 = pair * 2;
            const int g1 = pair * 2 + 1;
            q_dst0[c] = sub * SubHeadBytes + ((r / 16) * 64 + q_slot(g0 * 16 + r % 16, 0)) * 8;
            q_dst1[c] = sub * SubHeadBytes + ((r / 16) * 64 + q_slot(g1 * 16 + r % 16, 0)) * 8;
        } else {
            constexpr int ChunksPerHead = HeadDim / LoadBytes;
            const int sub = ch / ChunksPerHead;
            const int chunk = ch % ChunksPerHead;
            const int half = chunk % Halves;
            const int g = chunk / Halves;
            q_dst0[c] = sub * SubHeadBytes +
                        ((r / 16 * Halves + half) * 64 + q_slot(g * 16 + r % 16, half)) * LoadBytes;
            q_dst1[c] = 0;
        }
    }

    auto load_q = [&](int group, LoadPacket (&q)[Copies]) {
        const I4 qr = make_kv_resource(q_block + int64_t(group) * HeadDim);
#pragma unroll
        for (int c = 0; c < Copies; ++c) {
            if constexpr (sizeof(LoadPacket) == 8)
                q[c] = __builtin_bit_cast(
                    I2, __builtin_hcu_buffer_load_dwordx2(qr, 0, q_src[c], false, false));
            else
                q[c] = __builtin_bit_cast(
                    I4, __builtin_hcu_buffer_load_dwordx4(qr, 0, q_src[c], false, false));
        }
    };
    auto store_q = [&](int stage, const LoadPacket (&q)[Copies]) {
        int8_t *base = shared + stage * StageBytes;
#pragma unroll
        for (int c = 0; c < Copies; ++c) {
            if constexpr (IsBatchedD32) {
                *reinterpret_cast<I2 *>(base + q_dst0[c]) = I2{q[c][0], q[c][1]};
                *reinterpret_cast<I2 *>(base + q_dst1[c]) = I2{q[c][2], q[c][3]};
            } else {
                *reinterpret_cast<LoadPacket *>(base + q_dst0[c]) = q[c];
            }
        }
    };

    I4 dot_bias = dot_init();
    F2 neg_bias = {-kDotBiasValue, -kDotBiasValue};
    // Pin resident bias constants in VGPRs: sched_barrier does not prevent LLVM IR
    // constant rematerialization (v_mov_b64 + hazard s_nop in hot loop, -0.6%..-1.0%).
    asm("" : "+v"(dot_bias), "+v"(neg_bias));

    using WVal = std::conditional_t<HeadBatch == 4, F4,
                 std::conditional_t<HeadBatch == 2, F2, float>>;
    const int w_row = EvenM ? ((BM == 64) ? lane : min(lane, 31)) : min(lane, valid_m - 1);
    const float *w_block = p.weights + int64_t(row_begin) * p.stride_weights;
    const int w_src = w_row * int(p.stride_weights) * 4;
    auto load_weight = [&](int h) -> WVal {
        const I4 wr = make_kv_resource(w_block + h);
        if constexpr (HeadBatch == 4)
            return __builtin_bit_cast(F4, __builtin_hcu_buffer_load_dwordx4(wr, 0, w_src, false, false));
        else if constexpr (HeadBatch == 2)
            return __builtin_bit_cast(F2, __builtin_hcu_buffer_load_dwordx2(wr, 0, w_src, false, false));
        else
            return __builtin_bit_cast(float, __builtin_hcu_buffer_load_dword(wr, 0, w_src, false, false));
    };

    {
        LoadPacket q[Copies] = {};
        load_q(0, q);
        store_q(0, q);
    }
    WVal weight = load_weight(0);
    __syncthreads();

    auto do_mmac = [&](const KPacket (&qv)[Halves], I4 (&dot)[NT]) {
#pragma unroll
        for (int d = 0; d < DSteps; ++d) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                I2 qr, kv;
                if constexpr (IsD32) {
                    qr = qv[0];
                    kv = kr[t][0];
                } else {
                    const I4 &qd = qv[d / 2];
                    const I4 &kd = kr[t][d / 2];
                    qr = (d & 1) ? I2{qd[2], qd[3]} : I2{qd[0], qd[1]};
                    kv = (d & 1) ? I2{kd[2], kd[3]} : I2{kd[0], kd[1]};
                }
                if (d == 0)
                    dot[t] = __builtin_hcu_mmac_i32_16x16x32_i8(qr, kv, dot_bias);
                else
                    mmac_i8(qr, kv, dot[t]);
            }
            __builtin_hcu_sched_barrier(0);
        }
    };

    I4 pend_dot[NT];
    float pend_w = 0.f;

    auto head_step = [&](auto stage_tag, auto first_tag, int h) {
        constexpr int Stage = decltype(stage_tag)::value;
        constexpr bool IsFirst = decltype(first_tag)::value;
        const int next = h + HeadBatch < Heads ? h + HeadBatch : h;
        LoadPacket next_q[Copies] = {};
        load_q(next, next_q);
        const WVal next_weight = load_weight(next);
        const int8_t *stage = shared + Stage * StageBytes;

#pragma unroll
        for (int sub = 0; sub < HeadBatch; ++sub) {
            float wl;
            if constexpr (HeadBatch == 1)
                wl = weight;
            else
                wl = weight[sub];
            const int8_t *sub_stage = stage + sub * SubHeadBytes;
            auto read_q = [&](int r, KPacket (&q)[Halves]) {
#pragma unroll
                for (int half = 0; half < Halves; ++half)
                    q[half] = *reinterpret_cast<const KPacket *>(
                        sub_stage + (r * Halves + half) * TileStageBytes +
                        q_slot(lane, half) * KPacketBytes);
            };
            auto read_w = [&](int r) {
                return __builtin_bit_cast(
                    float, __builtin_amdgcn_ds_bpermute((r * 16 + (lane & 15)) * 4,
                                                        __builtin_bit_cast(int, wl)));
            };
            KPacket q[2][Halves];
            float w[2];
            read_q(0, q[0]);
            w[0] = read_w(0);
            if (!(IsFirst && sub == 0)) {
                relu_weighted_sum_4tiles<NT, FreeRelu>(pend_dot, pend_w, neg_bias, accum[MT - 1]);
                __builtin_hcu_sched_barrier(0);
            }
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                const int cur = r & 1;
                if (r + 1 < MT) {
                    read_q(r + 1, q[cur ^ 1]);
                    w[cur ^ 1] = read_w(r + 1);
                }
                if (sub == HeadBatch - 1 && r == MT - 1)
                    store_q(Stage ^ 1, next_q);
                I4 dot[NT];
                do_mmac(q[cur], dot);
                if (r == MT - 1) {
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        pend_dot[t] = dot[t];
                    pend_w = w[cur];
                } else {
                    relu_weighted_sum_4tiles<NT, FreeRelu>(dot, w[cur], neg_bias, accum[r]);
                    __builtin_hcu_sched_barrier(0);
                }
            }
        }
        __syncthreads();
        weight = next_weight;
    };

    head_step(std::integral_constant<int, 0>{}, std::integral_constant<bool, true>{}, 0);
    if (HeadBatch < Heads)
        head_step(std::integral_constant<int, 1>{}, std::integral_constant<bool, false>{}, HeadBatch);
#pragma unroll 1
    for (int h = 2 * HeadBatch; h < Heads; h += 2 * HeadBatch) {
        head_step(std::integral_constant<int, 0>{}, std::integral_constant<bool, false>{}, h);
        if (h + HeadBatch < Heads)
            head_step(std::integral_constant<int, 1>{}, std::integral_constant<bool, false>{}, h + HeadBatch);
    }
    relu_weighted_sum_4tiles<NT, FreeRelu>(pend_dot, pend_w, neg_bias, accum[MT - 1]);

    auto swizzle = [](int row) { return row & (Slots - 1); };
    using LdsF4 = F4 __attribute__((address_space(3)));
    const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(shared));
    auto *output = reinterpret_cast<LdsF4 *>(uintptr_t(lds_base)) + wave * 16 * Slots;
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        const int producer_row = lane & 15;
#pragma unroll
        for (int t = 0; t < NT; ++t)
            output[producer_row * Slots + ((t * 4 + (lane >> 4)) ^ swizzle(producer_row))] =
                accum[r][t];
        __builtin_hcu_sched_barrier(0);
        __builtin_hcu_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_hcu_sched_barrier(0);
#pragma unroll
        for (int packet = 0; packet < NT; ++packet) {
            const int consumer_row = packet * (64 / Slots) + lane / Slots;
            const F4 value =
                output[consumer_row * Slots + ((lane % Slots) ^ swizzle(consumer_row))];
            const int out_row = row_begin + r * 16 + consumer_row;
            common::RowWindow bounds{};
            if (EvenM || row_begin + r * 16 + packet * (64 / Slots) < seq_len)
                bounds = common::shuffle_row_window(
                    cached_window, r * 16 + consumer_row, tile_full);
            if ((EvenM || out_row < seq_len) && (EvenN || out_col < seq_len_kv)) {
                const F4 result = pk_mul4(value, scale);
                common::store_logits4(p, out_row, out_col, result, bounds, tile_full);
            }
        }
        __builtin_hcu_sched_barrier(0);
        __builtin_hcu_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_hcu_sched_barrier(0);
    }
}

#endif
} // namespace deepgemm::mqa::int8
