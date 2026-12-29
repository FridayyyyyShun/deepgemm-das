// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "mqa_logits/common/types.hpp"
#include "mqa_logits/common/window.hpp"
#include "mqa_logits/common/epilogue.hpp"
#include "mqa_logits/common/params.hpp"
#include <type_traits>

namespace deepgemm::mqa::fp8 {
using common::F2;
using common::F4;
using common::I2;
using common::I4;
using common::tail_rows;
using common::TileWindow;

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)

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

__device__ __forceinline__ F4 pk_mul(F4 a, F4 b) {
    F4 result;
    result.xy = __builtin_hcu_pk_mul_f32(a.xy, b.xy);
    result.zw = __builtin_hcu_pk_mul_f32(a.zw, b.zw);
    return result;
}

// Within a group of query tiles, schedule the longer causal windows first.
__device__ __forceinline__ void swizzle_tile_mn(int &row_begin, int &col_begin) {
    const int gm = int(gridDim.y);
    const int gn = int(gridDim.x);
    const int group_size = gn <= 64 ? 16 : 4;
    const int by = int(blockIdx.y);
    const int base = by / group_size * group_size;
    const int count = min(group_size, gm - base);
    const int tile = (by - base) * gn + int(blockIdx.x);
    row_begin = (gm - 1 - (base + tile % count)) * 64;
    col_begin = (tile / count) * 256;
}

template <bool EvenN>
__device__ __forceinline__ F4 load_scale_buffer(const float *scale, int col, int seq_len_kv) {
    if (!scale)
        return F4{1.f, 1.f, 1.f, 1.f};
    if (EvenN || col + 3 < seq_len_kv)
        return load_aligned4<F4>(scale + col);
    F4 value = {};
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (col + i < seq_len_kv)
            value[i] = scale[col + i];
    return value;
}

__device__ __forceinline__ F4 mmac_lit_i2(I2 a, I2 b, F4 c) {
    return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(a, b, c, true, false);
}

template <bool IsMX, int K>
__device__ __forceinline__ void relu_weighted_sum_4tiles(F4 (&dot)[K], float w, F4 (&accum)[K]) {
    F2 weight = {w, w};
    asm("" : "+v"(weight));
#pragma unroll
    for (int t = 0; t < K; ++t) {
#pragma unroll
        for (int e = 0; e < 4; ++e)
            dot[t][e] = common::mmac_relu<IsMX>(dot[t][e]);
    }
    __builtin_hcu_sched_barrier(0);
#pragma unroll
    for (int t = 0; t < K; ++t) {
        accum[t].xy = __builtin_hcu_pk_fma_f32(dot[t].xy, weight, accum[t].xy);
        accum[t].zw = __builtin_hcu_pk_fma_f32(dot[t].zw, weight, accum[t].zw);
    }
}

// Each 16-byte MX K packet pairs two 8-byte slices from consecutive groups.
// A wave reads 16 keys and four slices per key as one contiguous block.
// The producer, the main kernel and Q-row repair share this byte offset.
template <int HeadDim, class Index>
__device__ __forceinline__ Index mx_k_offset(Index row, int group, int byte) {
    const int slice = group / 2 * 4 + byte / 8;
    return row / 16 * (16 * HeadDim) + (slice * 16 + row % 16) * 16 + group % 2 * 8;
}

// Ordinary FP8 and the MX single-scale stage share this wave64 kernel.
// Four waves share a double-buffered Q tile. Each wave keeps 64 keys in registers.
template <int HeadDim, int HeadBatch, bool EvenM, bool EvenN, bool Bf16Out, class Params>
__global__ __launch_bounds__(256) void mqa_fp8_64x256_kernel(Params p) {
    constexpr int BM = 64;
    constexpr bool IsMX = !std::is_same_v<Params, MqaFp8Params>;
    static_assert(!Bf16Out || IsMX);
    if constexpr (IsMX) {
        if (__builtin_expect(__builtin_hcu_readfirstlane(*p.fallback_flag) != 0, false))
            return;
    }
    static_assert(HeadDim == 32 || HeadDim == 64 || HeadDim == 128);
    static_assert(HeadBatch == 1 || HeadBatch * HeadDim == 128);
    constexpr int BN = 256, WN = 64, NT = 4, MT = BM / 16;
    constexpr bool IsD32 = (HeadDim == 32);
    using QPacket = std::conditional_t<IsD32, I2, I4>;
    using LoadPacket = std::conditional_t<HeadBatch * HeadDim == 32, I2, I4>;
    constexpr int QPacketBytes = int(sizeof(QPacket));
    constexpr int LoadBytes = int(sizeof(LoadPacket));
    constexpr int Halves = IsD32 ? 1 : HeadDim / 64;
    constexpr int DSteps = HeadDim / 32;
    constexpr int SubHeadBytes = BM * HeadDim;
    constexpr int StageBytes = HeadBatch * SubHeadBytes;
    constexpr int TileStageBytes = 64 * QPacketBytes;
    constexpr int OutputBytes = BN * 16 * sizeof(float);
    static_assert(2 * StageBytes <= OutputBytes, "two stages fit in 16 KiB output scratch");

    __shared__ __align__(16) uint8_t shared[OutputBytes];

    const int seq_len = int(p.seq_len);
    const int seq_len_kv = int(p.seq_len_kv);
    const int Heads = __builtin_hcu_readfirstlane(int(p.num_heads));
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_hcu_readfirstlane(tid >> 6);
    int row_begin, col_begin;
    swizzle_tile_mn(row_begin, col_begin);

    const int valid_m = EvenM ? BM : tail_rows<BM>(int64_t(seq_len) - row_begin);
    const int valid_n = EvenN ? BN : tail_rows<BN>(int64_t(seq_len_kv) - col_begin);
    common::RowWindow cached_window;
    const TileWindow tile =
        common::load_tile_window(p, row_begin, col_begin, valid_m, valid_n, lane, cached_window);
    const bool tile_full = tile.full;
    if (!tile.any)
        return;

    const I4 kv_resource = make_kv_resource(p.kv + int64_t(col_begin) * HeadDim);
    // One MMAC consumes eight bytes from each lane of a 32-channel group.
    // Preserve the group order: interleaving channels changes FP32 rounding.
    const int key = lane & 15;
    I2 kr[NT][DSteps];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int col = col_begin + wave * WN + t * 16 + key;
        // Lanes paired by XOR 16 use the same key. Clamp the N tail before
        // loading so all lanes can participate in the shuffle below.
        const int row = (EvenN ? col : min(col, seq_len_kv - 1)) - col_begin;
        if constexpr (IsD32) {
            const int off = row * HeadDim + (lane / 16) * 8;
            kr[t][0] = __builtin_bit_cast(
                I2, __builtin_hcu_buffer_load_dwordx2(kv_resource, 0, off, false, false));
        } else {
            const bool hi = (lane & 16) != 0;
#pragma unroll
            for (int d = 0; d < DSteps; d += 2) {
                const int off = IsMX ? mx_k_offset<HeadDim>(row, d, (lane / 16) * 8)
                                     : row * HeadDim + (d + hi) * 32 + (lane / 32) * 16;
                const I4 v = __builtin_bit_cast(
                    I4, __builtin_hcu_buffer_load_dwordx4(kv_resource, 0, off, false, false));
                if constexpr (IsMX) {
                    kr[t][d] = I2{v[0], v[1]};
                    kr[t][d + 1] = I2{v[2], v[3]};
                } else {
                    // Exchange the middle two halves of the paired 16-byte loads.
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int other = __shfl_xor(hi ? v[j] : v[j + 2], 16);
                        kr[t][d][j] = hi ? other : v[j];
                        kr[t][d + 1][j] = hi ? v[j + 2] : other;
                    }
                }
            }
        }
    }

    constexpr int Slots = WN / 4;
    const int out_col = col_begin + wave * WN + 4 * (lane % Slots);
    const F4 scale = load_scale_buffer<EvenN>(p.kv_sf, out_col, seq_len_kv);

    F4 accum[MT][NT] = {};
    constexpr int RowLoadChunks = (HeadBatch * HeadDim) / LoadBytes;
    static_assert(BM * RowLoadChunks % 256 == 0);
    constexpr int Copies = BM * RowLoadChunks / 256;
    const uint8_t *q_block = p.q + int64_t(row_begin) * Heads * HeadDim;
    // Pair adjacent groups in LDS so a single 16-byte read feeds two MMACs.
    auto q_slot = [](int l, int half) { return l ^ (2 * (l / 16) + half); };

    int q_src[Copies], q_dst0[Copies], q_dst1[Copies];
#pragma unroll
    for (int c = 0; c < Copies; ++c) {
        const int i = tid + c * 256;
        const int r = i / RowLoadChunks;
        const int ch = i % RowLoadChunks;
        const int src_row = EvenM ? r : min(r, valid_m - 1);
        q_src[c] = src_row * Heads * HeadDim + ch * LoadBytes;
        constexpr int ChunksPerHead = HeadDim / LoadBytes;
        const int sub = ch / ChunksPerHead;
        const int byte = (ch % ChunksPerHead) * LoadBytes;
        const int half = byte / 64;
        const int slice = (byte % 32) / 8;
        const int offset = sub * SubHeadBytes + (r / 16 * Halves + half) * TileStageBytes
                         + (byte / 32 % 2) * 8;
        q_dst0[c] = offset + q_slot(slice * 16 + r % 16, half) * QPacketBytes;
        if constexpr (LoadBytes == 16)
            q_dst1[c] = offset + q_slot((slice + 1) * 16 + r % 16, half) * QPacketBytes;
    }

    auto load_q = [&](int group, LoadPacket (&q)[Copies]) {
        const I4 qr = make_kv_resource(q_block + int64_t(group) * HeadDim);
#pragma unroll
        for (int c = 0; c < Copies; ++c) {
            if constexpr (LoadBytes == 8)
                q[c] = __builtin_bit_cast(
                    I2, __builtin_hcu_buffer_load_dwordx2(qr, 0, q_src[c], false, false));
            else
                q[c] = __builtin_bit_cast(
                    I4, __builtin_hcu_buffer_load_dwordx4(qr, 0, q_src[c], false, false));
        }
    };
    auto store_q = [&](int stage, const LoadPacket (&q)[Copies]) {
        uint8_t *base = shared + stage * StageBytes;
#pragma unroll
        for (int c = 0; c < Copies; ++c) {
            if constexpr (LoadBytes == 16) {
                *reinterpret_cast<I2 *>(base + q_dst0[c]) = I2{q[c][0], q[c][1]};
                *reinterpret_cast<I2 *>(base + q_dst1[c]) = I2{q[c][2], q[c][3]};
            } else {
                *reinterpret_cast<LoadPacket *>(base + q_dst0[c]) = q[c];
            }
        }
    };

    F4 zero_acc = {};
    asm("" : "+v"(zero_acc));

    using WVal = std::conditional_t<HeadBatch == 4, F4,
                 std::conditional_t<HeadBatch == 2, F2, float>>;
    const int w_row = EvenM ? lane : min(lane, valid_m - 1);
    const float *w_block = p.weights + int64_t(row_begin) * p.stride_weights;
    const uint32_t w_src = uint32_t(w_row) * uint32_t(p.stride_weights) * 4;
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

    auto do_mmac = [&](const QPacket (&qv)[Halves], F4 (&dot)[NT]) {
#pragma unroll
        for (int d = 0; d < DSteps; ++d) {
            I2 qr;
            if constexpr (IsD32) {
                qr = qv[0];
            } else {
                const I4 &qd = qv[d / 2];
                qr = (d & 1) ? I2{qd[2], qd[3]} : I2{qd[0], qd[1]};
            }
#pragma unroll
            for (int t = 0; t < NT; ++t)
                dot[t] = mmac_lit_i2(qr, kr[t][d], d == 0 ? zero_acc : dot[t]);
            __builtin_hcu_sched_barrier(0);
        }
    };

    F4 pend_dot[NT];
    float pend_w = 0.f;

    auto head_step = [&](auto stage_tag, auto first_tag, int h) {
        constexpr int Stage = decltype(stage_tag)::value;
        constexpr bool IsFirst = decltype(first_tag)::value;
        const int next = h + HeadBatch < Heads ? h + HeadBatch : h;
        LoadPacket next_q[Copies] = {};
        load_q(next, next_q);
        const WVal next_weight = load_weight(next);
        const uint8_t *stage = shared + Stage * StageBytes;

#pragma unroll
        for (int sub = 0; sub < HeadBatch; ++sub) {
            float wl;
            if constexpr (HeadBatch == 1)
                wl = weight;
            else
                wl = weight[sub];
            const uint8_t *sub_stage = stage + sub * SubHeadBytes;
            auto read_q = [&](int r, QPacket (&q)[Halves]) {
#pragma unroll
                for (int half = 0; half < Halves; ++half)
                    q[half] = *reinterpret_cast<const QPacket *>(
                        sub_stage + (r * Halves + half) * TileStageBytes +
                        q_slot(lane, half) * QPacketBytes);
            };
            auto read_w = [&](int r) {
                return __builtin_bit_cast(
                    float, __builtin_amdgcn_ds_bpermute((r * 16 + (lane & 15)) * 4,
                                                        __builtin_bit_cast(int, wl)));
            };
            QPacket q[2][Halves];
            float w[2];
            read_q(0, q[0]);
            w[0] = read_w(0);
            if (!(IsFirst && sub == 0)) {
                relu_weighted_sum_4tiles<IsMX>(pend_dot, pend_w, accum[MT - 1]);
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
                F4 dot[NT];
                do_mmac(q[cur], dot);
                if (r == MT - 1) {
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        pend_dot[t] = dot[t];
                    pend_w = w[cur];
                } else {
                    relu_weighted_sum_4tiles<IsMX>(dot, w[cur], accum[r]);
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
    relu_weighted_sum_4tiles<IsMX>(pend_dot, pend_w, accum[MT - 1]);

    using LdsF4 = F4 __attribute__((address_space(3)));
    const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(shared));
    auto *output = reinterpret_cast<LdsF4 *>(uintptr_t(lds_base)) + wave * 16 * Slots;
    // Each wave reuses its own LDS slice to transpose the accumulator packets.
    // Fully covered tiles with a common start need no per-row window shuffles.
    auto write_rows = [&](auto uniform, int start) {
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            const int producer_row = lane & 15;
#pragma unroll
            for (int t = 0; t < NT; ++t)
                output[producer_row * Slots + ((t * 4 + (lane >> 4)) ^ producer_row)] =
                    accum[r][t];
            __builtin_hcu_sched_barrier(0);
            __builtin_hcu_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_hcu_sched_barrier(0);
            if constexpr (decltype(uniform)::value) {
                F4 values[NT];
#pragma unroll
                for (int packet = 0; packet < NT; ++packet) {
                    const int consumer_row = packet * (64 / Slots) + lane / Slots;
                    values[packet] = output[consumer_row * Slots + ((lane % Slots) ^ consumer_row)];
                }
                __builtin_hcu_sched_barrier(0);
#pragma unroll
                for (int packet = 0; packet < NT; ++packet) {
                    const int out_row = row_begin + r * 16 + packet * (64 / Slots) + lane / Slots;
                    const F4 value = pk_mul(values[packet], scale);
                    if constexpr (IsMX)
                        p.template store4<Bf16Out>(out_row, out_col, value, {start, 0}, true);
                    else
                        common::store_logits4(p, out_row, out_col, value, {start, 0}, true);
                }
            } else {
#pragma unroll
                for (int packet = 0; packet < NT; ++packet) {
                    const int consumer_row = packet * (64 / Slots) + lane / Slots;
                    const F4 value =
                        output[consumer_row * Slots + ((lane % Slots) ^ consumer_row)];
                    const int out_row = row_begin + r * 16 + consumer_row;
                    common::RowWindow bounds{};
                    if (EvenM || row_begin + r * 16 + packet * (64 / Slots) < seq_len)
                        bounds = common::shuffle_row_window(
                            cached_window, r * 16 + consumer_row, tile_full);
                    if ((EvenM || out_row < seq_len) && (EvenN || out_col < seq_len_kv)) {
                        const F4 result = pk_mul(value, scale);
                        if constexpr (IsMX)
                            p.template store4<Bf16Out>(out_row, out_col, result, bounds, tile_full);
                        else
                            common::store_logits4(p, out_row, out_col, result, bounds, tile_full);
                    }
                }
            }
            __builtin_hcu_sched_barrier(0);
            __builtin_hcu_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_hcu_sched_barrier(0);
        }
    };
    if constexpr (EvenM && EvenN) {
        const int start = __builtin_hcu_readfirstlane(cached_window.start);
        if (tile_full && __ballot(cached_window.start != start) == 0) {
            write_rows(std::true_type{}, start);
            return;
        }
    }
    write_rows(std::false_type{}, 0);
}

template <class Params>
using Fp8Kernel = void (*)(Params);

template <int HeadDim, int HeadBatch, bool Bf16Out, class Params>
Fp8Kernel<Params> select_m64_d(const Params &p) {
    const bool even_n = p.seq_len_kv % 256 == 0;
    if (p.seq_len % 64 == 0)
        return even_n ? mqa_fp8_64x256_kernel<HeadDim, HeadBatch, true, true, Bf16Out, Params>
                      : mqa_fp8_64x256_kernel<HeadDim, HeadBatch, true, false, Bf16Out, Params>;
    return even_n ? mqa_fp8_64x256_kernel<HeadDim, HeadBatch, false, true, Bf16Out, Params>
                  : mqa_fp8_64x256_kernel<HeadDim, HeadBatch, false, false, Bf16Out, Params>;
}

// A multi-head load must stay within its row, including for odd MX head counts.
template <bool Bf16Out, class Params>
Fp8Kernel<Params> select_m64(const Params &p, int head_dim) {
    switch (head_dim) {
    case 32:
        return p.num_heads % 4 == 0 ? select_m64_d<32, 4, Bf16Out>(p) : select_m64_d<32, 1, Bf16Out>(p);
    case 64:
        return p.num_heads % 2 == 0 ? select_m64_d<64, 2, Bf16Out>(p) : select_m64_d<64, 1, Bf16Out>(p);
    case 128:
        return select_m64_d<128, 1, Bf16Out>(p);
    }
    return nullptr;
}
#endif
} // namespace deepgemm::mqa::fp8
