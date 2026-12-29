// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// gfx936 MXFP4 uses INT8 MMAC for D=64/128. Doubling an E2M1 value gives
// an integer in [-12, 12]. When the exponents differ by at most three,
// aligning to the smallest exponent keeps the result in [-96, 96].
// Other inputs use the shared fallback.

#pragma once
#include "mqa_logits/common/mx_scale.hpp"
#include "mqa_logits_int8_impl.hpp"
#include "mqa_logits_mx_impl.hpp"
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace deepgemm::mqa::mx {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)

__device__ __forceinline__ float mx_ue8m0_to_f32(uint32_t e) {
    return __builtin_bit_cast(float, e << 23);
}

// Branchless bit-exact SWAR FP4x8 -> INT8x8: (2 * fp4_val) << shift, shift in [0, 3].
// Handles -0.0 cleanly via zero-borrow byte negation: ((0x80808080 - m) ^ 0x80808080).
__device__ __forceinline__ I2 fp4x8_to_int8x8(uint32_t w, int shift) {
    const uint32_t p_lo = 0x03020100u << shift;
    const uint32_t p_hi = 0x0c080604u << shift;
    const uint32_t se = w & 0x07070707u;
    const uint32_t so = (w >> 4) & 0x07070707u;
    const uint32_t me = __builtin_amdgcn_perm(p_hi, p_lo, se);
    const uint32_t mo = __builtin_amdgcn_perm(p_hi, p_lo, so);
    const uint32_t ne = (0x80808080u - me) ^ 0x80808080u;
    const uint32_t no = (0x80808080u - mo) ^ 0x80808080u;
    const uint32_t sme = ((w >> 3) & 0x01010101u) * 0xffu;
    const uint32_t smo = ((w >> 7) & 0x01010101u) * 0xffu;
    const uint32_t ef = (me & ~sme) | (ne & sme);
    const uint32_t of = (mo & ~smo) | (no & smo);
    return {int(__builtin_amdgcn_perm(of, ef, 0x05010400u)),
            int(__builtin_amdgcn_perm(of, ef, 0x07030602u))};
}

template <int HeadDim, bool IsQ, bool Bf16W>
__global__ __launch_bounds__(256) void stage1_mxfp4_to_int8(
    const uint8_t *__restrict__ src, const int32_t *__restrict__ sf,
    const void *__restrict__ weights, int64_t stride_weights, int num_heads,
    int8_t *__restrict__ dst, float *__restrict__ scale_or_weff,
    int64_t stride_weights_eff, int32_t *__restrict__ fallback_flag, int64_t num_rows) {
    constexpr int G = HeadDim / 32;
    const int64_t total_lanes = num_rows * (G * 2);
    const int64_t step = int64_t(gridDim.x) * 256;
    for (int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x; idx < total_lanes; idx += step) {
        const int64_t gid = idx >> 1;
        const int half = int(idx & 1);
        const int64_t row = gid / G;
        const int g = int(gid % G);
        const uint32_t sf_word = uint32_t(sf[row]);
        uint32_t w0, w1;
        __builtin_memcpy(&w0, src + idx * 8, 4);
        __builtin_memcpy(&w1, src + idx * 8 + 4, 4);
        uint32_t lo, hi;
        common::sf_min_max<G>(sf_word, lo, hi);
        uint32_t eg = (sf_word >> (g * 8)) & 0xffu;
        if (__builtin_expect(!common::fit_mx_exponents<G, true>(w0 | w1, 3u, hi, lo, eg), false)) {
            if (g == 0 && half == 0)
                atomicExch(fallback_flag, 1);
            continue;
        }
        const int shift = int(eg - lo);
        const I2 r0 = fp4x8_to_int8x8(w0, shift);
        const I2 r1 = fp4x8_to_int8x8(w1, shift);
        const I4 out_v = {r0[0], r0[1], r1[0], r1[1]};
        *reinterpret_cast<I4 *>(dst + idx * 16) = out_v;
        if (g == 0 && half == 0) {
            // Factor out 2^(lo - 128) to cancel the x2 integer scaling of FP4 values.
            const float sc = mx_ue8m0_to_f32(lo - 1u);
            if constexpr (IsQ) {
                const int64_t m_idx = row / num_heads;
                const int64_t h_idx = row % num_heads;
                float wv;
                if constexpr (Bf16W) {
                    const uint16_t wb =
                        reinterpret_cast<const uint16_t *>(weights)[m_idx * stride_weights + h_idx];
                    wv = __builtin_bit_cast(float, uint32_t(wb) << 16);
                } else {
                    wv = reinterpret_cast<const float *>(weights)[m_idx * stride_weights + h_idx];
                }
                const float we = wv * sc;
                const float awe = fabsf(we);
                if (__builtin_expect(!isfinite(we) || awe > 1e28f || (wv != 0.f && awe < 1e-30f), false))
                    atomicExch(fallback_flag, 1);
                scale_or_weff[m_idx * stride_weights_eff + h_idx] = we;
            } else {
                scale_or_weff[row] = sc;
            }
        }
    }
}

struct MqaMxInt8Params {
    uint32_t max_seqlen_k = 0;
    const int8_t *q;
    const int8_t *kv;
    const float *weights;
    const float *kv_sf;
    const int32_t *fallback_flag;
    void *logits;
    const int32_t *cu_seq_len_k_start;
    const int32_t *cu_seq_len_k_end;
    int64_t seq_len, seq_len_kv, num_heads;
    int64_t stride_weights, stride_logits;
};

static_assert(std::is_standard_layout_v<MqaMxInt8Params>);

// Unified INT8 MXFP4 kernel (4 waves, BN=256, BM in {32, 64}, D in {64, 128}, 16 KiB LDS, Occ=4):
// - Large shapes (M*N > 64M): BM=64 (D=128 HB=1; D=64 HB=2/1) for ~460 / ~302 TF
// - Medium shapes (M*N <= 64M): BM=32 with 2D tile swizzle (D=128 HB=2/1; D=64 HB=4/2)
template <int HeadDim, int BM, int HeadBatch, bool UseSwiz2D, bool Bf16Out, bool EvenM, bool EvenN>
__global__ __launch_bounds__(256) void tiled_opt_mx_i8(MqaMxInt8Params p) {
    static_assert(HeadDim == 64 || HeadDim == 128);
    static_assert(BM == 32 || BM == 64);
    static_assert(HeadBatch == 1 || HeadBatch == 2 || HeadBatch == 4);
    if (__builtin_expect(__builtin_hcu_readfirstlane(*p.fallback_flag) != 0, false))
        return;

    constexpr int BN = 256, WN = 64, NT = 4, MT = BM / 16;
    constexpr bool FreeRelu = (HeadDim == 128);
    constexpr int KPacketBytes = 16, LoadBytes = 16;
    constexpr int Halves = HeadDim / 64, DSteps = HeadDim / 32;
    constexpr int SubHeadBytes = BM * HeadDim, StageBytes = HeadBatch * SubHeadBytes;
    constexpr int TileStageBytes = 64 * KPacketBytes;
    constexpr int OutputBytes = 4 * 16 * WN * 4;
    static_assert(StageBytes == 4096 || StageBytes == 8192, "full 256-thread utilization");
    static_assert(2 * StageBytes <= OutputBytes, "two stages fit in 16 KiB output scratch");

    __shared__ __align__(16) int8_t shared[OutputBytes];

    const int seq_len = int(p.seq_len), seq_len_kv = int(p.seq_len_kv);
    const int Heads = __builtin_hcu_readfirstlane(int(p.num_heads));
    const int tid = threadIdx.x, lane = tid & 63;
    const int wave = __builtin_hcu_readfirstlane(tid >> 6);
    int row_begin, col_begin;
    if constexpr (UseSwiz2D) {
        int8::swizzle_2d(BM, row_begin, col_begin);
    } else {
        row_begin = int(blockIdx.y) * BM;
        col_begin = int((blockIdx.x + blockIdx.y) % gridDim.x) * BN;
    }

    const int valid_m = EvenM ? BM : tail_rows<BM>(int64_t(seq_len) - row_begin);
    const int valid_n = EvenN ? BN : tail_rows<BN>(int64_t(seq_len_kv) - col_begin);
    RowWindow cached_window;
    const TileWindow tile =
        common::load_tile_window(p, row_begin, col_begin, valid_m, valid_n, lane, cached_window);
    const bool tile_full = tile.full;
    if (!tile.any)
        return;

    const I4 kv_resource = int8::make_kv_resource(p.kv + int64_t(col_begin) * HeadDim);
    const int key = (lane % 4) * 4 + (lane % 16) / 4;
    I4 kr[NT][Halves];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int col = col_begin + wave * WN + t * 16 + key;
#pragma unroll
        for (int half = 0; half < Halves; ++half) {
            kr[t][half] = I4{};
            if (EvenN || col < seq_len_kv) {
                const int off = (col - col_begin) * HeadDim +
                                (lane / 16) * (Halves * KPacketBytes) + half * KPacketBytes;
                kr[t][half] = __builtin_bit_cast(
                    I4, __builtin_hcu_buffer_load_dwordx4(kv_resource, 0, off, false, true));
            }
        }
    }

    constexpr int Slots = WN / 4;
    const int out_col = col_begin + wave * WN + 4 * (lane % Slots);
    F4 scale = {0.f, 0.f, 0.f, 0.f};
    if (EvenN || out_col + 3 < seq_len_kv)
        scale = int8::load_aligned4<F4>(p.kv_sf + out_col);
    else {
#pragma unroll
        for (int e = 0; e < 4; ++e)
            if (out_col + e < seq_len_kv)
                scale[e] = p.kv_sf[out_col + e];
    }

    F4 accum[MT][NT] = {};
    constexpr int RowLoadChunks = (HeadBatch * HeadDim) / LoadBytes;
    constexpr int Copies = (BM * RowLoadChunks + 255) / 256;
    const int8_t *q_block = p.q + int64_t(row_begin) * Heads * HeadDim;
    auto q_slot = [](int l, int half) { return l ^ (2 * (l / 16) + half); };

    int q_src[Copies], q_dst0[Copies];
#pragma unroll
    for (int c = 0; c < Copies; ++c) {
        const int i = tid + c * 256;
        const int r = i / RowLoadChunks;
        const int ch = i % RowLoadChunks;
        const int src_row = EvenM ? r : min(r, valid_m - 1);
        q_src[c] = src_row * Heads * HeadDim + ch * LoadBytes;
        constexpr int ChunksPerHead = HeadDim / LoadBytes;
        const int sub = ch / ChunksPerHead;
        const int chunk = ch % ChunksPerHead;
        const int half = chunk % Halves;
        const int g = chunk / Halves;
        q_dst0[c] = sub * SubHeadBytes +
                    ((r / 16 * Halves + half) * 64 + q_slot(g * 16 + r % 16, half)) * LoadBytes;
    }

    auto load_q = [&](int group, I4 (&q)[Copies]) {
        const I4 qr = int8::make_kv_resource(q_block + int64_t(group) * HeadDim);
#pragma unroll
        for (int c = 0; c < Copies; ++c)
            q[c] = __builtin_bit_cast(
                I4, __builtin_hcu_buffer_load_dwordx4(qr, 0, q_src[c], false, false));
    };
    auto store_q = [&](int stage, const I4 (&q)[Copies]) {
        int8_t *base = shared + stage * StageBytes;
#pragma unroll
        for (int c = 0; c < Copies; ++c)
            *reinterpret_cast<I4 *>(base + q_dst0[c]) = q[c];
    };

    I4 dot_bias = int8::dot_init();
    F2 neg_bias = {-int8::kDotBiasValue, -int8::kDotBiasValue};
    // Pin resident bias constants in VGPRs: sched_barrier does not prevent LLVM IR
    // constant rematerialization (v_mov_b64 + hazard s_nop in hot loop, -0.6%..-1.0%).
    asm("" : "+v"(dot_bias), "+v"(neg_bias));

    using WVal = std::conditional_t<HeadBatch == 4, F4,
                 std::conditional_t<HeadBatch == 2, F2, float>>;
    const int w_row = EvenM ? ((BM == 64) ? lane : min(lane, 31)) : min(lane, valid_m - 1);
    const float *w_block = p.weights + int64_t(row_begin) * p.stride_weights;
    const int w_src = w_row * int(p.stride_weights) * 4;
    auto load_weight = [&](int h) -> WVal {
        const I4 wr = int8::make_kv_resource(w_block + h);
        if constexpr (HeadBatch == 4)
            return __builtin_bit_cast(F4, __builtin_hcu_buffer_load_dwordx4(wr, 0, w_src, false, false));
        else if constexpr (HeadBatch == 2)
            return __builtin_bit_cast(F2, __builtin_hcu_buffer_load_dwordx2(wr, 0, w_src, false, false));
        else
            return __builtin_bit_cast(float, __builtin_hcu_buffer_load_dword(wr, 0, w_src, false, false));
    };

    {
        I4 q[Copies] = {};
        load_q(0, q);
        store_q(0, q);
    }
    WVal weight = load_weight(0);
    __syncthreads();

    auto do_mmac = [&](const I4 (&qv)[Halves], I4 (&dot)[NT]) {
#pragma unroll
        for (int d = 0; d < DSteps; ++d) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const I4 &qd = qv[d / 2];
                const I4 &kd = kr[t][d / 2];
                const I2 qr = (d & 1) ? I2{qd[2], qd[3]} : I2{qd[0], qd[1]};
                const I2 kv = (d & 1) ? I2{kd[2], kd[3]} : I2{kd[0], kd[1]};
                if (d == 0)
                    dot[t] = __builtin_hcu_mmac_i32_16x16x32_i8(qr, kv, dot_bias);
                else
                    int8::mmac_i8(qr, kv, dot[t]);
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
        I4 next_q[Copies] = {};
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
            auto read_q = [&](int r, I4 (&q)[Halves]) {
#pragma unroll
                for (int half = 0; half < Halves; ++half)
                    q[half] = *reinterpret_cast<const I4 *>(
                        sub_stage + (r * Halves + half) * TileStageBytes +
                        q_slot(lane, half) * KPacketBytes);
            };
            auto read_w = [&](int r) {
                return __builtin_bit_cast(
                    float, __builtin_amdgcn_ds_bpermute((r * 16 + (lane & 15)) * 4,
                                                        __builtin_bit_cast(int, wl)));
            };
            I4 q[2][Halves];
            float w[2];
            read_q(0, q[0]);
            w[0] = read_w(0);
            if (!(IsFirst && sub == 0)) {
                int8::relu_weighted_sum_4tiles<NT, FreeRelu>(pend_dot, pend_w, neg_bias, accum[MT - 1]);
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
                    int8::relu_weighted_sum_4tiles<NT, FreeRelu>(dot, w[cur], neg_bias, accum[r]);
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
    int8::relu_weighted_sum_4tiles<NT, FreeRelu>(pend_dot, pend_w, neg_bias, accum[MT - 1]);

    auto swizzle = [](int row) { return row & (Slots - 1); };
    using LdsF4 = F4 __attribute__((address_space(3)));
    const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(shared));
    auto *output = reinterpret_cast<LdsF4 *>(uintptr_t(lds_base)) + wave * 16 * Slots;

    auto write_output = [&](auto aligned_full_tag, int start) {
        constexpr bool AlignedFull = decltype(aligned_full_tag)::value;
        const int producer_row = lane & 15, consumer_group = lane / Slots;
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
            for (int pkt = 0; pkt < NT; ++pkt) {
                const int consumer_row = pkt * (64 / Slots) + consumer_group;
                const F4 value =
                    output[consumer_row * Slots + ((lane % Slots) ^ swizzle(consumer_row))];
                const F4 result = int8::pk_mul4(value, scale);
                if constexpr (AlignedFull) {
                    if constexpr (Bf16Out) {
                        *reinterpret_cast<I2 *>(
                            reinterpret_cast<uint16_t *>(p.logits) + base +
                            (r * 16 + pkt * (64 / Slots)) * stride) = pack_f4_to_bf16_i2(result);
                    } else {
                        auto *dst = __builtin_assume_aligned(
                            reinterpret_cast<float *>(p.logits) + base +
                                (r * 16 + pkt * (64 / Slots)) * stride,
                            16);
                        __builtin_memcpy(dst, &result, sizeof(result));
                    }
                } else if (EvenM || row_begin + r * 16 + pkt * (64 / Slots) < seq_len) {
                    const int out_row = row_begin + r * 16 + consumer_row;
                    const RowWindow bounds = common::shuffle_row_window(
                        cached_window, r * 16 + consumer_row, tile_full);
                    if ((EvenM || out_row < seq_len) && (EvenN || out_col < seq_len_kv))
                        common::store_mx_logits4<Bf16Out>(p, out_row, out_col, result, bounds, tile_full);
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
} // namespace deepgemm::mqa::mx
