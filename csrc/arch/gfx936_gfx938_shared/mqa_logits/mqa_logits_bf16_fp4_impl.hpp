// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// BF16-Q / packed MXFP4-K MQA logits kernels (BN = 256, direct register FP4 decode).
#pragma once

#include "mqa_logits/common/epilogue.hpp"
#include "mqa_logits/common/params.hpp"
#include "mqa_logits/common/types.hpp"
#include "mqa_logits/common/window.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace deepgemm::mqa::bf16_fp4 {

using bf16_t = __hip_bfloat16;
using common::F4;
using common::I2;
using common::I4;
using common::tail_rows;
using common::TileWindow;
using B4 = short __attribute__((ext_vector_type(4)));
using uint32x4_t = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ I4 make_rsrc(const void* base) {
    const uint64_t addr = reinterpret_cast<uint64_t>(base);
    return {static_cast<int>(addr), static_cast<int>(addr >> 32), -1, 0x00020000};
}

__device__ __forceinline__ void mmac_bf16(const B4& a, const B4& b, F4& c) {
#if defined(__gfx936__) || defined(__gfx938__)
    c = __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, c);
#endif
}

__device__ __forceinline__ F4 mmac_first(const B4& a, const B4& b, const F4& zero) {
    F4 result = zero;
#if defined(__gfx936__) || defined(__gfx938__)
    result = __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, zero);
#endif
    return result;
}

__device__ __forceinline__ void relu_fma(F4& dot, float w, F4& accum) {
#pragma unroll
    for (int e = 0; e < 4; ++e)
        dot[e] = common::mmac_relu<false>(dot[e]);

    using F2 = float __attribute__((ext_vector_type(2)));
    accum.xy = __builtin_hcu_pk_fma_f32(dot.xy, F2{w, w}, accum.xy);
    accum.zw = __builtin_hcu_pk_fma_f32(dot.zw, F2{w, w}, accum.zw);
}

__device__ __forceinline__ void swizzle_2d(int bm, int& row_begin, int& col_begin) {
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

__device__ __forceinline__ uint16_t round_bf16(float x) {
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return (bits >> 16) | 0x40u;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

// A UE8M0 byte encodes 2^(scale_byte - 127). The reserved byte 0xff gives NaN
// even when the E2M1 value is zero.
__device__ __forceinline__ uint16_t decode_fp4_bf16(unsigned code, unsigned scale_byte) {
    if (scale_byte == 0xffu)
        return 0x7fc0u;
    const unsigned mag = code & 7u;
    const unsigned sign = (code & 8u) << 12;
    const unsigned base = mag >= 2 ? 0x3f00u + (mag << 6)
                                   : (mag == 1 ? 0x3f00u : 0u);
    const int exponent = static_cast<int>(base >> 7) + static_cast<int>(scale_byte) - 127;
    if (mag == 0 || (exponent > 0 && exponent < 255))
        return sign | (mag == 0 ? 0u : (static_cast<unsigned>(exponent) << 7) | (base & 0x7fu));
    const float factor = ldexpf(1.0f, static_cast<int>(scale_byte) - 127);
    return round_bf16(__uint_as_float((sign | base) << 16) * factor);
}

#if defined(__gfx936__) || defined(__gfx938__)
// Store the low and high BF16 bytes separately for the eight E2M1 magnitudes.
// The decoder selects both bytes by magnitude and inserts the sign from each nibble.
struct Fp4Lut {
    uint32_t lo0, lo1, hi0, hi1;
};

__device__ __forceinline__ Fp4Lut make_fp4_lut(unsigned scale_byte) {
    // The BF16 exponent starts at bit 7. Shift the exponent of each nonzero entry.
    const int delta = (static_cast<int>(scale_byte) - 127) * 128;
    const uint32_t delta_pair = static_cast<uint32_t>(delta) * 0x10001u;
    const uint32_t p0 = 0x3f000000u + (static_cast<uint32_t>(delta) << 16);
    const uint32_t p1 = 0x3fc03f80u + delta_pair;
    const uint32_t p2 = 0x40404000u + delta_pair;
    const uint32_t p3 = 0x40c04080u + delta_pair;
    return {__builtin_amdgcn_perm(p1, p0, 0x06040200u),
            __builtin_amdgcn_perm(p3, p2, 0x06040200u),
            __builtin_amdgcn_perm(p1, p0, 0x07050301u),
            __builtin_amdgcn_perm(p3, p2, 0x07050301u)};
}

__device__ __forceinline__ uint32x4_t decode_fp4x8_lut(uint32_t packed_fp4, const Fp4Lut& lut) {
    const uint32_t sel_even = packed_fp4 & 0x07070707u;
    const uint32_t sel_odd = (packed_fp4 >> 4) & 0x07070707u;
    const uint32_t even_lo = __builtin_amdgcn_perm(lut.lo1, lut.lo0, sel_even);
    const uint32_t odd_lo = __builtin_amdgcn_perm(lut.lo1, lut.lo0, sel_odd);
    const uint32_t even_hi = __builtin_amdgcn_perm(lut.hi1, lut.hi0, sel_even) |
                             ((packed_fp4 << 4) & 0x80808080u);
    const uint32_t odd_hi = __builtin_amdgcn_perm(lut.hi1, lut.hi0, sel_odd) |
                            (packed_fp4 & 0x80808080u);
    const uint32_t lo01 = __builtin_amdgcn_perm(odd_lo, even_lo, 0x05010400u);
    const uint32_t lo23 = __builtin_amdgcn_perm(odd_lo, even_lo, 0x07030602u);
    const uint32_t hi01 = __builtin_amdgcn_perm(odd_hi, even_hi, 0x05010400u);
    const uint32_t hi23 = __builtin_amdgcn_perm(odd_hi, even_hi, 0x07030602u);
    return {__builtin_amdgcn_perm(hi01, lo01, 0x05010400u),
            __builtin_amdgcn_perm(hi01, lo01, 0x07030602u),
            __builtin_amdgcn_perm(hi23, lo23, 0x05010400u),
            __builtin_amdgcn_perm(hi23, lo23, 0x07030602u)};
}
#endif

__device__ __forceinline__ uint32x4_t decode_fp4x8_exact(uint32_t packed_fp4, unsigned scale_byte) {
    uint32x4_t decoded_bf16 = {0, 0, 0, 0};
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const unsigned byte = (packed_fp4 >> (pair * 8)) & 255u;
        const unsigned lo = decode_fp4_bf16(byte & 15u, scale_byte);
        const unsigned hi = decode_fp4_bf16(byte >> 4, scale_byte);
        decoded_bf16[pair] = lo | (hi << 16);
    }
    return decoded_bf16;
}

__device__ __forceinline__ void decode_group32(
    const uint32x4_t& packed_fp4, unsigned scale_byte, uint32x4_t (&decoded_bf16)[4]) {
#if defined(__gfx936__) || defined(__gfx938__)
    // E2M1 magnitudes 0.5 through 6 give biased BF16 exponents from
    // scale_byte - 1 to scale_byte + 2. The LUT requires all of them in [1, 254].
    if (scale_byte >= 2 && scale_byte <= 252) {
        const Fp4Lut lut = make_fp4_lut(scale_byte);
#pragma unroll
        for (int word_idx = 0; word_idx < 4; ++word_idx)
            decoded_bf16[word_idx] = decode_fp4x8_lut(packed_fp4[word_idx], lut);
        return;
    }
#endif
#pragma unroll
    for (int word_idx = 0; word_idx < 4; ++word_idx)
        decoded_bf16[word_idx] = decode_fp4x8_exact(packed_fp4[word_idx], scale_byte);
}

// Direct-register FP4-decode BN=256 MQA kernel (4 waves, 16 KiB LDS, Occ=4):
// - D=128: BM=32, HeadBatch=1 (8 KiB/stage)
// - D=64 : BM=32, HeadBatch=2 (8 KiB/stage, small shapes with even H) or BM=64, HeadBatch=1
template <int HeadDim, int BM, int HeadBatch, bool EvenM, bool EvenN>
__global__ __launch_bounds__(256) void bf16_fp4_tiled_kernel(
    const bf16_t* __restrict__ q_fp, const uint8_t* __restrict__ kv_fp,
    const int32_t* __restrict__ kv_sf, const float* __restrict__ weights,
    const int32_t* __restrict__ cu_seq_len_k_start, const int32_t* __restrict__ cu_seq_len_k_end,
    float* __restrict__ logits, int seq_len, int seq_len_kv,
    int num_heads, int max_seqlen_k, int64_t stride_logits) {
    static_assert(HeadDim == 64 || HeadDim == 128);
    static_assert(BM == 32 || BM == 64);
    static_assert(HeadBatch == 1 || HeadBatch == 2);
#if defined(__gfx936__) || defined(__gfx938__)
    // Reserve two 8 KiB Q stages in LDS. The logits reorder reuses both stages.
    constexpr int BN = 256, WN = 64, NT = 4, MT = BM / 16;
    constexpr int Frags = HeadDim / 32;
    constexpr int ChunksPerRow = HeadDim / 8;
    constexpr int StageChunks = BM * HeadBatch * ChunksPerRow;
    constexpr int Copies = (StageChunks + 255) / 256;
    constexpr int StageBytes = StageChunks * 16;
    constexpr int OutputBytes = 4 * 16 * WN * 4;
    static_assert(StageChunks == 512 && 2 * StageBytes <= OutputBytes);
    __shared__ __align__(16) uint8_t shared[OutputBytes];

    // Map the CTA to a tile. Its four waves share the Q rows and cover 64 KV tokens each.
    const int Heads = __builtin_hcu_readfirstlane(num_heads);
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_hcu_readfirstlane(tid >> 6);
    int row_begin, col_begin;
    swizzle_2d(BM, row_begin, col_begin);

    // Skip the tile if none of its KV columns fall inside a query window.
    common::MqaParams p{};
    p.cu_seq_len_k_start = cu_seq_len_k_start;
    p.cu_seq_len_k_end = cu_seq_len_k_end;
    p.logits = logits;
    p.stride_logits = stride_logits;
    p.seq_len = seq_len;
    p.seq_len_kv = seq_len_kv;
    p.num_heads = num_heads;
    p.head_dim = HeadDim;
    p.max_seqlen_k = uint32_t(max_seqlen_k);

    const int valid_m = EvenM ? BM : tail_rows<BM>(int64_t(seq_len) - row_begin);
    const int valid_n = EvenN ? BN : tail_rows<BN>(int64_t(seq_len_kv) - col_begin);
    common::RowWindow cached_window;
    const TileWindow tile =
        common::load_tile_window(p, row_begin, col_begin, valid_m, valid_n, lane, cached_window);
    const bool tile_full = tile.full;
    if (!tile.any)
        return;

    // Decode FP4 KV directly into registers and reuse the BF16 fragments across heads.
    // kv_fp [seq_len_kv, HeadDim / 2] packs even dimensions in the low nibble.
    // kv_sf [seq_len_kv] holds one UE8M0 byte per 32 dimensions, lowest group first.
    const I4 kv_rsrc = make_rsrc(kv_fp + int64_t(col_begin) * (HeadDim / 2));

    // Each iteration covers 16 keys. Lanes 0, 16, 32 and 48 split the first key along D.
    // D=128 loads 16 bytes (32 FP4) per lane, with a separate scale for each lane.
    // D=64 loads 8 bytes (16 FP4) per lane. Lanes 0 and 16 share a scale, as do 32 and 48.
    const int key_idx = (lane % 4) * 4 + (lane % 16) / 4;
    const int dim_group = lane >> 4;
    const int scale_group = (HeadDim == 128) ? dim_group : (dim_group >> 1);
    B4 kv_regs[NT][Frags * 2];

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int col = col_begin + wave * WN + t * 16 + key_idx;
        uint32x4_t decoded_bf16[Frags];
        if (EvenN || col < seq_len_kv) {
            const uint32_t packed_sf = static_cast<uint32_t>(kv_sf[col]);
            const unsigned scale_byte = (packed_sf >> (scale_group * 8)) & 255u;

            if constexpr (HeadDim == 128) {
                const int byte_offset = (col - col_begin) * 64 + dim_group * 16;
                const uint32x4_t packed_fp4 = __builtin_bit_cast(
                    uint32x4_t, __builtin_hcu_buffer_load_dwordx4(kv_rsrc, 0, byte_offset, false, true));
                decode_group32(packed_fp4, scale_byte, decoded_bf16);
            } else {
                const int byte_offset = (col - col_begin) * 32 + dim_group * 8;
                const I2 packed_fp4 = __builtin_bit_cast(
                    I2, __builtin_hcu_buffer_load_dwordx2(kv_rsrc, 0, byte_offset, false, true));
                // Both words share the same scale byte and the LUT bounds used by decode_group32.
                if (scale_byte >= 2 && scale_byte <= 252) {
                    const Fp4Lut lut = make_fp4_lut(scale_byte);
                    decoded_bf16[0] = decode_fp4x8_lut(uint32_t(packed_fp4[0]), lut);
                    decoded_bf16[1] = decode_fp4x8_lut(uint32_t(packed_fp4[1]), lut);
                } else {
                    decoded_bf16[0] = decode_fp4x8_exact(uint32_t(packed_fp4[0]), scale_byte);
                    decoded_bf16[1] = decode_fp4x8_exact(uint32_t(packed_fp4[1]), scale_byte);
                }
            }
        } else {
#pragma unroll
            for (int frag = 0; frag < Frags; ++frag)
                decoded_bf16[frag] = {0, 0, 0, 0};
        }

        // Each MMAC operand holds four of the eight BF16 values in a decoded fragment.
#pragma unroll
        for (int frag = 0; frag < Frags; ++frag) {
            __builtin_memcpy(&kv_regs[t][frag * 2], &decoded_bf16[frag], 8);
            __builtin_memcpy(&kv_regs[t][frag * 2 + 1],
                             reinterpret_cast<const char*>(&decoded_bf16[frag]) + 8, 8);
        }
    }

    // Prepare Q and weight loads. Q source offsets count bytes and LDS slots count 16-byte chunks.
    auto swizzle_q_lane = [](int lane_idx, int frag) {
        return lane_idx ^ (2 * frag + ((lane_idx / 16) & 1));
    };
    constexpr int SubHeadI4 = MT * Frags * 64;
    const uint16_t* q_block =
        reinterpret_cast<const uint16_t*>(q_fp) + int64_t(row_begin) * Heads * HeadDim;

    int q_byte_offsets[Copies], q_lds_slots[Copies];
#pragma unroll
    for (int c = 0; c < Copies; ++c) {
        const int i = tid + c * 256;
        constexpr int RowChunks = HeadBatch * ChunksPerRow;
        const int row = i / RowChunks;
        const int chunk_in_row = i % RowChunks;
        const int sub = chunk_in_row / ChunksPerRow;
        const int chunk = chunk_in_row % ChunksPerRow;
        const int src_row = EvenM ? row : min(row, valid_m - 1);
        const int frag = chunk % Frags;
        const int q_lane = (chunk / Frags) * 16 + (row % 16);
        q_byte_offsets[c] = (src_row * Heads + sub) * HeadDim * 2 + chunk * 16;
        q_lds_slots[c] = sub * SubHeadI4 + ((row / 16) * Frags + frag) * 64 + swizzle_q_lane(q_lane, frag);
    }

    using WVal = std::conditional_t<HeadBatch == 2, float __attribute__((ext_vector_type(2))), float>;
    const int weight_row = EvenM ? (BM == 64 ? lane : min(lane, 31)) : min(lane, valid_m - 1);
    const float* weight_block = weights + int64_t(row_begin) * Heads;
    const int weight_byte_offset = weight_row * Heads * 4;
    auto load_weight_batch = [&](int head) -> WVal {
        const I4 weight_rsrc = make_rsrc(weight_block + head);
        if constexpr (HeadBatch == 2)
            return __builtin_bit_cast(
                WVal, __builtin_hcu_buffer_load_dwordx2(weight_rsrc, 0, weight_byte_offset, false, false));
        else
            return __builtin_bit_cast(
                float, __builtin_hcu_buffer_load_dword(weight_rsrc, 0, weight_byte_offset, false, false));
    };

    auto load_q = [&](int head, I4 (&buf)[Copies]) {
        const I4 q_rsrc = make_rsrc(q_block + int64_t(head) * HeadDim);
#pragma unroll
        for (int c = 0; c < Copies; ++c)
            buf[c] = __builtin_bit_cast(
                I4, __builtin_hcu_buffer_load_dwordx4(q_rsrc, 0, q_byte_offsets[c], false, false));
    };

    auto store_q = [&](int stage, const I4 (&buf)[Copies]) {
        I4* dst = reinterpret_cast<I4*>(shared + stage * StageBytes);
#pragma unroll
        for (int c = 0; c < Copies; ++c) {
            dst[q_lds_slots[c]] = buf[c];
        }
    };

    // Initialize the pipeline with the first Q batch in LDS and its weights in registers.
    F4 accum[MT][NT] = {};
    F4 zero = {};
    // Pin zero as an opaque resident VGPR: sched_barrier does not stop LLVM IR
    // constant rematerialization inside the head loop (-0.7%..-1.9%).
    asm("" : "+v"(zero));
    {
        I4 init_q[Copies];
        load_q(0, init_q);
        store_q(0, init_q);
    }
    WVal current_weights = load_weight_batch(0);
    __syncthreads();

    // For each head batch, prefetch the next batch while computing from the current Q stage.
    auto run_step = [&](auto stage_tag, int head) {
        constexpr int Stage = decltype(stage_tag)::value;
        const int next_head = (head + HeadBatch < Heads) ? (head + HeadBatch) : head;
        I4 next_q[Copies];
        load_q(next_head, next_q);
        WVal next_weights = load_weight_batch(next_head);
        const I4* q_stage = reinterpret_cast<const I4*>(shared + Stage * StageBytes);

#pragma unroll
        for (int sub = 0; sub < HeadBatch; ++sub) {
            float lane_weight;
            if constexpr (HeadBatch == 2)
                lane_weight = current_weights[sub];
            else
                lane_weight = current_weights;

            const I4* q_head = q_stage + sub * SubHeadI4;
            auto load_q_fragments = [&](int r, I4 (&fragments)[Frags]) {
#pragma unroll
                for (int f = 0; f < Frags; ++f)
                    fragments[f] = q_head[(r * Frags + f) * 64 + swizzle_q_lane(lane, f)];
            };

            // The lane owning this query row supplies its weight to all four dimension groups.
            auto load_weight = [&](int r) {
                return __builtin_bit_cast(
                    float, __builtin_amdgcn_ds_bpermute((r * 16 + (lane & 15)) * 4,
                                                        __builtin_bit_cast(int, lane_weight)));
            };

            // Alternate register slots so the next 16 Q rows can load before the current MMACs.
            I4 q_fragments[2][Frags];
            float weight_values[2];
            load_q_fragments(0, q_fragments[0]);
            weight_values[0] = load_weight(0);
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                const int slot = r & 1;
                if (r + 1 < MT) {
                    load_q_fragments(r + 1, q_fragments[slot ^ 1]);
                    weight_values[slot ^ 1] = load_weight(r + 1);
                }

                // Accumulate over the full head dimension before applying ReLU and the head weight.
                F4 dot[NT];
#pragma unroll
                for (int f = 0; f < Frags; ++f) {
                    B4 q0, q1;
                    __builtin_memcpy(&q0, &q_fragments[slot][f], 8);
                    __builtin_memcpy(&q1, reinterpret_cast<const char*>(&q_fragments[slot][f]) + 8, 8);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (f == 0) {
                            dot[t] = mmac_first(q0, kv_regs[t][0], zero);
                            __builtin_hcu_sched_barrier(0);
                        } else {
                            mmac_bf16(q0, kv_regs[t][f * 2], dot[t]);
                        }
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        mmac_bf16(q1, kv_regs[t][f * 2 + 1], dot[t]);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    relu_fma(dot[t], weight_values[slot], accum[r][t]);
                __builtin_hcu_sched_barrier(0);
            }
        }

        store_q(Stage ^ 1, next_q);
        __syncthreads();
        current_weights = next_weights;
    };

#pragma unroll 1
    for (int h = 0; h < Heads; h += 2 * HeadBatch) {
        run_step(std::integral_constant<int, 0>{}, h);
        if (h + HeadBatch < Heads)
            run_step(std::integral_constant<int, 1>{}, h + HeadBatch);
    }

    // Reorder MMAC results in LDS so each store covers four adjacent KV columns.
    // Output columns are relative to the start of each query's window.
    constexpr int Slots = WN / 4;
    auto swizzle = [](int row) { return row & (Slots - 1); };
    using LdsF4 = F4 __attribute__((address_space(3)));
    const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(shared));
    auto* lds_logits = reinterpret_cast<LdsF4*>(uintptr_t(lds_base)) + wave * 16 * Slots;
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        const int producer_row = lane & 15;
#pragma unroll
        for (int t = 0; t < NT; ++t)
            lds_logits[producer_row * Slots + ((t * 4 + (lane >> 4)) ^ swizzle(producer_row))] =
                accum[r][t];
        __builtin_hcu_sched_barrier(0);
        __builtin_hcu_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_hcu_sched_barrier(0);
#pragma unroll
        for (int packet = 0; packet < NT; ++packet) {
            const int consumer_row = packet * (64 / Slots) + lane / Slots;
            const int consumer_col = 4 * (lane % Slots);
            const F4 result =
                lds_logits[consumer_row * Slots + ((lane % Slots) ^ swizzle(consumer_row))];
            const int out_row = row_begin + r * 16 + consumer_row;
            const int out_col = col_begin + wave * WN + consumer_col;
            if (EvenM || row_begin + r * 16 + packet * (64 / Slots) < seq_len) {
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
#else
    __builtin_trap();
#endif
}

}  // namespace deepgemm::mqa::bf16_fp4
