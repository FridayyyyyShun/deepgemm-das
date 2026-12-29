// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// gfx938 MXFP8 and MXFP4 use one scale per Q head and K vector for FP8 MMAC.
// D=32 MXFP8 only needs scale conversion. For D=64/128, realign groups to a
// common exponent and recompute rows or columns that would lose precision.

#pragma once
#include "mqa_logits/common/mx_scale.hpp"
#include "mqa_logits/common/types.hpp"
#include "mqa_logits/common/window.hpp"
#include "mqa_logits/common/mx_store.hpp"
#include "mqa_logits_fp8_impl.hpp"
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace deepgemm::mqa::mx_fp8 {
using common::F2;
using common::F4;
using common::I2;
using common::I4;
using common::RowWindow;
using common::TileWindow;
using common::shuffle_row_window;
using common::tail_rows;

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
using fp8::mmac_lit_i2;
using fp8::pk_mul;

__device__ __forceinline__ float shuffle_weight(float x, int row) {
    return __builtin_bit_cast(float,
                              __builtin_amdgcn_ds_bpermute(row * 4, __builtin_bit_cast(int, x)));
}

__device__ __forceinline__ void barrier() {
    __builtin_hcu_sched_barrier(0);
    __builtin_hcu_s_barrier();
    __builtin_hcu_sched_barrier(0);
}

// The repair kernels also receive quiet NaNs after rescaling group dots.
__device__ __forceinline__ F4 accumulate_relu_ready(F4 sum, F4 dot, F2 weight) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
        dot[j] = dot[j] < 0.f ? 0.f : dot[j];
    sum.xy = __builtin_hcu_pk_fma_f32(dot.xy, weight, sum.xy);
    sum.zw = __builtin_hcu_pk_fma_f32(dot.zw, weight, sum.zw);
    return sum;
}

using common::f32_to_bf16_rne;
using common::pack_f4_to_bf16_i2;

__device__ __forceinline__ float ue8m0_to_f32(uint32_t e) {
    return __builtin_bit_cast(float, e << 23);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}

// Bit-exact FP4x8 -> FP8x8 E4M3FN for delta in [-6, +5].
__device__ __forceinline__ I2 fp4x8_to_fp8x8(uint32_t w, int delta) {
    const uint32_t hi_tbl = (delta >= 0) ? (0x4c484440u - uint32_t(delta) * 0x08080808u)
                                         : (0x4c484440u + uint32_t(-delta) * 0x08080808u);
    const uint32_t lo_tbl = (delta >= 0) ? (0x3c383000u - uint32_t(delta) * 0x08080800u)
                                         : (0x3c383000u + uint32_t(-delta) * 0x08080800u);
    const uint32_t se = w & 0x07070707u;
    const uint32_t so = (w >> 4) & 0x07070707u;
    const uint32_t ef = __builtin_amdgcn_perm(hi_tbl, lo_tbl, se) | ((w << 4) & 0x80808080u);
    const uint32_t of = __builtin_amdgcn_perm(hi_tbl, lo_tbl, so) | (w & 0x80808080u);
    return {int(__builtin_amdgcn_perm(of, ef, 0x05010400u)),
            int(__builtin_amdgcn_perm(of, ef, 0x07030602u))};
}

template <int HeadDim, bool IsQ>
__device__ __forceinline__ void store_converted(uint8_t *dst, int64_t row, int g, int half, I4 v) {
    if constexpr (IsQ) {
        *reinterpret_cast<I4 *>(dst + row * HeadDim + g * 32 + half * 16) = v;
    } else {
        const auto lo = fp8::mx_k_offset<HeadDim>(row, g, half * 16);
        const auto hi = fp8::mx_k_offset<HeadDim>(row, g, half * 16 + 8);
        *reinterpret_cast<I2 *>(dst + lo) = I2{v[0], v[1]};
        *reinterpret_cast<I2 *>(dst + hi) = I2{v[2], v[3]};
    }
}

template <int HeadDim, bool IsQ, bool Bf16W>
__global__ __launch_bounds__(256) void stage1_mxfp4_to_fp8(
    const uint8_t *__restrict__ src, const int32_t *__restrict__ sf,
    const void *__restrict__ weights, int64_t stride_weights, int num_heads,
    uint8_t *__restrict__ dst, float *__restrict__ scale_or_weff,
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
        if (__builtin_expect(!common::fit_mx_exponents<G, true>(w0 | w1, 11u, hi, lo, eg), false)) {
            if (g == 0 && half == 0)
                atomicExch(fallback_flag, 1);
            continue;
        }
        const int pivot = int(min(hi, lo + 5u));
        const int delta = pivot - int(eg);
        const I2 r0 = fp4x8_to_fp8x8(w0, delta);
        const I2 r1 = fp4x8_to_fp8x8(w1, delta);
        const I4 out_v = {r0[0], r0[1], r1[0], r1[1]};
        store_converted<HeadDim, IsQ>(dst, row, g, half, out_v);
        if (g == 0 && half == 0) {
            const float sc = ue8m0_to_f32(uint32_t(pivot));
            if constexpr (IsQ) {
                const int64_t m_idx = row / num_heads;
                const int64_t h_idx = row % num_heads;
                const float wv = Bf16W
                    ? bf16_to_f32(reinterpret_cast<const uint16_t *>(weights)[m_idx * stride_weights + h_idx])
                    : reinterpret_cast<const float *>(weights)[m_idx * stride_weights + h_idx];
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

template <bool Bf16W>
__global__ __launch_bounds__(256) void stage1_mxfp8_d32_scales(
    const int32_t *__restrict__ q_sf, const void *__restrict__ weights,
    int64_t stride_weights, int num_heads, float *__restrict__ w_eff, int64_t stride_weights_eff,
    int64_t q_rows,
    const int32_t *__restrict__ kv_sf, float *__restrict__ kv_scales, int64_t k_rows,
    int32_t *__restrict__ fallback_flag) {
    const int64_t tid = int64_t(blockIdx.x) * 256 + threadIdx.x;
    const int64_t step = int64_t(gridDim.x) * 256;
    for (int64_t row = tid; row < q_rows; row += step) {
        const uint32_t e = uint32_t(q_sf[row]) & 0xffu;
        if (__builtin_expect(e < 32u || e > 220u, false)) {
            atomicExch(fallback_flag, 1);
            continue;
        }
        const int64_t m_idx = row / num_heads;
        const int64_t h_idx = row % num_heads;
        const float wv = Bf16W
            ? bf16_to_f32(reinterpret_cast<const uint16_t *>(weights)[m_idx * stride_weights + h_idx])
            : reinterpret_cast<const float *>(weights)[m_idx * stride_weights + h_idx];
        const float we = wv * ue8m0_to_f32(e);
        const float awe = fabsf(we);
        if (__builtin_expect(!isfinite(we) || awe > 1e28f || (wv != 0.f && awe < 1e-30f), false))
            atomicExch(fallback_flag, 1);
        w_eff[m_idx * stride_weights_eff + h_idx] = we;
    }
    for (int64_t col = tid; col < k_rows; col += step) {
        const uint32_t e = uint32_t(kv_sf[col]) & 0xffu;
        if (__builtin_expect(e < 32u || e > 220u, false)) {
            atomicExch(fallback_flag, 1);
            continue;
        }
        kv_scales[col] = ue8m0_to_f32(e);
    }
}

__device__ __forceinline__ I2 load_i2_a4(const uint8_t *ptr) {
    const auto *p = reinterpret_cast<const int *>(ptr);
    return I2{p[0], p[1]};
}

__device__ __forceinline__ I4 load_i4_a4(const uint8_t *ptr) {
    const auto *p = reinterpret_cast<const int *>(ptr);
    return I4{p[0], p[1], p[2], p[3]};
}

constexpr int kHeadMaskWords = 128 / 32;  // One bit per head, H <= 128.
constexpr int kMaxBadQRows = 1024;
constexpr int kMaxBadKCols = 1024;

__device__ __forceinline__ uint32_t shift_fp8_byte(uint32_t b, uint32_t delta, uint32_t &loss) {
    const uint32_t sign = b & 0x80u;
    const uint32_t mag = b & 0x7fu;
    if (mag == 0u || mag == 0x7fu)
        return b;
    const uint32_t exp = mag >> 3;
    if (exp > delta)
        return b - (delta << 3);
    const uint32_t mant = mag & 7u;
    const uint32_t sig = (exp > 0u) ? (8u + mant) : mant;
    const uint32_t sh = (exp > 0u) ? (delta + 1u - exp) : delta;
    if (sh >= 5u) {
        loss = 1u;
        return sign;
    }
    uint32_t q = sig >> sh;
    const uint32_t rem = sig & ((1u << sh) - 1u);
    if (rem != 0u)
        loss = 1u;
    const uint32_t half = 1u << (sh - 1u);
    if (rem > half || (rem == half && (q & 1u)))
        ++q;
    return sign | q;
}

__device__ __forceinline__ uint32_t shift_fp8x4(uint32_t w, uint32_t delta, uint32_t &loss) {
    if (delta == 0u)
        return w;
    const uint32_t thresh = (delta + 1u) << 3;
    const uint32_t x = w & 0x7f7f7f7fu;
    const uint32_t ge_t = common::fp8x4_finite_ge(x, thresh);
    if (__builtin_expect(ge_t == 0x80808080u, true))
        return w - delta * 0x08080808u;
    return shift_fp8_byte(w & 0xffu, delta, loss) |
           (shift_fp8_byte((w >> 8) & 0xffu, delta, loss) << 8) |
           (shift_fp8_byte((w >> 16) & 0xffu, delta, loss) << 16) |
           (shift_fp8_byte((w >> 24) & 0xffu, delta, loss) << 24);
}

template <int HeadDim, bool IsQ, bool Bf16W>
__device__ __forceinline__ void stage1_mxfp8_realign_side(
    const uint8_t *__restrict__ src, const int32_t *__restrict__ sf,
    const void *__restrict__ weights, int64_t stride_weights, int num_heads,
    uint8_t *__restrict__ dst, float *__restrict__ scale_or_weff,
    int64_t stride_weights_eff, int32_t *__restrict__ fallback_flag,
    int32_t *__restrict__ bad_cnt, uint32_t *__restrict__ bad_list,
    uint32_t *__restrict__ q_row_seen, uint32_t *__restrict__ q_bad_hmask,
    int64_t num_rows, uint32_t bid, uint32_t gdim) {
    // Allow sparse K columns to use the existing repair list. A delta of 15
    // is the largest safe byte threshold in shift_fp8x4. Keep Q at 8.
    constexpr uint32_t max_spread = IsQ ? 8u : 15u;
    constexpr int G = HeadDim / 32;
    const int64_t total_lanes = num_rows * (G * 2);
    const int64_t step = int64_t(gdim) * 256;
    for (int64_t idx = int64_t(bid) * 256 + threadIdx.x; idx < total_lanes; idx += step) {
        const int64_t gid = idx >> 1;
        const int half = int(idx & 1);
        const int64_t row = gid / G;
        const int g = int(gid % G);
        const uint32_t sf_word = uint32_t(sf[row]);
        const I4 in_v = load_i4_a4(src + idx * 16);
        const uint32_t payload = uint32_t(in_v[0] | in_v[1] | in_v[2] | in_v[3]);
        uint32_t lo, hi;
        common::sf_min_max<G>(sf_word, lo, hi);
        uint32_t eg = (sf_word >> (g * 8)) & 0xffu;
        if (__builtin_expect(!common::fit_mx_exponents<G, false>(
                payload, max_spread, hi, lo, eg), false)) {
            if (g == 0 && half == 0)
                atomicExch(fallback_flag, 1);
            continue;
        }
        const uint32_t delta = hi - eg;
        I4 out_v;
        uint32_t loss = 0u;
        if (delta == 0u) {
            out_v = in_v;
        } else {
            out_v[0] = int(shift_fp8x4(uint32_t(in_v[0]), delta, loss));
            out_v[1] = int(shift_fp8x4(uint32_t(in_v[1]), delta, loss));
            out_v[2] = int(shift_fp8x4(uint32_t(in_v[2]), delta, loss));
            out_v[3] = int(shift_fp8x4(uint32_t(in_v[3]), delta, loss));
        }
        // Reduce exact roundoff/underflow flag across all G*2 contiguous lanes of this row.
        uint32_t row_loss = loss;
        row_loss |= uint32_t(__shfl_xor(int(row_loss), 1));
        row_loss |= uint32_t(__shfl_xor(int(row_loss), 2));
        if constexpr (G == 4)
            row_loss |= uint32_t(__shfl_xor(int(row_loss), 4));
        if (__builtin_expect(row_loss != 0u, false))
            out_v = I4{0, 0, 0, 0};
        store_converted<HeadDim, IsQ>(dst, row, g, half, out_v);
        if (g == 0 && half == 0) {
            const float sc = ue8m0_to_f32(hi);
            if constexpr (IsQ) {
                const int64_t m_idx = row / num_heads;
                const int64_t h_idx = row % num_heads;
                const float wv = Bf16W
                    ? bf16_to_f32(reinterpret_cast<const uint16_t *>(weights)[m_idx * stride_weights + h_idx])
                    : reinterpret_cast<const float *>(weights)[m_idx * stride_weights + h_idx];
                const float we = wv * sc;
                const float awe = fabsf(we);
                if (__builtin_expect(!isfinite(we) || awe > 1e28f || (wv != 0.f && awe < 1e-30f), false))
                    atomicExch(fallback_flag, 1);
                if (__builtin_expect(row_loss != 0u, false)) {
                    scale_or_weff[m_idx * stride_weights_eff + h_idx] = 0.f;
                    atomicOr(&q_bad_hmask[m_idx * kHeadMaskWords + (h_idx >> 5)], 1u << (h_idx & 31));
                    const uint32_t bit = 1u << (m_idx & 31);
                    if ((atomicOr(&q_row_seen[m_idx >> 5], bit) & bit) == 0u) {
                        const int slot = atomicAdd(bad_cnt, 1);
                        if (slot < kMaxBadQRows)
                            bad_list[slot] = uint32_t(m_idx);
                        else
                            atomicExch(fallback_flag, 1);
                    }
                } else {
                    scale_or_weff[m_idx * stride_weights_eff + h_idx] = we;
                }
            } else {
                if (__builtin_expect(row_loss != 0u, false)) {
                    scale_or_weff[row] = 0.f;
                    const int slot = atomicAdd(bad_cnt, 1);
                    if (slot < kMaxBadKCols)
                        bad_list[slot] = uint32_t(row);
                    else
                        atomicExch(fallback_flag, 1);
                } else {
                    scale_or_weff[row] = sc;
                }
            }
        }
    }
}

struct MxFp8Stage1Params {
    const uint8_t *q_raw;
    const int32_t *q_sf;
    const void *weights;
    uint8_t *q_fp8;
    float *w_eff;
    const uint8_t *kv_raw;
    const int32_t *kv_sf;
    uint8_t *k_fp8;
    float *kv_scales;
    int32_t *fallback_flag;
    int32_t *q_bad_cnt;
    uint32_t *q_bad_rows;
    uint32_t *q_row_seen;
    uint32_t *q_bad_hmask;
    int32_t *k_bad_cnt;
    uint32_t *k_bad_cols;
    int64_t q_rows;
    int64_t k_rows;
    int64_t stride_weights;
    int64_t stride_weights_eff;
    int num_heads;
    uint32_t q_blocks;
    uint32_t k_blocks;
};

static_assert(std::is_standard_layout_v<MxFp8Stage1Params>);

template <int HeadDim, bool Bf16W>
__global__ __launch_bounds__(256) void stage1_mxfp8_realign_qk(MxFp8Stage1Params p) {
    if (blockIdx.x < p.q_blocks) {
        stage1_mxfp8_realign_side<HeadDim, true, Bf16W>(
            p.q_raw, p.q_sf, p.weights, p.stride_weights, p.num_heads, p.q_fp8, p.w_eff, p.stride_weights_eff,
            p.fallback_flag, p.q_bad_cnt, p.q_bad_rows, p.q_row_seen, p.q_bad_hmask,
            p.q_rows, blockIdx.x, p.q_blocks);
    } else {
        stage1_mxfp8_realign_side<HeadDim, false, Bf16W>(
            p.kv_raw, p.kv_sf, nullptr, int64_t(0), 0, p.k_fp8, p.kv_scales, int64_t(0),
            p.fallback_flag, p.k_bad_cnt, p.k_bad_cols, nullptr, nullptr,
            p.k_rows, blockIdx.x - p.q_blocks, p.k_blocks);
    }
}

struct MxFp8Stage2Params {
    const uint8_t *q;
    const uint8_t *kv;
    const float *weights;
    const float *kv_sf;
    const int32_t *cu_seq_len_k_start;
    const int32_t *cu_seq_len_k_end;
    void *logits;
    const int32_t *fallback_flag;
    int64_t seq_len, seq_len_kv, num_heads;
    int64_t stride_weights;
    int64_t stride_logits;
    uint32_t max_seqlen_k;

    template <bool Bf16Out>
    __device__ __forceinline__ void store4(int64_t row, int64_t col, F4 val,
                                          RowWindow w, bool tile_full) const {
        common::store_mx_logits4<Bf16Out>(*this, row, col, val, w, tile_full);
    }
};

static_assert(std::is_standard_layout_v<MxFp8Stage2Params>);

// Recompute marked Q rows in 32x256 tiles. Apply each per-group correction
// at the original head position to preserve the order of the weighted sum.
struct MxFp8QRepairParams {
    const uint8_t *q_fp8;
    const uint8_t *k_fp8;
    const float *w_eff;
    const float *kv_sf;
    const uint8_t *q_raw;
    const int32_t *q_sf;
    const void *weights_raw;
    const int32_t *cu_seq_len_k_start;
    const int32_t *cu_seq_len_k_end;
    void *logits;
    const int32_t *fallback_flag;
    const int32_t *q_bad_cnt;
    const uint32_t *q_bad_rows;
    const uint32_t *q_bad_hmask;
    int64_t seq_len, seq_len_kv, num_heads;
    int64_t stride_weights_eff;
    int64_t stride_weights_raw;
    int64_t stride_logits;
    uint32_t max_seqlen_k;
};

static_assert(std::is_standard_layout_v<MxFp8QRepairParams>);

template <int HeadDim, bool EvenN, bool Bf16IO>
__global__ __launch_bounds__(256) void repair_mxfp8_bad_q_rows(MxFp8QRepairParams p) {
    if (__builtin_expect(__builtin_hcu_readfirstlane(*p.fallback_flag) != 0, false))
        return;
    const int raw_q_cnt = __builtin_hcu_readfirstlane(*p.q_bad_cnt);
    if (__builtin_expect(raw_q_cnt <= 0, true))
        return;

    __shared__ __align__(256) uint8_t shared[16384];
    const uint32_t shared_base = uint32_t(reinterpret_cast<uintptr_t>(shared));
    using LdsI2 = I2 __attribute__((address_space(3)));
    using LdsF4 = F4 __attribute__((address_space(3)));
    auto *q_lds = reinterpret_cast<LdsI2 *>(uintptr_t(shared_base));
    auto *output_lds = reinterpret_cast<LdsF4 *>(uintptr_t(shared_base));

    const int tid = threadIdx.x;
    const int wave = __builtin_hcu_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int slot = lane & 15;
    const int col_grp = lane >> 4;
    const int boff = col_grp * 8;
    const int seq_len_kv = int(p.seq_len_kv);
    const int num_heads = int(p.num_heads);

    const int q_cnt = min(raw_q_cnt, kMaxBadQRows);
    const int qb_tiles = (q_cnt + 31) >> 5;
    const int n_tiles = int((p.seq_len_kv + 255) >> 8);
    const int64_t total_tasks = int64_t(qb_tiles) * int64_t(n_tiles);

    // 256 threads load 32 rows x 128B (= 16B/thread) or 32 rows x 64B (= 8B/thread, 128 active threads).
    const int load_r = (HeadDim == 128) ? (tid >> 3) : (tid >> 2); // 0..31 (for D=64, tid<128)
    const int load_c = (HeadDim == 128) ? (tid & 7) : (tid & 3);   // 0..7 (16B) or 0..3 (16B)
    const int consumer_col = 4 * slot;
    F4 zero_acc = {0.f, 0.f, 0.f, 0.f};
    asm("" : "+v"(zero_acc));

    for (int64_t task = int64_t(blockIdx.x); task < total_tasks; task += int64_t(gridDim.x)) {
        const int qb_idx = int(task / n_tiles);
        const int n_idx = int(task % n_tiles);
        const int qb0 = qb_idx * 32;
        const int valid_m = min(32, q_cnt - qb0);
        const int64_t n0 = int64_t(n_idx) * 256;
        const int valid_n = EvenN ? 256 : tail_rows<256>(p.seq_len_kv - n0);

        const int my_row32 = (lane < valid_m) ? int(p.q_bad_rows[qb0 + lane]) : -1;
        RowWindow cached_window = {0, 0};
        bool row_active = false;
        if (lane < valid_m) {
            cached_window = common::clamp_row_window(
                p.cu_seq_len_k_start ? p.cu_seq_len_k_start[my_row32] : 0,
                p.cu_seq_len_k_end ? p.cu_seq_len_k_end[my_row32] : seq_len_kv,
                seq_len_kv, p.max_seqlen_k);
            row_active = (cached_window.start < cached_window.end) &&
                         (cached_window.start < int32_t(n0 + valid_n)) &&
                         (cached_window.end > int32_t(n0));
        }
        // Identical across all 4 waves -> CTA-uniform skip.
        if (__ballot(row_active) == 0)
            continue;

        // Read one 8-byte slice per 32-channel group, as in the main kernel.
        F4 scales[4];
        I2 kv[4][HeadDim / 32] = {};
#pragma unroll
        for (int n16 = 0; n16 < 4; ++n16) {
            const int col = int(n0) + wave * 64 + n16 * 16;
            scales[n16] = fp8::load_scale_buffer<EvenN>(p.kv_sf, col + 4 * col_grp, seq_len_kv);
            if (EvenN || col + slot < seq_len_kv) {
#pragma unroll
                for (int g = 0; g < HeadDim / 32; ++g)
                    kv[n16][g] = load_i2_a4(
                        p.k_fp8 + fp8::mx_k_offset<HeadDim>(int64_t(col + slot), g, boff));
            }
        }

        // 2. Cache row pointers & bad-head masks once for this 32-row batch.
        const bool loader_active = (HeadDim == 128) ? (load_r < valid_m) : (tid < 128 && load_r < valid_m);
        const int load_row = loader_active ? int(p.q_bad_rows[qb0 + load_r]) : -1;
        const uint8_t *load_q_base = (load_row >= 0)
            ? (p.q_fp8 + int64_t(load_row) * num_heads * HeadDim + load_c * 16)
            : nullptr;
        const float *w_eff_row = (my_row32 >= 0) ? (p.w_eff + int64_t(my_row32) * p.stride_weights_eff) : nullptr;
        uint32_t my_hm[kHeadMaskWords]{};
        if (my_row32 >= 0) {
            const uint32_t *hm = p.q_bad_hmask + int64_t(my_row32) * kHeadMaskWords;
#pragma unroll
            for (int i = 0; i < kHeadMaskWords; ++i)
                my_hm[i] = hm[i];
        }

        auto load_q_to_reg = [&](int h_idx) -> I4 {
            if (load_q_base != nullptr)
                return *reinterpret_cast<const I4 *>(load_q_base + int64_t(h_idx) * HeadDim);
            return I4{0, 0, 0, 0};
        };
        auto store_q_to_lds = [&](int stage, const I4 &v0) {
            if constexpr (HeadDim == 128) {
                LdsI2 *row_dst = q_lds + stage * 512 + load_r * 16;
                const int r_xor = load_r & 15;
                const int c_base = load_c * 2;
                row_dst[(c_base + 0) ^ r_xor] = I2{v0[0], v0[1]};
                row_dst[(c_base + 1) ^ r_xor] = I2{v0[2], v0[3]};
            } else {
                if (tid < 128) {
                    LdsI2 *row_dst = q_lds + stage * 256 + load_r * 8;
                    const int r_xor = (load_r >> 1) & 7;
                    const int c_base = load_c * 2;
                    row_dst[(c_base + 0) ^ r_xor] = I2{v0[0], v0[1]};
                    row_dst[(c_base + 1) ^ r_xor] = I2{v0[2], v0[3]};
                }
            }
        };

        // Prime stage 0 with head 0.
        I4 pref0 = load_q_to_reg(0);
        float cur_w = (w_eff_row != nullptr) ? w_eff_row[0] : 0.f;
        store_q_to_lds(0, pref0);
        barrier();

        F4 sums[2][4] = {};
        int stage = 0;

        // 3. Strict head-ordered double-buffered main loop h = 0..H-1.
        for (int h = 0; h < num_heads; ++h) {
            float next_w = 0.f;
            if (h + 1 < num_heads) {
                pref0 = load_q_to_reg(h + 1);
                next_w = (w_eff_row != nullptr) ? w_eff_row[h + 1] : 0.f;
            }
            const uint32_t hm_word = (h < 32) ? my_hm[0] : (h < 64) ? my_hm[1] : (h < 96) ? my_hm[2] : my_hm[3];
            const uint32_t bad32 = uint32_t(__ballot((my_row32 >= 0) && (((hm_word >> (h & 31)) & 1u) != 0u)));

#pragma unroll
            for (int m16 = 0; m16 < 2; ++m16) {
                if (m16 * 16 >= valid_m)
                    break;
                const int r_loc = m16 * 16 + slot;
                I2 qg0, qg1, qg2 = {0, 0}, qg3 = {0, 0};
                if constexpr (HeadDim == 128) {
                    const LdsI2 *row_src = q_lds + stage * 512 + r_loc * 16;
                    qg0 = row_src[(0 + col_grp) ^ slot];
                    qg1 = row_src[(4 + col_grp) ^ slot];
                    qg2 = row_src[(8 + col_grp) ^ slot];
                    qg3 = row_src[(12 + col_grp) ^ slot];
                } else {
                    const LdsI2 *row_src = q_lds + stage * 256 + r_loc * 8;
                    const int s_xor = slot >> 1;
                    qg0 = row_src[(0 + col_grp) ^ s_xor];
                    qg1 = row_src[(4 + col_grp) ^ s_xor];
                }
                const float we = shuffle_weight(cur_w, r_loc);
                const F2 wep = {we, we};
                auto fast_dot = [&](int n16) {
                    F4 d = mmac_lit_i2(qg0, kv[n16][0], zero_acc);
                    d = mmac_lit_i2(qg1, kv[n16][1], d);
                    if constexpr (HeadDim == 128) {
                        d = mmac_lit_i2(qg2, kv[n16][2], d);
                        d = mmac_lit_i2(qg3, kv[n16][3], d);
                    }
                    return d;
                };
#pragma unroll
                for (int n16 = 0; n16 < 4; n16 += 2) {
                    F4 dot0 = fast_dot(n16);
                    F4 dot1 = fast_dot(n16 + 1);
                    __builtin_hcu_sched_barrier(0);
                    sums[m16][n16] = accumulate_relu_ready(sums[m16][n16], dot0, wep);
                    sums[m16][n16 + 1] = accumulate_relu_ready(sums[m16][n16 + 1], dot1, wep);
                }

                // Only marked heads need the original per-group scales.
                const uint32_t bad16 = (bad32 >> (m16 * 16)) & 0xffffu;
                if (__builtin_expect(bad16 != 0u, false)) {
                    const bool my_bad = ((bad16 >> slot) & 1u) != 0u;
                    const int r_abs = __shfl(my_row32, r_loc, 64);
                    I2 bq0 = {0, 0}, bq1 = {0, 0}, bq2 = {0, 0}, bq3 = {0, 0};
                    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
                    float bwe = 0.f;
                    if (my_bad) {
                        const int64_t q_vec = int64_t(r_abs) * num_heads + h;
                        const uint8_t *qr = p.q_raw + q_vec * HeadDim;
                        bq0 = load_i2_a4(qr + 0 + boff);
                        bq1 = load_i2_a4(qr + 32 + boff);
                        if constexpr (HeadDim == 128) {
                            bq2 = load_i2_a4(qr + 64 + boff);
                            bq3 = load_i2_a4(qr + 96 + boff);
                        }
                        const uint32_t sf_w = uint32_t(p.q_sf[q_vec]);
                        uint32_t lo, hi;
                        common::sf_min_max<HeadDim / 32>(sf_w, lo, hi);
                        r0 = ue8m0_to_f32(127u - (hi - (sf_w & 0xffu)));
                        r1 = ue8m0_to_f32(127u - (hi - ((sf_w >> 8) & 0xffu)));
                        if constexpr (HeadDim == 128) {
                            r2 = ue8m0_to_f32(127u - (hi - ((sf_w >> 16) & 0xffu)));
                            r3 = ue8m0_to_f32(127u - (hi - (sf_w >> 24)));
                        }
                        const float wv = Bf16IO
                            ? bf16_to_f32(reinterpret_cast<const uint16_t *>(p.weights_raw)[int64_t(r_abs) * p.stride_weights_raw + h])
                            : reinterpret_cast<const float *>(p.weights_raw)[int64_t(r_abs) * p.stride_weights_raw + h];
                        bwe = wv * ue8m0_to_f32(hi);
                    }
                    const F2 r1p = {r1, r1}, r2p = {r2, r2}, r3p = {r3, r3}, bwep = {bwe, bwe};
#pragma unroll
                    for (int n16 = 0; n16 < 4; ++n16) {
                        F4 d = mmac_lit_i2(bq0, kv[n16][0], zero_acc);
                        F4 dot = pk_mul(d, F4{r0, r0, r0, r0});
                        d = mmac_lit_i2(bq1, kv[n16][1], zero_acc);
                        dot.xy = __builtin_hcu_pk_fma_f32(d.xy, r1p, dot.xy);
                        dot.zw = __builtin_hcu_pk_fma_f32(d.zw, r1p, dot.zw);
                        if constexpr (HeadDim == 128) {
                            d = mmac_lit_i2(bq2, kv[n16][2], zero_acc);
                            dot.xy = __builtin_hcu_pk_fma_f32(d.xy, r2p, dot.xy);
                            dot.zw = __builtin_hcu_pk_fma_f32(d.zw, r2p, dot.zw);
                            d = mmac_lit_i2(bq3, kv[n16][3], zero_acc);
                            dot.xy = __builtin_hcu_pk_fma_f32(d.xy, r3p, dot.xy);
                            dot.zw = __builtin_hcu_pk_fma_f32(d.zw, r3p, dot.zw);
                        }
                        if (my_bad)
                            sums[m16][n16] = accumulate_relu_ready(sums[m16][n16], dot, bwep);
                    }
                }
            }

            if (h + 1 < num_heads) {
                stage ^= 1;
                store_q_to_lds(stage, pref0);
                cur_w = next_w;
            }
            barrier();
        }

        // 4. Epilogue: stage 32x256 results through wave-private LDS slices and write coalesced packets.
        const int64_t col = n0 + wave * 64 + consumer_col;
        const bool col_valid = EvenN || (wave * 64 + consumer_col < valid_n);
#pragma unroll
        for (int m16 = 0; m16 < 2; ++m16) {
            if (m16 * 16 >= valid_m)
                break;
#pragma unroll
            for (int n16 = 0; n16 < 4; ++n16) {
                const int producer_col = n16 * 16 + 4 * col_grp;
                const int swizzled_col = producer_col ^ (slot << 2);
                output_lds[wave * 256 + slot * 16 + swizzled_col / 4] = pk_mul(sums[m16][n16], scales[n16]);
            }
            __builtin_hcu_sched_barrier(0);
            __builtin_hcu_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_hcu_sched_barrier(0);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int consumer_row = 4 * r + col_grp;
                const int r_loc = m16 * 16 + consumer_row;
                const int r_abs = __shfl(my_row32, r_loc, 64);
                const RowWindow w = shuffle_row_window(cached_window, r_loc, false);
                if (col_valid && r_loc < valid_m) {
                    const int swizzled_col = consumer_col ^ (consumer_row << 2);
                    const F4 val = output_lds[wave * 256 + consumer_row * 16 + swizzled_col / 4];
                    const int32_t c = int32_t(col);
                    const int64_t idx = int64_t(r_abs) * p.stride_logits + int64_t(c - w.start);
                    if (w.start <= c && c + 3 < w.end) {
                        if constexpr (Bf16IO) {
                            const I2 pk = pack_f4_to_bf16_i2(val);
                            __builtin_memcpy(reinterpret_cast<uint16_t *>(p.logits) + idx, &pk, 8);
                        } else {
                            __builtin_memcpy(reinterpret_cast<float *>(p.logits) + idx, &val, 16);
                        }
                    } else if (w.start <= c + 3 && c < w.end) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (w.start <= c + j && c + j < w.end) {
                                if constexpr (Bf16IO)
                                    reinterpret_cast<uint16_t *>(p.logits)[idx + j] = f32_to_bf16_rne(val[j]);
                                else
                                    reinterpret_cast<float *>(p.logits)[idx + j] = val[j];
                            }
                        }
                    }
                }
            }
            __builtin_hcu_sched_barrier(0);
            __builtin_hcu_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_hcu_sched_barrier(0);
        }
        barrier();
    }
}

// Recompute marked K columns from the original Q and K. Run after Q repair
// on the same stream so this kernel owns the final result at intersections.
struct MxFp8KRepairParams {
    const uint8_t *q_raw;
    const uint8_t *kv_raw;
    const int32_t *q_sf;
    const int32_t *kv_sf;
    const void *weights_raw;
    const int32_t *cu_seq_len_k_start;
    const int32_t *cu_seq_len_k_end;
    void *logits;
    const int32_t *fallback_flag;
    const int32_t *k_bad_cnt;
    const uint32_t *k_bad_cols;
    int64_t seq_len, seq_len_kv, num_heads;
    int64_t stride_weights_raw;
    int64_t stride_logits;
    uint32_t max_seqlen_k;
};

static_assert(std::is_standard_layout_v<MxFp8KRepairParams>);

template <int HeadDim, bool Bf16IO>
__global__ __launch_bounds__(256) void repair_mxfp8_bad_k_cols(MxFp8KRepairParams p) {
    if (__builtin_expect(__builtin_hcu_readfirstlane(*p.fallback_flag) != 0, false))
        return;
    const int raw_k_cnt = __builtin_hcu_readfirstlane(*p.k_bad_cnt);
    if (__builtin_expect(raw_k_cnt <= 0, true))
        return;

    const int k_cnt = min(raw_k_cnt, kMaxBadKCols);
    const int kb_tiles = (k_cnt + 15) >> 4;
    const int m_tiles = int((p.seq_len + 15) >> 4);
    const int64_t k_total_tasks = int64_t(m_tiles) * int64_t(kb_tiles);
    const int wave = __builtin_hcu_readfirstlane(threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    const int slot = lane & 15;
    const int col_grp = lane >> 4;
    const int boff = col_grp * 8;
    const int seq_len_kv = int(p.seq_len_kv);
    const int num_heads = int(p.num_heads);
    const int64_t wave_gid = int64_t(blockIdx.x) * 4 + wave;
    const int64_t total_waves = int64_t(gridDim.x) * 4;
    F4 zero_acc = {0.f, 0.f, 0.f, 0.f};
    asm("" : "+v"(zero_acc));

    for (int64_t task = wave_gid; task < k_total_tasks; task += total_waves) {
        const int m16_idx = int(task / kb_tiles);
        const int kb_idx = int(task % kb_tiles);
        const int64_t m0 = int64_t(m16_idx) * 16;
        const int valid_m = int(min<int64_t>(16, p.seq_len - m0));
        const int kb0 = kb_idx * 16;
        const int valid_k = min(16, k_cnt - kb0);

        RowWindow rw = {0, 0};
        if (slot < valid_m) {
            const int64_t r_abs = m0 + slot;
            rw = common::clamp_row_window(
                p.cu_seq_len_k_start ? p.cu_seq_len_k_start[r_abs] : 0,
                p.cu_seq_len_k_end ? p.cu_seq_len_k_end[r_abs] : seq_len_kv,
                seq_len_kv, p.max_seqlen_k);
        }
        int32_t min_s = (slot < valid_m && rw.start < rw.end) ? rw.start : seq_len_kv;
        int32_t max_e = (slot < valid_m && rw.start < rw.end) ? rw.end : 0;
#pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) {
            min_s = min(min_s, __shfl_xor(min_s, mask));
            max_e = max(max_e, __shfl_xor(max_e, mask));
        }

        const int my_k_col = (slot < valid_k) ? int(p.k_bad_cols[kb0 + slot]) : -1;
        if (__ballot(my_k_col >= min_s && my_k_col < max_e) == 0)
            continue;

        int kc[4];
#pragma unroll
        for (int e = 0; e < 4; ++e)
            kc[e] = __shfl(my_k_col, col_grp * 4 + e, 64);

        I2 kg0 = {0, 0}, kg1 = {0, 0}, kg2 = {0, 0}, kg3 = {0, 0};
        float ek_hi = 0.f;
        float rk0 = 0.f, rk1 = 0.f, rk2 = 0.f, rk3 = 0.f;
        if (slot < valid_k) {
            const uint8_t *kr = p.kv_raw + int64_t(my_k_col) * HeadDim;
            kg0 = load_i2_a4(kr + 0 + boff);
            kg1 = load_i2_a4(kr + 32 + boff);
            if constexpr (HeadDim == 128) {
                kg2 = load_i2_a4(kr + 64 + boff);
                kg3 = load_i2_a4(kr + 96 + boff);
            }
            const uint32_t ksf = uint32_t(p.kv_sf[my_k_col]);
            uint32_t k_lo, k_hi;
            common::sf_min_max<HeadDim / 32>(ksf, k_lo, k_hi);
            ek_hi = ue8m0_to_f32(k_hi);
            rk0 = ue8m0_to_f32(127u - (k_hi - (ksf & 0xffu)));
            rk1 = ue8m0_to_f32(127u - (k_hi - ((ksf >> 8) & 0xffu)));
            if constexpr (HeadDim == 128) {
                rk2 = ue8m0_to_f32(127u - (k_hi - ((ksf >> 16) & 0xffu)));
                rk3 = ue8m0_to_f32(127u - (k_hi - (ksf >> 24)));
            }
        }
        F4 k_scale_hi, sk0, sk1, sk2, sk3;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int src_l = col_grp * 4 + e;
            k_scale_hi[e] = __shfl(ek_hi, src_l, 64);
            sk0[e] = __shfl(rk0, src_l, 64);
            sk1[e] = __shfl(rk1, src_l, 64);
            if constexpr (HeadDim == 128) {
                sk2[e] = __shfl(rk2, src_l, 64);
                sk3[e] = __shfl(rk3, src_l, 64);
            }
        }

        F4 acc = {0.f, 0.f, 0.f, 0.f};
        const int64_t r_abs = m0 + slot;
        const bool r_valid = (slot < valid_m);
        for (int h = 0; h < num_heads; ++h) {
            I2 qg0 = {0, 0}, qg1 = {0, 0}, qg2 = {0, 0}, qg3 = {0, 0};
            float rq0 = 0.f, rq1 = 0.f, rq2 = 0.f, rq3 = 0.f;
            float we = 0.f;
            if (r_valid) {
                const int64_t q_vec = r_abs * num_heads + h;
                const uint8_t *qr = p.q_raw + q_vec * HeadDim;
                qg0 = load_i2_a4(qr + 0 + boff);
                qg1 = load_i2_a4(qr + 32 + boff);
                if constexpr (HeadDim == 128) {
                    qg2 = load_i2_a4(qr + 64 + boff);
                    qg3 = load_i2_a4(qr + 96 + boff);
                }
                const uint32_t qsf = uint32_t(p.q_sf[q_vec]);
                uint32_t q_lo, q_hi;
                common::sf_min_max<HeadDim / 32>(qsf, q_lo, q_hi);
                rq0 = ue8m0_to_f32(127u - (q_hi - (qsf & 0xffu)));
                rq1 = ue8m0_to_f32(127u - (q_hi - ((qsf >> 8) & 0xffu)));
                if constexpr (HeadDim == 128) {
                    rq2 = ue8m0_to_f32(127u - (q_hi - ((qsf >> 16) & 0xffu)));
                    rq3 = ue8m0_to_f32(127u - (q_hi - (qsf >> 24)));
                }
                const float wv = Bf16IO
                    ? bf16_to_f32(reinterpret_cast<const uint16_t *>(p.weights_raw)[r_abs * p.stride_weights_raw + h])
                    : reinterpret_cast<const float *>(p.weights_raw)[r_abs * p.stride_weights_raw + h];
                we = wv * ue8m0_to_f32(q_hi);
            }
            F4 d0 = mmac_lit_i2(qg0, kg0, zero_acc);
            F4 d1 = mmac_lit_i2(qg1, kg1, zero_acc);
            F4 dot = pk_mul(pk_mul(d0, F4{rq0, rq0, rq0, rq0}), sk0)
                   + pk_mul(pk_mul(d1, F4{rq1, rq1, rq1, rq1}), sk1);
            if constexpr (HeadDim == 128) {
                F4 d2 = mmac_lit_i2(qg2, kg2, zero_acc);
                F4 d3 = mmac_lit_i2(qg3, kg3, zero_acc);
                // Accumulate groups in the same order as the Q repair and cold path.
                dot += pk_mul(pk_mul(d2, F4{rq2, rq2, rq2, rq2}), sk2);
                dot += pk_mul(pk_mul(d3, F4{rq3, rq3, rq3, rq3}), sk3);
            }
            acc = accumulate_relu_ready(acc, dot, F2{we, we});
        }
        acc = pk_mul(acc, k_scale_hi);

        if (r_valid) {
            const int64_t row_base = r_abs * p.stride_logits;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int c = kc[e];
                if (c >= rw.start && c < rw.end) {
                    const int64_t idx = row_base + int64_t(c - rw.start);
                    if constexpr (Bf16IO)
                        reinterpret_cast<uint16_t *>(p.logits)[idx] = f32_to_bf16_rne(acc[e]);
                    else
                        reinterpret_cast<float *>(p.logits)[idx] = acc[e];
                }
            }
        }
    }
}

#endif
} // namespace deepgemm::mqa::mx_fp8
