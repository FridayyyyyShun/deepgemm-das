// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SM100-compatible MXFP8 / MXFP4 MQA logits kernels (gfx936 / gfx938):
// Stage 1 dequantizes one group per four threads into BF16.
// Stage 2 runs BF16 MMAC with FP32 accumulation. Unsafe tiles use raw MX data.

#pragma once
#include "mqa_logits_bf16_impl.hpp"
#include "mqa_logits/common/mx_scale.hpp"
#include "mqa_logits/common/mx_store.hpp"
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace deepgemm::mqa::mx {
using common::F2;
using common::F4;
using common::I2;
using common::I4;
using common::RowWindow;
using common::tail_rows;
using common::TileWindow;

struct MqaMxParams {
    uint32_t max_seqlen_k = 0;
    int is_fp4 = 0;
    const uint16_t *q_bf16;
    const uint16_t *k_bf16;
    const uint8_t *q_raw;
    const uint8_t *kv_raw;
    const int32_t *q_sf;
    const int32_t *kv_sf;
    const int32_t *extreme_flag;
    const void *weights;
    void *logits;
    const int32_t *cu_seq_len_k_start;
    const int32_t *cu_seq_len_k_end;
    int64_t seq_len, seq_len_kv, num_heads, head_dim;
    int64_t stride_weights, stride_logits;
};

static_assert(std::is_standard_layout_v<MqaMxParams>);

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
using bf16::B4;
using bf16::bf16_relu_fma_ip;
using bf16::load_kv4;
using bf16::make_kv_resource;
using bf16::mmac_bf16;
using bf16::mmac_first;
using bf16::swizzle_2d;

using common::f32_to_bf16_rne;
using common::pack_f4_to_bf16_i2;

__device__ __forceinline__ float decode_fp4_raw_f32(uint32_t code) {
    const uint32_t mag = code & 7u;
    const uint32_t lo = __builtin_amdgcn_perm(0xc0804000u, 0xc0800000u, mag);
    const uint32_t hi = __builtin_amdgcn_perm(0x40404040u, 0x3f3f3f00u, mag);
    const uint32_t bf16 = ((code & 8u) << 12) | (hi << 8) | lo;
    return __builtin_bit_cast(float, bf16 << 16);
}

__device__ __forceinline__ float decode_fp8_raw_f32(uint8_t b) {
    const uint32_t sign = (uint32_t(b & 0x80u)) << 24;
    const uint32_t mag = b & 0x7fu;
    if (mag == 0u)
        return __builtin_bit_cast(float, sign);
    if (mag == 0x7fu)
        return __builtin_bit_cast(float, sign | 0x7fc00000u);
    const uint32_t exp = mag >> 3;
    const uint32_t mant = mag & 7u;
    if (exp == 0u) {
        const float v = float(mant) * 0.001953125f; // mant * 2^-9
        return sign ? -v : v;
    }
    const uint32_t f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __builtin_bit_cast(float, f32_bits);
}

struct Fp4Bf16Lut {
    uint32_t lo0, lo1, hi0, hi1;
};

__device__ __forceinline__ Fp4Bf16Lut make_fp4_bf16_lut(uint32_t scale) {
    const uint32_t delta = (scale - 127u) << 7;
    const uint32_t d_pair = delta * 0x10001u;
    const uint32_t p0 = 0x3f000000u + (delta << 16);
    const uint32_t p1 = 0x3fc03f80u + d_pair;
    const uint32_t p2 = 0x40404000u + d_pair;
    const uint32_t p3 = 0x40c04080u + d_pair;
    return {__builtin_amdgcn_perm(p1, p0, 0x06040200u),
            __builtin_amdgcn_perm(p3, p2, 0x06040200u),
            __builtin_amdgcn_perm(p1, p0, 0x07050301u),
            __builtin_amdgcn_perm(p3, p2, 0x07050301u)};
}

__device__ __forceinline__ I4 decode_fp4x8_bf16(uint32_t w, const Fp4Bf16Lut &lut) {
    const uint32_t se = w & 0x07070707u;
    const uint32_t so = (w >> 4) & 0x07070707u;
    const uint32_t el = __builtin_amdgcn_perm(lut.lo1, lut.lo0, se);
    const uint32_t ol = __builtin_amdgcn_perm(lut.lo1, lut.lo0, so);
    const uint32_t eh = __builtin_amdgcn_perm(lut.hi1, lut.hi0, se) | ((w << 4) & 0x80808080u);
    const uint32_t oh = __builtin_amdgcn_perm(lut.hi1, lut.hi0, so) | (w & 0x80808080u);
    const uint32_t l01 = __builtin_amdgcn_perm(ol, el, 0x05010400u);
    const uint32_t l23 = __builtin_amdgcn_perm(ol, el, 0x07030602u);
    const uint32_t h01 = __builtin_amdgcn_perm(oh, eh, 0x05010400u);
    const uint32_t h23 = __builtin_amdgcn_perm(oh, eh, 0x07030602u);
    return {int(__builtin_amdgcn_perm(h01, l01, 0x05010400u)),
            int(__builtin_amdgcn_perm(h01, l01, 0x07030602u)),
            int(__builtin_amdgcn_perm(h23, l23, 0x05010400u)),
            int(__builtin_amdgcn_perm(h23, l23, 0x07030602u))};
}

__device__ __forceinline__ uint32_t decode_fp8_1_slow(uint32_t b, uint32_t s_m7, uint32_t s_m127) {
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t mag = b & 0x7fu;
    // Select per byte so one subnormal or NaN does not serialize several
    // branches across a wave. Zero keeps its sign and skips the exponent shift.
    const uint32_t sl = __builtin_amdgcn_perm(0x60402000u, 0xc0800000u, mag);
    const uint32_t sh = __builtin_amdgcn_perm(0x3c3c3c3cu, 0x3b3b3b00u, mag);
    const uint32_t subnormal = ((sh << 8) | sl) + (mag ? s_m127 : 0u);
    const uint32_t normal = (mag << 4) + s_m7;
    const uint32_t bits = sign | (mag >= 8u ? normal : subnormal);
    return mag == 0x7fu ? 0x7fc0u : bits;  // Canonical positive NaN for signed integer ReLU.
}

__device__ __forceinline__ I2 decode_fp8x4_fast(uint32_t w, uint32_t s_m7, uint32_t s_m7_pair,
                                                uint32_t s_m127) {
    const uint32_t x = w & 0x7f7f7f7fu;
    const uint32_t ge8 = common::fp8x4_finite_ge(x, 8u);
    const uint32_t is0 = ((x + 0x7f7f7f7fu) ^ 0x80808080u) & 0x80808080u;
    if (__builtin_expect((ge8 | is0) == 0x80808080u, true)) {
        const uint32_t p01 = __builtin_amdgcn_perm(0u, w, 0x0c010c00u);
        const uint32_t p23 = __builtin_amdgcn_perm(0u, w, 0x0c030c02u);
        uint32_t r0 = ((p01 & 0x00800080u) << 8) | (((p01 & 0x007f007fu) << 4) + s_m7_pair);
        uint32_t r1 = ((p23 & 0x00800080u) << 8) | (((p23 & 0x007f007fu) << 4) + s_m7_pair);
        if (is0 != 0u) {
            const uint32_t m01 =
                ((__builtin_amdgcn_perm(0u, ge8, 0x0c010c00u) >> 7) * 0x7fffu) | 0x80008000u;
            const uint32_t m23 =
                ((__builtin_amdgcn_perm(0u, ge8, 0x0c030c02u) >> 7) * 0x7fffu) | 0x80008000u;
            r0 &= m01;
            r1 &= m23;
        }
        return {int(r0), int(r1)};
    }
    const uint32_t r0 = decode_fp8_1_slow(w & 0xffu, s_m7, s_m127) |
                        (decode_fp8_1_slow((w >> 8) & 0xffu, s_m7, s_m127) << 16);
    const uint32_t r1 = decode_fp8_1_slow((w >> 16) & 0xffu, s_m7, s_m127) |
                        (decode_fp8_1_slow((w >> 24) & 0xffu, s_m7, s_m127) << 16);
    return {int(r0), int(r1)};
}

// Coalesced 4-threads-per-group MXFP8/MXFP4 -> BF16 dequantization.
// Each thread reads 8 elements (4B FP4 or 8B FP8) and writes 16B coalesced BF16 (I4).
// Bound the decoded magnitudes, including dense groups with many large values.
// At these limits the largest E2M1 and E4M3FN values are 24576 and 28672.
// Their BF16 bits interpreted as FP16 have magnitude <= 6.875, so each
// squared term in the former packed guard is < 48. Even with 128 heads
// (at most 1096 terms per half), the FP16 sum cannot overflow.
__device__ __forceinline__ bool mx_needs_ordered(uint32_t sc, bool is_fp4) {
    // Keep nonzero operands >= 2^-63 so that FP32 products stay normal.
    const uint32_t lo = is_fp4 ? 65u : 73u;
    const uint32_t hi = is_fp4 ? 139u : 133u;
    return sc < lo || sc > hi;
}

template <int Groups>
__device__ __forceinline__ bool mx_vector_needs_ordered(uint32_t scales, bool is_fp4) {
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        if (mx_needs_ordered((scales >> (8 * g)) & 0xffu, is_fp4))
            return true;
    }
    return false;
}

struct DequantRows {
    const uint8_t *src;
    const int32_t *sf;
    uint16_t *dst;
    int64_t rows;
};

template <int HeadDim, bool IsFP4>
__device__ __forceinline__ void dequant_mx_rows(
    DequantRows input, int32_t *__restrict__ extreme_flag, uint32_t block) {
    constexpr int G = HeadDim / 32;
    const int64_t total_lanes = input.rows * G * 4;
    const int64_t step = int64_t(gridDim.x) * 256;
    for (int64_t idx = int64_t(block) * 256 + threadIdx.x; idx < total_lanes; idx += step) {
        const int64_t gid = idx >> 2;
        const int sub4 = int(idx & 3);
        const int64_t row = gid / G;
        const int g = int(gid % G);
        const uint32_t sf_word = uint32_t(input.sf[row]);
        const uint32_t sc = (sf_word >> (g * 8)) & 0xffu;
        I4 out_v;
        if (__builtin_expect(mx_needs_ordered(sc, IsFP4), false)) {
            if (sub4 == 0)
                atomicExch(extreme_flag, 1);
            out_v = {0x7fc07fc0, 0x7fc07fc0, 0x7fc07fc0, 0x7fc07fc0};
        } else if constexpr (IsFP4) {
            uint32_t w;
            __builtin_memcpy(&w, input.src + gid * 16 + sub4 * 4, 4);
            out_v = decode_fp4x8_bf16(w, make_fp4_bf16_lut(sc));
        } else {
            uint32_t w0, w1;
            __builtin_memcpy(&w0, input.src + gid * 32 + sub4 * 8, 4);
            __builtin_memcpy(&w1, input.src + gid * 32 + sub4 * 8 + 4, 4);
            const uint32_t s_m7 = (sc - 7u) << 7;
            const uint32_t s_m7_pair = s_m7 * 0x10001u;
            const uint32_t s_m127 = (sc - 127u) << 7;
            const I2 lo = decode_fp8x4_fast(w0, s_m7, s_m7_pair, s_m127);
            const I2 hi = decode_fp8x4_fast(w1, s_m7, s_m7_pair, s_m127);
            out_v = {lo[0], lo[1], hi[0], hi[1]};
        }
        *reinterpret_cast<I4 *>(input.dst + idx * 8) = out_v;
    }
}

template <int HeadDim, bool IsFP4>
__global__ __launch_bounds__(256) void dequant_mx_to_bf16(
    const uint8_t *__restrict__ src, const int32_t *__restrict__ sf,
    uint16_t *__restrict__ dst, int32_t *__restrict__ extreme_flag, int64_t num_rows) {
    dequant_mx_rows<HeadDim, IsFP4>({src, sf, dst, num_rows}, extreme_flag, blockIdx.x);
}

// One launch for gfx936 MXFP8. Each CTA accesses only one input, including the
// partially populated last block of Q. K's first block starts at local row 0.
template <int HeadDim>
__global__ __launch_bounds__(256) void dequant_mxfp8_qk(
    DequantRows q, DequantRows k, int32_t *__restrict__ extreme_flag, uint32_t q_blocks) {
    const bool use_k = blockIdx.x >= q_blocks;
    const uint32_t block = use_k ? blockIdx.x - q_blocks : blockIdx.x;
    dequant_mx_rows<HeadDim, false>(use_k ? k : q, extreme_flag, block);
}

// Raw group dots fit in FP32. Applying two UE8M0 scales can shift by
// [-254, 254] bits before a compensating weight brings the score back in
// range. Keep that intermediate and the ordered head sum in FP64 here only.
template <int HeadDim, bool Bf16IO>
__device__ __noinline__ void mx_cold_ordered_tile(
    const uint8_t *q_raw, const uint8_t *kv_raw, const int32_t *q_sf, const int32_t *kv_sf,
    const void *weights, const int32_t *cu_seq_len_k_start, const int32_t *cu_seq_len_k_end, void *logits,
    int seq_len_kv, int num_heads, int is_fp4, int64_t stride_weights,
    uint32_t max_seqlen_k, int64_t stride_logits,
    int row_begin, int col_begin, int valid_m, int valid_n, uint8_t *repair_mask = nullptr) {
    constexpr int G = HeadDim / 32;
    const int tid = threadIdx.x;
    const int total = valid_m * valid_n;
    const int row_bytes = is_fp4 ? (HeadDim / 2) : HeadDim;
    // The shared BF16 path has already written its normal scores. Reuse its
    // LDS to mark the rows and columns needing repair. The INT8/FP8 paths
    // skip their main kernel on failure and still require a full recompute.
    if (repair_mask) {
        __syncthreads();
        if (tid < valid_m) {
            const int64_t base = int64_t(row_begin + tid) * num_heads;
            bool repair = false;
            for (int h = 0; h < num_heads && !repair; ++h)
                repair = mx_vector_needs_ordered<G>(uint32_t(q_sf[base + h]), is_fp4);
            repair_mask[tid] = repair;
        }
        if (tid < valid_n)
            repair_mask[valid_m + tid] =
                mx_vector_needs_ordered<G>(uint32_t(kv_sf[col_begin + tid]), is_fp4);
        __syncthreads();
    }
    for (int idx = tid; idx < total; idx += 256) {
        const int row = row_begin + idx / valid_n;
        const int col = col_begin + idx % valid_n;
        if (repair_mask && !repair_mask[row - row_begin] && !repair_mask[valid_m + (col - col_begin)])
            continue;
        const common::RowWindow w = common::clamp_row_window(
            cu_seq_len_k_start ? cu_seq_len_k_start[row] : 0,
            cu_seq_len_k_end ? cu_seq_len_k_end[row] : seq_len_kv,
            seq_len_kv, max_seqlen_k);
        if (col < w.start || col >= w.end)
            continue;
        const int local_col = col - w.start;
        const uint8_t *k_row = kv_raw + int64_t(col) * row_bytes;
        const uint32_t ksf_word = uint32_t(kv_sf[col]);
        double acc = 0.0;
        for (int h = 0; h < num_heads; ++h) {
            const uint8_t *q_row = q_raw + (int64_t(row) * num_heads + h) * row_bytes;
            const uint32_t qsf_word = uint32_t(q_sf[int64_t(row) * num_heads + h]);
            double dot = 0.0;
            for (int g = 0; g < G; ++g) {
                const uint32_t eq = (qsf_word >> (g * 8)) & 0xffu;
                const uint32_t ek = (ksf_word >> (g * 8)) & 0xffu;
                float gd = 0.f;
                if (is_fp4) {
                    const uint8_t *qg = q_row + g * 16;
                    const uint8_t *kg = k_row + g * 16;
                    for (int b = 0; b < 16; ++b) {
                        const uint32_t qb = qg[b], kb = kg[b];
                        gd += decode_fp4_raw_f32(qb & 15u) * decode_fp4_raw_f32(kb & 15u);
                        gd += decode_fp4_raw_f32(qb >> 4) * decode_fp4_raw_f32(kb >> 4);
                    }
                } else {
                    const uint8_t *qg = q_row + g * 32;
                    const uint8_t *kg = k_row + g * 32;
                    for (int b = 0; b < 32; ++b)
                        gd += decode_fp8_raw_f32(qg[b]) * decode_fp8_raw_f32(kg[b]);
                }
                if (eq == 255u || ek == 255u)
                    dot += __builtin_bit_cast(float, 0x7fc00000u);
                else
                    dot += ldexp(static_cast<double>(gd), int(eq) + int(ek) - 254);
            }
            float wv;
            if constexpr (Bf16IO) {
                const uint16_t wb =
                    reinterpret_cast<const uint16_t *>(weights)[int64_t(row) * stride_weights + h];
                wv = __builtin_bit_cast(float, uint32_t(wb) << 16);
            } else {
                wv = reinterpret_cast<const float *>(weights)[int64_t(row) * stride_weights + h];
            }
            acc += (dot < 0.0 ? 0.0 : dot) * wv;  // Preserve NaN through ReLU.
        }
        const float result = static_cast<float>(acc);
        const int64_t out_idx = int64_t(row) * stride_logits + local_col;
        if constexpr (Bf16IO)
            reinterpret_cast<uint16_t *>(logits)[out_idx] = f32_to_bf16_rne(result);
        else
            reinterpret_cast<float *>(logits)[out_idx] = result;
    }
}

template <int HeadBatch, bool Bf16IO>
using MxWRaw = std::conditional_t<
    Bf16IO,
    std::conditional_t<HeadBatch == 4, I2, int>,
    std::conditional_t<HeadBatch == 4, I4, std::conditional_t<HeadBatch == 2, I2, int>>>;

// Branchless raw weight load with ZERO post-load ALU so buffer_load stays asynchronous across
// MMAC + barrier. Host dispatch guarantees 4B/8B alignment whenever Bf16IO selects HB=2/4.
template <int HeadBatch, bool Bf16IO>
__device__ __forceinline__ MxWRaw<HeadBatch, Bf16IO> mx_load_w_raw(
    const void *w_block_base, int head, uint32_t w_row_off_elems) {
    if constexpr (Bf16IO) {
        const auto *wb = reinterpret_cast<const uint16_t *>(w_block_base) + head;
        const I4 wr = make_kv_resource(wb);
        const uint32_t off = w_row_off_elems * 2u;
        if constexpr (HeadBatch == 4)
            return __builtin_bit_cast(I2, __builtin_hcu_buffer_load_dwordx2(wr, 0, off, false, false));
        else if constexpr (HeadBatch == 2)
            return int(__builtin_hcu_buffer_load_dword(wr, 0, off, false, false));
        else
            return int(uint32_t(__builtin_hcu_buffer_load_ushort(wr, 0, off, false, false)));
    } else {
        const auto *wf = reinterpret_cast<const float *>(w_block_base) + head;
        const I4 wr = make_kv_resource(wf);
        const uint32_t off = w_row_off_elems * 4u;
        if constexpr (HeadBatch == 4)
            return __builtin_bit_cast(I4, __builtin_hcu_buffer_load_dwordx4(wr, 0, off, false, false));
        else if constexpr (HeadBatch == 2)
            return __builtin_bit_cast(I2, __builtin_hcu_buffer_load_dwordx2(wr, 0, off, false, false));
        else
            return int(__builtin_hcu_buffer_load_dword(wr, 0, off, false, false));
    }
}

template <bool Bf16IO>
__device__ __forceinline__ float mx_bpermute_w(int lane, int r, int w_word_raw, int sub) {
    const uint32_t bits = uint32_t(__builtin_amdgcn_ds_bpermute((r * 16 + (lane & 15)) * 4, w_word_raw));
    if constexpr (Bf16IO)
        return __builtin_bit_cast(float, (sub & 1) ? (bits & 0xffff0000u) : (bits << 16));
    else
        return __builtin_bit_cast(float, bits);
}

// Double-buffered BN=256 MX MQA kernel (small shapes & non-divisible-H fallbacks).
template <int HeadDim, int BM, int HeadBatch, bool Bf16IO, bool EvenM, bool EvenN>
__global__ __launch_bounds__(256) void tiled_opt_mx(MqaMxParams p) {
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
    static_assert(StageChunks == 256 || StageChunks == 512);
    static_assert(2 * StageBytes <= OutputBytes);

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
    RowWindow cached_window;
    const TileWindow tile =
        common::load_tile_window(p, row_begin, col_begin, valid_m, valid_n, lane, cached_window);
    const bool tile_full = tile.full;
    if (!tile.any)
        return;

    const I4 kv_resource = make_kv_resource(p.k_bf16 + int64_t(col_begin) * HeadDim);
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
    const uint16_t *q_block = p.q_bf16 + int64_t(row_begin) * Heads * HeadDim;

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

    using WVal = MxWRaw<HeadBatch, Bf16IO>;
    const int w_row = EvenM ? (BM == 64 ? lane : min(lane, 31)) : min(lane, valid_m - 1);
    const void *w_block = Bf16IO
        ? static_cast<const void *>(reinterpret_cast<const uint16_t *>(p.weights) +
                                    int64_t(row_begin) * p.stride_weights)
        : static_cast<const void *>(reinterpret_cast<const float *>(p.weights) +
                                    int64_t(row_begin) * p.stride_weights);
    const uint32_t w_row_off = uint32_t(w_row) * uint32_t(p.stride_weights);
    auto load_w = [&](int head) -> WVal {
        return mx_load_w_raw<HeadBatch, Bf16IO>(w_block, head, w_row_off);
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
            int w_lane_raw;
            if constexpr (Bf16IO) {
                if constexpr (HeadBatch == 4)
                    w_lane_raw = cur_w[sub >> 1];
                else
                    w_lane_raw = cur_w;
            } else {
                if constexpr (HeadBatch == 1)
                    w_lane_raw = cur_w;
                else
                    w_lane_raw = cur_w[sub];
            }
            const I4 *sub_ptr = st_ptr + sub * SubHeadI4;
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                I4 q_cur[Frags];
#pragma unroll
                for (int f = 0; f < Frags; ++f)
                    q_cur[f] = sub_ptr[(r * Frags + f) * 64 + q_slot(lane, f)];
                const float wr = mx_bpermute_w<Bf16IO>(lane, r, w_lane_raw, sub);
                if (sub == HeadBatch - 1 && r == MT - 1) {
                    store_q(Stage ^ 1, next_q);
                    cur_w = load_w(next_head);
                }
                if (!(IsFirst && sub == 0 && r == 0)) {
                    const int prev_r = (r == 0) ? (MT - 1) : (r - 1);
                    bf16_relu_fma_ip<true>(dot, pend_w2, accum[prev_r]);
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
    bf16_relu_fma_ip<true>(dot, pend_w2, accum[MT - 1]);

    constexpr int Slots = WN / 4;
    auto swizzle = [](int row) { return row & (Slots - 1); };
    // On gfx936 a ragged grid uses the bounded stores throughout. Convert
    // once before the LDS exchange so vector and scalar tails share the
    // same NaN-safe rounding, and exchange 8 bytes per packet instead of 16.
#if defined(__gfx936__)
    constexpr bool PackBeforeLDS = Bf16IO && (!EvenM || !EvenN);
#else
    constexpr bool PackBeforeLDS = false;
#endif
    using Packet = std::conditional_t<PackBeforeLDS, I2, F4>;
    using LdsPacket = Packet __attribute__((address_space(3)));
    const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(shared));
    auto *output = reinterpret_cast<LdsPacket *>(uintptr_t(lds_base)) + wave * 16 * Slots;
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
            for (int t = 0; t < NT; ++t) {
                const int offset = producer_row * Slots + ((t * 4 + (lane >> 4)) ^ swizzle(producer_row));
                if constexpr (PackBeforeLDS)
                    output[offset] = pack_f4_to_bf16_i2(accum[r][t]);
                else
                    output[offset] = accum[r][t];
            }
            __builtin_hcu_sched_barrier(0);
            __builtin_hcu_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_hcu_sched_barrier(0);
#pragma unroll
            for (int packet = 0; packet < NT; ++packet) {
                const int consumer_row = packet * RowsPerPacket + consumer_group;
                const Packet result =
                    output[consumer_row * Slots + ((lane % Slots) ^ swizzle(consumer_row))];
                if constexpr (AlignedFull) {
                    if constexpr (Bf16IO) {
                        *reinterpret_cast<I2 *>(
                            reinterpret_cast<uint16_t *>(p.logits) + base +
                            (r * 16 + packet * RowsPerPacket) * stride) = common::bf16_store_packet(result);
                    } else {
                        auto *dst = __builtin_assume_aligned(
                            reinterpret_cast<float *>(p.logits) + base +
                                (r * 16 + packet * RowsPerPacket) * stride,
                            16);
                        __builtin_memcpy(dst, &result, sizeof(result));
                    }
                } else if (EvenM || row_begin + r * 16 + packet * RowsPerPacket < seq_len) {
                    const int out_row = row_begin + r * 16 + consumer_row;
                    const auto bounds = common::shuffle_row_window(
                        cached_window, r * 16 + consumer_row, tile_full);
                    if ((EvenM || out_row < seq_len) && (EvenN || out_col < seq_len_kv))
                        common::store_mx_logits4<Bf16IO>(p, out_row, out_col, result, bounds, tile_full);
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
        if (tile_full && aligned_start)
            write_output(std::true_type{}, start);
        else
            write_output(std::false_type{}, 0);
    } else {
        write_output(std::false_type{}, 0);
    }

    // A scale outside a row's window must not change that row's rounding.
    // Only the affected scores are overwritten after the regular stores.
    if (__builtin_expect(__builtin_hcu_readfirstlane(*p.extreme_flag) != 0, false)) {
        mx_cold_ordered_tile<HeadDim, Bf16IO>(
            p.q_raw, p.kv_raw, p.q_sf, p.kv_sf, p.weights, p.cu_seq_len_k_start, p.cu_seq_len_k_end, p.logits,
            seq_len_kv, Heads, p.is_fp4, p.stride_weights, p.max_seqlen_k, p.stride_logits,
            row_begin, col_begin, valid_m, valid_n, shared);
    }
}

// The INT8 and FP8 paths share this device-side fallback to avoid a host sync.
struct MqaMxColdParams {
    uint32_t max_seqlen_k = 0;
    int is_fp4 = 0;
    const uint8_t *q_raw;
    const uint8_t *kv_raw;
    const int32_t *q_sf;
    const int32_t *kv_sf;
    const int32_t *fallback_flag;
    const void *weights;
    void *logits;
    const int32_t *cu_seq_len_k_start;
    const int32_t *cu_seq_len_k_end;
    int64_t seq_len, seq_len_kv, num_heads;
    int64_t stride_weights, stride_logits;
};

static_assert(std::is_standard_layout_v<MqaMxColdParams>);

template <int HeadDim, bool Bf16IO>
__global__ __launch_bounds__(256) void mx_cold_ordered_fallback_kernel(MqaMxColdParams p) {
    if (__builtin_expect(__builtin_hcu_readfirstlane(*p.fallback_flag) == 0, true))
        return;
    constexpr int TileM = 32, TileN = 64;
    const int64_t gm = (p.seq_len + TileM - 1) / TileM;
    const int64_t gn = (p.seq_len_kv + TileN - 1) / TileN;
    const int64_t total_tiles = gm * gn;
    const int lane = threadIdx.x & 63;
    const int num_heads = int(p.num_heads);
    for (int64_t tile_idx = int64_t(blockIdx.x); tile_idx < total_tiles; tile_idx += int64_t(gridDim.x)) {
        const int row_begin = int(tile_idx / gn) * TileM;
        const int col_begin = int(tile_idx % gn) * TileN;
        const int valid_m = int(min<int64_t>(TileM, p.seq_len - row_begin));
        const int valid_n = int(min<int64_t>(TileN, p.seq_len_kv - col_begin));
        bool row_overlaps = false;
        const int seq_len_kv = int(p.seq_len_kv);
        if (lane < valid_m) {
            const common::RowWindow w = common::clamp_row_window(
                p.cu_seq_len_k_start ? p.cu_seq_len_k_start[row_begin + lane] : 0,
                p.cu_seq_len_k_end ? p.cu_seq_len_k_end[row_begin + lane] : seq_len_kv,
                seq_len_kv, p.max_seqlen_k);
            row_overlaps = (w.start < w.end) && (w.start < col_begin + valid_n) && (w.end > col_begin);
        }
        if (__ballot(row_overlaps) == 0)
            continue;
        mx_cold_ordered_tile<HeadDim, Bf16IO>(
            p.q_raw, p.kv_raw, p.q_sf, p.kv_sf, p.weights, p.cu_seq_len_k_start, p.cu_seq_len_k_end, p.logits,
            seq_len_kv, num_heads, p.is_fp4, p.stride_weights, p.max_seqlen_k, p.stride_logits,
            row_begin, col_begin, valid_m, valid_n);
    }
}

#endif
} // namespace deepgemm::mqa::mx
