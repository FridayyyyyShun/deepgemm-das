// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once
#include "paged_mqa_logits/paged_mqa_logits.h"
#include "paged_mqa_logits/cta_schedule.h"

namespace deepgemm {
using PagedFp4Float4 = float __attribute__((ext_vector_type(4)));
using PagedFp4Bf16x4 = short __attribute__((ext_vector_type(4)));
using PagedFp4Uint4 = unsigned __attribute__((ext_vector_type(4)));

struct PagedFp4Bf16 {
    using Fragment = PagedFp4Bf16x4;
    static constexpr int Steps = 8;

    __device__ static bool normal(unsigned x) {
        const unsigned low = x & 0x7f7f7f7fu;
        const unsigned below = ~((low + 0x20202020u) | x);
        const unsigned above = (low + 0x5f5f5f5fu) & x;
        return ((below | above) & 0x80808080u) == 0;
    }

    __device__ static Fragment convert(PagedFp4Uint4 bits, int step, int e) {
        const unsigned word = bits[step / 2] >> ((step & 1) * 16);
        // Magnitudes 0,.5,1,1.5,2,3,4,6 form two byte tables. The exponent's
        // parity determines the low bytes; adjacent exponent pairs share the
        // high byte. Four nibbles are expanded with byte-permute instructions.
        const unsigned parity = unsigned(e) & 1;
        const unsigned base = unsigned(e) >> 1;
        const unsigned low0 = 0x40008000u ^ ((0u - parity) & 0x80808000u);
        const unsigned low1 = 0x4000c080u ^ ((0u - parity) & 0x80808080u);
        const unsigned high0 = base * 0x01010100u - ((1u - parity) << 8);
        const unsigned high1 = base * 0x01010101u + parity * 0x00000101u + 0x01010000u;
        const unsigned code = __builtin_amdgcn_perm(word >> 4, word, 0x05010400u);
        const unsigned index = code & 0x07070707u;
        const unsigned low = __builtin_amdgcn_perm(low1, low0, index);
        const unsigned high = __builtin_amdgcn_perm(high1, high0, index) | ((code & 0x08080808u) << 4);
        const unsigned packed[2] = {
            __builtin_amdgcn_perm(high, low, 0x05010400u), __builtin_amdgcn_perm(high, low, 0x07030602u)};
        return __builtin_bit_cast(Fragment, packed);
    }

    static constexpr int ConvertSteps = 2;

    __device__ static void convert_block(PagedFp4Uint4 bits, int step, int exp, Fragment* out) {
        out[0] = convert(bits, step, exp);
        out[1] = convert(bits, step + 1, exp);
    }

    __device__ static PagedFp4Float4 mma(Fragment k, Fragment q, PagedFp4Float4 c) {
#if defined(__gfx936__)
        return __builtin_amdgcn_mmac_f32_16x16x16bf16(k, q, c);
#elif defined(__gfx938__)
        return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(k, q, c, false, false);
#else
        return c;
#endif
    }
};

// E8M0 exponents 114 through 140 keep every nonzero E2M1 value in the normal FP16 range.
struct PagedFp4Fp16 : PagedFp4Bf16 {
    static constexpr int ConvertSteps = 2;
    using Fragment = __fp16 __attribute__((ext_vector_type(4)));
    __device__ static bool normal(unsigned x) {
        const unsigned low = x & 0x7f7f7f7fu;
        const unsigned below = ~((low + 0x0e0e0e0eu) | x);
        const unsigned above = (low + 0x73737373u) & x;
        return ((below | above) & 0x80808080u) == 0;
    }

    __device__ static Fragment convert(PagedFp4Uint4 bits, int step, int e) {
        const unsigned word = bits[step / 2] >> ((step & 1) * 16);
        // The high byte of an exact FP16 E2M1 value is its E5M2 encoding.
        const unsigned delta = unsigned(e - 127);
        const unsigned low = 0x3e3c3800u + delta * 0x04040400u;
        const unsigned high = 0x46444240u + delta * 0x04040404u;
        const unsigned code = __builtin_amdgcn_perm(word >> 4, word, 0x05010400u);
        const unsigned bytes = __builtin_amdgcn_perm(high, low, code & 0x07070707u) | ((code & 0x08080808u) << 4);
        const unsigned packed[2] = {
            __builtin_amdgcn_perm(bytes, 0, 0x05000400u), __builtin_amdgcn_perm(bytes, 0, 0x07000600u)};
        return __builtin_bit_cast(Fragment, packed);
    }

    __device__ static void convert_block(PagedFp4Uint4 bits, int step, int e, Fragment* out) {
        const unsigned word = bits[step / 2];
        // The high byte of an exact FP16 E2M1 value is its E5M2 encoding.
        const unsigned delta = unsigned(e - 127);
        const unsigned low = 0x3e3c3800u + delta * 0x04040400u;
        const unsigned high = 0x46444240u + delta * 0x04040404u;
        const unsigned even = __builtin_amdgcn_perm(high, low, word & 0x07070707u) | ((word & 0x08080808u) << 4);
        const unsigned odd = __builtin_amdgcn_perm(high, low, (word >> 4) & 0x07070707u) | (word & 0x80808080u);
        const unsigned first[2] = {
            __builtin_amdgcn_perm(odd, even, 0x040c000cu), __builtin_amdgcn_perm(odd, even, 0x050c010cu)};
        const unsigned second[2] = {
            __builtin_amdgcn_perm(odd, even, 0x060c020cu), __builtin_amdgcn_perm(odd, even, 0x070c030cu)};
        out[0] = __builtin_bit_cast(Fragment, first);
        out[1] = __builtin_bit_cast(Fragment, second);
    }

    __device__ static PagedFp4Float4 mma(Fragment k, Fragment q, PagedFp4Float4 c) {
#if defined(__gfx936__)
        return __builtin_amdgcn_mmac_f32_16x16x16f16(k, q, c);
#elif defined(__gfx938__)
        return __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(k, q, c, false, false);
#else
        return c;
#endif
    }
};

template <int Block = 0>
__device__ inline const uint8_t* paged_fp4_token(const PagedMqaFp4Args& a, int row, int t, int& offset) {
    const int shift = Block ? (Block == 64 ? 6 : 3) : a.table_shift;
    const int page = a.table[int64_t(row) * a.table_stride + (t >> shift)];
    offset = t & ((1 << shift) - 1);
    return a.kv + int64_t(page) * a.kv_stride;
}

// Match LightOp's finite BF16 conversion range, including subnormals. Invalid
// MX scale 255 and FP4 values overflowing BF16 convert to zero in this API.
__device__ inline double paged_fp4_exact(unsigned code, unsigned scale) {
    const unsigned m = code & 7;
    if (m == 0 || scale == 255) {
        return 0;
    }
    const unsigned base = 0x3f00 + ((m >= 2 ? m : 0) << 6);
    if (int(base >> 7) + int(scale) - 127 >= 255) {
        return 0;
    }
    const double raw = m == 1 ? 0.5 : m < 4 ? m * 0.5 : m < 6 ? m - 2.0 : 2.0 * m - 8.0;
    return ldexp((code & 8) ? -raw : raw, int(scale) - 127);
}

template <int HT>
struct PagedFp4Fallback {
    PagedFp4Uint4 qbits[HT];
    int qexp[HT], loaded_row = -1;
    float weights[HT][4];
    bool normal_q = false;
    __device__ __forceinline__ void score(PagedMqaFp4Args a, int row, int start) {
        const int lane = threadIdx.x & 63, pos = lane & 15, group = lane >> 4;
        const int length = ::min(a.width, a.lens[row]), t = start + pos;
        if (loaded_row != row) {
            loaded_row = row;
            normal_q = true;
#pragma unroll
            for (int h = 0; h < HT; ++h) {
                const int head = h * 16 + pos;
                const unsigned sf = a.sf[int64_t(row) * a.heads + head];
                normal_q &= PagedFp4Bf16::normal(sf);
                qexp[h] = (sf >> (group * 8)) & 255;
                qbits[h] =
                    *reinterpret_cast<const PagedFp4Uint4*>(a.q + (int64_t(row) * a.heads + head) * 64 + group * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    weights[h][j] = a.weights[int64_t(row) * a.weight_stride + h * 16 + j * 4 + group];
                }
            }
            normal_q = __all(normal_q);
        }
        int offset = 0;
        const uint8_t* page = t < length ? paged_fp4_token(a, row, t, offset) : a.kv;
        const unsigned ks = t < length ? *reinterpret_cast<const unsigned*>(page + ((1 << a.table_shift) * 64) + offset * 4) : 0x7f7f7f7f;
        if (normal_q && __all(PagedFp4Bf16::normal(ks))) {
            auto bits = t < length ? *reinterpret_cast<const PagedFp4Uint4*>(page + offset * 64 + group * 16)
                                   : PagedFp4Uint4{0, 0, 0, 0};
            PagedFp4Float4 dot[HT];
#pragma unroll
            for (int h = 0; h < HT; ++h) {
                dot[h] = {0, 0, 0, 0};
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                asm volatile("" : "+v"(bits) : "v"(dot[0]));
                const auto k = PagedFp4Bf16::convert(bits, s, (ks >> (group * 8)) & 255);
#pragma unroll
                for (int h = 0; h < HT; ++h) {
                    asm volatile("" : "+v"(qbits[h]) : "v"(dot[h]));
                    const auto q = PagedFp4Bf16::convert(qbits[h], s, qexp[h]);
                    dot[h] = PagedFp4Bf16::mma(k, q, dot[h]);
                }
            }
            float value = 0;
#pragma unroll
            for (int h = 0; h < HT; ++h) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    value = fmaf(fmaxf(dot[h][j], 0.f), weights[h][j], value);
                }
            }
            value += __shfl_xor(value, 16, 64);
            value += __shfl_xor(value, 32, 64);
            if (group == 0 && t < length) {
                a.output[int64_t(row) * a.output_stride + t] = value;
            }
            return;
        }
        if (t >= length) {
            return;
        }
        const uint8_t* kp = page + offset * 64;
        double sum = 0;
        for (int h = group; h < a.heads; h += 4) {
            const uint8_t* qp = a.q + (int64_t(row) * a.heads + h) * 64;
            const unsigned qs = a.sf[int64_t(row) * a.heads + h];
            double dot = 0;
            for (int d = 0; d < 128; ++d) {
                const unsigned qv = (qp[d / 2] >> ((d & 1) * 4)) & 15;
                const unsigned kv = (kp[d / 2] >> ((d & 1) * 4)) & 15;
                dot += paged_fp4_exact(qv, (qs >> ((d / 32) * 8)) & 255) *
                       paged_fp4_exact(kv, (ks >> ((d / 32) * 8)) & 255);
            }
            sum += fmax(dot, 0.) * double(a.weights[int64_t(row) * a.weight_stride + h]);
        }
        sum += __shfl_xor(sum, 16, 64);
        sum += __shfl_xor(sum, 32, 64);
        if (group == 0) {
            a.output[int64_t(row) * a.output_stride + t] = float(sum);
        }
    }
};

// Defer the FP16 fallback until the expanded Q fragments are dead.
template <class Math>
constexpr bool paged_fp4_defer_fallback = std::is_same_v<Math, PagedFp4Fp16>;

// The converted Q fragments live only while scoring regular tiles. A wave
// can remember up to 64 exceptional (row, tile) pairs in this window.
// Small grids retain packed Q rather than expanded fragments. This bounds
// live registers while handling both normal and exceptional values in one launch.
template <class Math, int HT, int TableBlock>
struct PagedFp4Direct {
    PagedFp4Uint4 qbits[HT];
    int qexp[HT], loaded_row = -1;
    float weights[HT][4];
    bool normal_q = false;
    __device__ __forceinline__ void load(PagedMqaFp4Args a, int row) {
        const int lane = threadIdx.x & 63, pos = lane & 15, group = lane >> 4;
        if (loaded_row != row) {
            loaded_row = row;
            normal_q = true;
#pragma unroll
            for (int h = 0; h < HT; ++h) {
                const int head = h * 16 + pos;
                const unsigned sf = a.sf[int64_t(row) * a.heads + head];
                normal_q &= Math::normal(sf);
                qexp[h] = (sf >> (group * 8)) & 255;
                qbits[h] =
                    *reinterpret_cast<const PagedFp4Uint4*>(a.q + (int64_t(row) * a.heads + head) * 64 + group * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float w = a.weights[int64_t(row) * a.weight_stride + h * 16 + j * 4 + group];
                    weights[h][j] = w;
                }
            }
            normal_q = __all(normal_q);
        }
    }

    __device__ __forceinline__ void score(PagedMqaFp4Args a, int row, int start) {
        const int lane = threadIdx.x & 63, pos = lane & 15, group = lane >> 4;
        const int length = ::min(a.width, a.lens[row]), t = start + pos;
        load(a, row);
        int offset = 0;
        const uint8_t* page = t < length ? paged_fp4_token<TableBlock>(a, row, t, offset) : a.kv;
        const unsigned sf = t < length ? *reinterpret_cast<const unsigned*>(page + TableBlock * 64 + offset * 4) : 0x7f7f7f7f;
        if (normal_q && __all(Math::normal(sf))) {
            const int exp = (sf >> (group * 8)) & 255;
            auto bits = t < length ? *reinterpret_cast<const PagedFp4Uint4*>(page + offset * 64 + group * 16)
                                   : PagedFp4Uint4{0, 0, 0, 0};
            PagedFp4Float4 dot[HT];
#pragma unroll
            for (int h = 0; h < HT; ++h) {
                dot[h] = {0, 0, 0, 0};
            }
#pragma unroll
            for (int step = 0; step < Math::Steps; step += Math::ConvertSteps) {
                asm volatile("" : "+v"(bits) : "v"(dot[0]));
                typename Math::Fragment k[Math::ConvertSteps];
                Math::convert_block(bits, step, exp, k);
#pragma unroll
                for (int h = 0; h < HT; ++h) {
                    asm volatile("" : "+v"(qbits[h]) : "v"(dot[h]));
                    typename Math::Fragment q[Math::ConvertSteps];
                    Math::convert_block(qbits[h], step, qexp[h], q);
#pragma unroll
                    for (int j = 0; j < Math::ConvertSteps; ++j) {
                        dot[h] = Math::mma(k[j], q[j], dot[h]);
                    }
                }
            }
            float value = 0;
#pragma unroll
            for (int h = 0; h < HT; ++h) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    value = fmaf(fmaxf(dot[h][j], 0.f), weights[h][j], value);
                }
            }
            value += __shfl_xor(value, 16, 64);
            value += __shfl_xor(value, 32, 64);
            if (group == 0 && t < length) {
                a.output[int64_t(row) * a.output_stride + t] = value;
            }
        } else {
            PagedFp4Fallback<HT> fallback;
            fallback.score(a, row, start);
        }
    }
};

// A direct grid consumes explicit request descriptors or pairs adjacent rows
// within a run of device indices. Packed Q bounds the live register count.
template <class Math, int HT, int TableBlock, bool SingleRow, bool PairGrid = false>
__device__ __forceinline__ void paged_mqa_fp4_direct_compute(PagedMqaFp4Args a) {
    constexpr int Split = 64;
    const int first = int(blockIdx.y) * (PairGrid ? 2 : 1);
    int count = 1;
    bool same_request = true;
    if constexpr (PairGrid) {
        count = first + 1 < a.rows ? 2 : 1;
        if (count == 2) {
            same_request = a.request_plan ? a.request_plan[4 + first] == a.request_plan[4 + first + 1] :
                                           a.indices[first] == a.indices[first + 1];
        }
    } else if (!SingleRow && a.request_plan) {
        count = uint64_t(a.request_plan[4 + a.rows + first]) >> 32;
    } else if (!SingleRow && a.indices) {
        // The leading row of each pair is an even distance from its request start.
        // Search consecutive IDs in wave-sized groups, including the left sentinel.
        const int id = a.indices[first];
        const int lane = threadIdx.x & 63;
        for (int end = first;; end -= 64) {
            const int row = end - 1 - lane;
            const uint64_t stop = __ballot(row < 0 || a.indices[row] != id);
            if (stop) {
                if (__builtin_ctzll(stop) & 1) {
                    return;
                }
                break;
            }
        }
        count = first + 1 < a.rows && a.indices[first + 1] == id ? 2 : 1;
    }
    if (!count) {
        return;
    }
    const int lane = threadIdx.x & 63, pos = lane & 15, group = lane >> 4;
    const int start = int(blockIdx.x) * Split + int(threadIdx.x >> 6) * (Split / 4);
    int length[2] = {::min(a.width, a.lens[first]), count == 2 ? ::min(a.width, a.lens[first + 1]) : 0};
    const int reach = ::max(length[0], length[1]), leader = length[1] > length[0];
    if (start >= reach) {
        return;
    }
    PagedFp4Direct<Math, HT, TableBlock> scorer[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (i < count && start < length[i]) {
            scorer[i].load(a, first + i);
        }
    }
    const int t = start + pos;
    bool same = same_request;
    int page_id = 0;
    if constexpr (PairGrid) {
        constexpr int PagesPerTile = (16 + TableBlock - 1) / TableBlock;
        const int head_token = start + (lane % PagesPerTile) * TableBlock;
        if (lane < PagesPerTile && head_token < reach) {
            const int column = head_token / TableBlock;
            page_id = a.table[int64_t(first + leader) * a.table_stride + column];
            if (same_request && count == 2 && head_token < ::min(length[0], length[1])) {
                same = page_id == a.table[int64_t(first + 1 - leader) * a.table_stride + column];
            }
        }
        page_id = __shfl(page_id, pos / TableBlock, 64);
    } else if (count == 2 && t < ::min(length[0], length[1])) {
        constexpr int shift = TableBlock == 64 ? 6 : 3;
        same = a.table[int64_t(first) * a.table_stride + (t >> shift)] ==
               a.table[int64_t(first + 1) * a.table_stride + (t >> shift)];
    }
    if (!__all(same)) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (i < count && start < length[i]) {
                scorer[i].score(a, first + i, start);
            }
        }
        return;
    }
    int offset = 0;
    const uint8_t* page;
    if constexpr (PairGrid) {
        offset = t % TableBlock;
        page = a.kv + int64_t(page_id) * a.kv_stride;
    } else {
        page = t < reach ? paged_fp4_token<TableBlock>(a, first + leader, t, offset) : a.kv;
    }
    const unsigned sf = t < reach ? *reinterpret_cast<const unsigned*>(page + TableBlock * 64 + offset * 4) : 0x7f7f7f7f;
    const bool normal_k = __all(Math::normal(sf));
    const bool wide_k = PairGrid && !normal_k && __all(PagedFp4Bf16::normal(sf));
    bool fast[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        fast[i] = i < count && start < length[i] && scorer[i].normal_q && (normal_k || wide_k);
    }
    if (fast[0] || fast[1]) {
        auto accumulate = [&](auto arithmetic, auto all_rows) {
            using Compute = decltype(arithmetic);
            constexpr bool AllRowsActive = decltype(all_rows)::value;
            const int exp = (sf >> (group * 8)) & 255;
            auto bits = t < reach ? *reinterpret_cast<const PagedFp4Uint4*>(page + offset * 64 + group * 16)
                                  : PagedFp4Uint4{0, 0, 0, 0};
            PagedFp4Float4 dot[2][HT];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int h = 0; h < HT; ++h) {
                    dot[i][h] = {0, 0, 0, 0};
                }
            }
#pragma unroll
            for (int step = 0; step < Compute::Steps; step += Compute::ConvertSteps) {
                asm volatile("" : "+v"(bits) : "v"(dot[0][0]), "v"(dot[1][0]));
                typename Compute::Fragment k[Compute::ConvertSteps];
                Compute::convert_block(bits, step, exp, k);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (!AllRowsActive && !fast[i]) {
                        continue;
                    }
#pragma unroll
                    for (int h = 0; h < HT; ++h) {
                        typename Compute::Fragment q[Compute::ConvertSteps];
                        Compute::convert_block(scorer[i].qbits[h], step, scorer[i].qexp[h], q);
#pragma unroll
                        for (int j = 0; j < Compute::ConvertSteps; ++j) {
                            dot[i][h] = Compute::mma(k[j], q[j], dot[i][h]);
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (!AllRowsActive && !fast[i]) {
                    continue;
                }
                float value = 0;
#pragma unroll
                for (int h = 0; h < HT; ++h) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        value = fmaf(fmaxf(dot[i][h][j], 0.f), scorer[i].weights[h][j], value);
                    }
                }
                value += __shfl_xor(value, 16, 64);
                value += __shfl_xor(value, 32, 64);
                if (!group && t < length[i]) {
                    a.output[int64_t(first + i) * a.output_stride + t] = value;
                }
            }
        };
        auto score = [&](auto arithmetic) {
            if (fast[0] && fast[1]) {
                accumulate(arithmetic, std::true_type{});
            } else {
                accumulate(arithmetic, std::false_type{});
            }
        };
        if (wide_k) {
            score(PagedFp4Bf16{});
        } else {
            score(Math{});
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (i < count && start < length[i] && !fast[i]) {
            PagedFp4Fallback<HT> fallback;
            fallback.score(a, first + i, start);
        }
    }
}

template <bool SameTable, class Math, int HT, int TableBlock, int Rows = 2>
__device__ __forceinline__ uint64_t paged_mqa_fp4_score_window(PagedMqaFp4Args a, int first, int count, int split0, int split1) {
    const int lane = threadIdx.x & 63, pos = lane & 15, group = lane >> 4, wave = threadIdx.x >> 6;
    int length[Rows], reach = 0;
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        length[i] = i < count ? ::min(a.width, a.lens[first + i]) : 0;
        reach = ::max(reach, length[i]);
    }
    if (int64_t(split0) * 256 >= reach) {
        return 0;
    }
    uint64_t pending = 0;
    const int leader = Rows == 2 && length[1] > length[0];
    typename Math::Fragment q[Rows][HT][Math::Steps];
    float weight[Rows][HT][4];
    bool normal[Rows];
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        normal[i] = false;
        if (split0 * 256 >= length[i]) {
            continue;
        }
        normal[i] = true;
#pragma unroll
        for (int h = 0; h < HT; ++h) {
            const int head = h * 16 + pos;
            const unsigned sf = a.sf[int64_t(first + i) * a.heads + head];
            normal[i] &= Math::normal(sf);
            const int exp = (sf >> (group * 8)) & 255;
            const auto bits = *reinterpret_cast<const PagedFp4Uint4*>(
                a.q + (int64_t(first + i) * a.heads + head) * 64 + group * 16);
#pragma unroll
            for (int step = 0; step < Math::Steps; ++step) {
                q[i][h][step] = Math::convert(bits, step, exp);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = a.weights[int64_t(first + i) * a.weight_stride + h * 16 + j * 4 + group];
                weight[i][h][j] = w;
            }
        }
        normal[i] = __all(normal[i]);
    }
    for (int split = split0; split < ::min(split1, (reach + 255) / 256); ++split) {
        PagedFp4Uint4 payload[4];
        unsigned scales[4];
        bool shared[4] = {true, true, true, true};
        const uint8_t* dense_page = nullptr;
        if constexpr (TableBlock == 64) {
            const int base = split * 256 + wave * 64;
            int page = 0;
            if (!lane && base < reach) {
                page = a.table[int64_t(first + leader) * a.table_stride + (base >> 6)];
            }
            dense_page = a.kv + int64_t(__shfl(page, 0, 64)) * a.kv_stride;
        }
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int t = split * 256 + wave * 64 + tile * 16 + pos;
            payload[tile] = {0, 0, 0, 0};
            scales[tile] = 0x7f7f7f7f;
            if (t < reach) {
                int offset;
                const uint8_t* page = dense_page;
                if constexpr (TableBlock == 64) {
                    offset = t & 63;
                } else {
                    page = paged_fp4_token<TableBlock>(a, first + leader, t, offset);
                }
                if constexpr (!SameTable) {
#pragma unroll
                    for (int i = 0; i < Rows; ++i) {
                        if (t < length[i]) {
                            constexpr int shift = TableBlock == 64 ? 6 : 3;
                            const int column = t >> shift;
                            shared[tile] &= a.table[int64_t(first + i) * a.table_stride + column] ==
                                            a.table[int64_t(first + leader) * a.table_stride + column];
                        }
                    }
                }
                scales[tile] = *reinterpret_cast<const unsigned*>(page + TableBlock * 64 + offset * 4);
                payload[tile] = *reinterpret_cast<const PagedFp4Uint4*>(page + offset * 64 + group * 16);
            }
        }
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int start = split * 256 + wave * 64 + tile * 16, t = start + pos;
            if (start >= reach) {
                break;
            }
            const bool reuse = SameTable || __all(shared[tile]);
            if (!reuse) {
                // Different per-query tables need distinct K operands,
                // but normal scales still use the normal arithmetic.
#pragma unroll
                for (int i = 0; i < Rows; ++i) {
                    if (start >= length[i]) {
                        continue;
                    }
                    PagedFp4Uint4 row_bits{0, 0, 0, 0};
                    unsigned row_sf = 0x7f7f7f7fu;
                    if (i == leader) {
                        row_bits = payload[tile];
                        row_sf = scales[tile];
                    } else if (t < length[i]) {
                        int offset;
                        const auto page = paged_fp4_token<TableBlock>(a, first + i, t, offset);
                        row_sf = *reinterpret_cast<const unsigned*>(page + TableBlock * 64 + offset * 4);
                        row_bits = *reinterpret_cast<const PagedFp4Uint4*>(page + offset * 64 + group * 16);
                    }
                    const bool fast = normal[i] && __all(t >= length[i] || Math::normal(row_sf));
                    if (!fast) {
                        pending |= uint64_t(1) << ((split - split0) * 8 + i * 4 + tile);
                        continue;
                    }
                    const int row_exp = (row_sf >> (group * 8)) & 255;
                    PagedFp4Float4 dots[HT];
#pragma unroll
                    for (int h = 0; h < HT; ++h) {
                        dots[h] = {0, 0, 0, 0};
                    }
#pragma unroll
                    for (int step = 0; step < Math::Steps; step += Math::ConvertSteps) {
                        asm volatile("" : "+v"(row_bits) : "v"(dots[0]));
                        typename Math::Fragment k[Math::ConvertSteps];
                        Math::convert_block(row_bits, step, row_exp, k);
#pragma unroll
                        for (int j = 0; j < Math::ConvertSteps; ++j) {
#pragma unroll
                            for (int h = 0; h < HT; ++h) {
                                dots[h] = Math::mma(k[j], q[i][h][step + j], dots[h]);
                            }
                        }
                    }
                    float sum = 0.f;
#pragma unroll
                    for (int h = 0; h < HT; ++h) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            sum = fmaf(fmaxf(dots[h][j], 0.f), weight[i][h][j], sum);
                        }
                    }
                    sum += __shfl_xor(sum, 16, 64);
                    sum += __shfl_xor(sum, 32, 64);
                    if (!group && t < length[i]) {
                        a.output[int64_t(first + i) * a.output_stride + t] = sum;
                    }
                }
                continue;
            }
            unsigned sf = scales[tile];
            if constexpr (!paged_fp4_defer_fallback<Math>) {
                if (sf == 0) {
                    const auto bits = payload[tile];
                    if (((bits[0] | bits[1] | bits[2] | bits[3]) & 0x77777777u) == 0)
                        sf = 0x7f7f7f7fu;
                }
            }
            const int exp = (sf >> (group * 8)) & 255;
            bool fast[Rows], any_fast = false;
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
                fast[i] = reuse && start < length[i] && normal[i] && __all(t >= length[i] || Math::normal(sf));
                any_fast |= fast[i];
                if (!fast[i] && start < length[i]) {
                    pending |= uint64_t(1) << ((split - split0) * 8 + i * 4 + tile);
                }
            }
            if (!any_fast) {
                continue;
            }
            auto accumulate = [&](auto all_rows) {
                constexpr bool AllRowsActive = decltype(all_rows)::value;
                auto bits = payload[tile];
                PagedFp4Float4 dots[Rows][HT];
#pragma unroll
                for (int i = 0; i < Rows; ++i) {
#pragma unroll
                    for (int h = 0; h < HT; ++h) {
                        dots[i][h] = {0, 0, 0, 0};
                    }
                }
#pragma unroll
                for (int step = 0; step < Math::Steps; step += Math::ConvertSteps) {
                    asm volatile("" : "+v"(bits) : "v"(dots[0][0]));
                    typename Math::Fragment k[Math::ConvertSteps];
                    Math::convert_block(bits, step, exp, k);
#pragma unroll
                    for (int i = 0; i < Rows; ++i) {
                        if (!AllRowsActive && !fast[i]) {
                            continue;
                        }
#pragma unroll
                        for (int j = 0; j < Math::ConvertSteps; ++j) {
#pragma unroll
                            for (int h = 0; h < HT; ++h) {
                                dots[i][h] = Math::mma(k[j], q[i][h][step + j], dots[i][h]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < Rows; ++i) {
                    if (!AllRowsActive && !fast[i]) {
                        continue;
                    }
                    float sum = 0;
#pragma unroll
                    for (int h = 0; h < HT; ++h) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            sum = fmaf(fmaxf(dots[i][h][j], 0.f), weight[i][h][j], sum);
                        }
                    }
                    sum += __shfl_xor(sum, 16, 64);
                    sum += __shfl_xor(sum, 32, 64);
                    if (group == 0 && t < length[i]) {
                        a.output[int64_t(first + i) * a.output_stride + t] = sum;
                    }
                }
            };
            if constexpr (Rows == 2 && SameTable) {
                if (fast[0] && fast[1]) {
                    accumulate(std::true_type{});
                } else {
                    accumulate(std::false_type{});
                }
            } else {
                accumulate(std::false_type{});
            }
        }
    }
    return pending;
}

template <int HT>
__device__ __forceinline__ void paged_mqa_fp4_replay_fallback(
    PagedMqaFp4Args a, uint64_t pending, int first, int window, int wave) {
    PagedFp4Fallback<HT> fallback;
    while (pending) {
        const int work = __builtin_ctzll(pending);
        pending &= pending - 1;
        const int row = first + (work / 4) % 2;
        const int start = (window + work / 8) * 256 + wave * 64 + (work % 4) * 16;
        fallback.score(a, row, start);
    }
}

// Keep the cold fallback out of the hot window's register allocation.
template <int HT>
__device__ __noinline__ void paged_mqa_fp4_replay_fallback_outlined(
    PagedMqaFp4Args a, uint64_t pending, int first, int window, int wave) {
    paged_mqa_fp4_replay_fallback<HT>(a, pending, first, window, wave);
}

// With one query per request, a wave can scan up to 64 row lengths in registers.
// The graph keeps the same launch while each CTA derives its current work range.
template <class Math, int HT, int TableBlock>
__device__ __forceinline__ void paged_mqa_fp4_extent_compute(PagedMqaFp4Args a) {
    const int lane = threadIdx.x & 63;
    const int wave = threadIdx.x >> 6;
    int prefix = 0;
    if (lane < a.rows) {
        const int length = ::max(0, ::min(a.lens[lane], a.width));
        prefix = (length + 255) / 256;
    }
#pragma unroll
    for (int delta = 1; delta < 64; delta <<= 1) {
        const int other = __shfl_up(prefix, delta, 64);
        if (lane >= delta) {
            prefix += other;
        }
    }
    const int total = __shfl(prefix, 63, 64);
    const int begin = uint64_t(total) * blockIdx.x / gridDim.x;
    const int end = uint64_t(total) * (blockIdx.x + 1) / gridDim.x;
    if (begin == end) {
        return;
    }
    const int first = __popcll(__ballot(prefix <= begin));
    int before = first ? __shfl(prefix, first - 1, 64) : 0;
    for (int row = first; before < end; ++row) {
        const int after = __shfl(prefix, row, 64);
        const int stop = ::min(end, after) - before;
        for (int split = ::max(0, begin - before); split < stop; split += 8) {
            const uint64_t pending = paged_mqa_fp4_score_window<true, Math, HT, TableBlock, 1>(
                a, row, 1, split, ::min(split + 8, stop));
            if (pending) {
                paged_mqa_fp4_replay_fallback_outlined<HT>(a, pending, row, split, wave);
            }
        }
        before = after;
    }
}

#if defined(__gfx936__)
// A validated page window fits in one wave register: each lane owns one page ID.
template <int TableBlock>
__device__ __forceinline__ bool paged_fp4_window_pages(
    const PagedMqaFp4Args& a, int first, const int (&length)[2], int begin, int end, int& page) {
    constexpr int PagesPerWave = 64 / TableBlock;
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int owner = length[1] > length[0];
    const int64_t token = (int64_t(begin) + lane / PagesPerWave) * 256 +
                          wave * 64 + (lane % PagesPerWave) * TableBlock;
    bool shared = true;
    page = 0;
    if (lane < (end - begin) * PagesPerWave && token < length[owner]) {
        const int column = int(token) / TableBlock;
        page = a.table[int64_t(first + owner) * a.table_stride + column];
        if (token < length[1 - owner]) {
            shared = page == a.table[int64_t(first + 1 - owner) * a.table_stride + column];
        }
    }
    return __all(shared);
}

template <class Math, int HT, int TableBlock>
__device__ __forceinline__ uint64_t paged_fp4_score_shared_pages(
    const PagedMqaFp4Args& a, int first, const int (&length)[2], int begin, int end, int pages) {
    const int lane = threadIdx.x & 63, pos = lane & 15, group = lane >> 4, wave = threadIdx.x >> 6;
    const int reach = ::max(length[0], length[1]);
    // Keep at most four (16 heads, 16 tokens) tiles live across the head loop.
    constexpr int HeadTokenTiles = 4;
    constexpr int Tiles = 2 * HT <= HeadTokenTiles ? 2 : 1;
    auto expand = [](PagedFp4Uint4 bits, int step, int exp, typename Math::Fragment* out) {
        if constexpr (std::is_same_v<Math, PagedFp4Bf16>) {
            // Form the low/high BF16 byte tables once for eight E2M1 codes.
            const unsigned delta = unsigned(exp - 127) << 7;
            const unsigned adjust = delta * 0x10001u;
            const unsigned a0 = 0x3f000000u + (delta << 16);
            const unsigned a1 = 0x3fc03f80u + adjust;
            const unsigned a2 = 0x40404000u + adjust;
            const unsigned a3 = 0x40c04080u + adjust;
            const unsigned lo0 = __builtin_amdgcn_perm(a1, a0, 0x06040200u);
            const unsigned lo1 = __builtin_amdgcn_perm(a3, a2, 0x06040200u);
            const unsigned hi0 = __builtin_amdgcn_perm(a1, a0, 0x07050301u);
            const unsigned hi1 = __builtin_amdgcn_perm(a3, a2, 0x07050301u);
#pragma unroll
            for (int j = 0; j < Math::ConvertSteps; ++j) {
                const unsigned word = bits[step / 2] >> (j * 16);
                const unsigned code = __builtin_amdgcn_perm(word >> 4, word, 0x05010400u);
                const unsigned index = code & 0x07070707u;
                const unsigned low = __builtin_amdgcn_perm(lo1, lo0, index);
                const unsigned high = __builtin_amdgcn_perm(hi1, hi0, index) | ((code & 0x08080808u) << 4);
                const unsigned packed[2] = {__builtin_amdgcn_perm(high, low, 0x05010400u),
                                            __builtin_amdgcn_perm(high, low, 0x07030602u)};
                out[j] = __builtin_bit_cast(typename Math::Fragment, packed);
            }
        } else {
            Math::convert_block(bits, step, exp, out);
        }
    };
    PagedFp4Uint4 q[2][HT]{};
    typename Math::Fragment expanded[2][HT][Math::Steps];
    int exponent[2][HT]{};
    float weight[2][HT][4]{};
    constexpr unsigned MinExp = std::is_same_v<Math, PagedFp4Fp16> ? 114 : 96;
    constexpr unsigned Span = std::is_same_v<Math, PagedFp4Fp16> ? 26 : 64;
    bool regular = true;
#pragma unroll
    for (int row = 0; row < 2; ++row) {
        if (begin * 256 + wave * 64 >= length[row]) {
            continue;
        }
#pragma unroll
        for (int h = 0; h < HT; ++h) {
            const int head = 16 * h + pos;
            const int64_t at = int64_t(first + row) * a.heads + head;
            const unsigned sf = a.sf[at];
            exponent[row][h] = (sf >> (8 * group)) & 255;
            regular &= unsigned(exponent[row][h]) - MinExp <= Span;
            q[row][h] = *reinterpret_cast<const PagedFp4Uint4*>(a.q + at * 64 + group * 16);
            if constexpr (Tiles == 1) {
#pragma unroll
                for (int step = 0; step < Math::Steps; step += Math::ConvertSteps) {
                    expand(q[row][h], step, exponent[row][h], &expanded[row][h][step]);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                weight[row][h][j] = a.weights[int64_t(first + row) * a.weight_stride + 16 * h + 4 * j + group];
            }
        }
    }
    regular = __all(regular);
    uint64_t pending = 0;
    for (int split = begin; split < end; ++split) {
        const int base = split * 256 + wave * 64;
        if (base >= reach) {
            break;
        }
        PagedFp4Uint4 payload[4]{};
        unsigned scales[4];
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int slot = tile * 16 + pos;
            const int pn = __shfl(pages, (split - begin) * (64 / TableBlock) + slot / TableBlock, 64);
            scales[tile] = 0x7f7f7f7fu;
            if (base + slot < reach) {
                const int off = slot % TableBlock;
                const auto* page = a.kv + int64_t(pn) * a.kv_stride;
                scales[tile] = *reinterpret_cast<const unsigned*>(page + TableBlock * 64 + off * 4);
                payload[tile] = *reinterpret_cast<const PagedFp4Uint4*>(page + off * 64 + group * 16);
            }
        }
        // Both rows share K. Narrow head panels also share expanded Q across two K tiles.
#pragma unroll
        for (int t0 = 0; t0 < 4; t0 += Tiles) {
            if (base + t0 * 16 >= reach) {
                break;
            }
            typename Math::Fragment k[Tiles][Math::Steps];
            bool active[Tiles];
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                unsigned sf = scales[t0 + tile];
                if constexpr (!paged_fp4_defer_fallback<Math>) {
                    if (sf == 0) {
                        const auto bits = payload[t0 + tile];
                        if (((bits[0] | bits[1] | bits[2] | bits[3]) & 0x77777777u) == 0)
                            sf = 0x7f7f7f7fu;
                    }
                }
                const int exp = (sf >> (8 * group)) & 255;
                active[tile] = regular && __all(unsigned(exp) - MinExp <= Span);
                if (!active[tile]) {
#pragma unroll
                    for (int row = 0; row < 2; ++row) {
                        if (base + (t0 + tile) * 16 < length[row]) {
                            pending |= uint64_t(1) << ((split - begin) * 8 + row * 4 + t0 + tile);
                        }
                    }
                }
#pragma unroll
                for (int step = 0; step < Math::Steps; step += Math::ConvertSteps) {
                    expand(payload[t0 + tile], step, exp, &k[tile][step]);
                }
            }
#pragma unroll
            for (int row = 0; row < 2; ++row) {
                if (base + t0 * 16 >= length[row]) {
                    continue;
                }
                float sum[Tiles]{};
#pragma unroll
                for (int h = 0; h < HT; ++h) {
                    PagedFp4Float4 dot[Tiles]{};
#pragma unroll
                    for (int step = 0; step < Math::Steps; step += Math::ConvertSteps) {
                        typename Math::Fragment fragment[Math::ConvertSteps];
                        if constexpr (Tiles == 1) {
#pragma unroll
                            for (int j = 0; j < Math::ConvertSteps; ++j) {
                                fragment[j] = expanded[row][h][step + j];
                            }
                        } else {
                            expand(q[row][h], step, exponent[row][h], fragment);
                        }
#pragma unroll
                        for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
                            for (int j = 0; j < Math::ConvertSteps; ++j) {
                                dot[tile] = Math::mma(k[tile][step + j], fragment[j], dot[tile]);
                            }
                        }
                    }
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            sum[tile] = fmaf(fmaxf(dot[tile][j], 0.f), weight[row][h][j], sum[tile]);
                        }
                    }
                }
#pragma unroll
                for (int tile = 0; tile < Tiles; ++tile) {
                    const int t = base + (t0 + tile) * 16 + pos;
                    float value = sum[tile];
                    value += __shfl_xor(value, 16, 64);
                    value += __shfl_xor(value, 32, 64);
                    if (active[tile] && !group && t < length[row]) {
                        a.output[int64_t(first + row) * a.output_stride + t] = value;
                    }
                }
            }
        }
    }
    return pending;
}
#endif

template <class Math, int HT, int TableBlock>
__device__ __forceinline__ void paged_mqa_fp4_persistent_compute(PagedMqaFp4Args a) {
    const int64_t* boundaries = a.request_plan + 4 + 3 * a.rows;
    for (int64_t task = blockIdx.x; task < a.schedule_ctas; task += gridDim.x) {
        const int begin_route = uint64_t(boundaries[task]) >> 32;
        if (begin_route >= a.rows) {
            break;
        }
        const int end_route = uint64_t(boundaries[task + 1]) >> 32;
        const int begin_split = uint32_t(boundaries[task]), end_split = uint32_t(boundaries[task + 1]);
        for (int first = begin_route; first <= end_route && first < a.rows; ++first) {
            const uint64_t descriptor = a.request_plan[4 + a.rows + first];
            const int count = descriptor >> 32;
            if (!count) {
                continue;
            }
            const int split0 = first == begin_route ? begin_split : 0;
            const int split1 = first == end_route ? end_split :
                (::min(int(uint32_t(descriptor)), a.width) + 255) / 256;
#if defined(__gfx936__)
            const int length[2] = {::min(a.width, a.lens[first]),
                                   count == 2 ? ::min(a.width, a.lens[first + 1]) : 0};
#else
            bool same_table = true;
            if (count == 2) {
                constexpr int shift = TableBlock == 64 ? 6 : 3;
                const int joint = ::min(a.width, ::min(a.lens[first], a.lens[first + 1]));
                const int64_t limit = int64_t(split1) * 256;
                const int64_t last = ((joint < limit ? int64_t(joint) : limit) + TableBlock - 1) >> shift;
                const int64_t begin = (int64_t(split0) * 256) >> shift;
                for (int64_t column = begin + threadIdx.x; column < last; column += 256) {
                    same_table &= a.table[int64_t(first) * a.table_stride + column] ==
                                  a.table[int64_t(first + 1) * a.table_stride + column];
                }
                same_table = __syncthreads_and(same_table);
            }
#endif
            const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
            constexpr int SplitsPerWindow = 8;
            const int last_split = ::min(split1, (a.width + 255) / 256);
            for (int window = split0; window < last_split; window += SplitsPerWindow) {
                const int end = ::min(window + SplitsPerWindow, last_split);
                uint64_t pending;
#if defined(__gfx936__)
                int pages;
                const bool same_table = paged_fp4_window_pages<TableBlock>(a, first, length, window, end, pages);
#endif
                if (same_table) {
#if defined(__gfx936__)
                    const int pos = threadIdx.x & 15;
                    const int t = window * 256 + wave * 64 + pos;
                    const int page = __shfl(pages, pos / TableBlock, 64);
                    unsigned sf = 0x7f7f7f7fu;
                    if (t < ::max(length[0], length[1])) {
                        const auto* data = a.kv + int64_t(page) * a.kv_stride + TableBlock * 64;
                        sf = reinterpret_cast<const unsigned*>(data)[t % TableBlock];
                    }
                    if (__all(Math::normal(sf))) {
                        pending = paged_fp4_score_shared_pages<Math, HT, TableBlock>(
                            a, first, length, window, end, pages);
                    } else {
                        pending = paged_fp4_score_shared_pages<PagedFp4Bf16, HT, TableBlock>(
                            a, first, length, window, end, pages);
                    }
#else
                    // Sample the first tile before choosing the Q fragment representation for this window.
                    // Later tiles still check their own scales and can use the exact fallback.
                    const int l0 = ::min(a.width, a.lens[first]);
                    const int l1 = count == 2 ? ::min(a.width, a.lens[first + 1]) : 0;
                    const int t = window * 256 + wave * 64 + (threadIdx.x & 15);
                    unsigned scale = 0x7f7f7f7fu;
                    if (t < ::max(l0, l1)) {
                        int offset;
                        const auto* page = paged_fp4_token<TableBlock>(a, first + int(l1 > l0), t, offset);
                        scale = *reinterpret_cast<const unsigned*>(page + TableBlock * 64 + offset * 4);
                    }
                    if (__all(Math::normal(scale))) {
                        pending = paged_mqa_fp4_score_window<true, Math, HT, TableBlock>(a, first, count, window, end);
                    } else {
                        pending = paged_mqa_fp4_score_window<true, PagedFp4Bf16, HT, TableBlock>(
                            a, first, count, window, end);
                    }
#endif
                } else {
                    pending = paged_mqa_fp4_score_window<false, Math, HT, TableBlock>(a, first, count, window, end);
                }
                if constexpr (paged_fp4_defer_fallback<Math>) {
                    if (pending) {
                        paged_mqa_fp4_replay_fallback_outlined<HT>(a, pending, first, window, wave);
                    }
                } else {
                    paged_mqa_fp4_replay_fallback<HT>(a, pending, first, window, wave);
                }
            }
        }
    }
}

} // namespace deepgemm
