// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// gfx938 MLS (matrix_load_64x16_b8 / 64x32_b8) + ds_read_matrix_trans_format
// + U1_OFFSET_BIN (Cross-N Offset-Binary) W4A8 INT8 MMAC GEMM primitives.
//
// C++17-compatible production port for deepgemm.mega._C (gfx938 only).

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <utility>

namespace deep_gemm::mega::w4a8_mls {

using vec4_int  = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
using vec8_int8 = __attribute__((__vector_size__(8 * sizeof(int8_t)))) int8_t;
using dword2_t  = int32_t __attribute__((ext_vector_type(2)));
using dword4_t  = int32_t __attribute__((ext_vector_type(4)));
using rsrc_t    = int32_t __attribute__((ext_vector_type(4)));
using f32x2_t   = float __attribute__((ext_vector_type(2)));
using u32x4_t   = uint32_t __attribute__((ext_vector_type(4)));
using intx4     = int __attribute__((ext_vector_type(4)));

union Reg8  { dword2_t d2; vec8_int8 i8; };
union Reg16 { dword4_t d4; vec8_int8 i8[2]; };

// ============================================================================
// C++17 compile-time unrolled index loop (replaces C++20 templated lambda)
// ============================================================================
template <int I>
struct StaticIdx {
    static constexpr int value = I;
};

template <int N, typename F, int... Is>
__device__ __forceinline__ void static_for_impl(F&& f, std::integer_sequence<int, Is...>) {
    (f(StaticIdx<Is>{}), ...);
}

template <int N, typename F>
__device__ __forceinline__ void static_for(F&& f) {
    static_for_impl<N>(f, std::make_integer_sequence<int, N>{});
}

// ============================================================================
// Branch-free exact 32-bit unsigned fast division (Granlund-Montgomery):
//   Exact for all x in [0, 2^32 - 1] and all d in [1, 2^31 - 1].
//   Packs into 1 uint64_t (lo32 = mul, hi32 = s1 | (s2 << 8)) for SMEM load.
// ============================================================================
struct FastDivU32 {
    uint32_t mul;
    uint32_t shift_pack;  // lo8 = s1, bits [8..15] = s2

    __host__ __device__ static inline FastDivU32 make(uint32_t d) {
        FastDivU32 f{0u, 0u};
        if (d <= 1u) return f;
        if ((d & (d - 1u)) == 0u) {
            uint32_t l = 0u;
            uint32_t v = d;
            while (v > 1u) { v >>= 1u; ++l; }
            f.mul = 0u;
            f.shift_pack = l << 8u;
            return f;
        }
        uint32_t l = 0u;
        uint32_t v = d - 1u;
        while (v > 0u) { v >>= 1u; ++l; }
        const uint64_t rem = (1ull << l) - uint64_t(d);
        f.mul = static_cast<uint32_t>(((1ull << 32) * rem) / uint64_t(d) + 1ull);
        f.shift_pack = 1u | ((l - 1u) << 8u);
        return f;
    }

    __host__ __device__ inline uint64_t pack_u64() const {
        return uint64_t(mul) | (uint64_t(shift_pack) << 32);
    }

    __host__ __device__ static inline FastDivU32 unpack_u64(uint64_t pk) {
        return FastDivU32{uint32_t(pk), uint32_t(pk >> 32)};
    }

    __device__ __forceinline__ uint32_t div(uint32_t x) const {
        const uint32_t t = __umulhi(x, mul);
        const uint32_t s1 = shift_pack & 0xffu;
        const uint32_t s2 = shift_pack >> 8u;
        return (t + ((x - t) >> s1)) >> s2;
    }
};

// ============================================================================
// Synchronization, fences, and explicit scalar/vector memory helpers
// ============================================================================
__device__ __forceinline__ void s_bar() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_barrier\n" ::: "memory");
    __builtin_hcu_sched_barrier(0);
}

__device__ __forceinline__ void s_bar_lgkm() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
    __builtin_hcu_sched_barrier(0);
}

// Full system-scope drain fence: required before cross-GPU release flags/barriers
// so prior inline-asm global_store_* instructions are guaranteed visible system-wide.
__device__ __forceinline__ void hf_fence_system() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n" ::: "memory");
    __threadfence_system();
    __builtin_amdgcn_sched_barrier(0);
}

template <typename T>
__device__ __forceinline__ T* uniform_ptr(T* p) {
    const uint64_t v = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_hcu_readfirstlane(uint32_t(v)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_hcu_readfirstlane(uint32_t(v >> 32)));
    return reinterpret_cast<T*>((uint64_t(hi) << 32) | lo);
}

__device__ __forceinline__ uint64_t to_scalar_addr(const void* ptr) {
    const uint64_t a = reinterpret_cast<uint64_t>(ptr);
    const uint32_t lo = static_cast<uint32_t>(__builtin_hcu_readfirstlane(uint32_t(a)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_hcu_readfirstlane(uint32_t(a >> 32)));
    return uint64_t(lo) | (uint64_t(hi) << 32);
}

__device__ __forceinline__ uint32_t gld_u32(const void* p) {
    uint32_t v;
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    asm volatile("global_load_dword %0, %1, off\n" : "=&v"(v) : "v"(a) : "memory");
    return v;
}

__device__ __forceinline__ float gld_f32(const void* p) {
    float v;
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    asm volatile("global_load_dword %0, %1, off\n" : "=&v"(v) : "v"(a) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t gld_u64(const void* p) {
    uint64_t v;
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    asm volatile("global_load_dwordx2 %0, %1, off\n" : "=&v"(v) : "v"(a) : "memory");
    return v;
}

__device__ __forceinline__ intx4 gld_i32x4(const void* p) {
    intx4 v;
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    asm volatile("global_load_dwordx4 %0, %1, off\n" : "=&v"(v) : "v"(a) : "memory");
    return v;
}

__device__ __forceinline__ void gst_f32(void* p, float v) {
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    asm volatile("global_store_dword %0, %1, off\n" :: "v"(a), "v"(v) : "memory");
}

__device__ __forceinline__ void gst_u64(void* p, uint64_t v) {
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    asm volatile("global_store_dwordx2 %0, %1, off\n" :: "v"(a), "v"(v) : "memory");
}

__device__ __forceinline__ void gst_u32x4(void* p, u32x4_t v) {
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(a), "v"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_u32_glc(const uint32_t* p) {
    uint32_t v;
    const uint64_t addr = reinterpret_cast<uint64_t>(p);
    asm volatile("global_load_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n"
                 : "=&v"(v) : "v"(addr) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_u32_smem(const void* ptr) {
    const uint64_t sa = to_scalar_addr(ptr);
    uint32_t val;
    asm volatile("s_load_dword %0, %1, 0x0\n\ts_waitcnt lgkmcnt(0)\n"
                 : "=&s"(val) : "s"(sa) : "memory");
    return val;
}

__device__ __forceinline__ uint64_t ld_u64_smem(const void* ptr) {
    const uint64_t sa = to_scalar_addr(ptr);
    uint64_t val;
    asm volatile("s_load_dwordx2 %0, %1, 0x0\n\ts_waitcnt lgkmcnt(0)\n"
                 : "=&s"(val) : "s"(sa) : "memory");
    return val;
}

__device__ __forceinline__ void ld_4_smem(
    const void* p0, const void* p1, const void* p2, const void* p3,
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3)
{
    const uint64_t s0 = to_scalar_addr(p0);
    const uint64_t s1 = to_scalar_addr(p1);
    const uint64_t s2 = to_scalar_addr(p2);
    const uint64_t s3 = to_scalar_addr(p3);
    asm volatile(
        "s_load_dword %0, %4, 0x0\n\t"
        "s_load_dword %1, %5, 0x0\n\t"
        "s_load_dword %2, %6, 0x0\n\t"
        "s_load_dword %3, %7, 0x0\n\t"
        "s_waitcnt lgkmcnt(0)\n"
        : "=&s"(v0), "=&s"(v1), "=&s"(v2), "=&s"(v3)
        : "s"(s0), "s"(s1), "s"(s2), "s"(s3) : "memory");
}

// ============================================================================
// Buffer descriptors & gfx938 MLS / LDS matrix-read instructions
// ============================================================================
__device__ __forceinline__ rsrc_t make_buf_rsrc(const void* ptr, uint32_t size_bytes) {
    rsrc_t r;
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    r[0] = int32_t(__builtin_hcu_readfirstlane(uint32_t(addr & 0xffffffffull)));
    r[1] = int32_t(__builtin_hcu_readfirstlane(uint32_t(addr >> 32)));
    r[2] = int32_t(__builtin_hcu_readfirstlane(size_bytes));
    r[3] = 0x00020000;
    return r;
}

__device__ __forceinline__ rsrc_t make_b_rsrc(const void* ptr) {
    rsrc_t r = make_buf_rsrc(ptr, 0x80000000u);
    r[1] += 0x00800000;
    return r;
}

__device__ __forceinline__ void mls_64x16_b8_t(const rsrc_t& sr, uint32_t lds_addr) {
#if defined(__gfx938__)
    const uint32_t dst = lds_addr | 0x80000000u;
    asm volatile(
        "s_nop 0\n\t"
        "matrix_load_64x16_b8 %0, %1, moffset:0 t lds\n"
        :: "s"(sr), "s"(dst) : "memory");
#endif
}

__device__ __forceinline__ void mls_64x32_b8_t(const rsrc_t& sr, uint32_t lds_addr) {
#if defined(__gfx938__)
    const uint32_t dst = lds_addr | 0x80000000u;
    asm volatile(
        "s_nop 0\n\t"
        "matrix_load_64x32_b8 %0, %1, moffset:0 t lds\n"
        :: "s"(sr), "s"(dst) : "memory");
#endif
}

__device__ __forceinline__ void mls_128x16_b8_t(const rsrc_t& sr, uint32_t lds_addr) {
#if defined(__gfx938__)
    const uint32_t dst = lds_addr | 0x80000000u;
    asm volatile(
        "s_nop 4\n\t"
        "matrix_load_128x16_b8 %0, %1, moffset:0 t lds\n"
        :: "s"(sr), "s"(dst) : "memory");
#endif
}

__device__ __forceinline__ void set_m0_lds(uint32_t lds_addr) {
#if defined(__gfx938__)
    const uint32_t m0v = lds_addr | 0x80000000u;
    asm volatile("s_mov_b32 m0, %0\n\ts_nop 0\n" :: "s"(m0v) : "memory");
#endif
}

template <int OFF>
__device__ __forceinline__ void ds_read_a_1(Reg16& dst) {
#if defined(__gfx938__)
    asm volatile(
        "ds_read_matrix_trans_format %0, m0 offset:%c1 element:0x1 row:0x3 col:0x1 alt:0x0\n"
        : "=&v"(dst.d4) : "n"(OFF) : "memory");
#endif
}

// ============================================================================
// gfx938 packed FP32 / BF16 / INT8 arithmetic & wave reductions
// ============================================================================
__device__ __forceinline__ float clamp_med3(float x, float lo, float hi) {
#if defined(__gfx938__)
    float out;
    asm volatile("v_med3_f32 %0, %1, %2, %3\n" : "=v"(out) : "v"(x), "v"(lo), "v"(hi));
    return out;
#else
    return fminf(fmaxf(x, lo), hi);
#endif
}

__device__ __forceinline__ uint32_t cvt_pk_bf16(float lo, float hi) {
#if defined(__gfx938__)
    uint32_t pk;
    asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2\n" : "=v"(pk) : "v"(lo), "v"(hi));
    return pk;
#else
    auto f2b = [](float f) -> uint32_t {
        uint32_t u = __builtin_bit_cast(uint32_t, f);
        return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    };
    return f2b(lo) | (f2b(hi) << 16);
#endif
}

__device__ __forceinline__ f32x2_t pk_mul_f32(f32x2_t a, f32x2_t b) {
#if defined(__gfx938__)
    f32x2_t r;
    asm volatile("v_pk_mul_f32 %0, %1, %2\n" : "=v"(r) : "v"(a), "v"(b));
    return r;
#else
    return {a[0] * b[0], a[1] * b[1]};
#endif
}

__device__ __forceinline__ f32x2_t pk_fma_f32(f32x2_t a, f32x2_t b, f32x2_t c) {
#if defined(__gfx938__)
    f32x2_t r = c;
    asm volatile("v_pk_fma_f32 %0, %1, %2, %0\n" : "+v"(r) : "v"(a), "v"(b));
    return r;
#else
    return {a[0] * b[0] + c[0], a[1] * b[1] + c[1]};
#endif
}

template <bool kFastMath>
__device__ __forceinline__ float swiglu_hw_t(float g, float u, float clamp_val) {
    g = fminf(g, clamp_val);
    u = clamp_med3(u, -clamp_val, clamp_val);
    if constexpr (kFastMath) {
        const float denom = 1.0f + __expf(-g);
        return (g * __frcp_rn(denom)) * u;
    } else {
        const float denom = 1.0f + expf(-g);
        return (g / denom) * u;
    }
}

__device__ __forceinline__ float bf16_bits_to_f32(uint32_t bits) {
    return __builtin_bit_cast(float, (bits & 0xffffu) << 16);
}

__device__ __forceinline__ float cvt_i8_b0(int32_t v) {
    float r;
    asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0"
        : "=v"(r) : "v"(v));
    return r;
}
__device__ __forceinline__ float cvt_i8_b1(int32_t v) {
    float r;
    asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1"
        : "=v"(r) : "v"(v));
    return r;
}
__device__ __forceinline__ float cvt_i8_b2(int32_t v) {
    float r;
    asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2"
        : "=v"(r) : "v"(v));
    return r;
}
__device__ __forceinline__ float cvt_i8_b3(int32_t v) {
    float r;
    asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3"
        : "=v"(r) : "v"(v));
    return r;
}

__device__ __forceinline__ uint32_t wave_reduce_sum_u32(uint32_t v) {
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) v += __shfl_xor(v, off);
    return v;
}

__device__ __forceinline__ int32_t wave_reduce_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) v += __shfl_xor(v, off);
    return v;
}

__device__ __forceinline__ uint32_t wave_reduce_min_u32(uint32_t v) {
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) v = min(v, __shfl_xor(v, off));
    return v;
}

__device__ __forceinline__ uint32_t pack_f32x4_to_i8x4_noclamp(
    float a, float b, float c, float d, float inv, uint32_t sp0, uint32_t sp1)
{
    const f32x2_t inv2 = {inv, inv};
    const f32x2_t p0 = pk_mul_f32(f32x2_t{a, b}, inv2);
    const f32x2_t p1 = pk_mul_f32(f32x2_t{c, d}, inv2);
    const int32_t q0 = __float2int_rn(p0[0]);
    const int32_t q1 = __float2int_rn(p0[1]);
    const int32_t q2 = __float2int_rn(p1[0]);
    const int32_t q3 = __float2int_rn(p1[1]);
    return __builtin_amdgcn_perm(__builtin_amdgcn_perm(uint32_t(q3), uint32_t(q2), sp0),
                                 __builtin_amdgcn_perm(uint32_t(q1), uint32_t(q0), sp0), sp1);
}

__device__ __forceinline__ uint32_t pack_f32x4_to_i8x4_sum(
    float a, float b, float c, float d, float inv, uint32_t sp0, uint32_t sp1, int32_t& rsum)
{
    const f32x2_t inv2 = {inv, inv};
    const f32x2_t p0 = pk_mul_f32(f32x2_t{a, b}, inv2);
    const f32x2_t p1 = pk_mul_f32(f32x2_t{c, d}, inv2);
    const int32_t q0 = __float2int_rn(p0[0]);
    const int32_t q1 = __float2int_rn(p0[1]);
    const int32_t q2 = __float2int_rn(p1[0]);
    const int32_t q3 = __float2int_rn(p1[1]);
    rsum += (q0 + q1) + (q2 + q3);
    return __builtin_amdgcn_perm(__builtin_amdgcn_perm(uint32_t(q3), uint32_t(q2), sp0),
                                 __builtin_amdgcn_perm(uint32_t(q1), uint32_t(q0), sp0), sp1);
}

// ============================================================================
// Core U1_OFFSET_BIN 2-VALU/N16 MLS GEMM K-Loop (BK = 64, 2-stage A LDS)
//   - Works for ANY K % 128 == 0 (both compile-time SIZE_K > 0 and runtime SIZE_K == 0)
//   - Supports BM in {32, 64, 96, 128} (USE_64X32 for BM>=96; 64x16 for BM<=64)
//   - Exact algebraic equivalence (0 ULP) with HIPC N32 via Cross-N Offset-Binary:
//       byte B = 16*w_even + (w_odd + 8) in [-128, 127]
//       acc_even = sum(A * B), acc_odd = sum(A * (B & 0x0F))
//       recover: g_even = acc_even - acc_odd = 16 * dot(A, w_even)
//                g_odd  = acc_odd - 8*rsum   = dot(A, w_odd)
// ============================================================================
template <int BM, int SIZE_K>
__device__ __forceinline__ void mls_gemm_kloop_ob(
    const int8_t* __restrict__ matA,
    const int8_t* __restrict__ matB,
    int32_t valid_m,
    int warp_id,
    int lane_id,
    const int (&band_n32)[2],
    char* smem_a,
    vec4_int (&acc)[BM / 16][4],
    int runtime_k = SIZE_K)
{
    constexpr int M_TILES = BM / 16;
    constexpr bool USE_64X32 = (BM >= 96);
    constexpr int STAGE_BYTES = BM * 64;
    constexpr int LOAD_ROWS = USE_64X32 ? 32 : 16;
    constexpr int LOAD_WAVES = BM / LOAD_ROWS; // 2 (BM32), 3 (BM96), 4 (BM64, BM128)
    constexpr bool ALL_WAVES_LOAD = (LOAD_WAVES == 4);
    if constexpr (SIZE_K > 0) {
        static_assert(((SIZE_K / 64) & 1) == 0, "NUM_STAGES must be even for 2x unrolled b_raw ping-pong");
    }
    const int size_k = (SIZE_K > 0) ? SIZE_K : int(__builtin_hcu_readfirstlane(uint32_t(runtime_k)));
    const int num_stages = (SIZE_K > 0) ? (SIZE_K / 64) : (size_k >> 6);

    matA = uniform_ptr(matA);
    matB = uniform_ptr(matB);
    valid_m = int32_t(__builtin_hcu_readfirstlane(uint32_t(valid_m)));

    const uint32_t lds_base = __builtin_hcu_readfirstlane(
        uint32_t(reinterpret_cast<uintptr_t>(smem_a)));
    uint32_t mask_lo;
    asm("s_mov_b32 %0, 0x0f0f0f0f" : "=s"(mask_lo));
    const uint32_t b_lane = uint32_t(lane_id) * 16u;
    const rsrc_t br = make_b_rsrc(matB);

    const bool is_loader = ALL_WAVES_LOAD || (warp_id < LOAD_WAVES);
    const int my_row0 = warp_id * LOAD_ROWS;
    int nm_filter = LOAD_ROWS - (valid_m - my_row0);
    if (nm_filter < 0) nm_filter = 0;
    if (nm_filter > LOAD_ROWS) nm_filter = LOAD_ROWS;
    const int safe_row0 = (nm_filter >= LOAD_ROWS) ? 0 : my_row0;
    const uint64_t a_wave_base = reinterpret_cast<uint64_t>(matA + int64_t(safe_row0) * size_k);
    const uint32_t a_ctrl_s = __builtin_hcu_readfirstlane(
        (USE_64X32 ? ((1u << 17) | (1u << 16)) : 0u) | (uint32_t(nm_filter) << 8));
    const uint32_t a_lds_wave = __builtin_hcu_readfirstlane(
        lds_base + uint32_t(warp_id) * uint32_t(LOAD_ROWS * 64));

    uint32_t band_off_s[2];
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        band_off_s[b] = __builtin_hcu_readfirstlane(uint32_t(band_n32[b]) * 1024u);
    }
    constexpr uint32_t k64_b_step = 8u * 1024u;

    auto load_a = [&](int stage) {
        if constexpr (ALL_WAVES_LOAD) {
            const uint64_t addr = a_wave_base + uint64_t(stage) * 64ull;
            const rsrc_t ar = {
                int32_t(__builtin_hcu_readfirstlane(uint32_t(addr))),
                int32_t(__builtin_hcu_readfirstlane(uint32_t((addr >> 32) & 0xffffull))),
                size_k, int32_t(a_ctrl_s)
            };
            const uint32_t dst = a_lds_wave + uint32_t(stage & 1) * uint32_t(STAGE_BYTES);
            if constexpr (USE_64X32) mls_64x32_b8_t(ar, dst);
            else                     mls_64x16_b8_t(ar, dst);
        } else {
            if (is_loader) {
                const uint64_t addr = a_wave_base + uint64_t(stage) * 64ull;
                const rsrc_t ar = {
                    int32_t(__builtin_hcu_readfirstlane(uint32_t(addr))),
                    int32_t(__builtin_hcu_readfirstlane(uint32_t((addr >> 32) & 0xffffull))),
                    size_k, int32_t(a_ctrl_s)
                };
                const uint32_t dst = a_lds_wave + uint32_t(stage & 1) * uint32_t(STAGE_BYTES);
                if constexpr (USE_64X32) mls_64x32_b8_t(ar, dst);
                else                     mls_64x16_b8_t(ar, dst);
            }
        }
        __builtin_hcu_sched_barrier(0);
    };

    Reg16 b_raw_0[2], b_raw_1[2], b_n1[2];
    auto load_b_into = [&](int stage, Reg16 (&dst)[2]) {
        const uint32_t k_off = __builtin_hcu_readfirstlane(uint32_t(stage) * k64_b_step);
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint32_t soff = __builtin_hcu_readfirstlane(k_off + band_off_s[b]);
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                         : "=&v"(dst[b].d4) : "v"(b_lane), "s"(br), "s"(soff) : "memory");
        }
        __builtin_hcu_sched_barrier(0);
    };

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
        #pragma unroll
        for (int n = 0; n < 4; ++n) acc[mi][n] = {0, 0, 0, 0};

    load_a(0);
    load_b_into(0, b_raw_0);
    if constexpr (ALL_WAVES_LOAD) asm volatile("s_waitcnt vmcnt(2)\n\ts_barrier\n" ::: "memory");
    else                          asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier\n" ::: "memory");

    Reg16 a_ring[3];

    auto run_stage = [&](int s, const Reg16 (&cur_b0)[2], Reg16 (&nxt_b0)[2]) {
        set_m0_lds(__builtin_hcu_readfirstlane(lds_base + uint32_t(s & 1) * uint32_t(STAGE_BYTES)));
        ds_read_a_1<0 * 1024>(a_ring[0]);
        if constexpr (M_TILES > 1) ds_read_a_1<1 * 1024>(a_ring[1]);

        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        __builtin_hcu_sched_barrier(0);
        if (s + 1 < num_stages) {
            load_a(s + 1);
            load_b_into(s + 1, nxt_b0);
        }

        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t v;
                asm("v_and_b32 %0, %1, %2" : "=v"(v) : "s"(mask_lo), "v"(cur_b0[b].d4[w]));
                b_n1[b].d4[w] = int32_t(v);
            }
        }

        static_for<M_TILES>([&](auto ic) {
            constexpr int mi = decltype(ic)::value;
            if constexpr (mi < M_TILES - 1) asm volatile("s_waitcnt lgkmcnt(1)\n" ::: "memory");
            else                            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            const Reg16& cur_a = a_ring[mi % 3];
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                acc[mi][b * 2 + 0] = __builtin_hcu_mmac_i32_16x16x32_i8(cur_a.i8[0], cur_b0[b].i8[0], acc[mi][b * 2 + 0]);
                acc[mi][b * 2 + 1] = __builtin_hcu_mmac_i32_16x16x32_i8(cur_a.i8[0], b_n1[b].i8[0],   acc[mi][b * 2 + 1]);
            }
            if constexpr (mi + 2 < M_TILES) {
                ds_read_a_1<(mi + 2) * 1024>(a_ring[(mi + 2) % 3]);
            }
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                acc[mi][b * 2 + 0] = __builtin_hcu_mmac_i32_16x16x32_i8(cur_a.i8[1], cur_b0[b].i8[1], acc[mi][b * 2 + 0]);
                acc[mi][b * 2 + 1] = __builtin_hcu_mmac_i32_16x16x32_i8(cur_a.i8[1], b_n1[b].i8[1],   acc[mi][b * 2 + 1]);
            }
        });

        if (s + 1 < num_stages) {
            if constexpr (ALL_WAVES_LOAD) asm volatile("s_waitcnt vmcnt(2)\n\ts_barrier\n" ::: "memory");
            else                          asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier\n" ::: "memory");
        }
    };

    #pragma unroll 1
    for (int s = 0; s < num_stages; s += 2) {
        run_stage(s,     b_raw_0, b_raw_1);
        run_stage(s + 1, b_raw_1, b_raw_0);
    }
}

}  // namespace deep_gemm::mega::w4a8_mls
