// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// High-throughput GEMM device function for HCU gfx938 MFMA FP8.
// Adapted from m_grouped_fp8_gemm_nt_contiguous BM128 kernel.
//
// Key differences from gemm_channelwise_tile (low-latency version):
//   - A matrix loaded via matrix_load_64x16_b8_t_lds (hardware LDS write)
//   - B matrix uses w6_offset indexing (Marlin permuted 6D weights)
//   - BM=128, BN=256, BK=64 (larger M tile, fewer K iterations)
//   - 8 warps with kNFragments=2 (vs 4 warps with kNFragments=4)
//   - Double-buffered A (LDS) and B (registers)
//   - Output written directly to GMEM (no SMEM staging)

#include <cstdint>
#include <type_traits>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "params.h"
#include "unified_pair32.cuh"
#include "int8_combine_layout.h"
#include "warp_reduce.cuh"       // broadcast_lane0
#include "activation_device.cuh"  // swiglu_nv

namespace deep_gemm::mega::hcu {

// W16 register-pressure relief for the HT tiles of the 1024-thread launch
// (W16 L1 1024/16w and both W16 L2 layouts), whose k-loop live set otherwise
// exactly exhausts the 192-VGPR budget.  Callers pass kRegOptArg only from
// kernels with kNumTotalWarps >= 16, so 768-thread layouts (V4.1 W12-P /
// L2-W12X, 256 VGPR) keep their historical register layout untouched.
//   bit 0 = 3 A-frag rotation slots instead of 4 (saves 8 dword)
//   bit 1 = 4 fused-epilogue row rounds instead of 2 (needs a kernel without
//           mirror warps, i.e. the 16-warp W16 layout)
// Both are on by default; set DG_MEGA_W16_REGOPT=0 (or another bit mask) at
// build time to A/B against the historical layout.
#if defined(DG_MEGA_W16_REGOPT)
constexpr int kRegOptMask = DG_MEGA_W16_REGOPT;
#else
constexpr int kRegOptMask = 3;
#endif

// Vector types
template <typename scalar_t, size_t len>
using vec = __attribute__((__vector_size__(len * sizeof(scalar_t)))) scalar_t;

using vec4_u32 = vec<uint32_t, 4>;
using vec4_i32 = vec<int32_t, 4>;
using vec2_i32 = vec<int32_t, 2>;
using vec8_i8  = vec<int8_t, 8>;
using vec4_f32 = vec<float, 4>;

union AOperandHT {
    vec8_i8 fp8x8[4];
    vec4_i32 i32x4[2];
};

union BOperandHT {
    vec8_i8 fp8x8[2];
    vec2_i32 i32x2[2];
    vec4_i32 i32x4;
};

// ---------------------------------------------------------------------------
// Helper functions (ported from bm128_bn256_bk64_nloop4.inc.cuh)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t pack_bf16x2_ht(float lo, float hi) {
#if defined(__gfx938__)
    using bf16x2_t = __attribute__((__vector_size__(2 * sizeof(__bf16)))) __bf16;
    const bf16x2_t packed = __builtin_hcu_cvt_pk_bf16_f32(lo, hi, false);
    return __builtin_bit_cast(uint32_t, packed);
#else
    union {
        hip_bfloat16 b[2];
        uint32_t u32;
    } pk;
    pk.b[0] = hip_bfloat16(lo);
    pk.b[1] = hip_bfloat16(hi);
    return pk.u32;
#endif
}

__device__ __forceinline__ uint64_t pack_bf16x4_ht(float v0, float v1,
                                                    float v2, float v3) {
    const uint32_t lo = pack_bf16x2_ht(v0, v1);
    const uint32_t hi = pack_bf16x2_ht(v2, v3);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

template <typename T>
__device__ __forceinline__ vec4_u32 make_matrix_resource_ht(const T* ptr,
                                                             int stride) {
    vec4_u32 rsrc;
    *reinterpret_cast<uint64_t*>(&rsrc) =
        reinterpret_cast<uint64_t>(ptr) & 0xffffffffffffULL;
    rsrc[2] = stride;
    rsrc[3] = 0;
    return rsrc;
}

__device__ __forceinline__ vec4_u32 make_matrix_resource_uniform_ht(
    uint64_t addr, int stride) {
    vec4_u32 rsrc;
    rsrc[0] = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
        static_cast<int>(static_cast<uint32_t>(addr))));
    rsrc[1] = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
        static_cast<int>(static_cast<uint32_t>(addr >> 32)))) & 0xffffu;
    rsrc[2] = static_cast<uint32_t>(stride);
    rsrc[3] = 0u;
    return rsrc;
}

__forceinline__ __device__ void buffer_load_i32x4_ht(const char* base,
                                                      vec4_i32& value,
                                                      int byte_offset) {
    __builtin_amdgcn_sched_barrier(0);
    using intx4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
    intx4 resource;
    *reinterpret_cast<uint64_t*>(&resource) = reinterpret_cast<uint64_t>(base);
    resource[1] += 0x40400000;
    resource[2] = 0x80000000;
    resource[3] = 0x00020000;
    asm volatile(
        "s_nop 2 \n\t"
        "buffer_load_dwordx4 %0,%1,%2,0, offen offset:0\n"
        : "=v"(value), "+v"(byte_offset), "+s"(resource));
}

// B buffer descriptor hoisted out of the K loop (A1): buffer_load_i32x4_ht
// rebuilds all four SGPRs on every call because its descriptor operand is "+s"
// (inout), costing ~5 SALU plus an s_nop 2 and two sched_barriers per load.
// The base never changes inside the K loop, so build it once in the prologue.
using ht_rsrc_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;

__device__ __forceinline__ ht_rsrc_t make_buffer_resource_ht(const void* base) {
    ht_rsrc_t rsrc;
    *reinterpret_cast<uint64_t*>(&rsrc) = reinterpret_cast<uint64_t>(base);
    rsrc[1] += 0x40400000;
    rsrc[2] = 0x80000000;
    rsrc[3] = 0x00020000;
    return rsrc;
}

__forceinline__ __device__ void buffer_load_i32x4_rsrc_ht(
    ht_rsrc_t& rsrc, vec4_i32& value, int byte_offset) {
    // The original buffer_load_i32x4_ht needed `sched_barrier`
    // + `s_nop 2` to cover the SALU->VMEM hazard of rebuilding the descriptor
    // inside the call, and a plain `asm volatile` carries every dependency
    // without a "memory" clobber.  With the descriptor built once in the
    // prologue neither the barrier nor the nop is needed; dropping both
    // measured neutral-to-faster than keeping them (7.487 vs 7.529 fused_min).
    asm volatile("buffer_load_dwordx4 %0,%1,%2,0, offen offset:0\n"
                 : "=v"(value), "+v"(byte_offset), "+s"(rsrc));
}

template <int kImmOffset>
__forceinline__ __device__ void buffer_load_i32x4_rsrc_soff_ht(
    const ht_rsrc_t& rsrc, vec4_i32& value, int voffset, int soffset) {
    static_assert(kImmOffset >= 0 && kImmOffset < 4096,
                  "buffer_load immediate offset must fit 12-bit unsigned");
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:%c4\n\t"
                 : "=v"(value)
                 : "v"(voffset), "s"(rsrc), "s"(soffset), "n"(kImmOffset));
}

__device__ __forceinline__ void wait_vmcnt_zero_ht() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void wait_vmcnt4_zero_ht() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(4)\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void wait_vmcnt5_zero_ht() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(5)\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void wait_vmcnt7_zero_ht() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(7)\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void wait_vmcnt2_zero_ht() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(2)\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

template <int N>
__device__ __forceinline__ void wait_vmcnt_ht() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "n"(N) : "memory");
    __builtin_amdgcn_sched_barrier(0);
}

// Sense-reversing subset barrier for kNumMathWarps warps.
// Only the first lane of each participating warp touches the counter.
// All other lanes in the wavefront are in lockstep, so no intra-warp sync needed.
// p_count and p_sense must be in shared memory, initialized to {0, 0} before
// the first call.  The sense auto-flips on each barrier, so successive calls
// work without re-initialization as long as all participating warps call the
// barrier the same number of times.
__device__ __forceinline__ void math_warp_barrier_ht(
    volatile uint32_t* p_count, volatile uint32_t* p_sense, uint32_t num_warps) {
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (lane == 0) {
        const uint32_t my_sense = *p_sense;
        const uint32_t old = __hip_atomic_fetch_add(
            (uint32_t*)p_count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == num_warps - 1) {
            *p_count = 0u;
            __threadfence_block();
            *p_sense = my_sense ^ 1u;
        } else {
#if DG_HANG_DIAG
            const auto t0 = clock64();
            bool printed = false;
#endif
            while (*p_sense == my_sense) {
#if DG_HANG_DIAG
                if (!printed && clock64() - t0 > DG_HANG_TIMEOUT_CYCLES) {
                    DG_HANG_PRINTF("MegaMoE hang [mwbar]: blk=%d warp=%d sense=%u\n",
                           (int)blockIdx.x, (int)(threadIdx.x / kWarpSize), my_sense);
                    DG_HANG_MARK(8, my_sense, *p_count, 0);
                    printed = true;
                }
#endif
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
}

// Combined: wait for all VM ops + subset barrier (replaces s_barrier version)
// s_barrier implicitly waits for vmcnt(0) and lgkmcnt(0); our subset barrier
// must explicitly do the same, otherwise matrix_load data may not be in LDS
// when we start reading it.
__device__ __forceinline__ void wait_vmcnt4_subset_barrier_ht(
    volatile uint32_t* p_count, volatile uint32_t* p_sense, uint32_t num_warps) {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    math_warp_barrier_ht(p_count, p_sense, num_warps);
}

// Hardware all-wave barrier (s_barrier) stage sync. Cheaper than the LDS
// sense-reversal subset barrier, but requires EVERY warp in the block to
// execute it 鈥?callers must mirror the call count in the non-math-warp
// else branch (each gemm_ht_tile_* call contains exactly K / BLOCK_K
// stage barriers). Non-math warps mirror with raw s_barrier only.
__device__ __forceinline__ void wait_vmcnt0_all_barrier_ht() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

// Same, but the explicit vmcnt(N) leaves the N most-recent VMEM ops in
// flight across the barrier -- s_barrier only waits for wave arrival, it
// does NOT drain the wait counters.  This is the wait_vmcntN_barrier
// pattern from m_grouped_*_gemm_nt_contiguous: the next tile's A
// matrix_load + B buffer_loads keep fetching while all warps sync, which
// is what gives the multi-stage pipeline real prefetch depth.
template <int N>
__device__ __forceinline__ void wait_vmcnt_all_barrier_ht() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier\n\t"
                 :: "n"(N) : "memory");
    __builtin_amdgcn_sched_barrier(0);
}

// Same, but drains LDS ops instead of VMEM ops.  Use when the barrier
// publishes SMEM data to other warps (e.g. the row-amax reduction table):
// writers ds_write before the barrier, readers consume it afterwards.
__device__ __forceinline__ void wait_lgkmcnt0_all_barrier_ht() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void wait_lgkmcnt_zero_ht() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

// lgkmcnt(1): allow the most-recent LDS op to stay in flight -- used by
// the 3-slot A-frag rotation so the m+1 prefetch needn't land before the
// current row's MMAs issue.
__device__ __forceinline__ void wait_lgkmcnt_one_ht() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(1)\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

// A-frag wait used by the unrolled COMPUTE_TILE_HT body: same s_waitcnt as
// wait_lgkmcnt_one_ht but without the sched_barrier(0) pairs, so the compiler is
// free to interleave ds_read with the MMAs across M-subtiles.  ds_read and this
// wait are both `asm volatile` + "memory", so their relative order is still
// guaranteed; only the MFMA (builtin, non-volatile) can now be scheduled across
// the wait, which is the point.  N is the exact number of newer LDS ops allowed
// to stay in flight.
template <int N>
__device__ __forceinline__ void wait_lgkmcnt_raw_ht() {
    asm volatile("s_waitcnt lgkmcnt(%0)\n\t" :: "n"(N) : "memory");
}

// For the S64 K128 loop, each ds_read_b128 feeds one M16 panel.
// Pair32 buffers four reads and waits once per two panels. The last
// group may have fewer reads in flight when the pipeline drains.
template <int Panels, bool Paired>
struct A128ReadSchedule {
    static_assert(2 <= Panels && Panels <= 8);
    static constexpr int depth = Paired && Panels >= 4 ? 4 : 2;

    template <int M, bool Carry>
    static __device__ __forceinline__ void wait() {
        constexpr int group = depth / 2;
        if constexpr (M % group == 0) {
            constexpr int left = Panels - M;
            constexpr int pending = (Carry || left >= depth) ? depth : left;
            constexpr int required = left < group ? left : group;
            wait_lgkmcnt_raw_ht<pending - required>();
        }
    }
};

// VMEM-wait + math-warp subset barrier with an in-flight allowance.
// Unlike s_barrier, the subset barrier is a pure LDS spin and does NOT
// drain this warp's outstanding VMEM ops, so s_waitcnt vmcnt(N) can leave
// the next tile's A matrix_load + B buffer_loads in flight across the
// stage boundary -- this is what gives the 3-stage pipeline real prefetch
// depth.  Use N=0 for the last tile (nothing left to overlap).
template <int N>
__device__ __forceinline__ void wait_vmcnt_subset_barrier_ht(
    volatile uint32_t* p_count, volatile uint32_t* p_sense, uint32_t num_warps) {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "n"(N) : "memory");
    __builtin_amdgcn_sched_barrier(0);
    math_warp_barrier_ht(p_count, p_sense, num_warps);
}

// lgkmcnt(0) + subset barrier: publishes SMEM writes (e.g. row-amax
// partials) to the math warps when the all-wave s_barrier is not used.
__device__ __forceinline__ void wait_lgkmcnt0_subset_barrier_ht(
    volatile uint32_t* p_count, volatile uint32_t* p_sense, uint32_t num_warps) {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    math_warp_barrier_ht(p_count, p_sense, num_warps);
}

#define MATRIX_LOAD_64X16_B8_T_LDS_HT(LDSADDR, SRSRC)                         \
  do {                                                                         \
    int soffset = (LDSADDR) + 0x80000000;                                      \
    __builtin_amdgcn_sched_barrier(0);                                         \
    asm volatile("s_nop 4\n\t"                                                \
                 "matrix_load_64x16_b8 %0, %1, moffset:0 t lds\n\t"           \
                 :: "s"(SRSRC), "s"(soffset)                                 \
                 : "memory");                                                 \
    __builtin_amdgcn_sched_barrier(0);                                         \
  } while (0)

// Fast path when SRSRC and SOFFSET (LDS addr | 0x80000000) are warp-uniform
// SGPRs; omits the conservative s_nop 4 and outer sched_barriers.
#define MATRIX_LOAD_64X16_B8_T_LDS_FAST_HT(SOFFSET, SRSRC)                    \
  do {                                                                         \
    asm volatile("matrix_load_64x16_b8 %0, %1, moffset:0 t lds\n\t"           \
                 :: "s"(SRSRC), "s"(SOFFSET)                                  \
                 : "memory");                                                  \
  } while (0)

#define MATRIX_LOAD_128X16_B8_T_LDS_HT(LDSADDR, SRSRC)                        \
  do {                                                                         \
    int soffset = (LDSADDR) + 0x80000000;                                      \
    asm volatile("s_nop 4\n\t"                                                \
                 "matrix_load_128x16_b8 %0, %1, moffset:0 t lds\n\t"          \
                 :: "s"(SRSRC), "s"(soffset)                                 \
                 : "memory");                                                 \
  } while (0)

#define DS_READ_A_M16_FROM_LDS_HT(STAGE_BASE, M_LOOP, A_REG)                   \
  do {                                                                         \
    const int a_lds_load_base = (M_LOOP) * kALdsTileBytes;                     \
    const int a_lds_load_offset =                                              \
        a_lds_load_base + a_lane_row_pair * kALdsRowPairStride +               \
        a_col_swizzle * 16 + a_lane_odd_k;                                     \
    const int a_lds_read_addr = (STAGE_BASE) + a_lds_load_offset;              \
    asm volatile("ds_read_b128 %0, %1\n\t"                                    \
                 : "=v"((A_REG).i32x4[0])                                     \
                 : "v"(a_lds_read_addr)                                      \
                 : "memory");                                                \
  } while (0)

#define DS_READ_A_M16_OFF_FROM_LDS_HT(STAGE_LANE_ADDR, M_LOOP, A_REG)          \
  do {                                                                         \
    static_assert(((M_LOOP) * kALdsTileBytes) >= 0 &&                          \
                  ((M_LOOP) * kALdsTileBytes) < 65536,                         \
                  "ds_read_b128 offset must fit 16-bit unsigned");             \
    asm volatile("ds_read_b128 %0, %1 offset:%c2\n\t"                          \
                 : "=v"((A_REG).i32x4[0])                                      \
                 : "v"(STAGE_LANE_ADDR), "n"((M_LOOP) * kALdsTileBytes)        \
                 : "memory");                                                  \
  } while (0)

__device__ __forceinline__ vec4_f32 fp8_mmac_16x16x32_ht(
    const vec8_i8& a, const vec8_i8& b, vec4_f32 acc) {
#if defined(__gfx938__)
    acc = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(a, b, acc, 1, 0);
#endif
    return acc;
}

__device__ __forceinline__ vec4_i32 i8_mmac_16x16x32_ht(
    const vec8_i8& a, const vec8_i8& b, vec4_i32 acc) {
#if defined(__gfx938__)
    acc = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(a, b, acc, 1, 0, 0);
#endif
    return acc;
}

// MMA traits for template-based fp8/int8 dispatch
template <bool kIsInt8>
struct GemmMmaTraits;

template <>
struct GemmMmaTraits<false> {  // FP8
    using acc_t = vec4_f32;
    static __device__ __forceinline__ acc_t mma(const vec8_i8& a, const vec8_i8& b, acc_t acc) {
        return fp8_mmac_16x16x32_ht(a, b, acc);
    }
    static __device__ __forceinline__ float to_float(float v) { return v; }
    static __device__ __forceinline__ acc_t zero() { return {0.0f, 0.0f, 0.0f, 0.0f}; }
    static __device__ __forceinline__ float rescale(float v, float rg) { return v * rg; }
};

// lit=0 maps a complete pair32 plane directly to the four even
// (or odd) channels of each eight-column output group.
struct Pair32Mma : GemmMmaTraits<false> {
    static __device__ __forceinline__ acc_t mma(const vec8_i8& a, const vec8_i8& b, acc_t acc) {
#if defined(__gfx938__)
        acc = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(a, b, acc, 0, 0);
#endif
        return acc;
    }
};

template <>
struct GemmMmaTraits<true> {  // INT8
    using acc_t = vec4_i32;
    static __device__ __forceinline__ acc_t mma(const vec8_i8& a, const vec8_i8& b, acc_t acc) {
        return i8_mmac_16x16x32_ht(a, b, acc);
    }
    static __device__ __forceinline__ float to_float(int32_t v) { return static_cast<float>(v); }
    static __device__ __forceinline__ acc_t zero() { return {0, 0, 0, 0}; }
    static __device__ __forceinline__ int32_t rescale(int32_t v, float rg) {
        return __float2int_rn(static_cast<float>(v) * rg);
    }
};

// w6_offset: index into Marlin permuted [E, K/64, N/16, 4, 16, 16] weight
__device__ __forceinline__ int w6_offset_ht(int size_n, int n, int k) {
    const int n_band = n / 16;
    const int n_inner = n & 15;
    const int k_band = k / 64;
    const int k_mid = (k & 63) / 16;
    const int k_inner = k & 15;
    return (((k_band * (size_n / 16) + n_band) * 4 + k_mid) * 16 + n_inner) *
               16 + k_inner;
}

// ---------------------------------------------------------------------------
// High-throughput tile GEMM
//
// Template params:
//   N:          output columns (e.g. 2*intermediate_hidden for L1, hidden for L2)
//   K:          reduction dimension (e.g. hidden for L1, intermediate_hidden for L2)
//   BLOCK_M:    128
//   BLOCK_N:    256
//   BLOCK_K:    64
//   NUM_WARPS:  8 (uses all math warps)
//
// Args:
//   matrixA:       [M, K] FP8 contiguous (already offset to expert/pool block)
//   matrixB_w6:     Marlin permuted 6D weight [E, K/64, N/16, 4, 16, 16] (flat)
//   expert_b_base:  byte offset for this expert in matrixB_w6
//   matrixA_scale: [M] float per-token
//   matrixB_scale: [N] float per-channel (already offset to expert)
//   tile_m:        m tile index (0-based, each tile is BLOCK_M rows)
//   tile_n:        n tile index (0-based, each tile is BLOCK_N columns)
//   valid_m:       actual valid rows in this tile (for masking, <= BLOCK_M)
//   MatrixC:       output BF16 buffer (GMEM), layout [M, N] row-major
//   M:             max tokens for this expert (stride of A and C)
//   math_warp_offset: threadIdx.x offset of math warps (0 for epilogue blocks)
//   C_stride:      output stride (typically N)
//   a_lds:         LDS buffer for A matrix (caller-allocated, 16KB)
// ---------------------------------------------------------------------------
template <int32_t N, int K,
          int BLOCK_M = 128, int BLOCK_N = 256, int BLOCK_K = 64,
          int NUM_WARPS = 8, bool kIsInt8 = false,
          bool kAllWaveBarrier = false, int kAStagesArg = 3>
__device__ void gemm_ht_tile_bm128_bk64(
    const char* __restrict__ matrixA,
    const char* __restrict__ matrixB_w6,
    int expert_b_base,
    const float* __restrict__ matrixA_scale,
    const float* __restrict__ matrixB_scale,
    const int32_t tile_m,
    const int32_t tile_n,
    const int32_t valid_m,
    hip_bfloat16* __restrict__ MatrixC,
    const int32_t M,
    const uint32_t math_warp_offset,
    const int32_t C_stride,
    char* a_lds,
    volatile uint32_t* p_bar_count,
    volatile uint32_t* p_bar_sense)
{
    constexpr int kMmacRows = 16;
    constexpr int kMmacCols = 16;
    constexpr int kMmacVgprs = 4;
    static_assert(BLOCK_M % kMmacRows == 0 && BLOCK_N % (NUM_WARPS * kMmacCols) == 0 &&
                  BLOCK_K % 64 == 0 && N % kMmacCols == 0,
                  "tile dims must divide evenly by the MMA fragment sizes");
    constexpr int kMSubtiles = BLOCK_M / kMmacRows;  // 8
    constexpr int kK64Tile = 64;
    constexpr int kKLoops = BLOCK_K / 32;            // 2
    constexpr int kK64Loops = BLOCK_K / kK64Tile;    // 1
    constexpr int kNFragments = BLOCK_N / (NUM_WARPS * kMmacCols);  // 2
    constexpr int kAStageBytes = BLOCK_M * BLOCK_K;  // 128*64 = 8192
    constexpr int kAStages = kAStagesArg;
    constexpr int kALdsTotalBytes = kAStages * kAStageBytes;  // 24576
    constexpr int kALdsTileBytes = kMmacRows * BLOCK_K;       // 16*64 = 1024
    constexpr int kALdsRowPairStride = 128;

    static_assert(kMSubtiles >= 8, "expects at least 8 M-subtiles (BM>=128)");
    static_assert(kNFragments >= 1 && kNFragments <= 4, "BN256/512 expects 1..4 N-fragments per warp");
    static_assert(kK64Loops == 1, "BK64 expects 1 K64 loop");

    // Stage barrier for the 3-stage pipeline.  s_barrier only waits for
    // wave arrival -- it does NOT drain the wait counters -- so the
    // explicit vmcnt(kLoadsPerTile) keeps tile k+1's A matrix_load + B
    // buffer_loads in flight across the barrier, giving the pipeline real
    // depth (same wait_vmcntN_barrier pattern as the grouped-GEMM
    // inc.cuh kernels).  stage_sync_drain() is for the last tile, whose
    // own loads must all be resident before compute.
    constexpr int kALoadsPerWarp =
        (kMSubtiles + NUM_WARPS - 1) / NUM_WARPS;
    constexpr int kLoadsPerTile = kALoadsPerWarp + kNFragments;
    // Per-warp vmcnt budget: the allowance must match the number of
    // loads this warp itself issued last iteration.  With
    // NUM_WARPS > kMSubtiles some warps skip their A matrix_load, so
    // kLoadsPerTile would leave one extra slot of slack -- a B
    // buffer_load straggler from the previous tile could then stay in
    // flight across the barrier and feed stale registers to mma.
    // n_a_issued: A matrix_loads issued by an A-loading warp in the
    // half-iteration that just elapsed (0 or 2 per k-tile); the
    // allowance keeps exactly that half's loads (A + B fragments) in
    // flight.
    auto stage_sync = [&](int n_a_issued) {
        const int my_wid = (threadIdx.x - math_warp_offset) / kWarpSize;
        const bool full_a =
            (my_wid * kMmacRows < BLOCK_M) &&
            (kALoadsPerWarp == 1 ||
             my_wid * kMmacRows + NUM_WARPS * kMmacRows < BLOCK_M);
        if constexpr (kAllWaveBarrier) {
            if (full_a && n_a_issued)
                wait_vmcnt_all_barrier_ht<kALoadsPerWarp + kNFragments>();
            else
                wait_vmcnt_all_barrier_ht<kNFragments>();
        } else {
            if (full_a && n_a_issued)
                wait_vmcnt_subset_barrier_ht<kALoadsPerWarp + kNFragments>(
                    p_bar_count, p_bar_sense, NUM_WARPS);
            else
                wait_vmcnt_subset_barrier_ht<kNFragments>(
                    p_bar_count, p_bar_sense, NUM_WARPS);
        }
    };
    auto stage_sync_drain = [&]() {
        if constexpr (kAllWaveBarrier) {
            wait_vmcnt_all_barrier_ht<0>();
        } else {
            wait_vmcnt_subset_barrier_ht<0>(
                p_bar_count, p_bar_sense, NUM_WARPS);
        }
    };
    // Split M-subtiles into two halves to reduce peak VGPR pressure.
    // a_regs[8] = 64 VGPRs; by processing 4 at a time, peak drops to 32 VGPRs.
    constexpr int kMSubtilesHalf = kMSubtiles / 2;  // 4

    // Remap thread index for math warps
    const uint32_t math_tid = threadIdx.x - math_warp_offset;
    const int warp_id = broadcast_lane0(math_tid / kWarpSize);
    const int lane_id = math_tid % kWarpSize;
    const int lane_row = lane_id & 15;
    const int lane_group = lane_id >> 4;

    const int n_block_start = tile_n * BLOCK_N;
    const int m_block_start = tile_m * BLOCK_M;
    const int k_tiles = K / BLOCK_K;
    const int b_n_tiles = N / kMmacCols;

    // A LDS addresses
    // With NUM_WARPS < kMSubtiles (e.g. 4 warps for BM=128), each warp loads
    // 2 A tiles (a_load_m0, a_load_m1) to cover all BLOCK_M rows.
    constexpr int kNumALoadsPerWarp = (kMSubtiles + NUM_WARPS - 1) / NUM_WARPS;
    const int a_lds_base_addr = static_cast<int>(reinterpret_cast<size_t>(a_lds));
    const int a_load_m0 = warp_id * kMmacRows;
    const int a_load_m1 = a_load_m0 + NUM_WARPS * kMmacRows;
    const int a_lds_write_bytes0 = a_load_m0 * BLOCK_K;
    const int a_lds_write_bytes1 = a_load_m1 * BLOCK_K;
    // For backward compatibility with existing code using a_lds_write_bytes
    const int a_lds_write_bytes = a_lds_write_bytes0;

    // N base for this warp
    const int logical_n_base =
        n_block_start + warp_id * kNFragments * kMmacCols + (lane_id & 15);

    // B byte offset is affine in the K-tile index: b_k = KT*64+lane_group*16
    // stays inside one 64-row band, so b_k_band==KT, b_k_mid==lane_group and
    // b_k_inner==0.  Hoist the per-fragment constant out of the K loop --
    // each buffer_load then costs one IADD instead of ~10 ALU ops.
    const int b_stride_bytes = b_n_tiles * 4 * kMmacCols * 16;
    // Per-frag byte offset is affine: logical_n advances exactly one
    // 16-col group per fragment, so b_off(f) = b_off0 + f*(4*16*16).
    // One scalar instead of a kNFragments table (the f*step term folds
    // into the load's immediate add).
    const int b_off_base0 = expert_b_base +
        ((logical_n_base / kMmacCols) * 4 + lane_group) * (kMmacCols * 16) +
        (logical_n_base & (kMmacCols - 1)) * 16;
    constexpr int kBOffFragStep = 4 * kMmacCols * 16;

    // Accumulators
    using MmaT = GemmMmaTraits<kIsInt8>;
    typename MmaT::acc_t acc[kMSubtiles][kNFragments];
    #pragma unroll
    for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
        #pragma unroll
        for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
            acc[m_loop][n_frag] = MmaT::zero();
        }
    }

    // LDS read parameters
    const int a_lane_row_pair = (lane_id & 15) >> 1;
    const int a_lane_col_group = lane_id >> 4;
    const int a_col_swizzle = (a_lane_row_pair + a_lane_col_group) & 3;
    const int a_lane_odd_k = (lane_id & 1) * kK64Tile;

    // B register double-buffer (explicit names to avoid private memory)
    // Support kNFragments=2 (BN256) or kNFragments=4 (BN512)
    BOperandHT b_even0, b_even1;
    BOperandHT b_odd0, b_odd1;
    BOperandHT b_even2, b_even3;
    BOperandHT b_odd2, b_odd3;

    // Helper macros to select B register by fragment index
    #define B_EVEN_AT_HT(IDX) \
        ((IDX) == 0 ? b_even0 : (IDX) == 1 ? b_even1 : (IDX) == 2 ? b_even2 : b_even3)
    #define B_ODD_AT_HT(IDX) \
        ((IDX) == 0 ? b_odd0 : (IDX) == 1 ? b_odd1 : (IDX) == 2 ? b_odd2 : b_odd3)

    // A matrix base pointer for this warp's rows (first tile)
    const char* a_ptr_base0 =
        matrixA + static_cast<int64_t>(m_block_start + a_load_m0) * K;
    const char* a_ptr_base1 =
        matrixA + static_cast<int64_t>(m_block_start + a_load_m1) * K;

    // Helper macro: load A tile pair to a given LDS stage base
    // STAGE_BASE is the LDS base address for the pipeline stage
    // K_OFFSET is the K offset (in bytes) for the A tile
    #define LOAD_A_TILE_PAIR_HT(STAGE_BASE, K_OFFSET) \
        do { \
            if (a_load_m0 < BLOCK_M) { \
                const char* a0 = a_ptr_base0 + static_cast<int64_t>(K_OFFSET); \
                vec4_u32 srsrc0 = make_matrix_resource_ht(a0, K); \
                MATRIX_LOAD_64X16_B8_T_LDS_HT((STAGE_BASE) + a_lds_write_bytes0, srsrc0); \
            } \
            if constexpr (kNumALoadsPerWarp > 1) { \
                if (a_load_m1 < BLOCK_M) { \
                    const char* a1 = a_ptr_base1 + static_cast<int64_t>(K_OFFSET); \
                    vec4_u32 srsrc1 = make_matrix_resource_ht(a1, K); \
                    MATRIX_LOAD_64X16_B8_T_LDS_HT((STAGE_BASE) + a_lds_write_bytes1, srsrc1); \
                } \
            } \
        } while (0)

    #define LOAD_B_TILE_HT(KT, B_SEL)                                          \
        do {                                                                   \
            _Pragma("unroll")                                                  \
            for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {             \
                buffer_load_i32x4_ht(matrixB_w6, B_SEL(n_frag).i32x4,          \
                                     b_off_base0 +                           \
                                     (n_frag) * kBOffFragStep +             \
                                     (KT) * b_stride_bytes);                 \
            }                                                                  \
        } while (0)

    // Compute one K-tile: stage (KT % kAStages), B regs selected by B_SEL.
    // 4-slot A-frag rotation with prefetch distance 2 + lgkmcnt(1): the read
    // for subtile m+2 stays in flight while the mmas for m issue, hiding
    // ~30cyc of LDS latency that the old lgkmcnt(0) ping-pong exposed on
    // every subtile.  Slot (m+2)&3 was last read by mma(m-2), two full
    // iterations back, so the DS_READ writeback cannot collide with an
    // in-flight operand fetch (the failed 3-slot variant only had one
    // iteration of margin).
    #define COMPUTE_TILE_HT(KT, B_SEL)                                         \
        do {                                                                   \
            const int a_stage_base_c =                                         \
                a_lds_base_addr + (((KT) % kAStages) * kAStageBytes);          \
            AOperandHT a_regs[4];                                              \
            DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, 0, a_regs[0]);           \
            DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, 1, a_regs[1]);           \
            wait_lgkmcnt_one_ht();                                             \
            wait_vmcnt7_zero_ht();                                             \
            _Pragma("unroll")                                                  \
            for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {              \
                const int compute_slot = m_loop & 3;                           \
                if (m_loop + 2 < kMSubtiles) {                                 \
                    DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, m_loop + 2,      \
                                              a_regs[(m_loop + 2) & 3]);       \
                }                                                              \
                _Pragma("unroll")                                              \
                for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {         \
                    const BOperandHT& b_reg = B_SEL(n_frag);                   \
                    acc[m_loop][n_frag] = MmaT::mma(                           \
                        a_regs[compute_slot].fp8x8[0], b_reg.fp8x8[0],         \
                        acc[m_loop][n_frag]);                                  \
                    acc[m_loop][n_frag] = MmaT::mma(                           \
                        a_regs[compute_slot].fp8x8[1], b_reg.fp8x8[1],         \
                        acc[m_loop][n_frag]);                                  \
                }                                                              \
                if (m_loop + 2 < kMSubtiles) {                                 \
                    wait_lgkmcnt_one_ht();                                     \
                } else if (m_loop + 1 < kMSubtiles) {                          \
                    wait_lgkmcnt_zero_ht();                                    \
                }                                                              \
            }                                                                  \
        } while (0)

    // =========================================================================
    // Prologue: tiles 0/1 -> stages 0/1 (depth-2 prefetch), B0/B1 -> regs
    // =========================================================================
    {
        LOAD_A_TILE_PAIR_HT(a_lds_base_addr, 0);
        LOAD_B_TILE_HT(0, B_EVEN_AT_HT);
        if (k_tiles > 1) {
            LOAD_A_TILE_PAIR_HT(a_lds_base_addr + kAStageBytes, BLOCK_K);
            LOAD_B_TILE_HT(1, B_ODD_AT_HT);
        }
    }

    // =========================================================================
    // Main loop: 3-stage A LDS pipeline, one stage barrier per K-tile.
    // Each barrier publishes this tile's LDS writes and retires the stage
    // read two tiles ago, which the k+2 A-load then refills.  B(k+2) goes
    // into the just-consumed register slot after compute.  vmcnt(N) at the
    // barrier keeps the next tile's loads in flight (s_barrier alone does
    // not drain the counters).
    // =========================================================================
    int k_tile = 0;
    for (; k_tile + 2 < k_tiles; k_tile += 2) {
        // alpha half: A(k+2) always issues here.  With 3 stages A(k+3)
        // must wait for the beta barrier (stage (k+3)%3 aliases the tile
        // compute(k) is still reading); with 4 stages stage (k+3)%4's
        // last reader was compute(k-1), already ordered by the alpha
        // barrier, so it can issue in the beta half as well -- keeping
        // the matrix_load traffic symmetric across the iteration.
        stage_sync(0);
        LOAD_A_TILE_PAIR_HT(
            a_lds_base_addr + (((k_tile + 2) % kAStages) * kAStageBytes),
            (k_tile + 2) * BLOCK_K);
        COMPUTE_TILE_HT(k_tile, B_EVEN_AT_HT);
        LOAD_B_TILE_HT(k_tile + 2, B_EVEN_AT_HT);

        // Beta barrier: required for 3 stages and measurably better for
        // 4 too -- the vmcnt wait forces B(k+1) stragglers and A(k+2) to
        // land (dropping it cost ~0.3ms @16384 in testing).
        stage_sync(1);
        if (k_tile + 3 < k_tiles) {
            LOAD_A_TILE_PAIR_HT(
                a_lds_base_addr + (((k_tile + 3) % kAStages) * kAStageBytes),
                (k_tile + 3) * BLOCK_K);
        }
        COMPUTE_TILE_HT(k_tile + 1, B_ODD_AT_HT);
        if (k_tile + 3 < k_tiles) {
            LOAD_B_TILE_HT(k_tile + 3, B_ODD_AT_HT);
        }
    }

    // =========================================================================
    // Epilogue: drain the last 1-2 tiles (loads already issued)
    // =========================================================================
    {
        const int remaining_tiles = k_tiles - k_tile;
        if (remaining_tiles >= 1) {
            if (remaining_tiles == 2) {
                stage_sync(0);  // tile k_tile+1's loads may still be in flight
            } else {
                stage_sync_drain();
            }
            COMPUTE_TILE_HT(k_tile, B_EVEN_AT_HT);
            ++k_tile;
            if (k_tile < k_tiles) {
                stage_sync_drain();
                COMPUTE_TILE_HT(k_tile, B_ODD_AT_HT);
            }
        }
    }

    // =========================================================================
    // Channel-wise dequant and output: acc * input_scale * weight_scale ?BF16
    // =========================================================================
    // Load col_scale per-fragment to reduce VGPR pressure (4 vs 8 VGPRs)

    // Check if full block is valid
    const bool full_block_valid =
        (m_block_start + BLOCK_M <= M) && (valid_m >= BLOCK_M);

    if (full_block_valid) {
        #pragma unroll
        for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
            const int row = m_block_start + m_loop * kMmacRows + lane_row;
            const float row_scale = matrixA_scale[row];
            #pragma unroll
            for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
                const int col_base = n_block_start +
                                     warp_id * kNFragments * kMmacCols +
                                     n_frag * kMmacCols + lane_group * kMmacVgprs;
                float col_scale[kMmacVgprs];
                #pragma unroll
                for (int elem = 0; elem < kMmacVgprs; ++elem) {
                    col_scale[elem] = matrixB_scale[col_base + elem];
                }
                const float v0 = MmaT::to_float(acc[m_loop][n_frag][0]) * row_scale * col_scale[0];
                const float v1 = MmaT::to_float(acc[m_loop][n_frag][1]) * row_scale * col_scale[1];
                const float v2 = MmaT::to_float(acc[m_loop][n_frag][2]) * row_scale * col_scale[2];
                const float v3 = MmaT::to_float(acc[m_loop][n_frag][3]) * row_scale * col_scale[3];
                *reinterpret_cast<uint64_t*>(
                    MatrixC + static_cast<int64_t>(row) * C_stride + col_base) =
                    pack_bf16x4_ht(v0, v1, v2, v3);
            }
        }
    } else {
        // Boundary handling: check each row
        #pragma unroll
        for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
            const int row = m_block_start + m_loop * kMmacRows + lane_row;
            if (row >= M || (int)(m_loop * kMmacRows + lane_row) >= valid_m) {
                continue;
            }
            const float row_scale = matrixA_scale[row];
            #pragma unroll
            for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
                const int col_base = n_block_start +
                                     warp_id * kNFragments * kMmacCols +
                                     n_frag * kMmacCols + lane_group * kMmacVgprs;
                float col_scale[kMmacVgprs];
                #pragma unroll
                for (int elem = 0; elem < kMmacVgprs; ++elem) {
                    col_scale[elem] = matrixB_scale[col_base + elem];
                }
                const float v0 = MmaT::to_float(acc[m_loop][n_frag][0]) * row_scale * col_scale[0];
                const float v1 = MmaT::to_float(acc[m_loop][n_frag][1]) * row_scale * col_scale[1];
                const float v2 = MmaT::to_float(acc[m_loop][n_frag][2]) * row_scale * col_scale[2];
                const float v3 = MmaT::to_float(acc[m_loop][n_frag][3]) * row_scale * col_scale[3];
                *reinterpret_cast<uint64_t*>(
                    MatrixC + static_cast<int64_t>(row) * C_stride + col_base) =
                    pack_bf16x4_ht(v0, v1, v2, v3);
            }
        }
    }
    #undef B_EVEN_AT_HT
    #undef B_ODD_AT_HT
    #undef LOAD_A_TILE_PAIR_HT
    #undef LOAD_B_TILE_HT
    #undef COMPUTE_TILE_HT
}

// ===========================================================================
// Fused variant of gemm_ht_tile_bm128_bk64 for the HT L1 GEMM: SwiGLU +
// group-wise FP8 quantization folded into the GEMM epilogue (FP8 only).
//
// The Marlin weight layout interleaves gate/up at granularity 8: each
// 16-col MMA fragment holds [gate[0..7] | up[0..7]], so lane_group 0/1 hold
// gate cols and lane_group 2/3 hold the paired up cols of the same row.
// silu(g)*u is computed by exchanging fragments with __shfl_xor(...,32);
// both partner lanes compute the same product redundantly.
//
// Each call covers BLOCK_N raw cols -> BLOCK_N/2 SwiGLU cols starting at
// out_base = tile_n * (BLOCK_N/2).  One group of BLOCK_N/2 output cols
// shares one amax/scale: NUM_WARPS*kNFragments*8 == BLOCK_N/2 holds, so a
// group always spans exactly all NUM_WARPS warps of the block.
//   - BN256 (or split BN512 call): one call = one 128-col group
//   - BN512 direct: one call = one 256-col group
//
// Contains exactly ONE s_barrier (row-amax cross-warp reduction), on top of
// the K/BLOCK_K stage barriers 鈥?callers must mirror both counts in warps
// that skip this function.
//
// Args (in addition to gemm_ht_tile_bm128_bk64):
//   l2_token_out: [pool_tokens, ih] FP8 output base (row 0)
//   l2_sf:        [pool_tokens, sf_stride] group scale output base (row 0)
//   m_idx:        pool-buffer row offset of this tile
//   ih:           row stride of l2_token_out (intermediate_hidden)
//   sf_stride:    floats per l2_sf row (ceil(ih / GROUP_SIZE))
//   smem_amax:    scratch [NUM_WARPS * BLOCK_M] floats (caller-allocated)
// ===========================================================================
// For clamp c, abs(SwiGLU) is bounded by c * max(c, 0.279).
// Use one FP8 unit for the launch, leaving room below the FP8 maximum of 448.
__device__ __forceinline__ float ht_fixed_activation_scale(float clamp) {
    return fmaxf(clamp * fmaxf(clamp, 0.279f) * (1.0f / 440.0f), 0x1p-24f);
}

// Signed INT8 return uses 1/64 of the FP8 activation unit.
constexpr float kFixedReturnInv = 64.0f;

template <int32_t N, int K,
          int BLOCK_M = 128, int BLOCK_N = 256, int BLOCK_K = 64,
          int NUM_WARPS = 8, bool kIsInt8 = false,
          bool kAllWaveBarrier = false, int kAStagesArg = 3,
          int kGroupSizeArg = 0, bool kAbsNColBaseArg = false,
          bool kRegOptArg = false, bool kPairA128 = false,
          bool kAdjacentGateUp = false, bool kFixedScale = false,
          int kMinValidRows = 0, bool kStageFullRow = false, bool kStaticFastMath = false, bool kS64HT = false,
          class Weight = UnifiedWeight<UnifiedPack::W6>>
__device__ void gemm_ht_tile_bm128_bk64_silu_quant(
    const char* __restrict__ matrixA,
    Weight matrixB,
    int expert_b_base,
    const float* __restrict__ matrixA_scale,
    const float* __restrict__ matrixB_scale,
    const int32_t tile_m,
    const int32_t tile_n,
    const int32_t valid_m,
    const int32_t M,
    const uint32_t math_warp_offset,
    uint8_t* __restrict__ l2_token_out,
    float* __restrict__ l2_sf,
    const int32_t m_idx,
    const int32_t sf_stride,
    const int32_t ih,
    float* __restrict__ smem_amax,
    char* a_lds,
    volatile uint32_t* p_bar_count,
    volatile uint32_t* p_bar_sense,
    const float activation_clamp,
    const bool fast_math,
    const int32_t n_col_base = 0)
{
    constexpr int kMmacRows = 16;
    constexpr int kMmacCols = 16;
    constexpr int kMmacVgprs = 4;
    // Non-uniform N-fragment split (examples at kNFragments below): a tile whose
    // width does not divide by NUM_WARPS * 16 still covers every column -- the
    // lowest warp ids simply take one fragment more than the rest.
    constexpr int kTotalFrags = BLOCK_N / kMmacCols;
    constexpr int kBaseFrags = kTotalFrags / NUM_WARPS;
    constexpr int kExtraFrags = kTotalFrags % NUM_WARPS;
    constexpr bool kNonUniformFrags = (kExtraFrags != 0);
    static_assert(BLOCK_M % kMmacRows == 0 &&
                  (kNonUniformFrags || BLOCK_N % (NUM_WARPS * kMmacCols) == 0) &&
                  BLOCK_K % 64 == 0 && N % kMmacCols == 0,
                  "tile dims must divide evenly by the MMA fragment sizes");
    constexpr int kMSubtiles = BLOCK_M / kMmacRows;  // 8
    constexpr int kK64Tile = 64;
    constexpr int kKLoops = BLOCK_K / 32;            // 2
    constexpr int kK64Loops = BLOCK_K / kK64Tile;    // 1
    constexpr int kNFragments = BLOCK_N / (NUM_WARPS * kMmacCols);  // 2 or 4
    // Per-warp upper bound of the split.  The 256-wide L1 tail on 12 warps has
    // 256 / 16 = 16 fragments over 12 warps: warp 0..3 takes 2 (16 out cols),
    // warp 4..11 takes 1 (8 out cols) -> 4*16 + 8*8 = 128 = one quant group.
    // Uniform tiles have kExtraFrags == 0, so every use below folds back to the
    // original constant and their codegen stays bit-identical.
    constexpr int kNFragMax = kNonUniformFrags ? (kBaseFrags + 1) : kNFragments;
    constexpr int kAStageBytes = BLOCK_M * BLOCK_K;
    constexpr int kAStages = kAStagesArg;
    // A 4-N-fragment tile keeps acc[8][4] = 128 dword live; under the
    // 1024-thread launch (192 VGPR cap) that exhausts the budget.  Three
    // rotation slots still give one full iteration of prefetch margin
    // ((m+2)%3 != m%3) and free 8 dword of live VGPR.
    constexpr bool kRegOptTile = kRegOptArg && (kNFragMax >= 4);
    constexpr int kASlots = (kRegOptTile && (kRegOptMask & 1)) ? 3 : 4;
    static_assert(kASlots >= 3, "prefetch distance 2 needs >= 3 A-frag slots");
    constexpr int kALdsTotalBytes = kAStages * kAStageBytes;
    constexpr int kALdsTileBytes = kMmacRows * BLOCK_K;
    constexpr int kALdsRowPairStride = 128;

    static_assert(kMSubtiles >= 2, "the HT prefetch prologue needs two M-subtiles");
    static_assert(kNFragMax >= 1 && kNFragMax <= 4,
                  "BN256/512 expects at most 4 N-fragments per warp");
    static_assert(kK64Loops == 1, "BK64 expects 1 K64 loop");
    static_assert(kNonUniformFrags
                      ? (kTotalFrags * 8 == BLOCK_N / 2 && kBaseFrags >= 1)
                      : (NUM_WARPS * kNFragments * 8 == BLOCK_N / 2),
                  "warps must exactly cover the SwiGLU output width");
    // An explicit group size can subdivide a full SwiGLU tile.
    // The last HY4 tile emits only 128 values. Reduce over those eight
    // waves, but index its scale by the nominal group width (1920 / 384).
    constexpr int kGroupStride = (kGroupSizeArg != 0) ? kGroupSizeArg : (BLOCK_N / 2);
    constexpr bool kHy4Tail = N == 4096 && K == 6144 && BLOCK_N == 256 &&
        NUM_WARPS == 8 && kGroupStride == 384 && kAdjacentGateUp && !kIsInt8;
    constexpr int kGS = kHy4Tail ? BLOCK_N / 2 : kGroupStride;

    // Stage barrier for the 3-stage pipeline.  s_barrier only waits for
    // wave arrival -- it does NOT drain the wait counters -- so the
    // explicit vmcnt(kLoadsPerTile) keeps tile k+1's A matrix_load + B
    // buffer_loads in flight across the barrier, giving the pipeline real
    // depth (same wait_vmcntN_barrier pattern as the grouped-GEMM
    // inc.cuh kernels).  stage_sync_drain() is for the last tile, whose
    // own loads must all be resident before compute.
    constexpr int kALoadsPerWarp =
        (kMSubtiles + NUM_WARPS - 1) / NUM_WARPS;
    constexpr int kLoadsPerTile = kALoadsPerWarp + kNFragments;
    const int valid_m_u = broadcast_lane0(valid_m);
    // Per-warp vmcnt budget: the allowance must match the number of
    // loads this warp itself issued last iteration.  With
    // NUM_WARPS > kMSubtiles some warps skip their A matrix_load, so
    // kLoadsPerTile would leave one extra slot of slack -- a B
    // buffer_load straggler from the previous tile could then stay in
    // flight across the barrier and feed stale registers to mma.
    // n_a_issued: A matrix_loads issued by an A-loading warp in the
    // half-iteration that just elapsed (0 or 2 per k-tile); the
    // allowance keeps exactly that half's loads (A + B fragments) in
    // flight.
    // Split M-subtiles into two halves to reduce peak VGPR pressure.
    constexpr int kMSubtilesHalf = kMSubtiles / 2;  // 4

    // Remap thread index for math warps
    uint32_t math_tid = threadIdx.x - math_warp_offset;
    if constexpr (kS64HT) asm volatile("" : "+v"(math_tid));
    const int warp_id = broadcast_lane0(math_tid / kWarpSize);
    const int lane_id = math_tid % kWarpSize;
    const int lane_row = lane_id & 15;
    const int lane_group = lane_id >> 4;

    // Mixed L1 tiling passes an absolute column base: its tile_n stays inside
    // the scheduler's n-block range while the B columns still land on the
    // trailing segment.  Uniform tiles fold this straight back to the original
    // expression (kAbsNColBaseArg is a compile-time constant).
    const int n_block_start = kAbsNColBaseArg ? n_col_base : (tile_n * BLOCK_N);
    const int m_block_start = tile_m * BLOCK_M;
    constexpr int k_tiles = K / BLOCK_K;

    // Fragments this warp owns.  Uniform tiles fold this to kNFragments (a
    // compile-time constant), so every loop below keeps its original trip
    // count; only the non-uniform tail evaluates the split at runtime.
    const int my_frags = kNonUniformFrags
        ? (kBaseFrags + ((warp_id < kExtraFrags) ? 1 : 0))
        : kNFragments;
    // First fragment index of this warp (16 raw columns each), the SwiGLU
    // output column base it owns (8 out cols per fragment) and its width.
    const int my_frag_start = kNonUniformFrags
        ? ((warp_id < kExtraFrags)
               ? warp_id * (kBaseFrags + 1)
               : kExtraFrags * (kBaseFrags + 1) +
                     (warp_id - kExtraFrags) * kBaseFrags)
        : warp_id * kNFragments;
    const int my_out_base = my_frag_start * 8;

    // A LDS addresses & loop-invariant per-warp A-load counts
    constexpr int kNumALoadsPerWarp = (kMSubtiles + NUM_WARPS - 1) / NUM_WARPS;
    const int a_lds_base_addr = static_cast<int>(reinterpret_cast<size_t>(a_lds));
    const int a_load_m0 = warp_id * kMmacRows;
    const int a_load_m1 = a_load_m0 + NUM_WARPS * kMmacRows;
    const int a_lds_write_bytes0 = a_load_m0 * BLOCK_K;
    const int a_lds_write_bytes1 = a_load_m1 * BLOCK_K;
    const int a_lds_write_bytes = a_lds_write_bytes0;
    const bool do_load_a0 = (a_load_m0 < valid_m_u);
    const bool do_load_a1 = (kNumALoadsPerWarp > 1) && (a_load_m1 < valid_m_u);
    const int my_a_per_tile = (do_load_a0 ? 1 : 0) + (do_load_a1 ? 1 : 0);

    // Stage barrier using hoisted per-warp A/B counts (avoids readfirstlane in K-loop).
    auto stage_sync = [&](int n_a_issued) {
        const int my_a = n_a_issued ? my_a_per_tile : 0;
        auto dispatch_b = [&](auto a_tag) {
            constexpr int kAInFlight = decltype(a_tag)::value;
            if constexpr (kNonUniformFrags) {
                const int b_frags = kBaseFrags + ((warp_id < kExtraFrags) ? 1 : 0);
                if (b_frags > kBaseFrags) {
                    if constexpr (kAllWaveBarrier)
                        wait_vmcnt_all_barrier_ht<kAInFlight + kBaseFrags + 1>();
                    else
                        wait_vmcnt_subset_barrier_ht<kAInFlight + kBaseFrags + 1>(
                            p_bar_count, p_bar_sense, NUM_WARPS);
                } else {
                    if constexpr (kAllWaveBarrier)
                        wait_vmcnt_all_barrier_ht<kAInFlight + kBaseFrags>();
                    else
                        wait_vmcnt_subset_barrier_ht<kAInFlight + kBaseFrags>(
                            p_bar_count, p_bar_sense, NUM_WARPS);
                }
            } else {
                if constexpr (kAllWaveBarrier)
                    wait_vmcnt_all_barrier_ht<kAInFlight + kNFragments>();
                else
                    wait_vmcnt_subset_barrier_ht<kAInFlight + kNFragments>(
                        p_bar_count, p_bar_sense, NUM_WARPS);
            }
        };
        if (my_a == 0) {
            dispatch_b(std::integral_constant<int, 0>{});
        } else if (my_a == 1 || kALoadsPerWarp == 1) {
            dispatch_b(std::integral_constant<int, 1>{});
        } else {
            dispatch_b(std::integral_constant<int, 2>{});
        }
    };
    auto stage_sync_drain = [&]() {
        if constexpr (kAllWaveBarrier) {
            wait_vmcnt_all_barrier_ht<0>();
        } else {
            wait_vmcnt_subset_barrier_ht<0>(
                p_bar_count, p_bar_sense, NUM_WARPS);
        }
    };

    // N base for this warp
    const int logical_n_base =
        n_block_start + my_frag_start * kMmacCols + (lane_id & 15);

    constexpr bool kPlanes = Weight::paired;
    static_assert(!kPlanes || (kNFragments == 4 && !kNonUniformFrags),
                  "Pair32 G1 requires one gate/up panel pair per wave");
    constexpr bool kPlaneSilu = kPlanes && kS64HT;
    // lit=0 groups eight adjacent gate channels in one accumulator lane.
    auto gate_scale_column = [&](int fragment, int group, int pair) {
        if constexpr (kPlanes) return n_block_start / 2 + fragment * 8 + group * 8 + pair * 4;
        return Weight::gate(n_block_start + (fragment + 2 * pair) * kMmacCols) + group * kMmacVgprs;
    };
    const int b_column = Weight::gate(logical_n_base);
    const auto b_cursor = matrixB.template cursor<N>(b_column);
    const int b_off_base0 = b_cursor.origin() + [&]() {
        if constexpr (kPlanes)
            return unified_pair32::natural_lane<N>(matrixB, b_column, lane_id);
        return ((logical_n_base / kMmacCols) * 4 + lane_group) * (kMmacCols * 16) +
               (logical_n_base & (kMmacCols - 1)) * 16;
    }();
    const ht_rsrc_t b_rsrc = make_buffer_resource_ht(
        matrixB.data + static_cast<int64_t>(expert_b_base));

    // Accumulators.  The non-uniform split sizes this by the per-warp maximum,
    // so the light warps carry one idle fragment's worth of VGPRs (8 for BM128).
    using MmaT = std::conditional_t<kPlanes, Pair32Mma, GemmMmaTraits<kIsInt8>>;
    typename MmaT::acc_t acc[kMSubtiles][kNFragMax];
    #pragma unroll
    for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
        #pragma unroll
        for (int n_frag = 0; n_frag < kNFragMax; ++n_frag) {
            acc[m_loop][n_frag] = MmaT::zero();
        }
    }

    // LDS read parameters (hoisted base lane offset; M_LOOP*kALdsTileBytes fits 16-bit ds_read offset)
    const int a_lane_row_pair = (lane_id & 15) >> 1;
    const int a_lane_col_group = lane_id >> 4;
    const int a_col_swizzle = (a_lane_row_pair + a_lane_col_group) & 3;
    const int a_lane_odd_k = (lane_id & 1) * kK64Tile;
    const int a_lds_read_base_lane = a_lds_base_addr +
        a_lane_row_pair * kALdsRowPairStride +
        a_col_swizzle * 16 + a_lane_odd_k;

    // B register ring buffer: 3 sets when VGPR budget permits (256-VGPR
    // 12-warp layouts) so B(k+2) is completely free during tile k and its
    // 4 buffer_loads interleave evenly across M-subtiles (m=0,2,4,6 for BM128,
    // m=0,1,2,3 for BM64), giving ~1.7x deeper B prefetch and 4x lower VMEM
    // issue burst.  16-warp reg-opt layouts (192-VGPR cap) keep 2 sets.
    constexpr bool kUse3BufB = !kRegOptTile && (kMSubtiles >= 4 || (kS64HT && kPairA128)) && kMSubtiles <= 8 && kNFragMax <= 4;
    constexpr int kBPrefetchStep = kMSubtiles == 8 ? 2 : 1;
    static_assert(!kPairA128 || (!kIsInt8 && kUse3BufB && kAllWaveBarrier &&
        (kS64HT || BLOCK_M >= 64) && BLOCK_M <= 128 && BLOCK_N == 768 && NUM_WARPS == 12 && kAStages == 4 &&
        kNFragments == 4 && kNumALoadsPerWarp == 1 && k_tiles % 2 == 0));
    BOperandHT b_even0, b_even1, b_even2, b_even3;
    BOperandHT b_odd0, b_odd1, b_odd2, b_odd3;
    BOperandHT b_tri0, b_tri1, b_tri2, b_tri3;

    #define B_EVEN_AT_HT(IDX) \
        ((IDX) == 0 ? b_even0 : (IDX) == 1 ? b_even1 : (IDX) == 2 ? b_even2 : b_even3)
    #define B_ODD_AT_HT(IDX) \
        ((IDX) == 0 ? b_odd0 : (IDX) == 1 ? b_odd1 : (IDX) == 2 ? b_odd2 : b_odd3)
    #define B_TRI_AT_HT(IDX) \
        ((IDX) == 0 ? b_tri0 : (IDX) == 1 ? b_tri1 : (IDX) == 2 ? b_tri2 : b_tri3)

    const uint64_t a_raw_base0 = reinterpret_cast<uint64_t>(
        matrixA + static_cast<int64_t>(m_block_start + a_load_m0) * K);
    const uint64_t a_addr_base0 =
        static_cast<uint64_t>(static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
            static_cast<int>(static_cast<uint32_t>(a_raw_base0))))) |
        (static_cast<uint64_t>(static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
            static_cast<int>(static_cast<uint32_t>(a_raw_base0 >> 32))))) << 32);
    const uint64_t a_addr_base1 =
        a_addr_base0 + static_cast<uint64_t>(static_cast<int64_t>(NUM_WARPS * kMmacRows) * K);
    const uint32_t a_lds_soffset_base0 =
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
            static_cast<int>(static_cast<uint32_t>(a_lds_base_addr + a_lds_write_bytes0) | 0x80000000u)));
    const uint32_t a_lds_soffset_base1 =
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
            static_cast<int>(static_cast<uint32_t>(a_lds_base_addr + a_lds_write_bytes1) | 0x80000000u)));

    #define LOAD_A_TILE_PAIR_HT(STAGE_OFF, K_OFFSET) \
        do { \
            if (do_load_a0) { \
                const vec4_u32 srsrc0 = make_matrix_resource_uniform_ht( \
                    a_addr_base0 + static_cast<uint64_t>(K_OFFSET), K); \
                const uint32_t soff0 = a_lds_soffset_base0 + static_cast<uint32_t>(STAGE_OFF); \
                MATRIX_LOAD_64X16_B8_T_LDS_FAST_HT(soff0, srsrc0); \
            } \
            if constexpr (kNumALoadsPerWarp > 1) { \
                if (do_load_a1) { \
                    const vec4_u32 srsrc1 = make_matrix_resource_uniform_ht( \
                        a_addr_base1 + static_cast<uint64_t>(K_OFFSET), K); \
                    const uint32_t soff1 = a_lds_soffset_base1 + static_cast<uint32_t>(STAGE_OFF); \
                    MATRIX_LOAD_64X16_B8_T_LDS_FAST_HT(soff1, srsrc1); \
                } \
            } \
        } while (0)

    #define LOAD_B_FRAG_HT(F, B_SEL) \
        if constexpr ((F) < kNFragMax) { \
            if (!kNonUniformFrags || (F) < my_frags) { \
                const int extra = Weight::interleaved ? (F) / 2 * matrixB.template plane<N>() : \
                    Weight::paired ? ((F) & 1) * (N / 2 * 64) : 0; \
                constexpr int imm = Weight::interleaved ? ((F) & 1) * 1024 : \
                    Weight::paired ? ((F) / 2) * 1024 : (F) * 1024; \
                buffer_load_i32x4_rsrc_soff_ht<imm>( \
                    b_rsrc, B_SEL(F).i32x4, b_off_base0 + extra, s_k_off); \
            } \
        }

    #define LOAD_B_TILE_HT(KT, B_SEL)                                          \
        do {                                                                   \
            const int s_k_off = b_cursor(KT);                                  \
            LOAD_B_FRAG_HT(0, B_SEL);                                          \
            LOAD_B_FRAG_HT(1, B_SEL);                                          \
            LOAD_B_FRAG_HT(2, B_SEL);                                          \
            LOAD_B_FRAG_HT(3, B_SEL);                                          \
        } while (0)

    // Compute one K-tile.
    // The 8 M-subtiles are fully unrolled (COMPUTE_M_HT below) instead of being run
    // through a loop: the old loop body fenced every wait with sched_barrier() pairs,
    // which pinned the scheduling regions and serialised the subtiles.  Unrolling
    // lets the MFMA block of subtile m overlap the A-frag ds_read of subtile m+2.
    // Prefetch distance stays 2 (measured optimum: 3 is ~1.6% slower) and the MFMA
    // issue order is unchanged, so every accumulator still accumulates k-half 0 then
    // 1 in ascending k-tile order -> results are bit-identical to the baseline.
    //
    // kWaitN(m) = min(kAPrefetch, kMSubtiles-m) - 1 is the exact number of newer LDS
    // ops allowed in flight when subtile m starts (2,2,2,2,2,2,1,0 for 8 subtiles):
    // a flat lgkmcnt(1) exposes an extra LDS round-trip per subtile, while
    // lgkmcnt(0) at the tail would drain earlier than needed.
    constexpr int kAPrefetch = 2;
    static_assert(kAPrefetch >= 1 && kAPrefetch <= kASlots,
                  "prefetch depth must fit the A-frag slot ring");

#define MFMA_M_BLOCK_HT(M, SLOT, B_SEL)                                    \
        do { \
            _Pragma("unroll") \
            for (int n_frag = 0; n_frag < kNFragMax; ++n_frag) { \
                if (!kNonUniformFrags || n_frag < my_frags) { \
                    acc[M][n_frag] = MmaT::mma( \
                        a_regs[SLOT].fp8x8[0], B_SEL(n_frag).fp8x8[0], \
                        acc[M][n_frag]); \
                    acc[M][n_frag] = MmaT::mma( \
                        a_regs[SLOT].fp8x8[1], B_SEL(n_frag).fp8x8[1], \
                        acc[M][n_frag]); \
                } \
            } \
        } while (0)

    #define COMPUTE_M_HT(M, B_SEL)                                             \
        do {                                                                   \
            if constexpr ((M) < kMSubtiles) {                                   \
                wait_lgkmcnt_raw_ht<(((kAPrefetch) < (kMSubtiles - (M)))        \
                                         ? (kAPrefetch)                         \
                                         : (kMSubtiles - (M))) - 1>();          \
                MFMA_M_BLOCK_HT(M, (M) % kASlots, B_SEL);                       \
                if constexpr ((M) + (kAPrefetch) < kMSubtiles) {                \
                    DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr,            \
                                                  (M) + (kAPrefetch),           \
                                                  a_regs[((M) + kAPrefetch) % kASlots]); \
                }                                                               \
            }                                                                   \
        } while (0)

    // Legacy path for kMSubtiles > 8 (BM256 HT), where the manual 8-way
    // expansion below cannot cover all subtiles.
    #define COMPUTE_TILE_HT_LEGACY(KT, B_SEL)                                  \
        do {                                                                   \
            const int a_stage_base_c =                                         \
                a_lds_base_addr + (((KT) % kAStages) * kAStageBytes);          \
            AOperandHT a_regs_l[kASlots];                                      \
            DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, 0, a_regs_l[0]);         \
            DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, 1, a_regs_l[1]);         \
            wait_lgkmcnt_one_ht();                                             \
            wait_vmcnt7_zero_ht();                                             \
            _Pragma("unroll")                                                  \
            for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {              \
                const int compute_slot = m_loop % kASlots;                     \
                if (m_loop + 2 < kMSubtiles) {                                 \
                    DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, m_loop + 2,      \
                                              a_regs_l[(m_loop + 2) % kASlots]); \
                }                                                              \
                _Pragma("unroll")                                              \
                for (int n_frag = 0; n_frag < kNFragMax; ++n_frag) {           \
                    if (!kNonUniformFrags || n_frag < my_frags) {              \
                        const BOperandHT& b_reg = B_SEL(n_frag);               \
                        acc[m_loop][n_frag] = MmaT::mma(                       \
                            a_regs_l[compute_slot].fp8x8[0], b_reg.fp8x8[0],   \
                            acc[m_loop][n_frag]);                              \
                        acc[m_loop][n_frag] = MmaT::mma(                       \
                            a_regs_l[compute_slot].fp8x8[1], b_reg.fp8x8[1],   \
                            acc[m_loop][n_frag]);                              \
                    }                                                          \
                }                                                              \
                if (m_loop + 2 < kMSubtiles) {                                 \
                    wait_lgkmcnt_one_ht();                                     \
                } else if (m_loop + 1 < kMSubtiles) {                          \
                    wait_lgkmcnt_zero_ht();                                    \
                }                                                              \
            }                                                                  \
        } while (0)

    #define COMPUTE_TILE_HT(KT, B_SEL)                                         \
        do {                                                                   \
            if constexpr (kMSubtiles <= 8) {                                   \
                const int a_stage_lane_addr =                                  \
                    a_lds_read_base_lane + (((KT) % kAStages) * kAStageBytes); \
                AOperandHT a_regs[kASlots];                                    \
                static_assert(kAPrefetch <= 2, "explicit prefetch unroll assumes <=2"); \
                if constexpr (0 < kAPrefetch && 0 < kMSubtiles) {              \
                    DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr, 0, a_regs[0]); \
                }                                                              \
                if constexpr (1 < kAPrefetch && 1 < kMSubtiles) {              \
                    DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr, 1, a_regs[1]); \
                }                                                              \
                COMPUTE_M_HT(0, B_SEL); COMPUTE_M_HT(1, B_SEL);                \
                COMPUTE_M_HT(2, B_SEL); COMPUTE_M_HT(3, B_SEL);                \
                COMPUTE_M_HT(4, B_SEL); COMPUTE_M_HT(5, B_SEL);                \
                COMPUTE_M_HT(6, B_SEL); COMPUTE_M_HT(7, B_SEL);                \
            } else {                                                           \
                COMPUTE_TILE_HT_LEGACY(KT, B_SEL);                             \
            }                                                                  \
        } while (0)

    #define COMPUTE_M_HT_3BUF(M, B_CUR, B_NXT, DO_LOAD_B)                      \
        do {                                                                   \
            if constexpr ((M) < kMSubtiles) {                                  \
                wait_lgkmcnt_raw_ht<(((kAPrefetch) < (kMSubtiles - (M)))       \
                                         ? (kAPrefetch)                        \
                                         : (kMSubtiles - (M))) - 1>();         \
                MFMA_M_BLOCK_HT(M, (M) % kASlots, B_CUR);                      \
                if constexpr ((M) + (kAPrefetch) < kMSubtiles) {               \
                    DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr,           \
                                                  (M) + (kAPrefetch),          \
                                                  a_regs[((M) + kAPrefetch) % kASlots]); \
                }                                                              \
                if constexpr ((DO_LOAD_B) && (M) % kBPrefetchStep == 0 &&      \
                              (M) / kBPrefetchStep < 4) {                     \
                    LOAD_B_FRAG_HT((M) / kBPrefetchStep, B_NXT);              \
                }                                                              \
            }                                                                  \
        } while (0)

    #define COMPUTE_TILE_HT_3BUF(KT, B_CUR, B_NXT, DO_LOAD_A, DO_LOAD_B)       \
        do {                                                                   \
            const int a_stage_lane_addr =                                      \
                a_lds_read_base_lane + (((KT) % kAStages) * kAStageBytes);     \
            const int s_k_off = b_cursor((KT) + 2);                            \
            AOperandHT a_regs[kASlots];                                        \
            DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr, 0, a_regs[0]);    \
            DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr, 1, a_regs[1]);    \
            if constexpr (DO_LOAD_A) {                                         \
                LOAD_A_TILE_PAIR_HT((((KT) + 2) % kAStages) * kAStageBytes,    \
                                    ((KT) + 2) * BLOCK_K);                     \
            }                                                                  \
            COMPUTE_M_HT_3BUF(0, B_CUR, B_NXT, DO_LOAD_B);                     \
            COMPUTE_M_HT_3BUF(1, B_CUR, B_NXT, DO_LOAD_B);                     \
            COMPUTE_M_HT_3BUF(2, B_CUR, B_NXT, DO_LOAD_B);                     \
            COMPUTE_M_HT_3BUF(3, B_CUR, B_NXT, DO_LOAD_B);                     \
            COMPUTE_M_HT_3BUF(4, B_CUR, B_NXT, DO_LOAD_B);                     \
            COMPUTE_M_HT_3BUF(5, B_CUR, B_NXT, DO_LOAD_B);                     \
            COMPUTE_M_HT_3BUF(6, B_CUR, B_NXT, DO_LOAD_B);                     \
            COMPUTE_M_HT_3BUF(7, B_CUR, B_NXT, DO_LOAD_B);                     \
        } while (0)

    constexpr bool kOverlapScales = kS64HT && kPairA128;
    vec4_f32 gate_scale[2], up_scale[2];
    float row_scale[kMSubtiles];
    // For this full-row 64-CU layout each K128 stage is consumed by both halves.
    // A barrier follows the last LDS read. The remaining MMACs use registers.
    if constexpr (kS64HT && kPairA128) {
        static_assert(kMSubtiles >= 2 && kNFragments == 4);
        // Favor waves that only fetch B while other waves issue matrix_load.
        // For pair32, keep the boost through the first two M16 panels of
        // the odd K64 half. All waves return to normal before the barrier.
        int b_prefetch_offset = b_cursor(2);
        uint64_t matrix_cursor = a_addr_base0 & 0xffffffffffffull;
#define LOAD_A_K128_HT(KT, STAGE)                                                                           \
        do {                                                                                                \
            if (do_load_a0) {                                                                               \
                const vec4_u32 resource{static_cast<uint32_t>(matrix_cursor),                               \
                    static_cast<uint32_t>(matrix_cursor >> 32), K, 0u};                                     \
                matrix_cursor += 128;                                                                       \
                const uint32_t stage_off = (STAGE) * (2 * kAStageBytes);                                    \
                const uint32_t soff = (a_lds_base_addr + a_load_m0 * 128 + stage_off) | 0x80000000u;        \
                asm volatile("matrix_load_128x16_b8 %0, %1, moffset:0 t lds"                                \
                             :: "s"(resource), "s"(soff) : "memory");                                       \
            }                                                                                               \
        } while (0)

#define READ_A_K128_HT(BASE, ROW_SUBTILE, SLOT)                                                             \
        do {                                                                                                \
            constexpr int offset = (ROW_SUBTILE) * 2048;                                                    \
            asm volatile("ds_read_b128 %0, %1 offset:%c2"                                                   \
                         : "=v"(a_regs[(SLOT)].i32x4[0]) : "v"(BASE), "n"(offset) : "memory");              \
        } while (0)

        // The barrier publishes the next A pair. Carry the first
        // reads across stages when the same wave owns both stages
        // and the tile has enough panels to hide the latency.
        using Reads = A128ReadSchedule<kMSubtiles, kPlanes>;
        constexpr bool kCrossStage = (kPlanes || kMSubtiles >= 6);
        AOperandHT a_regs[8];
        // Distribute four B fetches across the M16 panels. M32 and M48
        // need two fetches in at least one panel to fill the next B slot.
#define COMPUTE_M_A128_HT(M, B_CUR, B_NXT, PREFETCH, EARLY_ODD)                                             \
        do {                                                                                                \
            if constexpr ((M) < kMSubtiles) {                                                               \
                Reads::template wait<(M), carry>();                                                         \
                if constexpr (publish && !(EARLY_ODD) && (PREFETCH) && (M) == kMSubtiles - 1) {             \
                    __builtin_amdgcn_sched_barrier(0);                                                      \
                    asm volatile("s_barrier" ::: "memory");                                                 \
                    __builtin_amdgcn_sched_barrier(0);                                                      \
                }                                                                                           \
                if constexpr (kPlanes && boost && !(EARLY_ODD) && (M) == 2)                                 \
                    asm volatile("s_setprio 0" ::: "memory");                                               \
                MFMA_M_BLOCK_HT(M, (M), B_CUR);                                                             \
                if constexpr ((M) + Reads::depth < kMSubtiles) {                                            \
                    READ_A_K128_HT(a_pair_lane, (M) + Reads::depth, (M) + Reads::depth);                    \
                } else if constexpr (carry) {                                                               \
                    constexpr int slot = (M) - (kMSubtiles - Reads::depth);                                 \
                    READ_A_K128_HT(next_lane, slot, slot);                                                  \
                }                                                                                           \
                if constexpr (PREFETCH) {                                                                   \
                    constexpr int bias = kMSubtiles >= 4 ? 3 : 0;                                           \
                    if constexpr ((M) == 0) LOAD_B_FRAG_HT(0, B_NXT);                                       \
                    if constexpr ((M) == (kMSubtiles + bias) / 4) LOAD_B_FRAG_HT(1, B_NXT);                 \
                    if constexpr ((M) == (2 * kMSubtiles + bias) / 4) LOAD_B_FRAG_HT(2, B_NXT);             \
                    if constexpr ((M) == (3 * kMSubtiles + bias) / 4) LOAD_B_FRAG_HT(3, B_NXT);             \
                }                                                                                           \
            }                                                                                               \
        } while (0)

#define COMPUTE_TILE_A128_HT(KT, STAGE, B_CUR, B_NXT, PREFETCH, ODD, FETCH_A)                               \
        do {                                                                                                \
            const int s_k_off = b_cursor.template prefetch<ODD>((KT), b_prefetch_offset);                   \
            const int a_pair_lane = a_lds_read_base_lane +                                                  \
                (STAGE) * (2 * kAStageBytes) + ((KT) & 1) * 1024;                                           \
            constexpr bool publish = (FETCH_A);                                                             \
            constexpr bool boost = (FETCH_A) && kMSubtiles >= 4;                                            \
            constexpr bool early_odd = !(ODD);                                                              \
            constexpr bool carry = early_odd || (kCrossStage && (PREFETCH));                                \
            const int next_lane = early_odd ? a_pair_lane + 1024                                            \
                : a_lds_read_base_lane + (((STAGE) + 1) % 3) * (2 * kAStageBytes);                          \
            if constexpr (early_odd && !kCrossStage) {                                                      \
                READ_A_K128_HT(a_pair_lane, 0, 0);                                                          \
                READ_A_K128_HT(a_pair_lane, 1, 1);                                                          \
                if constexpr (Reads::depth == 4) {                                                          \
                    READ_A_K128_HT(a_pair_lane, 2, 2);                                                      \
                    READ_A_K128_HT(a_pair_lane, 3, 3);                                                      \
                }                                                                                           \
            }                                                                                               \
            if constexpr (!(ODD)) {                                                                         \
                if constexpr (boost) {                                                                      \
                    if (!do_load_a0) asm volatile("s_setprio 1" ::: "memory");                              \
                }                                                                                           \
                if constexpr (FETCH_A) LOAD_A_K128_HT((KT) + 4, ((STAGE) + 2) % 3);                         \
                wait_vmcnt4_zero_ht();                                                                      \
            }                                                                                               \
            COMPUTE_M_A128_HT(0, B_CUR, B_NXT, PREFETCH, early_odd);                                        \
            COMPUTE_M_A128_HT(1, B_CUR, B_NXT, PREFETCH, early_odd);                                        \
            COMPUTE_M_A128_HT(2, B_CUR, B_NXT, PREFETCH, early_odd);                                        \
            COMPUTE_M_A128_HT(3, B_CUR, B_NXT, PREFETCH, early_odd);                                        \
            COMPUTE_M_A128_HT(4, B_CUR, B_NXT, PREFETCH, early_odd);                                        \
            COMPUTE_M_A128_HT(5, B_CUR, B_NXT, PREFETCH, early_odd);                                        \
            COMPUTE_M_A128_HT(6, B_CUR, B_NXT, PREFETCH, early_odd);                                        \
            COMPUTE_M_A128_HT(7, B_CUR, B_NXT, PREFETCH, early_odd);                                        \
            if constexpr (!kPlanes && boost && !(ODD))                                                      \
                asm volatile("s_setprio 0" ::: "memory");                                                   \
        } while (0)

        auto prefetch_scales = [&]() __attribute__((always_inline)) {
            uint32_t tid = threadIdx.x - math_warp_offset;
            asm volatile("" : "+v"(tid));
            const int wa = broadcast_lane0(tid >> 6);
            const uint32_t column = n_block_start + wa * 64 + ((tid & 63) >> 4) * kMmacVgprs;
            const uint64_t sc = reinterpret_cast<uint64_t>(matrixB_scale +
                (kPlaneSilu ? n_block_start / 2 + wa * 32 + ((tid & 63) >> 4) * 8 : column));
            if constexpr (Weight::paired) {
                const uint64_t up = sc + (N / 2) * sizeof(float);
                asm volatile("global_load_dwordx4 %0, %4, off\n\t"
                             "global_load_dwordx4 %1, %5, off\n\t"
                             "global_load_dwordx4 %2, %4, off offset:16\n\t"
                             "global_load_dwordx4 %3, %5, off offset:16"
                    : "=&v"(gate_scale[0]), "=&v"(up_scale[0]), "=&v"(gate_scale[1]), "=v"(up_scale[1])
                    : "v"(sc), "v"(up) : "memory");
            } else {
                asm volatile("global_load_dwordx4 %0, %4, off\n\t"
                             "global_load_dwordx4 %1, %4, off offset:64\n\t"
                             "global_load_dwordx4 %2, %4, off offset:128\n\t"
                             "global_load_dwordx4 %3, %4, off offset:192"
                    : "=&v"(gate_scale[0]), "=&v"(up_scale[0]), "=&v"(gate_scale[1]), "=v"(up_scale[1]) : "v"(sc) : "memory");
            }
            const uint64_t sr = reinterpret_cast<uint64_t>(matrixA_scale + m_block_start);
            const uint32_t lane_offset = (tid & 15) * 4;
            #pragma unroll
            for (int m = 0; m < kMSubtiles; ++m) {
                const uint32_t rr = m * 16 + (tid & 15);
                row_scale[m] = 0.0f;
                if ((m + 1) * 16 <= kMinValidRows || (rr < valid_m_u && m_block_start + rr < M)) {
                    const uint32_t off = lane_offset + m * 64;
                    asm volatile("global_load_dword %0, %1, %2" : "=v"(row_scale[m]) : "v"(off),"s"(sr) : "memory");
                }
            }
        };
#define COMPUTE_K_PAIR_A128_HT(KT, STAGE, B_CUR, B_ODD, B_NXT, PREFETCH_A, PREFETCH_B)                      \
        do {                                                                                                \
            COMPUTE_TILE_A128_HT((KT), (STAGE), B_CUR, B_NXT, PREFETCH_B, false, PREFETCH_A);               \
            __builtin_amdgcn_sched_barrier(0);                                                              \
            if constexpr (!(PREFETCH_B)) {                                                                  \
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");                                            \
            } else {                                                                                        \
                asm volatile("s_waitcnt vmcnt(%0)" :: "n"(kNFragments) : "memory");                         \
            }                                                                                               \
            __builtin_amdgcn_sched_barrier(0);                                                              \
            if constexpr (kOverlapScales && !(PREFETCH_B)) prefetch_scales();                               \
            COMPUTE_TILE_A128_HT((KT) + 1, (STAGE), B_ODD, B_CUR, PREFETCH_B, true, PREFETCH_A);            \
        } while (0)

        // prime_ht_a issued the first two A pairs.
        matrix_cursor += 2 * 128;
        LOAD_B_TILE_HT(0, B_EVEN_AT_HT);
        LOAD_B_TILE_HT(1, B_ODD_AT_HT);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(8)" ::: "memory");
        asm volatile("s_barrier" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (kCrossStage) {
            READ_A_K128_HT(a_lds_read_base_lane, 0, 0);
            READ_A_K128_HT(a_lds_read_base_lane, 1, 1);
            if constexpr (Reads::depth == 4) {
                READ_A_K128_HT(a_lds_read_base_lane, 2, 2);
                READ_A_K128_HT(a_lds_read_base_lane, 3, 3);
            }
        }
        COMPUTE_K_PAIR_A128_HT(0, 0, B_EVEN_AT_HT, B_ODD_AT_HT, B_TRI_AT_HT, true, true);
        #pragma unroll 1
        for (int k_tile = 2; k_tile < 74; k_tile += 6) {
            COMPUTE_K_PAIR_A128_HT(k_tile, 1, B_TRI_AT_HT, B_EVEN_AT_HT, B_ODD_AT_HT, true, true);
            COMPUTE_K_PAIR_A128_HT(k_tile + 2, 2, B_ODD_AT_HT, B_TRI_AT_HT, B_EVEN_AT_HT, true, true);
            COMPUTE_K_PAIR_A128_HT(k_tile + 4, 0, B_EVEN_AT_HT, B_ODD_AT_HT, B_TRI_AT_HT, true, true);
        }
        COMPUTE_K_PAIR_A128_HT(74, 1, B_TRI_AT_HT, B_EVEN_AT_HT, B_ODD_AT_HT, true, true);
        // The previous barrier made both remaining A pairs visible.
        // Let the first four waves start the epilogue while the others finish.
        if (warp_id < 4) asm volatile("s_setprio 1" ::: "memory");
        COMPUTE_K_PAIR_A128_HT(76, 2, B_ODD_AT_HT, B_TRI_AT_HT, B_EVEN_AT_HT, false, true);
        COMPUTE_K_PAIR_A128_HT(78, 0, B_EVEN_AT_HT, B_ODD_AT_HT, B_TRI_AT_HT, false, false);
        asm volatile("s_setprio 0" ::: "memory");
#undef COMPUTE_K_PAIR_A128_HT
#undef COMPUTE_TILE_A128_HT
#undef COMPUTE_M_A128_HT
#undef READ_A_K128_HT
#undef LOAD_A_K128_HT
    } else {
    #define LOAD_A_K128_HT(KT, STAGE)                                                  \
        do {                                                                    \
            if (do_load_a0) {                                                   \
                const auto resource = make_matrix_resource_uniform_ht(          \
                    a_addr_base0 + static_cast<uint64_t>(KT) * BLOCK_K, K);     \
                const uint32_t stage_off = (STAGE) * (2 * kAStageBytes);          \
                const uint32_t soff = (a_lds_base_addr + a_load_m0 * 128 + stage_off) | 0x80000000u;\
                asm volatile("matrix_load_128x16_b8 %0, %1, moffset:0 t lds"    \
                             :: "s"(resource), "s"(soff) : "memory");           \
            }                                                                   \
        } while (0)

    #define READ_A_K128_HT(BASE, ROW_SUBTILE, SLOT)                             \
        do {                                                                    \
            constexpr int offset = (ROW_SUBTILE) * 2048;                        \
            asm volatile("ds_read_b128 %0, %1 offset:%c2"                       \
                         : "=v"(a_regs[(SLOT)].i32x4[0]) : "v"(BASE), "n"(offset) : "memory");\
        } while (0)

    // A for both K64 halves was published by the K128 CTA barrier.
    // Use the dead slots 0 and 1 near the end of the even half to start the
    // odd half's first two LDS reads. The last even wait may leave odd row 0 pending.
    constexpr bool kCarryAReads = kPairA128 &&
        (kFixedScale || (kStageFullRow && kStaticFastMath) ||
         (N == 4096 && K == 6144 && kGS == 384)) &&
        kMSubtiles == 8 && kASlots == 4;

    #define COMPUTE_M_A128_HT(M, B_CUR, B_NXT, PREFETCH, EARLY_ODD)                \
        do {                                                                       \
            if constexpr ((M) < kMSubtiles) {                                      \
                wait_lgkmcnt_raw_ht<((M) + 1 < kMSubtiles || (EARLY_ODD)) ? 1 : 0>();\
                MFMA_M_BLOCK_HT(M, (M) % kASlots, B_CUR);                          \
                if constexpr ((M) + 2 < kMSubtiles) {                              \
                    READ_A_K128_HT(a_pair_lane, (M) + 2, ((M) + 2) % kASlots);     \
                }                                                                  \
                if constexpr ((EARLY_ODD) && (M) >= 6) {                           \
                    READ_A_K128_HT(a_pair_lane + 1024, (M) - 6, (M) - 6);          \
                }                                                                  \
                constexpr int frag = (M) * 4 / kMSubtiles;                         \
                if constexpr ((PREFETCH) && ((M) == 0 ||                           \
                              frag != ((M) - 1) * 4 / kMSubtiles)) {               \
                    LOAD_B_FRAG_HT(frag, B_NXT);                                   \
                }                                                                  \
            }                                                                      \
        } while (0)

    #define COMPUTE_TILE_A128_HT(KT, STAGE, B_CUR, B_NXT, PREFETCH, ODD)           \
        do {                                                                       \
            const int s_k_off = b_cursor((KT) + 2);                                \
            const int a_pair_lane = a_lds_read_base_lane +                         \
                (STAGE) * (2 * kAStageBytes) + ((KT) & 1) * 1024;                  \
            constexpr bool early_odd = kCarryAReads && !(ODD);                     \
            if constexpr (!kCarryAReads || !(ODD)) {                               \
                READ_A_K128_HT(a_pair_lane, 0, 0);                                 \
                READ_A_K128_HT(a_pair_lane, 1, 1);                                 \
            }                                                                      \
            COMPUTE_M_A128_HT(0, B_CUR, B_NXT, PREFETCH, early_odd);               \
            COMPUTE_M_A128_HT(1, B_CUR, B_NXT, PREFETCH, early_odd);               \
            COMPUTE_M_A128_HT(2, B_CUR, B_NXT, PREFETCH, early_odd);               \
            COMPUTE_M_A128_HT(3, B_CUR, B_NXT, PREFETCH, early_odd);               \
            COMPUTE_M_A128_HT(4, B_CUR, B_NXT, PREFETCH, early_odd);               \
            COMPUTE_M_A128_HT(5, B_CUR, B_NXT, PREFETCH, early_odd);               \
            COMPUTE_M_A128_HT(6, B_CUR, B_NXT, PREFETCH, early_odd);               \
            COMPUTE_M_A128_HT(7, B_CUR, B_NXT, PREFETCH, early_odd);               \
        } while (0)

    #define COMPUTE_K_PAIR_A128_HT(KT, STAGE, B_CUR, B_ODD, B_NXT, PREFETCH_A, PREFETCH_B)\
        do {                                                                       \
            /* Retire the current A and even B, keeping the odd B in flight. */    \
            wait_vmcnt_all_barrier_ht<kNFragments>();                              \
            /* The third LDS slot lets us request the A pair two stages ahead. */  \
            if constexpr (PREFETCH_A) LOAD_A_K128_HT((KT) + 4, ((STAGE) + 2) % 3); \
            AOperandHT a_regs[kASlots];                                            \
            COMPUTE_TILE_A128_HT((KT), (STAGE), B_CUR, B_NXT, PREFETCH_B, false);  \
            __builtin_amdgcn_sched_barrier(0);                                     \
            if constexpr (!(PREFETCH_B)) {                                         \
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");                   \
            } else if ((PREFETCH_A) && do_load_a0) {                               \
                asm volatile("s_waitcnt vmcnt(%0)" :: "n"(kNFragments + 1) : "memory");\
            } else {                                                               \
                asm volatile("s_waitcnt vmcnt(%0)" :: "n"(kNFragments) : "memory");\
            }                                                                      \
            __builtin_amdgcn_sched_barrier(0);                                     \
            COMPUTE_TILE_A128_HT((KT) + 1, (STAGE), B_ODD, B_CUR, PREFETCH_B, true);\
        } while (0)

    // =========================================================================
    // Prologue: tiles 0/1 -> stages 0/1 (depth-2 prefetch), B0/B1 -> regs
    // =========================================================================
    if constexpr (kPairA128) {
        LOAD_A_K128_HT(0, 0);
        LOAD_A_K128_HT(2, 1);
        LOAD_B_TILE_HT(0, B_EVEN_AT_HT);
        LOAD_B_TILE_HT(1, B_ODD_AT_HT);
    } else {
        LOAD_A_TILE_PAIR_HT(0, 0);
        LOAD_B_TILE_HT(0, B_EVEN_AT_HT);
        if (k_tiles > 1) {
            LOAD_A_TILE_PAIR_HT(kAStageBytes, BLOCK_K);
            LOAD_B_TILE_HT(1, B_ODD_AT_HT);
        }
    }

    // =========================================================================
    // Main loop & Epilogue
    // =========================================================================
    if constexpr (kPairA128) {
        constexpr int kMainTiles = 6 * ((k_tiles - 4) / 6);
        int k_tile = 0;
        for (; k_tile < kMainTiles; k_tile += 6) {
            COMPUTE_K_PAIR_A128_HT(k_tile, 0, B_EVEN_AT_HT, B_ODD_AT_HT, B_TRI_AT_HT, true, true);
            COMPUTE_K_PAIR_A128_HT(k_tile + 2, 1, B_TRI_AT_HT, B_EVEN_AT_HT, B_ODD_AT_HT, true, true);
            COMPUTE_K_PAIR_A128_HT(k_tile + 4, 2, B_ODD_AT_HT, B_TRI_AT_HT, B_EVEN_AT_HT, true, true);
        }
        constexpr int kTailTiles = k_tiles - kMainTiles;
        static_assert(kTailTiles == 4 || kTailTiles == 6 || kTailTiles == 8);
        COMPUTE_K_PAIR_A128_HT(k_tile, 0, B_EVEN_AT_HT, B_ODD_AT_HT, B_TRI_AT_HT,
                               kTailTiles > 4, true);
        COMPUTE_K_PAIR_A128_HT(k_tile + 2, 1, B_TRI_AT_HT, B_EVEN_AT_HT, B_ODD_AT_HT,
                               kTailTiles > 6, kTailTiles > 4);
        if constexpr (kTailTiles > 4) {
            COMPUTE_K_PAIR_A128_HT(k_tile + 4, 2, B_ODD_AT_HT, B_TRI_AT_HT, B_EVEN_AT_HT,
                                   false, kTailTiles > 6);
        }
        if constexpr (kTailTiles > 6) {
            COMPUTE_K_PAIR_A128_HT(k_tile + 6, 0, B_EVEN_AT_HT, B_ODD_AT_HT, B_TRI_AT_HT,
                                   false, false);
        }
    } else if constexpr (kUse3BufB && k_tiles >= 5) {
        constexpr int kMainTrips = (k_tiles - 2) / 3;
        constexpr int kRem = k_tiles - kMainTrips * 3;  // in {2, 3, 4}
        int k_tile = 0;
        for (int trip = 0; trip < kMainTrips; ++trip, k_tile += 3) {
            stage_sync(1);
            COMPUTE_TILE_HT_3BUF(k_tile, B_EVEN_AT_HT, B_TRI_AT_HT, true, true);

            stage_sync(1);
            COMPUTE_TILE_HT_3BUF(k_tile + 1, B_ODD_AT_HT, B_EVEN_AT_HT, true, true);

            stage_sync(1);
            COMPUTE_TILE_HT_3BUF(k_tile + 2, B_TRI_AT_HT, B_ODD_AT_HT, true, true);
        }
        if constexpr (kRem == 4) {
            stage_sync(1);
            COMPUTE_TILE_HT_3BUF(k_tile, B_EVEN_AT_HT, B_TRI_AT_HT, true, true);
            stage_sync(1);
            COMPUTE_TILE_HT_3BUF(k_tile + 1, B_ODD_AT_HT, B_EVEN_AT_HT, true, true);
            stage_sync(1);
            COMPUTE_TILE_HT_3BUF(k_tile + 2, B_TRI_AT_HT, B_ODD_AT_HT, false, false);
            stage_sync_drain();
            COMPUTE_TILE_HT_3BUF(k_tile + 3, B_EVEN_AT_HT, B_TRI_AT_HT, false, false);
        } else if constexpr (kRem == 3) {
            stage_sync(1);
            COMPUTE_TILE_HT_3BUF(k_tile, B_EVEN_AT_HT, B_TRI_AT_HT, true, true);
            stage_sync(1);
            COMPUTE_TILE_HT_3BUF(k_tile + 1, B_ODD_AT_HT, B_EVEN_AT_HT, false, false);
            stage_sync_drain();
            COMPUTE_TILE_HT_3BUF(k_tile + 2, B_TRI_AT_HT, B_ODD_AT_HT, false, false);
        } else {
            // kRem == 2
            stage_sync(1);
            COMPUTE_TILE_HT_3BUF(k_tile, B_EVEN_AT_HT, B_TRI_AT_HT, false, false);
            stage_sync_drain();
            COMPUTE_TILE_HT_3BUF(k_tile + 1, B_ODD_AT_HT, B_EVEN_AT_HT, false, false);
        }
    } else {
        int k_tile = 0;
        for (; k_tile + 2 < k_tiles; k_tile += 2) {
            stage_sync(1);
            LOAD_A_TILE_PAIR_HT(
                (((k_tile + 2) % kAStages) * kAStageBytes),
                (k_tile + 2) * BLOCK_K);
            COMPUTE_TILE_HT(k_tile, B_EVEN_AT_HT);
            LOAD_B_TILE_HT(k_tile + 2, B_EVEN_AT_HT);

            // Beta barrier: required for 3 stages and measurably better for 4
            // too -- the vmcnt wait forces B(k+1) stragglers and A(k+2) to
            // land (dropping it cost ~0.3ms @16384 in testing).
            stage_sync(1);
            if (k_tile + 3 < k_tiles) {
                LOAD_A_TILE_PAIR_HT(
                    (((k_tile + 3) % kAStages) * kAStageBytes),
                    (k_tile + 3) * BLOCK_K);
            }
            COMPUTE_TILE_HT(k_tile + 1, B_ODD_AT_HT);
            if (k_tile + 3 < k_tiles) {
                LOAD_B_TILE_HT(k_tile + 3, B_ODD_AT_HT);
            }
        }

        // Epilogue: drain the last 1-2 tiles (loads already issued)
        {
            const int remaining_tiles = k_tiles - k_tile;
            if (remaining_tiles >= 1) {
                if (remaining_tiles == 2) {
                    stage_sync(1);  // tile k_tile+1's loads may still be in flight
                } else {
                    stage_sync_drain();
                }
                COMPUTE_TILE_HT(k_tile, B_EVEN_AT_HT);
                ++k_tile;
                if (k_tile < k_tiles) {
                    stage_sync_drain();
                    COMPUTE_TILE_HT(k_tile, B_ODD_AT_HT);
                }
            }
        }
    }
    #undef COMPUTE_K_PAIR_A128_HT
    #undef COMPUTE_TILE_A128_HT
    #undef COMPUTE_M_A128_HT
    #undef READ_A_K128_HT
    #undef LOAD_A_K128_HT
    }
    #undef COMPUTE_M_HT_3BUF
    #undef COMPUTE_TILE_HT_3BUF
    #undef B_TRI_AT_HT

    // Pair the scales once instead of repacking every M16 accumulator.
    if constexpr (kPlanes && !kPlaneSilu) unified_pair32::restore_columns<true>(acc);

    // =========================================================================
    // Fused SwiGLU + group-wise FP8 quant epilogue
    // -------------------------------------------------------------------------
    // Fragment (m_loop, n_frag): row = m_block_start + m_loop*16 + lane_row,
    // raw cols warp_id*kNFragments*16 + n_frag*16 + lane_group*4 + [0..3].
    // Granularity-8 interleave: lane_group<2 -> gate, >=2 -> paired up.
    // SwiGLU out col of raw col c: (c/16)*8 + c%8 -> warp w covers out cols
    // [warp_id*kNFragments*8, warp_id*kNFragments*8 + kNFragments*8).
    // =========================================================================
    constexpr int kOutPerWarp = kNFragments * 8;
    if constexpr (kFixedScale || kStageFullRow) {
        static_assert(!(kFixedScale && kStageFullRow));
        static_assert(kAdjacentGateUp && !kIsInt8 && !kNonUniformFrags &&
                      BLOCK_N == 768 && NUM_WARPS == 12 && kNFragments == 4);
#if defined(__gfx938__) && !defined(DG_MEGA_L1_NOQUANT)
        // Fold the launch quantization unit into the up weight scales, then
        // emit FP8 straight from SwiGLU without a BF16 or row-amax round trip.
        const float inverse_unit = kFixedScale
            ? __frcp_rn(ht_fixed_activation_scale(activation_clamp)) : 1.0f;
        const float up_limit = activation_clamp * inverse_unit;
        const bool fast_math_u = __builtin_amdgcn_readfirstlane(static_cast<int>(fast_math)) != 0;
        asm volatile("" : "+s"(l2_token_out), "+s"(matrixA_scale), "+s"(matrixB_scale));

        if constexpr (kS64HT) {
            uint32_t epi_tid = threadIdx.x - math_warp_offset;
            asm volatile("" : "+v"(epi_tid));
            const int warp_id = broadcast_lane0(epi_tid / kWarpSize);
            const int lane_id = epi_tid % kWarpSize;
            const int lane_row = lane_id & 15;
            const int lane_group = lane_id >> 4;
            const int my_frag_start = warp_id * kNFragments;
            bool row_ok[kMSubtiles];
        #pragma unroll
            for (int m = 0; m < kMSubtiles; ++m) {
                const int local_row = m * kMmacRows + lane_row;
                const int row = m_block_start + local_row;
                row_ok[m] = ((kStageFullRow || kFixedScale) && (m + 1) * kMmacRows <= kMinValidRows) ||
                            (local_row < valid_m_u && row < M);
                if constexpr (!kOverlapScales && kStageFullRow && kStaticFastMath) {
                    row_scale[m] = 0.0f;
                    if (row_ok[m]) {
                        const uint64_t addr = reinterpret_cast<uint64_t>(matrixA_scale + row);
                        asm volatile("global_load_dword %0, %1, off" : "=v"(row_scale[m]) : "v"(addr) : "memory");
                    }
                } else if constexpr (!kOverlapScales) {
                    row_scale[m] = row_ok[m] ? matrixA_scale[row] : 0.0f;
                }
            }

            using FloatPair = vec<float, 2>;
            {
                if constexpr (!kOverlapScales) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int col = gate_scale_column(my_frag_start, lane_group, p);
                        if constexpr (kStaticFastMath) {
                            const uint64_t addr = reinterpret_cast<uint64_t>(matrixB_scale + col);
                            asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(gate_scale[p]) : "v"(addr) : "memory");
                            asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(up_scale[p])
                                         : "v"(matrixB_scale + col + Weight::template up<N>) : "memory");
                        } else {
                            gate_scale[p] = unified_pair32::load_scale4<vec4_f32>(matrixB_scale + col);
                            up_scale[p] = unified_pair32::load_scale4<vec4_f32>(matrixB_scale + col + Weight::template up<N>);
                        }
                    }
                }
                if constexpr (kStaticFastMath) {
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                #pragma unroll
                    for (int m = 0; m < kMSubtiles; ++m)
                        asm volatile("" : "+v"(row_scale[m]));
                    asm volatile("" : "+v"(gate_scale[0]), "+v"(gate_scale[1]),
                                      "+v"(up_scale[0]), "+v"(up_scale[1]));
                }
                if constexpr (kPlaneSilu) {
                    unified_pair32::split_scales(gate_scale[0], gate_scale[1]);
                    unified_pair32::split_scales(up_scale[0], up_scale[1]);
                }
                // Four independent pairs per lane. Issue the gate operations
                // first, then overlap the exponent and reciprocal with the up path.
                constexpr int kPairs = 4;
                const FloatPair neg_log2e{-1.4426950408889634f, -1.4426950408889634f};
                const FloatPair ones{1.0f, 1.0f};
                const uint64_t dst = reinterpret_cast<uint64_t>(l2_token_out) +
                    2ull * (static_cast<uint64_t>(m_idx) * ih + n_block_start / 2 + warp_id * kOutPerWarp);
                auto pair_at = [](const auto& v, int j) __attribute__((always_inline)) {
                    const int i = 2 * (j & 1);
                    return FloatPair{v[i], v[i + 1]};
                };
                auto mul = [](FloatPair a, FloatPair b) __attribute__((always_inline)) {
                    FloatPair result;
                    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(a), "v"(b));
                    return result;
                };
                #pragma unroll
                for (int m = 0; m < kMSubtiles; ++m) {
                    FloatPair gate[kPairs], up[kPairs], x[kPairs];
                    const FloatPair rs{row_scale[m], row_scale[m]};
                    #pragma unroll
                    for (int j = 0; j < kPairs; ++j)
                        gate[j] = mul(pair_at(acc[m][j & ~1], j), rs);
                    #pragma unroll
                    for (int j = 0; j < kPairs; ++j)
                        gate[j] = mul(gate[j], pair_at(gate_scale[j / 2], j));
                    #pragma unroll
                    for (int j = 0; j < kPairs; ++j) {
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            float v;
                            asm volatile("v_min_f32 %0, %1, %2"
                                         : "=v"(v) : "s"(activation_clamp), "v"(gate[j][e]));
                            gate[j][e] = v;
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < kPairs; ++j) {
                        up[j] = mul(pair_at(acc[m][j | 1], j), rs);
                        x[j] = mul(gate[j], neg_log2e);
                    }
                    #pragma unroll
                    for (int j = 0; j < kPairs; ++j) {
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            float v;
                            asm volatile("v_exp_f32 %0, %1" : "=v"(v) : "v"(x[j][e]));
                            x[j][e] = v;
                        }
                        up[j] = mul(up[j], pair_at(up_scale[j / 2], j));
                    }
                    #pragma unroll
                    for (int j = 0; j < kPairs; ++j) {
                        asm volatile("v_pk_add_f32 %0, %0, %1" : "+v"(x[j]) : "v"(ones));
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            float v;
                            asm volatile("v_med3_f32 %0, %1, -%2, %2"
                                         : "=v"(v) : "v"(up[j][e]), "v"(up_limit));
                            up[j][e] = v;
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < kPairs; ++j) {
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            float v;
                            asm volatile("v_rcp_f32 %0, %1" : "=v"(v) : "v"(x[j][e]));
                            x[j][e] = v;
                        }
                        up[j] = mul(up[j], gate[j]);
                    }
                    #pragma unroll
                    for (int j = 0; j < kPairs; ++j)
                        up[j] = mul(up[j], x[j]);
                    vec4_u32 packed;
                    #pragma unroll
                    for (int j = 0; j < kPairs; ++j) {
                        uint32_t bf16;
                        if constexpr (kPlaneSilu) {
                            asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(bf16)
                                         : "v"(up[j / 2][j % 2]), "v"(up[j / 2 + 2][j % 2]));
                        } else {
                            asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2"
                                         : "=v"(bf16) : "v"(up[j][0]), "v"(up[j][1]));
                        }
                        packed[j] = bf16;
                    }
                    if (row_ok[m]) {
                        const uint32_t off = (m * kMmacRows + lane_row) * (2 * ih) + lane_group * 16u;
                        asm volatile("global_store_dwordx4 %0, %1, %2"
                                     :: "v"(off), "v"(packed), "s"(dst) : "memory");
                    }
                }
            }
        } else {
        bool row_ok[kMSubtiles];
        float row_scale[kMSubtiles];
        #pragma unroll
        for (int m = 0; m < kMSubtiles; ++m) {
            const int local_row = m * kMmacRows + lane_row;
            const int row = m_block_start + local_row;
            row_ok[m] = ((kStageFullRow || kFixedScale) && (m + 1) * kMmacRows <= kMinValidRows) ||
                        (local_row < valid_m_u && row < M);
            row_scale[m] = row_ok[m] ? matrixA_scale[row] : 0.0f;
        }

        using FloatPair = vec<float, 2>;
        auto compute_silu = [&](int m, int p, const float (&gate_scale)[4],
                                const float (&up_scale)[4], float (&silu)[4]) __attribute__((always_inline)) {
            const FloatPair rs{row_scale[m], row_scale[m]};
            float g[4], u[4];
            #pragma unroll
            for (int i = 0; i < kMmacVgprs; i += 2) {
                FloatPair gate{acc[m][2 * p][i], acc[m][2 * p][i + 1]};
                FloatPair up{acc[m][2 * p + 1][i], acc[m][2 * p + 1][i + 1]};
                const FloatPair gs_pair{gate_scale[i], gate_scale[i + 1]};
                const FloatPair us_pair{up_scale[i], up_scale[i + 1]};
                asm("v_pk_mul_f32 %0, %0, %2\n\t"
                    "v_pk_mul_f32 %1, %1, %2\n\t"
                    "v_pk_mul_f32 %0, %0, %3\n\t"
                    "v_pk_mul_f32 %1, %1, %4"
                    : "+&v"(gate), "+&v"(up) : "v"(rs), "v"(gs_pair), "v"(us_pair));
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    g[i + j] = fminf(gate[j], activation_clamp);
                    u[i + j] = fminf(fmaxf(up[j], -up_limit), up_limit);
                }
            }
            if (kStaticFastMath || __builtin_expect(fast_math_u, 1)) {
                asm volatile("");
                #pragma unroll
                for (int i = 0; i < kMmacVgprs; ++i)
                    silu[i] = (g[i] * __frcp_rn(1.0f + __expf(-g[i]))) * u[i];
            } else {
                asm volatile("");
                #pragma unroll
                for (int i = 0; i < kMmacVgprs; ++i)
                    silu[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
            }
        };
        if constexpr (kStageFullRow && kStaticFastMath) {
            float gate_scale[2][4], up_scale[2][4];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = gate_scale_column(my_frag_start, lane_group, p);
                const float4 gs = unified_pair32::load_scale4<float4>(matrixB_scale + col);
                const float4 us = unified_pair32::load_scale4<float4>(matrixB_scale + col + Weight::template up<N>);
                gate_scale[p][0] = gs.x;
                gate_scale[p][1] = gs.y;
                gate_scale[p][2] = gs.z;
                gate_scale[p][3] = gs.w;
                up_scale[p][0] = us.x;
                up_scale[p][1] = us.y;
                up_scale[p][2] = us.z;
                up_scale[p][3] = us.w;
            }
            #pragma unroll
            for (int m = 0; m < kMSubtiles; ++m) {
                if (m * kMmacRows >= kMinValidRows && m * kMmacRows >= valid_m_u)
                    break;
                if (row_ok[m]) {
                    vec4_u32 packed;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        float silu[4];
                        compute_silu(m, p, gate_scale[p], up_scale[p], silu);
                        const uint64_t group = pack_bf16x4_ht(silu[0], silu[1], silu[2], silu[3]);
                        packed[2 * p] = static_cast<uint32_t>(group);
                        packed[2 * p + 1] = static_cast<uint32_t>(group >> 32);
                    }
                    // Stage both fragments together per lane. The row quantizer
                    // restores the original column order before publishing FP8.
                    const int row = m_idx + m * kMmacRows + lane_row;
                    const uint64_t address = reinterpret_cast<uint64_t>(l2_token_out) +
                        2ull * (static_cast<uint64_t>(row) * ih + n_block_start / 2 +
                                warp_id * kOutPerWarp + lane_group * 8);
                    asm volatile("global_store_dwordx4 %0, %1, off"
                                 :: "v"(address), "v"(packed));
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < kNFragments / 2; ++p) {
                const int col = gate_scale_column(my_frag_start, lane_group, p);
                const float4 gs = unified_pair32::load_scale4<float4>(matrixB_scale + col);
                const float4 us = unified_pair32::load_scale4<float4>(matrixB_scale + col + Weight::template up<N>);
                const float gate_scale[4] = {gs.x, gs.y, gs.z, gs.w};
                const float up_scale[4] = {us.x * inverse_unit, us.y * inverse_unit,
                                           us.z * inverse_unit, us.w * inverse_unit};

                #pragma unroll
                for (int m = 0; m < kMSubtiles; ++m) {
                    if (m * kMmacRows >= kMinValidRows && m * kMmacRows >= valid_m_u)
                        break;
                    float silu[4];
                    compute_silu(m, p, gate_scale, up_scale, silu);
                    if constexpr (kStageFullRow) {
                        if (row_ok[m]) {
                            const int row = m_idx + m * kMmacRows + lane_row;
                            const uint64_t address = reinterpret_cast<uint64_t>(l2_token_out) +
                                2ull * (static_cast<uint64_t>(row) * ih + n_block_start / 2 +
                                        warp_id * kOutPerWarp + (kPlanes ? p * 4 + lane_group * 8 : p * 16 + lane_group * 4));
                            const uint64_t packed = pack_bf16x4_ht(silu[0], silu[1], silu[2], silu[3]);
                            asm volatile("global_store_dwordx2 %0, %1, off"
                                         :: "v"(address), "v"(packed));
                        }
                    } else {
                        const uint32_t lo = __builtin_hcu_cvt_pk_fp8_f32(
                            quant_clamp<false>(silu[0], 448.0f), quant_clamp<false>(silu[1], 448.0f), 0u, false);
                        const uint32_t bytes = __builtin_hcu_cvt_pk_fp8_f32(
                            quant_clamp<false>(silu[2], 448.0f), quant_clamp<false>(silu[3], 448.0f), lo, true);
                        if (row_ok[m]) {
                            const int row = m_idx + m * kMmacRows + lane_row;
                            const uint64_t address = reinterpret_cast<uint64_t>(l2_token_out) +
                                static_cast<uint64_t>(row) * ih + n_block_start / 2 + warp_id * kOutPerWarp + p * 16;
                            if constexpr (kPlanes) {
                                const uint64_t dst = address - p * 16 + p * 4 + lane_group * 8;
                                asm volatile("global_store_dword %0, %1, off" :: "v"(dst), "v"(bytes));
                                continue;
                            }
                            vec4_u32 packed;
                            packed[0] = bytes;
                            packed[1] = __shfl(bytes, lane_id + 16);
                            packed[2] = __shfl(bytes, lane_id + 32);
                            packed[3] = __shfl(bytes, lane_id + 48);
                            if (lane_id < 16)
                                asm volatile("global_store_dwordx4 %0, %1, off" :: "v"(address), "v"(packed));
                        }
                    }
                }
            }
        }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
        return;
    }
    static_assert(kNonUniformFrags || (kGS % kOutPerWarp == 0),
                  "quant group must cover a whole number of warps");
    // A non-uniform tile emits exactly one group over all NUM_WARPS warps, so
    // heavy and light warps take part in the same amax reduction.
    static_assert(!kNonUniformFrags || (kGS == kTotalFrags * 8),
                  "non-uniform split requires the tile to emit exactly one group");
    constexpr int kWarpsPerGroup =
        kNonUniformFrags ? static_cast<int>(NUM_WARPS) : (kGS / kOutPerWarp);
    static_assert(kWarpsPerGroup <= static_cast<int>(NUM_WARPS),
                  "one quant group must not span more warps than the tile has");
    const int out_base = kAbsNColBaseArg
        ? (n_col_base / 2) : (tile_n * (BLOCK_N / 2));
    const int group_warp_base = (warp_id / kWarpsPerGroup) * kWarpsPerGroup;
    // One group per kWarpsPerGroup warps: when kGS == BLOCK_N/2 that is every
    // warp and group_idx == tile_n; a smaller kGS makes the tile emit several
    // groups (hy4 L1 12-wave: 768-wide tile -> 3 groups of 128).
    // The single-group form keeps the exact pre-L1W12 expression so the
    // production epilogue generates identical code (no extra
    // warp_id/kWarpsPerGroup divide, which the compiler cannot fold because it
    // does not know warp_id < NUM_WARPS).
    int group_idx;
    if constexpr (kWarpsPerGroup == static_cast<int>(NUM_WARPS)) {
        group_idx = out_base / kGroupStride;
    } else {
        group_idx = out_base / kGS + warp_id / kWarpsPerGroup;
    }

    // Out-col base of this lane within its warp: lg0->0, lg1->4, lg2/3 mirror
    // lg0/lg1 (they recompute the same SwiGLU values for the other half).

    // Phase 1: dequant + SwiGLU, keep BF16-packed silu values in registers
    // (silu_pk, kMSubtiles*kNFragments u64 = 64 regs for BN512) instead of a
    // GMEM roundtrip 鈥?same scheme as the LL fused epilogue.  acc dies
    // progressively as each (m,n) fragment is consumed; the packed values
    // carry the same bf16 precision the GMEM staging used.  N-fragments are
    // processed in two halves so acc[m][first-half] dies early.
    constexpr bool kHalfWavePair = !kNonUniformFrags && ((kNFragMax % 2) == 0);
    static_assert(!kAdjacentGateUp || (!kIsInt8 && kHalfWavePair));
    constexpr int kSiluSlots = kHalfWavePair ? (kNFragMax / 2) : kNFragMax;
    constexpr int kFragHalf = (kNFragMax + 1) / 2;
    // Row-round count of the fused epilogue.  With half-wave pairing (kSiluSlots
    // halves silu_pk), W12-P/BN512 fit in 1 round (16 VGPR for silu_pk[8][2])
    // and W16 fits in 2 rounds (16 VGPR for silu_pk[4][2]), saving 1-2 barriers
    // per L1 tile.
    constexpr int kEpilogueMRounds = (kMSubtiles <= 4) ? 1
        : (kHalfWavePair
              ? ((kRegOptArg && (kRegOptMask & 2)) ? 2 : 1)
              : ((kRegOptArg && (kRegOptMask & 2)) ? 4 : 2));
    constexpr int kMHalf = (kMSubtiles > 4) ? (kMSubtiles / kEpilogueMRounds) : kMSubtiles;
    // Opaque fence: derived per-row address tables ((m_idx+row)*ih,
    // row*K, (m_idx+row)*sf) must rematerialize inside the epilogue
    // instead of living across the whole K loop as early-hoisted
    // temporaries.  '+s' keeps the pointers in SGPRs (they are uniform)
    // while making them opaque so SCEV cannot pre-form the row table.
    asm volatile("" : "+s"(l2_token_out), "+s"(l2_sf), "+s"(matrixA_scale),
                      "+s"(matrixB_scale));
    // Compact-row dispatch guarantees a fully populated prefix.
    static_assert(kMinValidRows >= 0 && kMinValidRows <= BLOCK_M);
    const auto empty_subtile = [&](int m_loop) {
        const int first_row = m_loop * kMmacRows;
        return m_loop >= kMSubtiles ||
               (first_row >= kMinValidRows && first_row >= valid_m_u);
    };
    #pragma unroll
    for (int mh = 0; mh < (kMSubtiles + kMHalf - 1) / kMHalf; ++mh) {
    // Phase 1: dequant + SwiGLU -> packed BF16 silu values in regs.
    float part[kMHalf];
    uint64_t silu_pk[kMHalf][kSiluSlots];
    #pragma unroll
    for (int m_loc = 0; m_loc < kMHalf; ++m_loc) part[m_loc] = 0.0f;
    // R-A: row_scale / row_ok only depend on the row, not on `half` (that loop
    // always runs twice when kNFragMax == 4), so evaluate them once per mh round
    // instead of re-reading matrixA_scale[] once per half.  The predicates are
    // also reused by the amax and quantize loops below (phase-2 rider).
    float row_scale_cache[kMHalf];
    bool row_ok_cache[kMHalf];
    #pragma unroll
    for (int m_loc = 0; m_loc < kMHalf; ++m_loc) {
        const int m_loop = mh * kMHalf + m_loc;
        if (empty_subtile(m_loop)) {
            row_scale_cache[m_loc] = 0.0f;
            row_ok_cache[m_loc] = false;
            continue;
        }
        const int row_local = m_loop * kMmacRows + lane_row;
        const int row = m_block_start + row_local;
        const bool row_ok = (m_loop + 1) * kMmacRows <= kMinValidRows ||
                            ((row_local < valid_m) && (row < M));
        row_ok_cache[m_loc] = row_ok;
        row_scale_cache[m_loc] = row_ok ? matrixA_scale[row] : 0.0f;
    }
    if constexpr (kHalfWavePair) {
        const bool fast_math_u = __builtin_amdgcn_readfirstlane(
            static_cast<int>(fast_math)) != 0;
        #pragma unroll
        for (int p = 0; p < kSiluSlots; ++p) {
            const int col_base0 = gate_scale_column(my_frag_start, lane_group, p);
            const int col_base1 = col_base0 + Weight::template up<N>;
            const float4 cs0 = unified_pair32::load_scale4<float4>(matrixB_scale + col_base0);
            const float4 cs1 = unified_pair32::load_scale4<float4>(matrixB_scale + col_base1);
            const float c0[4] = {cs0.x, cs0.y, cs0.z, cs0.w};
            const float c1[4] = {cs1.x, cs1.y, cs1.z, cs1.w};
            #pragma unroll
            for (int m_loc = 0; m_loc < kMHalf; ++m_loc) {
                const int m_loop = mh * kMHalf + m_loc;
                if (empty_subtile(m_loop)) break;
                const float row_scale = row_scale_cache[m_loc];
                float g4[kMmacVgprs], u4[kMmacVgprs];
                if constexpr (!kIsInt8 && BLOCK_N == 768 && NUM_WARPS == 12) {
                    using FloatPair = vec<float, 2>;
                    const FloatPair row_pair{row_scale, row_scale};
                    #pragma unroll
                    for (int i = 0; i < kMmacVgprs; i += 2) {
                        FloatPair v0{acc[m_loop][2 * p][i], acc[m_loop][2 * p][i + 1]};
                        FloatPair v1{acc[m_loop][2 * p + 1][i], acc[m_loop][2 * p + 1][i + 1]};
                        const FloatPair c0_pair{c0[i], c0[i + 1]};
                        const FloatPair c1_pair{c1[i], c1[i + 1]};
                        asm("v_pk_mul_f32 %0, %0, %2\n\t"
                            "v_pk_mul_f32 %1, %1, %2\n\t"
                            "v_pk_mul_f32 %0, %0, %3\n\t"
                            "v_pk_mul_f32 %1, %1, %4"
                            : "+&v"(v0), "+&v"(v1)
                            : "v"(row_pair), "v"(c0_pair), "v"(c1_pair));
                        #pragma unroll
                        for (int lane_col = 0; lane_col < 2; ++lane_col) {
                            float g = v0[lane_col];
                            float u = v1[lane_col];
                            if constexpr (!kAdjacentGateUp) {
                                const float send = lane_group < 2 ? u : g;
                                const float receive = __shfl_xor(send, 32);
                                g = lane_group < 2 ? g : receive;
                                u = lane_group < 2 ? receive : u;
                            }
                            g4[i + lane_col] = fminf(g, activation_clamp);
                            u4[i + lane_col] = fminf(fmaxf(u, -activation_clamp), activation_clamp);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < kMmacVgprs; ++i) {
                        const float v0 = MmaT::to_float(acc[m_loop][2 * p][i]) * row_scale * c0[i];
                        const float v1 = MmaT::to_float(acc[m_loop][2 * p + 1][i]) * row_scale * c1[i];
                        float g = v0;
                        float u = v1;
                        if constexpr (!kAdjacentGateUp) {
                            const float send = lane_group < 2 ? u : g;
                            const float receive = __shfl_xor(send, 32);
                            g = lane_group < 2 ? g : receive;
                            u = lane_group < 2 ? receive : u;
                        }
                        g4[i] = fminf(g, activation_clamp);
                        u4[i] = fminf(fmaxf(u, -activation_clamp), activation_clamp);
                    }
                }
                // Keep fast_math branch per-row (only 4 floats live across the
                // diamond, preventing acc/silu_pk register spills) and block
                // SimplifyCFG from speculatively executing expf() on the hot path.
                float s4[kMmacVgprs];
                if (__builtin_expect(fast_math_u, 1)) {
                    asm volatile("");
                    #pragma unroll
                    for (int i = 0; i < kMmacVgprs; ++i) {
                        const float denom = 1.0f + __expf(-g4[i]);
                        s4[i] = (g4[i] * __frcp_rn(denom)) * u4[i];
                    }
                } else {
                    asm volatile("");
                    #pragma unroll
                    for (int i = 0; i < kMmacVgprs; ++i) {
                        const float denom = 1.0f + expf(-g4[i]);
                        s4[i] = (g4[i] / denom) * u4[i];
                    }
                }
                #pragma unroll
                for (int i = 0; i < kMmacVgprs; ++i) {
                    part[m_loc] = fmaxf(part[m_loc], fabsf(s4[i]));
                }
                silu_pk[m_loc][p] = pack_bf16x4_ht(s4[0], s4[1], s4[2], s4[3]);
            }
        }
    } else {
        #pragma unroll
        for (int half = 0; half * kFragHalf < kNFragMax; ++half) {
            #pragma unroll
            for (int m_loc = 0; m_loc < kMHalf; ++m_loc) {
                const int m_loop = mh * kMHalf + m_loc;
                if (empty_subtile(m_loop)) break;
                const float row_scale = row_scale_cache[m_loc];
                #pragma unroll
                for (int n_frag = half * kFragHalf;
                     n_frag < min((half + 1) * kFragHalf, kNFragMax); ++n_frag) {
                    if (kNonUniformFrags && n_frag >= my_frags) break;
                    const int col_base = n_block_start +
                        my_frag_start * kMmacCols +
                        n_frag * kMmacCols + lane_group * kMmacVgprs;
                    uint64_t sv;
                    #pragma unroll
                    for (int i = 0; i < kMmacVgprs; ++i) {
                        const float v = MmaT::to_float(acc[m_loop][n_frag][i])
                            * row_scale * matrixB_scale[col_base + i];
                        const float partner = __shfl_xor(v, 32);
                        // lg<2: v=gate, partner=up; lg>=2: v=up, partner=gate.
                        const float g = (lane_group < 2) ? v : partner;
                        const float u = (lane_group < 2) ? partner : v;
                        const float s = swiglu_nv(g, u, activation_clamp, fast_math);
                        part[m_loc] = fmaxf(part[m_loc], fabsf(s));
                        reinterpret_cast<hip_bfloat16*>(&sv)[i] = hip_bfloat16(s);
                    }
                    silu_pk[m_loc][n_frag] = sv;
                }
            }
        }
    }
    #pragma unroll
    for (int m_loc = 0; m_loc < kMHalf; ++m_loc) {
        const int m_loop = mh * kMHalf + m_loc;
        if (empty_subtile(m_loop)) break;
        const int row_local = m_loop * kMmacRows + lane_row;
        const bool row_ok = row_ok_cache[m_loc];
        float p = row_ok ? part[m_loc] : 0.0f;
        // Both partner lanes produce identical silu values; row amax over the
        // warp's fragment cols needs only the {r, r+16, r+32, r+48} quad.
        p = fmaxf(p, __shfl_xor(p, 16));
        p = fmaxf(p, __shfl_xor(p, 32));
        if (lane_id < 16) {
            // Transposed [row][warp] layout: the cross-warp reduction
            // below then reads a contiguous float run (vectorizable)
            // instead of a strided gather over warp-major slots.
            smem_amax[row_local * NUM_WARPS + warp_id] = p;
        }
    }

    // Row-amax cross-warp reduction.  lgkmcnt(0) drains the smem_amax
    // ds_writes; the silu values themselves stay in registers.  With the
    // all-wave s_barrier non-math warps mirror this call; with the subset
    // barrier only the math warps participate.
    if constexpr (kAllWaveBarrier) {
        wait_lgkmcnt0_all_barrier_ht();
    } else {
        wait_lgkmcnt0_subset_barrier_ht(p_bar_count, p_bar_sense, NUM_WARPS);
    }

    // Phase 2: quantize the register-resident silu values, pack, repack to
    // 16B stores.  Accumulators are dead here -- only silu_pk, scales and
    // addresses stay live.
#ifndef DG_MEGA_L1_NOQUANT
    constexpr float qmax = kIsInt8 ? 127.0f : 448.0f;
    constexpr bool kSharedRowQuant =
        kPairA128 && kEpilogueMRounds == 1 && kWarpsPerGroup == 12;
    auto* const row_inv_scale = reinterpret_cast<float*>(a_lds);
    if constexpr (kSharedRowQuant) {
        static_assert(kAllWaveBarrier && NUM_WARPS == 12);
        // The last A LDS reads retired at the publication barrier. Reuse that
        // space for one reciprocal scale per row and emit the scale here.
        const uint32_t row_count = (static_cast<uint32_t>(valid_m_u) + 15) & ~15u;
        if (math_tid < row_count) {
            const int row = static_cast<int>(math_tid);
            float row_amax = 0.0f;
            #pragma unroll
            for (int w = 0; w < 12; w += 4) {
                const float4 a4 = *reinterpret_cast<const float4*>(
                    &smem_amax[row * NUM_WARPS + w]);
                row_amax = fmaxf(row_amax,
                    fmaxf(fmaxf(a4.x, a4.y), fmaxf(a4.z, a4.w)));
            }
            if (row < valid_m && m_block_start + row < M) {
                const float clamped_amax = fmaxf(row_amax, 1.0e-4f);
                row_inv_scale[row] = qmax * __frcp_rn(clamped_amax);
                const float scale = clamped_amax * (1.0f / qmax);
                const uint64_t sf_addr = reinterpret_cast<uint64_t>(
                    &l2_sf[static_cast<int64_t>(m_idx + row) * sf_stride + group_idx]);
                asm volatile("global_store_dword %0, %1, off\n\t"
                             : : "v"(sf_addr), "v"(scale));
            } else {
                row_inv_scale[row] = 0.0f;
            }
        }
        wait_lgkmcnt0_all_barrier_ht();
    }

    #pragma unroll
    for (int m_loc = 0; m_loc < kMHalf; ++m_loc) {
        const int m_loop = mh * kMHalf + m_loc;
        if (empty_subtile(m_loop)) break;
        const int row_local = m_loop * kMmacRows + lane_row;
        const bool row_ok = row_ok_cache[m_loc];
        float scale = 0.0f;
        float inv_scale;
        if constexpr (kSharedRowQuant) {
            inv_scale = row_inv_scale[row_local];
        } else {
            float row_amax = 0.0f;
            static_assert(kWarpsPerGroup % 4 == 0,
                          "row-amax vectorized read needs groups of 4 warps");
            #pragma unroll
            for (int w = 0; w < kWarpsPerGroup; w += 4) {
                const float4 a4 = *reinterpret_cast<const float4*>(
                    &smem_amax[row_local * NUM_WARPS + group_warp_base + w]);
                row_amax = fmaxf(row_amax,
                    fmaxf(fmaxf(a4.x, a4.y), fmaxf(a4.z, a4.w)));
            }
            constexpr float kInvQmax = kIsInt8 ? (1.0f / 127.0f) : (1.0f / 448.0f);
            const float clamped_amax = fmaxf(row_amax, kIsInt8 ? 1.0e-6f : 1.0e-4f);
            scale = clamped_amax * kInvQmax;
            inv_scale = qmax * __frcp_rn(clamped_amax);
        }
        // Prevent -ffast-math from reassociating (s * (qmax * rcp)) into
        // separate (s * qmax) * rcp multiplies per element inside the loop.
        asm volatile("" : "+v"(inv_scale));

        uint32_t packed[kSiluSlots];
        #pragma unroll
        for (int s_idx = 0; s_idx < kSiluSlots; ++s_idx) {
            if (!kHalfWavePair && kNonUniformFrags && s_idx >= my_frags) break;
            const hip_bfloat16* svb =
                reinterpret_cast<const hip_bfloat16*>(&silu_pk[m_loc][s_idx]);
            float q[kMmacVgprs];
            #pragma unroll
            for (int i = 0; i < kMmacVgprs; ++i) {
                const float s = static_cast<float>(svb[i]);
                q[i] = quant_clamp<kIsInt8>(s * inv_scale, qmax);
            }
            uint32_t p = 0;
            if constexpr (kIsInt8) {
                #pragma unroll
                for (int i = 0; i < kMmacVgprs; ++i) {
                    p |= (static_cast<uint32_t>(static_cast<uint8_t>(
                              static_cast<int8_t>(__float2int_rn(q[i]))))
                          << (i * 8));
                }
            } else {
#if defined(__gfx938__)
                p = __builtin_hcu_cvt_pk_fp8_f32(q[0], q[1], p, false);
                p = __builtin_hcu_cvt_pk_fp8_f32(q[2], q[3], p, true);
#else
                #pragma unroll
                for (int i = 0; i < kMmacVgprs; i += 2) {
                    float2 f2{q[i], q[i + 1]};
                    auto fp8x2 = __hip_cvt_float2_to_fp8x2(
                        f2, __HIP_SATFINITE, __HIP_E4M3);
                    p |= (static_cast<uint32_t>(
                              *reinterpret_cast<uint16_t*>(&fp8x2)) << (i * 8));
                }
#endif
            }
            packed[s_idx] = p;
        }

        // Repack: the warp's out cols are spread over lanes r/r+16 (frag
        // pairs).  A two-fragment warp gathers one 16B chunk, the light warps
        // of a non-uniform split own 8 columns and emit one 8B store.  All
        // indices stay compile-time so packed[] never spills to local memory.
        // Use explicit global_store_dwordx4/dword so the opaque pointer fence
        // above does not degrade writes into flat_store + lgkmcnt(0) stalls.
        if (row_ok) {
            if constexpr (kPlanes) {
                const uint64_t address = reinterpret_cast<uint64_t>(l2_token_out) +
                    static_cast<uint64_t>(m_idx + row_local) * ih +
                    out_base + warp_id * kOutPerWarp + lane_group * 8;
                const uint64_t values = packed[0] | (static_cast<uint64_t>(packed[1]) << 32);
                asm volatile("global_store_dwordx2 %0, %1, off" :: "v"(address), "v"(values));
            } else if constexpr (kHalfWavePair) {
                const uint64_t row_out_addr =
                    reinterpret_cast<uint64_t>(l2_token_out) +
                    static_cast<uint64_t>(static_cast<int64_t>(m_idx + row_local) * ih +
                                          out_base + warp_id * kOutPerWarp);
                #pragma unroll
                for (int chunk = 0; chunk < kOutPerWarp / 16; ++chunk) {
                    vec4_u32 v4;
                    v4[0] = packed[chunk];
                    v4[1] = static_cast<uint32_t>(__shfl(packed[chunk], lane_id + 16));
                    v4[2] = static_cast<uint32_t>(__shfl(packed[chunk], lane_id + 32));
                    v4[3] = static_cast<uint32_t>(__shfl(packed[chunk], lane_id + 48));
                    if (lane_id < 16) {
                        const uint64_t dst_addr = row_out_addr + static_cast<uint64_t>(chunk * 16);
                        asm volatile("global_store_dwordx4 %0, %1, off\n\t"
                                     : : "v"(dst_addr), "v"(v4));
                    }
                }
            } else if constexpr (kNonUniformFrags) {
                const uint64_t row_out_addr =
                    reinterpret_cast<uint64_t>(l2_token_out) +
                    static_cast<uint64_t>(static_cast<int64_t>(m_idx + row_local) * ih +
                                          out_base + my_out_base);
                #pragma unroll
                for (int pair = 0; pair < kNFragMax / 2; ++pair) {
                    if (pair * 2 + 1 < my_frags) {
                        vec4_u32 v4;
                        v4[0] = packed[pair * 2 + 0];
                        v4[1] = static_cast<uint32_t>(__shfl(packed[pair * 2 + 0], lane_id + 16));
                        v4[2] = packed[pair * 2 + 1];
                        v4[3] = static_cast<uint32_t>(__shfl(packed[pair * 2 + 1], lane_id + 16));
                        if (lane_id < 16) {
                            const uint64_t dst_addr = row_out_addr + static_cast<uint64_t>(pair * 16);
                            asm volatile("global_store_dwordx4 %0, %1, off\n\t"
                                         : : "v"(dst_addr), "v"(v4));
                        }
                    }
                }
                #pragma unroll
                for (int f = 0; f < kNFragMax; ++f) {
                    if ((my_frags & 1) && f == my_frags - 1) {
                        const uint32_t lo = packed[f];
                        const uint32_t hi = static_cast<uint32_t>(__shfl(packed[f], lane_id + 16));
                        const uint64_t v2 = (static_cast<uint64_t>(hi) << 32) | lo;
                        if (lane_id < 16) {
                            const uint64_t dst_addr = row_out_addr + static_cast<uint64_t>(f * 8);
                            asm volatile("global_store_dwordx2 %0, %1, off\n\t"
                                         : : "v"(dst_addr), "v"(v2));
                        }
                    }
                }
            } else {
                const uint64_t row_out_addr =
                    reinterpret_cast<uint64_t>(l2_token_out) +
                    static_cast<uint64_t>(static_cast<int64_t>(m_idx + row_local) * ih +
                                          out_base + warp_id * kOutPerWarp);
                #pragma unroll
                for (int chunk = 0; chunk < kOutPerWarp / 16; ++chunk) {
                    vec4_u32 v4;
                    v4[0] = packed[chunk * 2 + 0];
                    v4[1] = static_cast<uint32_t>(__shfl(packed[chunk * 2 + 0], lane_id + 16));
                    v4[2] = packed[chunk * 2 + 1];
                    v4[3] = static_cast<uint32_t>(__shfl(packed[chunk * 2 + 1], lane_id + 16));
                    if (lane_id < 16) {
                        const uint64_t dst_addr = row_out_addr + static_cast<uint64_t>(chunk * 16);
                        asm volatile("global_store_dwordx4 %0, %1, off\n\t"
                                     : : "v"(dst_addr), "v"(v4));
                    }
                }
            }
        }
        // One lane per row per group writes the scale (all lanes of the
        // group share row_amax; guard to the first warp of the group).
        if (!kSharedRowQuant && lane_id < 16 && row_ok &&
            warp_id % kWarpsPerGroup == 0) {
            const uint64_t sf_addr = reinterpret_cast<uint64_t>(
                &l2_sf[static_cast<int64_t>(m_idx + row_local) * sf_stride + group_idx]);
            asm volatile("global_store_dword %0, %1, off\n\t"
                         : : "v"(sf_addr), "v"(scale));
        }
    }
#else
    (void)silu_pk; (void)group_warp_base; (void)kWarpsPerGroup;
#endif
    }  // mh round
    // Drain all global_store writes before caller signals L2 arrival.
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");

    #undef B_EVEN_AT_HT
    #undef B_ODD_AT_HT
    #undef LOAD_A_TILE_PAIR_HT
    #undef LOAD_B_FRAG_HT
    #undef LOAD_B_TILE_HT
    #undef MFMA_M_BLOCK_HT
    #undef COMPUTE_M_HT
    #undef COMPUTE_TILE_HT_LEGACY
    #undef COMPUTE_TILE_HT
}

// ===========================================================================
// HT group-wise dequant GEMM for L2
// (FP8 only).  A-scale is [M, ceil(K/GROUP_SIZE)] per-token-per-group instead of
// per-token.  acc accumulates raw FP8 partials; at each GROUP_SIZE boundary
// the accumulator is rescaled in place by rg = s_{g-1}/s_g (telescoping to
// sum s_j*P_j), and the epilogue multiplies by s_last.
//
// Scale handling: the caller pre-fills a per-tile [BLOCK_M, K_OUT_ITERS]
// table in SMEM before the GEMM runs, storing boundary ratios
// r_g = s_{g-1}/s_g (slot 0 holds s_last for the epilogue).  The main loop
// holds no persistent scale registers 鈥?at each group-start iter a single
// LDS read per row supplies r_g, and the rescale multiply is interleaved
// into the MMA pipeline.  This avoids the register-ring pressure (32+ live
// VGPRs), per-boundary GMEM loads, and per-boundary frcp chains.
// ===========================================================================

template <int32_t N, int K, int32_t GROUP_SIZE,
          int BLOCK_M = 128, int BLOCK_N = 256, int BLOCK_K = 64,
          int NUM_WARPS = 8, bool kIsInt8 = false,
          bool kAllWaveBarrier = false, int kAStagesArg = 3,
          bool kRegOptArg = false, bool kDirectScatter = false,
          int kALdsCapacityBytes = kAStagesArg * BLOCK_M * BLOCK_K,
          bool kInt8Combine = false, bool kPackedScale = false, bool kPairA128 = false,
          bool kFixedScale = false, bool kFullRowMode = false,
          bool kFp8Return = false, bool kBand64 = false, int kInterleavedReturnTileN = 0,
          bool kExternalAProducer = false, bool kS64HT = false,
          class Weight = UnifiedWeight<UnifiedPack::W6>>
__device__ void gemm_ht_tile_bm128_bk64_groupwise(
    const char* __restrict__ matrixA,
    Weight matrixB,
    int expert_b_base,
    const float* __restrict__ matrixA_scale,
    const float* __restrict__ matrixB_scale,
    const int32_t tile_m,
    const int32_t tile_n,
    const int32_t valid_m,
    hip_bfloat16* __restrict__ MatrixC,
    const int32_t M,
    const uint32_t math_warp_offset,
    const int32_t C_stride,
    const float* __restrict__ smem_scale,
    char* a_lds,
    volatile uint32_t* p_bar_count,
    volatile uint32_t* p_bar_sense,
    const int32_t n_block_base = -1,
    uint8_t* const* smem_dst_row_ptr = nullptr,
    uint32_t smem_dst_row_ptr_lds = 0, float* return_scale_lds = nullptr,
    HTCombineReturn combine_return = HTCombineReturn::Bf16,
    float fixed_ht_activation_unit = 0.0f, uint32_t* next_cursor = nullptr, uint32_t* next_slot = nullptr)
{
    constexpr int kMmacRows = 16;
    constexpr int kMmacCols = 16;
    constexpr int kMmacVgprs = 4;
    static_assert(!kPackedScale || !kIsInt8);
    static_assert(!kFp8Return || ((kFullRowMode || kFixedScale) &&
                  kDirectScatter && kInt8Combine && !kIsInt8));
    constexpr bool kScalePrefetch = (kFullRowMode || kFixedScale) && kPairA128;
    static_assert(!kFixedScale || (!kIsInt8 && kDirectScatter && kInt8Combine));
    using FloatPair = vec<float, 2>;
    static_assert(BLOCK_M % kMmacRows == 0 && BLOCK_N % (NUM_WARPS * kMmacCols) == 0 &&
                  BLOCK_K % 64 == 0 && N % kMmacCols == 0,
                  "tile dims must divide evenly by the MMA fragment sizes");
    constexpr int kMSubtiles = BLOCK_M / kMmacRows;  // 8
    constexpr int kK64Tile = 64;
    constexpr int kKLoops = BLOCK_K / 32;            // 2
    constexpr int kK64Loops = BLOCK_K / kK64Tile;    // 1
    constexpr int kNFragments = BLOCK_N / (NUM_WARPS * kMmacCols);  // 2 or 4
    constexpr int kAStageBytes = BLOCK_M * BLOCK_K;
    constexpr int kAStages = kAStagesArg;
    // A 4-N-fragment tile keeps acc[8][4] = 128 dword live; under the
    // 1024-thread launch (192 VGPR cap) that exhausts the budget.  Three
    // rotation slots still give one full iteration of prefetch margin
    // ((m+2)%3 != m%3) and free 8 dword of live VGPR.
    constexpr bool kRegOptTile = kRegOptArg && (kNFragments >= 4);
    constexpr int kASlots = (kRegOptTile && (kRegOptMask & 1)) ? 3 : 4;
    static_assert(kASlots >= 3, "prefetch distance 2 needs >= 3 A-frag slots");
    constexpr int kALdsTotalBytes = kAStages * kAStageBytes;
    constexpr int kALdsTileBytes = kMmacRows * BLOCK_K;
    constexpr int kALdsRowPairStride = 128;
    // HY4 has five full groups and a final K128 pair. The scale table
    // includes that last group, even for a short M tile.
    constexpr bool kHy4Tail = N == 6144 && K == 2048 && GROUP_SIZE == 384 &&
        BLOCK_K == 64 && !kIsInt8;
    constexpr int K_OUT_ITERS = (K + GROUP_SIZE - 1) / GROUP_SIZE;
    static_assert(GROUP_SIZE % BLOCK_K == 0 && (K % GROUP_SIZE == 0 || kHy4Tail),
                  "only the HY4 K128 tail permits a partial scale group");
    constexpr int K_IN_ITERS = GROUP_SIZE / BLOCK_K;   // 2 for GS=128,BK=64

    static_assert(kMSubtiles >= 2, "the HT prefetch prologue needs two M-subtiles");
    static_assert(kNFragments >= 1 && kNFragments <= 4, "BN256/512 expects 1..4 N-fragments per warp");
    static_assert(kK64Loops == 1, "BK64 expects 1 K64 loop");
    static_assert(K_IN_ITERS % 2 == 0,
                  "group must span whole main-loop iters (2 K-tiles each)");

    // vmcnt(kLoadsPerTile) leaves the next tile's A matrix_load + B
    // buffer_loads in flight across the barrier; s_barrier alone only
    // waits for wave arrival and does not drain the counters.
    constexpr int kALoadsPerWarp =
        (kMSubtiles + NUM_WARPS - 1) / NUM_WARPS;
    constexpr int kLoadsPerTile = kALoadsPerWarp + kNFragments;
    const int valid_m_u = broadcast_lane0(valid_m);
    // Per-warp vmcnt budget: the allowance must match the number of
    // loads this warp itself issued last iteration.  With
    // NUM_WARPS > kMSubtiles some warps skip their A matrix_load, so
    // kLoadsPerTile would leave one extra slot of slack -- a B
    // buffer_load straggler from the previous tile could then stay in
    // flight across the barrier and feed stale registers to mma.
    // n_a_issued: A matrix_loads issued by an A-loading warp in the
    // half-iteration that just elapsed (0 or 2 per k-tile); the
    // allowance keeps exactly that half's loads (A + B fragments) in
    // flight.
    uint32_t math_tid = threadIdx.x - math_warp_offset;
    if constexpr (kS64HT) asm volatile("" : "+v"(math_tid));
    const int warp_id = broadcast_lane0(math_tid / kWarpSize);
    const int lane_id = math_tid % kWarpSize;
    const int lane_row = lane_id & 15;
    const int lane_group = lane_id >> 4;

    // Tile column base: n_block_base >= 0 carries an absolute column (used
    // when L2_SHAPE_N is not an exact multiple of BLOCK_N and the last tile
    // is shifted back so it overlaps its predecessor instead of running past
    // the end of the row).
    const int n_block_start = (n_block_base >= 0) ? n_block_base : tile_n * BLOCK_N;
    const int m_block_start = tile_m * BLOCK_M;
    constexpr int k_tiles = K / BLOCK_K;

    constexpr int kNumALoadsPerWarp = (kMSubtiles + NUM_WARPS - 1) / NUM_WARPS;
    const int a_lds_base_addr = static_cast<int>(reinterpret_cast<size_t>(a_lds));
    const int a_load_m0 = warp_id * kMmacRows;
    const int a_load_m1 = a_load_m0 + NUM_WARPS * kMmacRows;
    const int a_lds_write_bytes0 = a_load_m0 * BLOCK_K;
    const int a_lds_write_bytes1 = a_load_m1 * BLOCK_K;
    const int a_lds_write_bytes = a_lds_write_bytes0;
    const bool do_load_a0 = !kExternalAProducer && a_load_m0 < valid_m_u;
    const bool do_load_a1 = (kNumALoadsPerWarp > 1) && (a_load_m1 < valid_m_u);
    const int my_a_per_tile = (do_load_a0 ? 1 : 0) + (do_load_a1 ? 1 : 0);

    auto stage_sync = [&](int n_a_issued) {
        const int my_a = n_a_issued ? my_a_per_tile : 0;
        auto wait_a = [&](auto a_tag) {
            constexpr int kTot = decltype(a_tag)::value + kNFragments;
            if constexpr (kAllWaveBarrier)
                wait_vmcnt_all_barrier_ht<kTot>();
            else
                wait_vmcnt_subset_barrier_ht<kTot>(p_bar_count, p_bar_sense, NUM_WARPS);
        };
        if (my_a == 0) {
            wait_a(std::integral_constant<int, 0>{});
        } else if (my_a == 1 || kALoadsPerWarp == 1) {
            wait_a(std::integral_constant<int, 1>{});
        } else {
            wait_a(std::integral_constant<int, 2>{});
        }
    };
    auto stage_sync_drain = [&]() {
        if constexpr (kAllWaveBarrier) {
            wait_vmcnt_all_barrier_ht<0>();
        } else {
            wait_vmcnt_subset_barrier_ht<0>(
                p_bar_count, p_bar_sense, NUM_WARPS);
        }
    };

    const int logical_n_base =
        n_block_start + warp_id * kNFragments * kMmacCols + (lane_id & 15);

    constexpr bool kPlanes = Weight::paired;
    static_assert(!kPlanes || kNFragments == 4, "Pair32 G2 requires two N32 panels per wave");
    auto fragment_column = [](int f, int group) {
        if constexpr (kPlanes) return (f / 2) * 32 + (f & 1) * 4 + group * 8;
        return f * kMmacCols + group * kMmacVgprs;
    };
    const int b_column = logical_n_base;
    const auto b_cursor = matrixB.template cursor<N>(b_column);
    const int b_off_base0 = b_cursor.origin() + [&]() {
        if constexpr (kPlanes)
            return unified_pair32::natural_lane<N>(matrixB, b_column, lane_id);
        return ((logical_n_base / kMmacCols) * 4 + lane_group) * (kMmacCols * 16) +
               (logical_n_base & (kMmacCols - 1)) * 16;
    }();
    const ht_rsrc_t b_rsrc = make_buffer_resource_ht(
        matrixB.data + static_cast<int64_t>(expert_b_base));

    using MmaT = std::conditional_t<kPlanes, Pair32Mma, GemmMmaTraits<kIsInt8>>;
    typename MmaT::acc_t acc[kMSubtiles][kNFragments];
    #pragma unroll
    for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
        #pragma unroll
        for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
            acc[m_loop][n_frag] = MmaT::zero();
        }
    }

    const int a_lane_row_pair = (lane_id & 15) >> 1;
    const int a_lane_col_group = lane_id >> 4;
    const int a_col_swizzle = (a_lane_row_pair + a_lane_col_group) & 3;
    const int a_lane_odd_k = (lane_id & 1) * kK64Tile;
    const int a_lds_read_base_lane = a_lds_base_addr +
        a_lane_row_pair * kALdsRowPairStride +
        a_col_swizzle * 16 + a_lane_odd_k;

    // B register ring buffer: 3 sets when VGPR budget permits (256-VGPR
    // 12-warp layouts) so B(k+2) is completely free during tile k and its
    // 4 buffer_loads interleave evenly across M-subtiles (m=0,2,4,6 for BM128,
    // m=0,1,2,3 for BM64), giving ~1.7x deeper B prefetch and 4x lower VMEM
    // issue burst.  16-warp reg-opt layouts (192-VGPR cap) keep 2 sets.
    constexpr bool kUse3BufB = !kRegOptTile && (kMSubtiles >= 4 || (kS64HT && kPairA128)) && kMSubtiles <= 8 && kNFragments <= 4;
    constexpr int kBPrefetchStep = kMSubtiles == 8 ? 2 : 1;
    static_assert(!kPairA128 || (!kIsInt8 && kUse3BufB && kAllWaveBarrier &&
        (BLOCK_M == 128 || ((kFullRowMode || kFixedScale) && (kS64HT || BLOCK_M >= 64) && BLOCK_M < 128)) &&
        kAStages == 4 &&
        ((BLOCK_N == 768 && NUM_WARPS == 12) ||
         ((kFixedScale || kExternalAProducer) && BLOCK_N == 512 && NUM_WARPS == 8)) &&
        kNFragments == 4 && kNumALoadsPerWarp == 1 && K_IN_ITERS == 6 &&
        (k_tiles % 6 == 0 || kHy4Tail)));
    static_assert(!kExternalAProducer || (kPairA128 &&
        (kFullRowMode || kFixedScale) &&
        BLOCK_N == 512 && NUM_WARPS == 8));
    BOperandHT b_even0, b_even1, b_even2, b_even3;
    BOperandHT b_odd0, b_odd1, b_odd2, b_odd3;
    BOperandHT b_tri0, b_tri1, b_tri2, b_tri3;

    #define B_EVEN_AT_HT(IDX) \
        ((IDX) == 0 ? b_even0 : (IDX) == 1 ? b_even1 : (IDX) == 2 ? b_even2 : b_even3)
    #define B_ODD_AT_HT(IDX) \
        ((IDX) == 0 ? b_odd0 : (IDX) == 1 ? b_odd1 : (IDX) == 2 ? b_odd2 : b_odd3)
    #define B_TRI_AT_HT(IDX) \
        ((IDX) == 0 ? b_tri0 : (IDX) == 1 ? b_tri1 : (IDX) == 2 ? b_tri2 : b_tri3)

    const uint64_t a_raw_base0 = reinterpret_cast<uint64_t>(
        matrixA + static_cast<int64_t>(m_block_start + a_load_m0) * K);
    const uint64_t a_addr_base0 =
        static_cast<uint64_t>(static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
            static_cast<int>(static_cast<uint32_t>(a_raw_base0))))) |
        (static_cast<uint64_t>(static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
            static_cast<int>(static_cast<uint32_t>(a_raw_base0 >> 32))))) << 32);
    const uint64_t a_addr_base1 =
        a_addr_base0 + static_cast<uint64_t>(static_cast<int64_t>(NUM_WARPS * kMmacRows) * K);
    const uint32_t a_lds_soffset_base0 =
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
            static_cast<int>(static_cast<uint32_t>(a_lds_base_addr + a_lds_write_bytes0) | 0x80000000u)));
    const uint32_t a_lds_soffset_base1 =
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(
            static_cast<int>(static_cast<uint32_t>(a_lds_base_addr + a_lds_write_bytes1) | 0x80000000u)));

    #define LOAD_A_TILE_PAIR_HT(STAGE_OFF, K_OFFSET) \
        do { \
            if (do_load_a0) { \
                const vec4_u32 srsrc0 = make_matrix_resource_uniform_ht( \
                    a_addr_base0 + static_cast<uint64_t>(K_OFFSET), K); \
                const uint32_t soff0 = a_lds_soffset_base0 + static_cast<uint32_t>(STAGE_OFF); \
                MATRIX_LOAD_64X16_B8_T_LDS_FAST_HT(soff0, srsrc0); \
            } \
            if constexpr (kNumALoadsPerWarp > 1) { \
                if (do_load_a1) { \
                    const vec4_u32 srsrc1 = make_matrix_resource_uniform_ht( \
                        a_addr_base1 + static_cast<uint64_t>(K_OFFSET), K); \
                    const uint32_t soff1 = a_lds_soffset_base1 + static_cast<uint32_t>(STAGE_OFF); \
                    MATRIX_LOAD_64X16_B8_T_LDS_FAST_HT(soff1, srsrc1); \
                } \
            } \
        } while (0)

    // ---------------------------------------------------------------------
    // Groupwise scale state: the caller pre-fills SMEM with this tile's
    // [BLOCK_M, K_OUT_ITERS] table of *boundary ratios* r_g = s_{g-1}/s_g
    // (slot 0 holds s_last for the epilogue).  The main loop keeps ZERO
    // persistent scale registers 鈥?each boundary reads r_g with a single
    // LDS load per row, no frcp in the warp loop.  Invalid rows are padded
    // with 1.0f by the fill, giving rg == 1 (outputs are masked downstream).
    //   smem_scale[(m*kMmacRows + lane_row) * (K_OUT_ITERS + 1) + g] = r_row(g)
    //   (+1 stride avoids LDS bank conflicts when K_OUT_ITERS is even).
    // ---------------------------------------------------------------------
    #define SMEM_SCALE_ROW(m) \
        (smem_scale + (m * kMmacRows + lane_row) * (kS64HT ? 1 : K_OUT_ITERS + 1))
#ifdef DG_MEGA_GW_NORESCALE
    // Diagnostic build: skip the boundary rescale multiply entirely.
    // Results are wrong (each group's partial stays in its own scale
    // units); used only to measure the rescale's share of L2 runtime.
    #define RESCALE_GW_M(m, rg) do { (void)(rg); } while (0)
#else
    #define RESCALE_GW_M(m, rg)                                              \
        do {                                                                 \
            _Pragma("unroll")                                                \
            for (int f = 0; f < kNFragments; ++f) {                          \
                if constexpr (kPackedScale) {                                \
                    const FloatPair ratio{rg, rg};                            \
                    _Pragma("unroll")                                        \
                    for (int i = 0; i < kMmacVgprs; i += 2) {                 \
                        FloatPair values{acc[m][f][i], acc[m][f][i + 1]};     \
                        asm volatile("v_pk_mul_f32 %0, %0, %1"                 \
                                     : "+v"(values) : "v"(ratio));            \
                        acc[m][f][i] = values[0];                             \
                        acc[m][f][i + 1] = values[1];                         \
                    }                                                        \
                } else {                                                     \
                    _Pragma("unroll")                                        \
                    for (int i = 0; i < kMmacVgprs; ++i) {                    \
                        acc[m][f][i] = MmaT::rescale(acc[m][f][i], rg);       \
                    }                                                        \
                }                                                            \
            }                                                                \
        } while (0)
#endif
    #define RESCALE_GW(g)                                                    \
        do {                                                                 \
            _Pragma("unroll")                                                \
            for (int m = 0; m < kMSubtiles; ++m) {                           \
                const float rgm = SMEM_SCALE_ROW(m)[g];                      \
                RESCALE_GW_M(m, rgm);                                        \
            }                                                                \
        } while (0)

    #define LOAD_B_FRAG_GW_HT(F, B_SEL) \
        if constexpr ((F) < kNFragments) { \
            const int extra = Weight::interleaved ? ((F) & 1) * matrixB.template plane<N>() : 0; \
            constexpr int imm = Weight::interleaved ? (F) / 2 * 512 : (F) * 1024; \
            buffer_load_i32x4_rsrc_soff_ht<imm>( \
                b_rsrc, B_SEL(F).i32x4, b_off_base0 + extra, s_k_off); \
        }

    #define LOAD_B_TILE_HT(KT, B_SEL)                                          \
        do {                                                                   \
            const int s_k_off = b_cursor(KT);                                  \
            LOAD_B_FRAG_GW_HT(0, B_SEL);                                       \
            LOAD_B_FRAG_GW_HT(1, B_SEL);                                       \
            LOAD_B_FRAG_GW_HT(2, B_SEL);                                       \
            LOAD_B_FRAG_GW_HT(3, B_SEL);                                       \
        } while (0)

    constexpr int kAPrefetch = 2;
    static_assert(kAPrefetch >= 1 && kAPrefetch <= kASlots,
                  "prefetch depth must fit the A-frag slot ring");

#define MFMA_M_BLOCK_GW_HT(M, SLOT, B_SEL)                                 \
        do { \
            _Pragma("unroll") \
            for (int n_frag = 0; n_frag < kNFragments; ++n_frag) { \
                acc[M][n_frag] = MmaT::mma( \
                    a_regs[SLOT].fp8x8[0], B_SEL(n_frag).fp8x8[0], \
                    acc[M][n_frag]); \
                acc[M][n_frag] = MmaT::mma( \
                    a_regs[SLOT].fp8x8[1], B_SEL(n_frag).fp8x8[1], \
                    acc[M][n_frag]); \
            } \
        } while (0)

    #define COMPUTE_M_GW_HT(M, B_SEL)                                          \
        do {                                                                   \
            if constexpr ((M) < kMSubtiles) {                                   \
                wait_lgkmcnt_raw_ht<(((kAPrefetch) < (kMSubtiles - (M)))        \
                                         ? (kAPrefetch)                         \
                                         : (kMSubtiles - (M))) - 1>();          \
                MFMA_M_BLOCK_GW_HT(M, (M) % kASlots, B_SEL);                    \
                if constexpr ((M) + (kAPrefetch) < kMSubtiles) {                \
                    DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr,            \
                                                  (M) + (kAPrefetch),           \
                                                  a_regs[((M) + kAPrefetch) % kASlots]); \
                }                                                               \
            }                                                                   \
        } while (0)

    #define COMPUTE_TILE_GW_HT_LEGACY(KT, B_SEL, GW_BOUNDARY)                  \
        do {                                                                   \
            const int a_stage_base_c =                                         \
                a_lds_base_addr + (((KT) % kAStages) * kAStageBytes);          \
            AOperandHT a_regs_l[kASlots];                                      \
            DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, 0, a_regs_l[0]);         \
            DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, 1, a_regs_l[1]);         \
            wait_lgkmcnt_one_ht();                                             \
            wait_vmcnt7_zero_ht();                                             \
            _Pragma("unroll")                                                  \
            for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {              \
                const int compute_slot = m_loop % kASlots;                     \
                if (m_loop + 2 < kMSubtiles) {                                 \
                    DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, m_loop + 2,      \
                                              a_regs_l[(m_loop + 2) % kASlots]); \
                }                                                              \
                if (!kFixedScale && !kFullRowMode && (GW_BOUNDARY)) { RESCALE_GW_M(m_loop, gw_rg[m_loop]); }      \
                _Pragma("unroll")                                              \
                for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {         \
                    const BOperandHT& b_reg = B_SEL(n_frag);                   \
                    acc[m_loop][n_frag] = MmaT::mma(                           \
                        a_regs_l[compute_slot].fp8x8[0], b_reg.fp8x8[0],       \
                        acc[m_loop][n_frag]);                                  \
                    acc[m_loop][n_frag] = MmaT::mma(                           \
                        a_regs_l[compute_slot].fp8x8[1], b_reg.fp8x8[1],       \
                        acc[m_loop][n_frag]);                                  \
                }                                                              \
                if (m_loop + 2 < kMSubtiles) {                                 \
                    wait_lgkmcnt_one_ht();                                     \
                } else if (m_loop + 1 < kMSubtiles) {                          \
                    wait_lgkmcnt_zero_ht();                                    \
                }                                                              \
            }                                                                  \
        } while (0)

    #define COMPUTE_TILE_GW_HT(KT, B_SEL, GW_BOUNDARY, G_IDX)                  \
        do {                                                                   \
            if constexpr (kMSubtiles <= 8) {                                   \
                if (!kFixedScale && !kFullRowMode && (GW_BOUNDARY)) {                                             \
                    float gw_rg[kMSubtiles];                                   \
                    _Pragma("unroll")                                          \
                    for (int m = 0; m < kMSubtiles; ++m) {                     \
                        gw_rg[m] = SMEM_SCALE_ROW(m)[G_IDX];                   \
                    }                                                          \
                    _Pragma("unroll")                                          \
                    for (int m = 0; m < kMSubtiles; ++m) {                     \
                        RESCALE_GW_M(m, gw_rg[m]);                             \
                    }                                                          \
                }                                                              \
                const int a_stage_lane_addr =                                  \
                    a_lds_read_base_lane + (((KT) % kAStages) * kAStageBytes); \
                AOperandHT a_regs[kASlots];                                    \
                static_assert(kAPrefetch <= 2, "explicit prefetch unroll assumes <=2"); \
                if constexpr (0 < kAPrefetch && 0 < kMSubtiles) {              \
                    DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr, 0, a_regs[0]); \
                }                                                              \
                if constexpr (1 < kAPrefetch && 1 < kMSubtiles) {              \
                    DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr, 1, a_regs[1]); \
                }                                                              \
                COMPUTE_M_GW_HT(0, B_SEL);                                     \
                COMPUTE_M_GW_HT(1, B_SEL);                                     \
                COMPUTE_M_GW_HT(2, B_SEL);                                     \
                COMPUTE_M_GW_HT(3, B_SEL);                                     \
                COMPUTE_M_GW_HT(4, B_SEL);                                     \
                COMPUTE_M_GW_HT(5, B_SEL);                                     \
                COMPUTE_M_GW_HT(6, B_SEL);                                     \
                COMPUTE_M_GW_HT(7, B_SEL);                                     \
            } else {                                                           \
                float gw_rg[kMSubtiles];                                       \
                if (!kFixedScale && !kFullRowMode && (GW_BOUNDARY)) {                                             \
                    _Pragma("unroll")                                          \
                    for (int m = 0; m < kMSubtiles; ++m) {                     \
                        gw_rg[m] = SMEM_SCALE_ROW(m)[G_IDX];                   \
                    }                                                          \
                }                                                              \
                COMPUTE_TILE_GW_HT_LEGACY(KT, B_SEL, GW_BOUNDARY);             \
            }                                                                  \
        } while (0)

    #define COMPUTE_M_GW_HT_3BUF(M, B_CUR, B_NXT, DO_LOAD_B)                   \
        do {                                                                   \
            if constexpr ((M) < kMSubtiles) {                                  \
                wait_lgkmcnt_raw_ht<(((kAPrefetch) < (kMSubtiles - (M)))       \
                                         ? (kAPrefetch)                        \
                                         : (kMSubtiles - (M))) - 1>();         \
                MFMA_M_BLOCK_GW_HT(M, (M) % kASlots, B_CUR);                   \
                if constexpr ((M) + (kAPrefetch) < kMSubtiles) {               \
                    DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr,           \
                                                  (M) + (kAPrefetch),          \
                                                  a_regs[((M) + kAPrefetch) % kASlots]); \
                }                                                              \
                if constexpr ((DO_LOAD_B) && (M) % kBPrefetchStep == 0 &&      \
                              (M) / kBPrefetchStep < 4) {                     \
                    LOAD_B_FRAG_GW_HT((M) / kBPrefetchStep, B_NXT);              \
                }                                                              \
            }                                                                  \
        } while (0)

    #define COMPUTE_TILE_GW_HT_3BUF(KT, B_CUR, B_NXT, DO_LOAD_A, DO_LOAD_B, GW_BOUNDARY, G_IDX) \
        do {                                                                   \
            const int a_stage_lane_addr =                                      \
                a_lds_read_base_lane + (((KT) % kAStages) * kAStageBytes);     \
            const int s_k_off = b_cursor((KT) + 2);                            \
            AOperandHT a_regs[kASlots];                                        \
            if (!kFixedScale && !kFullRowMode && (GW_BOUNDARY)) {                                                 \
                float gw_rg[kMSubtiles];                                       \
                _Pragma("unroll")                                              \
                for (int m = 0; m < kMSubtiles; ++m) {                         \
                    gw_rg[m] = SMEM_SCALE_ROW(m)[G_IDX];                       \
                }                                                              \
                if constexpr (DO_LOAD_A) {                                     \
                    LOAD_A_TILE_PAIR_HT((((KT) + 2) % kAStages) * kAStageBytes,\
                                        ((KT) + 2) * BLOCK_K);                 \
                }                                                              \
                constexpr int kGwSplit = (kMSubtiles >= 6) ? (kMSubtiles - 2)  \
                                                           : (kMSubtiles / 2); \
                _Pragma("unroll")                                              \
                for (int m = 0; m < kGwSplit; ++m) {                           \
                    RESCALE_GW_M(m, gw_rg[m]);                                 \
                }                                                              \
                _Pragma("unroll")                                              \
                for (int m = kGwSplit; m < kMSubtiles; ++m) {                  \
                    asm volatile("" : "+v"(gw_rg[m]));                         \
                }                                                              \
                DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr, 0, a_regs[0]);\
                DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr, 1, a_regs[1]);\
                _Pragma("unroll")                                              \
                for (int m = kGwSplit; m < kMSubtiles; ++m) {                  \
                    RESCALE_GW_M(m, gw_rg[m]);                                 \
                }                                                              \
            } else {                                                           \
                DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr, 0, a_regs[0]);\
                DS_READ_A_M16_OFF_FROM_LDS_HT(a_stage_lane_addr, 1, a_regs[1]);\
                if constexpr (DO_LOAD_A) {                                     \
                    LOAD_A_TILE_PAIR_HT((((KT) + 2) % kAStages) * kAStageBytes,\
                                        ((KT) + 2) * BLOCK_K);                 \
                }                                                              \
            }                                                                  \
            COMPUTE_M_GW_HT_3BUF(0, B_CUR, B_NXT, DO_LOAD_B);                  \
            COMPUTE_M_GW_HT_3BUF(1, B_CUR, B_NXT, DO_LOAD_B);                  \
            COMPUTE_M_GW_HT_3BUF(2, B_CUR, B_NXT, DO_LOAD_B);                  \
            COMPUTE_M_GW_HT_3BUF(3, B_CUR, B_NXT, DO_LOAD_B);                  \
            COMPUTE_M_GW_HT_3BUF(4, B_CUR, B_NXT, DO_LOAD_B);                  \
            COMPUTE_M_GW_HT_3BUF(5, B_CUR, B_NXT, DO_LOAD_B);                  \
            COMPUTE_M_GW_HT_3BUF(6, B_CUR, B_NXT, DO_LOAD_B);                  \
            COMPUTE_M_GW_HT_3BUF(7, B_CUR, B_NXT, DO_LOAD_B);                  \
        } while (0)

    // For this full-row 64-CU layout each K128 stage is consumed by both halves.
    // A barrier follows the last LDS read. The remaining MMACs use registers.
    if constexpr (kS64HT && kPairA128) {
        static_assert(kMSubtiles >= 2 && kNFragments == 4);
        // Favor waves that only fetch B while other waves issue matrix_load.
        // For pair32, keep the boost through the first two M16 panels of
        // the odd K64 half. All waves return to normal before the barrier.
        int b_prefetch_offset = b_cursor(2);
        uint64_t matrix_cursor = a_addr_base0 & 0xffffffffffffull;
#define LOAD_A_K128_HT(KT, STAGE)                                                                           \
        do {                                                                                                \
            if (do_load_a0) {                                                                               \
                const vec4_u32 resource{static_cast<uint32_t>(matrix_cursor),                               \
                    static_cast<uint32_t>(matrix_cursor >> 32), K, 0u};                                     \
                matrix_cursor += 128;                                                                       \
                const uint32_t stage_off = (STAGE) * (2 * kAStageBytes);                                    \
                const uint32_t soff = (a_lds_base_addr + a_load_m0 * 128 + stage_off) | 0x80000000u;        \
                asm volatile("matrix_load_128x16_b8 %0, %1, moffset:0 t lds"                                \
                             :: "s"(resource), "s"(soff) : "memory");                                       \
            }                                                                                               \
        } while (0)

#define READ_A_K128_HT(BASE, ROW_SUBTILE, SLOT)                                                             \
        do {                                                                                                \
            constexpr int offset = (ROW_SUBTILE) * 2048;                                                    \
            asm volatile("ds_read_b128 %0, %1 offset:%c2"                                                   \
                         : "=v"(a_regs[(SLOT)].i32x4[0]) : "v"(BASE), "n"(offset) : "memory");              \
        } while (0)

        // The barrier publishes the next A pair. Carry the first
        // reads across stages when the same wave owns both stages
        // and the tile has enough panels to hide the latency.
        using Reads = A128ReadSchedule<kMSubtiles, kPlanes>;
        constexpr bool kCrossStage = (kPlanes || kMSubtiles >= 6) && !kExternalAProducer;
        AOperandHT a_regs[8];
        // Distribute four B fetches across the M16 panels. M32 and M48
        // need two fetches in at least one panel to fill the next B slot.
#define COMPUTE_M_A128_HT(M, B_CUR, B_NXT, PREFETCH, EARLY_ODD)                                             \
        do {                                                                                                \
            Reads::template wait<(M), carry>();                                                             \
            if constexpr (publish && !(EARLY_ODD) && (PREFETCH) && (M) == kMSubtiles - 1) {                 \
                __builtin_amdgcn_sched_barrier(0);                                                          \
                asm volatile("s_barrier" ::: "memory");                                                     \
                __builtin_amdgcn_sched_barrier(0);                                                          \
            }                                                                                               \
            if constexpr (kPlanes && boost && !(EARLY_ODD) && (M) == 2)                                     \
                asm volatile("s_setprio 0" ::: "memory");                                                   \
            MFMA_M_BLOCK_GW_HT(M, (M), B_CUR);                                                              \
            if constexpr ((M) + Reads::depth < kMSubtiles) {                                                \
                READ_A_K128_HT(a_pair_lane, (M) + Reads::depth, (M) + Reads::depth);                        \
            } else if constexpr (carry) {                                                                   \
                constexpr int slot = (M) - (kMSubtiles - Reads::depth);                                     \
                READ_A_K128_HT(next_lane, slot, slot);                                                      \
            }                                                                                               \
            if constexpr (PREFETCH) {                                                                       \
                if constexpr ((M) == 0) LOAD_B_FRAG_GW_HT(0, B_NXT);                                        \
                if constexpr ((M) == kMSubtiles / 4) LOAD_B_FRAG_GW_HT(1, B_NXT);                           \
                if constexpr ((M) == 2 * kMSubtiles / 4) LOAD_B_FRAG_GW_HT(2, B_NXT);                       \
                if constexpr ((M) == 3 * kMSubtiles / 4) LOAD_B_FRAG_GW_HT(3, B_NXT);                       \
            }                                                                                               \
        } while (0)

#define COMPUTE_TILE_A128_HT(KT, STAGE, B_CUR, B_NXT, PREFETCH, ODD, FETCH_A)                               \
        do {                                                                                                \
            const int s_k_off = b_cursor.template prefetch<ODD>((KT), b_prefetch_offset);                   \
            const int a_pair_lane = a_lds_read_base_lane +                                                  \
                (STAGE) * (2 * kAStageBytes) + ((KT) & 1) * 1024;                                           \
            constexpr bool publish = (FETCH_A) || kExternalAProducer;                                       \
            constexpr bool boost = (FETCH_A) && kMSubtiles >= 4 && !kExternalAProducer;                     \
            constexpr bool early_odd = !(ODD);                                                              \
            constexpr bool carry = early_odd || (kCrossStage && (PREFETCH));                                \
            const int next_lane = early_odd ? a_pair_lane + 1024                                            \
                : a_lds_read_base_lane + (((STAGE) + 1) % 3) * (2 * kAStageBytes);                          \
            if constexpr (early_odd && !kCrossStage) {                                                      \
                READ_A_K128_HT(a_pair_lane, 0, 0);                                                          \
                READ_A_K128_HT(a_pair_lane, 1, 1);                                                          \
                if constexpr (Reads::depth == 4) {                                                          \
                    READ_A_K128_HT(a_pair_lane, 2, 2);                                                      \
                    READ_A_K128_HT(a_pair_lane, 3, 3);                                                      \
                }                                                                                           \
            }                                                                                               \
            if constexpr (!(ODD)) {                                                                         \
                wait_vmcnt4_zero_ht();                                                                      \
                if constexpr (boost) {                                                                      \
                    if (!do_load_a0) asm volatile("s_setprio 1" ::: "memory");                              \
                }                                                                                           \
                if constexpr (FETCH_A) LOAD_A_K128_HT((KT) + 4, ((STAGE) + 2) % 3);                         \
            }                                                                                               \
            COMPUTE_M_A128_HT(0, B_CUR, B_NXT, PREFETCH, early_odd);                                        \
            COMPUTE_M_A128_HT(1, B_CUR, B_NXT, PREFETCH, early_odd);                                        \
            if constexpr (kMSubtiles > 2)                                                                   \
                COMPUTE_M_A128_HT(2, B_CUR, B_NXT, PREFETCH, early_odd);                                    \
            if constexpr (kMSubtiles > 3)                                                                   \
                COMPUTE_M_A128_HT(3, B_CUR, B_NXT, PREFETCH, early_odd);                                    \
            if constexpr (kMSubtiles > 4)                                                                   \
                COMPUTE_M_A128_HT(4, B_CUR, B_NXT, PREFETCH, early_odd);                                    \
            if constexpr (kMSubtiles > 5)                                                                   \
                COMPUTE_M_A128_HT(5, B_CUR, B_NXT, PREFETCH, early_odd);                                    \
            if constexpr (kMSubtiles > 6)                                                                   \
                COMPUTE_M_A128_HT(6, B_CUR, B_NXT, PREFETCH, early_odd);                                    \
            if constexpr (kMSubtiles > 7)                                                                   \
                COMPUTE_M_A128_HT(7, B_CUR, B_NXT, PREFETCH, early_odd);                                    \
            if constexpr (!kPlanes && boost && !(ODD))                                                      \
                asm volatile("s_setprio 0" ::: "memory");                                                   \
        } while (0)

        // Prefetch all column-scale vectors in the final K pair's dead B slot.
        auto issue_return_scale = [&](int fragment, vec4_i32& data) {
            uint32_t scale_tid = threadIdx.x - math_warp_offset;
            asm volatile("" : "+v"(scale_tid));
            const int column = n_block_start + (scale_tid >> 6) * kNFragments * kMmacCols +
                               fragment_column(fragment, (scale_tid & 63) >> 4);
            asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(data)
                         : "v"(matrixB_scale + column) : "memory");
        };

#define COMPUTE_K_PAIR_A128_HT(KT, STAGE, B_CUR, B_ODD, B_NXT, PREFETCH_A, PREFETCH_B, GROUP_BOUNDARY, G_IDX) \
        do {                                                                                                \
            if (!kFixedScale && !kFullRowMode && (GROUP_BOUNDARY)) {                                        \
                RESCALE_GW(G_IDX);                                                                          \
                wait_lgkmcnt_zero_ht();                                                                     \
            }                                                                                               \
            COMPUTE_TILE_A128_HT((KT), (STAGE), B_CUR, B_NXT, PREFETCH_B, false, PREFETCH_A);               \
            __builtin_amdgcn_sched_barrier(0);                                                              \
            if constexpr (!(PREFETCH_B)) {                                                                  \
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");                                            \
            } else {                                                                                        \
                asm volatile("s_waitcnt vmcnt(%0)" :: "n"(kNFragments) : "memory");                         \
            }                                                                                               \
            __builtin_amdgcn_sched_barrier(0);                                                              \
            if constexpr (kScalePrefetch && !(PREFETCH_B)) {                                                \
                /* The last K pair no longer refills B_NXT. */                                              \
                _Pragma("unroll")                                                                           \
                for (int f = 0; f < kNFragments; ++f) {                                                     \
                    issue_return_scale(f, B_NXT(f).i32x4);                                                  \
                }                                                                                           \
            }                                                                                               \
            COMPUTE_TILE_A128_HT((KT) + 1, (STAGE), B_ODD, B_CUR, PREFETCH_B, true, PREFETCH_A);            \
        } while (0)

        // prime_ht_a (or the tail producer) issued the first two A pairs.
        matrix_cursor += 2 * 128;
        LOAD_B_TILE_HT(0, B_EVEN_AT_HT);
        LOAD_B_TILE_HT(1, B_ODD_AT_HT);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(8)" ::: "memory");
        asm volatile("s_barrier" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (kCrossStage) {
            READ_A_K128_HT(a_lds_read_base_lane, 0, 0);
            READ_A_K128_HT(a_lds_read_base_lane, 1, 1);
            if constexpr (Reads::depth == 4) {
                READ_A_K128_HT(a_lds_read_base_lane, 2, 2);
                READ_A_K128_HT(a_lds_read_base_lane, 3, 3);
            }
        }
        COMPUTE_K_PAIR_A128_HT(0, 0, B_EVEN_AT_HT, B_ODD_AT_HT, B_TRI_AT_HT, true, true, false, 0);
        #pragma unroll 1
        for (int k_tile = 2; k_tile < 32; k_tile += 6) {
            COMPUTE_K_PAIR_A128_HT(k_tile, 1, B_TRI_AT_HT, B_EVEN_AT_HT, B_ODD_AT_HT, true, true, false, 0);
            COMPUTE_K_PAIR_A128_HT(k_tile + 2, 2, B_ODD_AT_HT, B_TRI_AT_HT, B_EVEN_AT_HT, true, true, false, 0);
            COMPUTE_K_PAIR_A128_HT(k_tile + 4, 0, B_EVEN_AT_HT, B_ODD_AT_HT, B_TRI_AT_HT, true, true, false, 0);
        }
        // The previous barrier made both remaining A pairs visible.
        // Let the first four waves start the epilogue while the others finish.
        if (!kExternalAProducer && warp_id < 4) asm volatile("s_setprio 1" ::: "memory");
        COMPUTE_K_PAIR_A128_HT(32, 1, B_TRI_AT_HT, B_EVEN_AT_HT, B_ODD_AT_HT, false, true, false, 0);
        COMPUTE_K_PAIR_A128_HT(34, 2, B_ODD_AT_HT, B_TRI_AT_HT, B_EVEN_AT_HT, false, false, false, 0);
        asm volatile("s_setprio 0" ::: "memory");
#undef COMPUTE_K_PAIR_A128_HT
#undef COMPUTE_TILE_A128_HT
#undef COMPUTE_M_A128_HT
#undef READ_A_K128_HT
#undef LOAD_A_K128_HT
    } else {
    #define LOAD_A_K128_HT(KT)                                                  \
        do {                                                                    \
            if (do_load_a0) {                                                   \
                const auto resource = make_matrix_resource_uniform_ht(          \
                    a_addr_base0 + static_cast<uint64_t>(KT) * BLOCK_K, K);     \
                const uint32_t stage_off = (((KT) / 2) & 1) * (2 * kAStageBytes);\
                const uint32_t soff = (a_lds_base_addr + a_load_m0 * 128 + stage_off) | 0x80000000u;\
                asm volatile("matrix_load_128x16_b8 %0, %1, moffset:0 t lds"    \
                             :: "s"(resource), "s"(soff) : "memory");           \
            }                                                                   \
        } while (0)

    #define READ_A_K128_HT(BASE, ROW_SUBTILE, SLOT)                             \
        do {                                                                    \
            constexpr int offset = (ROW_SUBTILE) * 2048;                        \
            asm volatile("ds_read_b128 %0, %1 offset:%c2"                       \
                         : "=v"(a_regs[(SLOT)].i32x4[0]) : "v"(BASE), "n"(offset) : "memory");\
        } while (0)

    // Both K64 halves were published together. While the final even
    // M fragments compute, read the first two odd A fragments into
    // the freed slots and let one request survive the last even wait.
    constexpr bool kCarryLdsAcrossHalves = (kBand64 || kFixedScale) &&
        kPairA128 && !kExternalAProducer && kMSubtiles == 8 && kASlots == 4;

    #define COMPUTE_M_A128_HT(M, B_CUR, B_NXT, PREFETCH, EARLY_ODD)                   \
        do {                                                                          \
            wait_lgkmcnt_raw_ht<((M) + 1 < kMSubtiles || (EARLY_ODD)) ? 1 : 0>();     \
            MFMA_M_BLOCK_GW_HT(M, (M) % kASlots, B_CUR);                              \
            if constexpr ((M) + 2 < kMSubtiles) {                                     \
                READ_A_K128_HT(a_pair_lane, (M) + 2, ((M) + 2) % kASlots);            \
            }                                                                         \
            if constexpr ((EARLY_ODD) && (M) >= 6) {                                  \
                READ_A_K128_HT(a_pair_lane + 1024, (M) - 6, (M) - 6);                 \
            }                                                                         \
            constexpr int fragment = ((M) * kNFragments + kMSubtiles - 1) / kMSubtiles;\
            if constexpr ((PREFETCH) && fragment < kNFragments &&                     \
                          fragment * kMSubtiles / kNFragments == (M)) {               \
                LOAD_B_FRAG_GW_HT(fragment, B_NXT);                                   \
            }                                                                         \
        } while (0)

    #define COMPUTE_TILE_A128_HT(KT, B_CUR, B_NXT, PREFETCH, ODD)                     \
        do {                                                                          \
            const int s_k_off = b_cursor((KT) + 2);                                   \
            const int a_pair_lane = a_lds_read_base_lane +                            \
                (((KT) / 2) & 1) * (2 * kAStageBytes) + ((KT) & 1) * 1024;            \
            constexpr bool early_odd = kCarryLdsAcrossHalves && !(ODD);               \
            if constexpr (!kCarryLdsAcrossHalves || !(ODD)) {                         \
                READ_A_K128_HT(a_pair_lane, 0, 0);                                    \
                READ_A_K128_HT(a_pair_lane, 1, 1);                                    \
            }                                                                         \
            COMPUTE_M_A128_HT(0, B_CUR, B_NXT, PREFETCH, early_odd);                  \
            COMPUTE_M_A128_HT(1, B_CUR, B_NXT, PREFETCH, early_odd);                  \
            COMPUTE_M_A128_HT(2, B_CUR, B_NXT, PREFETCH, early_odd);                  \
            COMPUTE_M_A128_HT(3, B_CUR, B_NXT, PREFETCH, early_odd);                  \
            if constexpr (kMSubtiles > 4)                                             \
                COMPUTE_M_A128_HT(4, B_CUR, B_NXT, PREFETCH, early_odd);              \
            if constexpr (kMSubtiles > 5)                                             \
                COMPUTE_M_A128_HT(5, B_CUR, B_NXT, PREFETCH, early_odd);              \
            if constexpr (kMSubtiles > 6)                                             \
                COMPUTE_M_A128_HT(6, B_CUR, B_NXT, PREFETCH, early_odd);              \
            if constexpr (kMSubtiles > 7)                                             \
                COMPUTE_M_A128_HT(7, B_CUR, B_NXT, PREFETCH, early_odd);              \
        } while (0)

    // Two column-scale vectors fit in the final pair's dead B slot.
    // Keep the other two loads after the loop to spread VMEM issue.
    auto issue_return_scale = [&](int fragment, vec4_i32& data) {
        const int column = n_block_start + warp_id * kNFragments * kMmacCols +
                           fragment_column(fragment, lane_group);
        asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(data)
                     : "v"(matrixB_scale + column) : "memory");
    };

    #define COMPUTE_K_PAIR_A128_HT(KT, B_CUR, B_ODD, B_NXT, PREFETCH, GROUP_BOUNDARY, G_IDX)\
        do {                                                                          \
            /* Publish A for both halves, leaving the odd B in flight. */             \
            wait_vmcnt_all_barrier_ht<kNFragments>();                                 \
            if constexpr (PREFETCH) LOAD_A_K128_HT((KT) + 2);                         \
            if (!kFixedScale && !kFullRowMode && (GROUP_BOUNDARY)) {                  \
                RESCALE_GW(G_IDX);                                                    \
                wait_lgkmcnt_zero_ht();                                               \
            }                                                                         \
            AOperandHT a_regs[kASlots];                                               \
            COMPUTE_TILE_A128_HT((KT), B_CUR, B_NXT, PREFETCH, false);                \
            __builtin_amdgcn_sched_barrier(0);                                        \
            if constexpr (!(PREFETCH)) {                                              \
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");                      \
            } else if (do_load_a0) {                                                  \
                asm volatile("s_waitcnt vmcnt(%0)" :: "n"(kNFragments + 1) : "memory");\
            } else {                                                                  \
                asm volatile("s_waitcnt vmcnt(%0)" :: "n"(kNFragments) : "memory");   \
            }                                                                         \
            __builtin_amdgcn_sched_barrier(0);                                        \
            if constexpr (kScalePrefetch && !(PREFETCH)) {                            \
                /* The last K pair no longer refills B_NXT. */                        \
                _Pragma("unroll")                                                     \
                for (int f = 0; f < kNFragments / 2; ++f) {                           \
                    issue_return_scale(f, B_NXT(f).i32x4);                            \
                }                                                                     \
            }                                                                         \
            COMPUTE_TILE_A128_HT((KT) + 1, B_ODD, B_CUR, PREFETCH, true);             \
        } while (0)

    // =========================================================================
    // Prologue: tiles 0/1 -> stages 0/1 (depth-2 prefetch), B0/B1 -> set A
    // =========================================================================
    if constexpr (kPairA128) {
        LOAD_A_K128_HT(0);
        LOAD_B_TILE_HT(0, B_EVEN_AT_HT);
        LOAD_B_TILE_HT(1, B_ODD_AT_HT);
    } else {
        LOAD_A_TILE_PAIR_HT(0, 0);
        LOAD_B_TILE_HT(0, B_EVEN_AT_HT);
        if (k_tiles > 1) {
            LOAD_A_TILE_PAIR_HT(kAStageBytes, BLOCK_K);
            LOAD_B_TILE_HT(1, B_ODD_AT_HT);
        }
    }

    // =========================================================================
    // Main loop & Epilogue
    // =========================================================================
    if constexpr (kPairA128) {
        int group = 0;
        for (; group < K_OUT_ITERS - 1; ++group) {
            const int k_tile = group * K_IN_ITERS;
            COMPUTE_K_PAIR_A128_HT(k_tile, B_EVEN_AT_HT, B_ODD_AT_HT, B_TRI_AT_HT, true, group != 0, group);
            COMPUTE_K_PAIR_A128_HT(k_tile + 2, B_TRI_AT_HT, B_EVEN_AT_HT, B_ODD_AT_HT, true, false, group);
            COMPUTE_K_PAIR_A128_HT(k_tile + 4, B_ODD_AT_HT, B_TRI_AT_HT, B_EVEN_AT_HT, true, false, group);
        }
        if constexpr (kHy4Tail) {
            // The fifth full group prefetched both halves of the tail.
            // Apply the last scale ratio once, then drain without a refill.
            COMPUTE_K_PAIR_A128_HT(k_tiles - 2, B_EVEN_AT_HT, B_ODD_AT_HT, B_TRI_AT_HT, false, true, group);
        } else {
            constexpr int kFinal = k_tiles - K_IN_ITERS;
            COMPUTE_K_PAIR_A128_HT(kFinal, B_EVEN_AT_HT, B_ODD_AT_HT, B_TRI_AT_HT, true, true, group);
            COMPUTE_K_PAIR_A128_HT(kFinal + 2, B_TRI_AT_HT, B_EVEN_AT_HT, B_ODD_AT_HT, true, false, group);
            COMPUTE_K_PAIR_A128_HT(kFinal + 4, B_ODD_AT_HT, B_TRI_AT_HT, B_EVEN_AT_HT, false, false, group);
        }
    } else if constexpr (kUse3BufB && k_tiles >= 5) {
        constexpr int kMainTrips = (k_tiles - 2) / 3;
        constexpr int kRem = k_tiles - kMainTrips * 3;  // in {2, 3, 4}
        int k_tile = 0;
        int in_grp = 0;
        int grp_idx = 0;
        auto adv_grp = [&]() {
            if (++in_grp == K_IN_ITERS) {
                in_grp = 0;
                ++grp_idx;
            }
        };
        for (int trip = 0; trip < kMainTrips; ++trip, k_tile += 3) {
            stage_sync(1);
            COMPUTE_TILE_GW_HT_3BUF(k_tile, B_EVEN_AT_HT, B_TRI_AT_HT, true, true,
                                    (k_tile > 0 && in_grp == 0), grp_idx);
            adv_grp();

            stage_sync(1);
            COMPUTE_TILE_GW_HT_3BUF(k_tile + 1, B_ODD_AT_HT, B_EVEN_AT_HT, true, true,
                                    ((K_IN_ITERS % 3) != 0 && in_grp == 0), grp_idx);
            adv_grp();

            stage_sync(1);
            COMPUTE_TILE_GW_HT_3BUF(k_tile + 2, B_TRI_AT_HT, B_ODD_AT_HT, true, true,
                                    ((K_IN_ITERS % 3) != 0 && in_grp == 0), grp_idx);
            adv_grp();
        }
        if constexpr (kRem == 4) {
            stage_sync(1);
            COMPUTE_TILE_GW_HT_3BUF(k_tile, B_EVEN_AT_HT, B_TRI_AT_HT, true, true,
                                    (in_grp == 0), grp_idx);
            adv_grp();
            stage_sync(1);
            COMPUTE_TILE_GW_HT_3BUF(k_tile + 1, B_ODD_AT_HT, B_EVEN_AT_HT, true, true,
                                    (in_grp == 0), grp_idx);
            adv_grp();
            stage_sync(1);
            COMPUTE_TILE_GW_HT_3BUF(k_tile + 2, B_TRI_AT_HT, B_ODD_AT_HT, false, false,
                                    (in_grp == 0), grp_idx);
            adv_grp();
            stage_sync_drain();
            COMPUTE_TILE_GW_HT_3BUF(k_tile + 3, B_EVEN_AT_HT, B_TRI_AT_HT, false, false,
                                    (in_grp == 0), grp_idx);
        } else if constexpr (kRem == 3) {
            stage_sync(1);
            COMPUTE_TILE_GW_HT_3BUF(k_tile, B_EVEN_AT_HT, B_TRI_AT_HT, true, true,
                                    (in_grp == 0), grp_idx);
            adv_grp();
            stage_sync(1);
            COMPUTE_TILE_GW_HT_3BUF(k_tile + 1, B_ODD_AT_HT, B_EVEN_AT_HT, false, false,
                                    (in_grp == 0), grp_idx);
            adv_grp();
            stage_sync_drain();
            COMPUTE_TILE_GW_HT_3BUF(k_tile + 2, B_TRI_AT_HT, B_ODD_AT_HT, false, false,
                                    (in_grp == 0), grp_idx);
        } else {
            // kRem == 2
            stage_sync(1);
            COMPUTE_TILE_GW_HT_3BUF(k_tile, B_EVEN_AT_HT, B_TRI_AT_HT, false, false,
                                    (in_grp == 0), grp_idx);
            adv_grp();
            stage_sync_drain();
            COMPUTE_TILE_GW_HT_3BUF(k_tile + 1, B_ODD_AT_HT, B_EVEN_AT_HT, false, false,
                                    (in_grp == 0), grp_idx);
        }
    } else {
        int k_tile = 0;
        int in_grp = 0;
        int grp_idx = 0;
        for (; k_tile + 2 < k_tiles; k_tile += 2) {
            stage_sync(1);
            LOAD_A_TILE_PAIR_HT(
                (((k_tile + 2) % kAStages) * kAStageBytes),
                (k_tile + 2) * BLOCK_K);

            const bool gw_boundary = (k_tile > 0 && in_grp == 0);
            COMPUTE_TILE_GW_HT(k_tile, B_EVEN_AT_HT, gw_boundary, grp_idx);
            LOAD_B_TILE_HT(k_tile + 2, B_EVEN_AT_HT);

            stage_sync(1);
            if (k_tile + 3 < k_tiles) {
                LOAD_A_TILE_PAIR_HT(
                    (((k_tile + 3) % kAStages) * kAStageBytes),
                    (k_tile + 3) * BLOCK_K);
            }
            COMPUTE_TILE_GW_HT(k_tile + 1, B_ODD_AT_HT, false, grp_idx);
            if (k_tile + 3 < k_tiles) {
                LOAD_B_TILE_HT(k_tile + 3, B_ODD_AT_HT);
            }
            in_grp += 2;
            if (in_grp == K_IN_ITERS) {
                in_grp = 0;
                ++grp_idx;
            }
        }

        // Epilogue: drain the last 1-2 tiles (loads already issued)
        {
            const int remaining_tiles = k_tiles - k_tile;
            if (remaining_tiles >= 1) {
                if (remaining_tiles == 2) {
                    stage_sync(1);
                } else {
                    stage_sync_drain();
                }
                const bool gw_boundary = (k_tile > 0 && in_grp == 0);
                COMPUTE_TILE_GW_HT(k_tile, B_EVEN_AT_HT, gw_boundary, grp_idx);
                ++k_tile;
                if (k_tile < k_tiles) {
                    stage_sync_drain();
                    COMPUTE_TILE_GW_HT(k_tile, B_ODD_AT_HT, false, grp_idx);
                }
            }
        }
    }
    #undef COMPUTE_K_PAIR_A128_HT
    #undef COMPUTE_TILE_A128_HT
    #undef COMPUTE_M_A128_HT
    #undef READ_A_K128_HT
    #undef LOAD_A_K128_HT
    }
    #undef COMPUTE_M_GW_HT_3BUF
    #undef COMPUTE_TILE_GW_HT_3BUF
    #undef B_TRI_AT_HT

    constexpr bool kPlaneReturn = kPlanes && kS64HT && kDirectScatter && kInt8Combine &&
        kBand64 && kPackedScale && !kFp8Return && !kFixedScale;
    if constexpr (kPlanes && !kPlaneReturn) unified_pair32::restore_columns<false>(acc);

    // =========================================================================
    // Dequant and output: acc * s_last(row) * col_scale -> BF16
    // =========================================================================
    if constexpr (kDirectScatter) {
        asm volatile("" : "+s"(matrixB_scale));
    }
    const bool full_block_valid =
        (m_block_start + BLOCK_M <= M) && (valid_m_u >= BLOCK_M);

    // Column scales are m-loop invariant: hoist them out (one float4 load per
    // fragment instead of four scalar loads or per-row loads).
    if constexpr (kScalePrefetch) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if constexpr (kS64HT)
            asm volatile("" : "+v"(b_even0.i32x4), "+v"(b_even1.i32x4),
                          "+v"(b_even2.i32x4), "+v"(b_even3.i32x4));
    }
    float col_scale[kNFragments][kMmacVgprs];
    #pragma unroll
    for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
        const int col_base = n_block_start +
                             warp_id * kNFragments * kMmacCols +
                             fragment_column(n_frag, lane_group);
        float4 cs;
        if (kScalePrefetch && (kS64HT || n_frag < kNFragments / 2)) {
            // The third slot of the final K pair is B_EVEN in the K128 path.
            const auto& saved = n_frag == 0 ? b_even0 : n_frag == 1 ? b_even1 :
                                n_frag == 2 ? b_even2 : b_even3;
            cs = __builtin_bit_cast(float4, saved.i32x4);
        } else {
            cs = unified_pair32::load_scale4<float4>(matrixB_scale + col_base);
        }
        col_scale[n_frag][0] = cs.x;
        col_scale[n_frag][1] = cs.y;
        col_scale[n_frag][2] = cs.z;
        col_scale[n_frag][3] = cs.w;
    }

    if constexpr (kPlaneReturn) {
        #pragma unroll
        for (int f = 0; f < kNFragments; f += 2)
            unified_pair32::split_scales(col_scale[f], col_scale[f + 1]);
    }
    constexpr bool kMmacReturnOrder = !kIsInt8 && !kFp8Return && !kFixedScale && use_mmac_return_order(N, K);
#if defined(__gfx938__)
    if constexpr (!kDirectScatter && !kIsInt8 && kNFragments * kMmacCols == 64) {
        if (combine_return != HTCombineReturn::Bf16) {
            // Each wave already owns an entire 64-column return group.
            // Reduce its peak and write from accumulators without BF16 scratch.
            constexpr float qmax = 127.0f;
            const int first_column = n_block_start + warp_id * 64;
            const uint32_t scale_offset = packed_return_scale_offset(N, first_column / 64);
            const uint32_t return_column = first_column + packed_return_payload_padding(first_column);
            #pragma unroll
            for (int m = 0; m < kMSubtiles; ++m) {
                const int row = m * kMmacRows + lane_row;
                if (row < valid_m_u) {
                    const float row_scale = SMEM_SCALE_ROW(m)[0];
                    float peak = 0.0f;
                    #pragma unroll
                    for (int f = 0; f < kNFragments; ++f) {
                        #pragma unroll
                        for (int j = 0; j < kMmacVgprs; ++j) {
                            acc[m][f][j] = (acc[m][f][j] * row_scale) * col_scale[f][j];
                            peak = fmaxf(peak, fabsf(acc[m][f][j]));
                        }
                    }
                    auto* dst = smem_dst_row_ptr[row];
                    peak = fmaxf(peak, __shfl_xor(peak, 16, 64));
                    peak = fmaxf(peak, __shfl_xor(peak, 32, 64));
                    const float inverse = peak > 0.0f ? qmax * __frcp_rn(peak) : 0.0f;
                    if (lane_group == 0)
                        *reinterpret_cast<float*>(dst + scale_offset) = peak * (1.0f / qmax);
                    vec4_u32 packed_group;
                    #pragma unroll
                    for (int f = 0; f < kNFragments; ++f) {
                        const uint32_t packed = pack_ht_return_four(
                            acc[m][f][0] * inverse, acc[m][f][1] * inverse,
                            acc[m][f][2] * inverse, acc[m][f][3] * inverse);
                        if constexpr (kMmacReturnOrder) {
                            packed_group[f] = packed;
                        } else {
                            const uint32_t offset = return_column + fragment_column(f, lane_group);
                            *reinterpret_cast<uint32_t*>(dst + offset) = packed;
                        }
                    }
                    if constexpr (kMmacReturnOrder) {
                        *reinterpret_cast<vec4_u32*>(dst + return_column + lane_group * 16) = packed_group;
                    }
                }
            }
            return;
        }
    }
#endif
    if constexpr (kDirectScatter && kInt8Combine) {
        uint32_t epi_tid = threadIdx.x - math_warp_offset;
        asm volatile("" : "+v"(epi_tid));
        const int warp_id = broadcast_lane0(epi_tid / kWarpSize);
        const int lane_id = epi_tid % kWarpSize;
        const int lane_row = lane_id & 15;
        const int lane_group = lane_id >> 4;
        // The 16-wave tile scatters one M16 subtile per band to fit LDS.
        using CombineLayout = Int8CombineLayoutHT<N, BLOCK_N, NUM_WARPS, kALdsCapacityBytes>;
        static_assert(kNFragments == 4 && CombineLayout::kSupported,
                      "unsupported group-64 combine layout");
        constexpr bool kFixedUnitReturn = kFixedScale && !kFp8Return;
        constexpr bool kWideBand = kFixedUnitReturn && kPairA128;
        static_assert(!kBand64 || ((kFullRowMode || kFixedScale) && kPairA128 &&
            ((BLOCK_N == 768 && NUM_WARPS == 12) ||
             (kExternalAProducer && BLOCK_N == 512 && NUM_WARPS == 8))));
        constexpr bool kLargeBand = kWideBand || kBand64;
        constexpr int kBandSubtiles = kLargeBand ? 4 : CombineLayout::kBandRows / kMmacRows;
        constexpr int kBandRows = kBandSubtiles * kMmacRows;
        constexpr int kNumBands = (kMSubtiles + kBandSubtiles - 1) / kBandSubtiles;
        // S64 streams each MMAC lane directly. Only the per-row scales need staging.
        constexpr bool kDirectInt8Return = kS64HT && kBand64;
        // A short tile may have more than one incomplete M16 panel.
        constexpr bool kOnlyLastPartial = kS64HT && kMSubtiles >= 3;
        constexpr int kBandStrideI8 = kLargeBand ? BLOCK_N : CombineLayout::kBandStride;
        static_assert(!kLargeBand || BLOCK_N % 128 == 0);
        auto band_offset = [](int row, int column) {
            // Keep each 16-byte vector contiguous. The row selects different
            // banks without paying padding on the 48 KiB wide band.
            if constexpr (kLargeBand) column ^= (row & 7) * 16;
            return row * kBandStrideI8 + column;
        };
        constexpr int kScaleStride = CombineLayout::kScaleStride;
        static_assert(kALdsCapacityBytes >=
                          kBandRows * kBandStrideI8 +
                              ((kFixedUnitReturn || kBand64) ? 0 : kBandRows * kScaleStride * static_cast<int>(sizeof(float))),
                      "a_lds must hold the INT8 scatter band and any scales");
        constexpr int kRowsPerPass = 16;
        constexpr int kScatterPasses = kBandRows / kRowsPerPass;
        using vec4i = __attribute__((__vector_size__(16))) int32_t;
        int8_t* const band_lds = reinterpret_cast<int8_t*>(a_lds);
        float* const scale_lds = kBand64
            ? return_scale_lds
            : reinterpret_cast<float*>(a_lds + kBandRows * kBandStrideI8);

        // Prevent LLVM from hoisting scatter index arithmetic above the L2 K-loop
        // (keeping extra VGPRs live across the 3-buf B register ring).
        int scatter_tid = static_cast<int>(epi_tid);
        asm volatile("" : "+v"(scatter_tid));
        const int s_warp_id = scatter_tid >> 6;
        const int s_lane_id = scatter_tid & 63;

        const int r_off0 = CombineLayout::scatter_row(s_warp_id, s_lane_id);
        const int c_off0 = CombineLayout::scatter_chunk(s_warp_id, s_lane_id);
        const int valid_rows = (valid_m_u < M) ? valid_m_u : M;
        constexpr bool kInterleavedReturnScales = kInterleavedReturnTileN > 0;
        // For groupwise Step5 the 512/1024-column GEMM tiles can straddle
        // a 768-column wire tile. Locate each 16-byte store independently.
        constexpr bool kGroupwisePacked = kInterleavedReturnScales && !kFullRowMode && !kFixedScale;
        static_assert(!kGroupwisePacked || (N == 4096 && K == 1536 && !kIsInt8 && !kPackedScale &&
                      (BLOCK_N == 512 || BLOCK_N == 1024) && !kFp8Return && !kBand64));
        constexpr bool kCrossTile = kGroupwisePacked ||
            (kFixedScale && kFp8Return && BLOCK_N != kInterleavedReturnTileN);
        static_assert(!kInterleavedReturnScales || kInterleavedReturnTileN == kReturnTileColumns);
        int dst_payload_base = n_block_start;
        if constexpr (kInterleavedReturnScales)
            dst_payload_base += (n_block_start / kInterleavedReturnTileN) * static_cast<int>(kReturnScaleStride);
        const int column = n_block_start + c_off0 * 16;
        const int dst_byte_col = kCrossTile
            ? column + packed_return_payload_padding(column) : dst_payload_base + c_off0 * 16;
        // A single-tile writer puts the scales immediately after its payload.
        // A cross-tile writer computes the position for each scale vector.
        const int dst_scale_base = kInterleavedReturnScales
            ? dst_payload_base + BLOCK_N : N + n_block_start / 16;
        auto scale_store_offset = [&](int vec) {
            if constexpr (kCrossTile)
                return packed_return_scale_offset(N, n_block_start / 64 + vec * 4);
            else
                return static_cast<uint32_t>(dst_scale_base + vec * 16);
        };

        auto epi_barrier = [&]() {
            if constexpr (kAllWaveBarrier)
                wait_lgkmcnt0_all_barrier_ht();
            else
                wait_lgkmcnt0_subset_barrier_ht(p_bar_count, p_bar_sense, NUM_WARPS);
        };

        auto pack_int8 = [](FloatPair low, FloatPair high) {
            const auto rounded_byte = [](float value) {
                float q = fminf(fmaxf(value, -127.0f), 127.0f);
                asm("v_add_f32 %0, %0, %1" : "+v"(q) : "v"(0x1.8p23f));
                return __builtin_bit_cast(uint32_t, q);
            };
            const uint32_t q01 = __builtin_amdgcn_perm(
                rounded_byte(low[1]), rounded_byte(low[0]), 0x00000400u);
            const uint32_t q23 = __builtin_amdgcn_perm(
                rounded_byte(high[1]), rounded_byte(high[0]), 0x00000400u);
            return __builtin_amdgcn_perm(q23, q01, 0x05040100u);
        };
        // S64: the peak is computed from these same row values, per 64
        // columns. A nonzero finite peak maps to 127; a zero group uses
        // multiplier 0. Both endpoints are at least half a unit from
        // rounding out of range. Extract signed low bytes in column order.
        auto pack_s64_return = [](FloatPair low, FloatPair high, FloatPair factor) {
            const FloatPair bias{0x1.8p23f, 0x1.8p23f};
            asm("v_pk_fma_f32 %0, %0, %2, %3\n\t"
                "v_pk_fma_f32 %1, %1, %2, %3"
                : "+&v"(low), "+&v"(high) : "v"(factor), "v"(bias));
            // Cast each complete pair before selecting lanes. A bit-cast
            // of a vector element lvalue may select element zero on DTK.
            using Bits2 = uint32_t __attribute__((vector_size(8)));
            const Bits2 lo = __builtin_bit_cast(Bits2, low);
            const Bits2 hi = __builtin_bit_cast(Bits2, high);
            const uint32_t q0 = lo[0], q1 = lo[1];
            const uint32_t q2 = hi[0], q3 = hi[1];
            const uint32_t q01 = __builtin_amdgcn_perm(q1, q0, 0x00000400u);
            const uint32_t q23 = __builtin_amdgcn_perm(q3, q2, 0x00000400u);
            return __builtin_amdgcn_perm(q23, q01, kPlaneReturn ? 0x05010400u : 0x05040100u);
        };

        // The direct return uses a separate scale table and never rewrites A.
        if constexpr (!kDirectInt8Return) epi_barrier();

        #pragma unroll
        for (int b = 0; b < kNumBands; ++b) {
            // Only the matching scheduler consumes the prefetched ticket.
            // The last band publishes it to the CTA before the next iteration.
            uint32_t next = 0;
            if (kS64HT && b == kNumBands - 1 && threadIdx.x == 0) {
                const uint64_t addr = reinterpret_cast<uint64_t>(next_cursor);
                const uint32_t one = 1;
                asm volatile("global_atomic_add %0, %1, %2, off glc" : "=v"(next) : "v"(addr), "v"(one) : "memory");
            }
            const int band_row_base = b * kBandRows;
            if constexpr ((!kFp8Return || DG_MEGA_QUANT_NOCLAMP) &&
                          kBand64 && (kS64HT || kMSubtiles % kBandSubtiles == 0) &&
                          kPackedScale && !kFixedUnitReturn) {
                // Make the two row reductions and reciprocals independent,
                // then consume each set of scaled registers in the pack loop.
                constexpr float qmax = kFp8Return ? 448.0f : 127.0f;
                #pragma unroll
                for (int sub = 0; sub < kBandSubtiles; sub += 2) {
                    float amax[2] = {};
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int m = b * kBandSubtiles + sub + i;
                        if (m >= kMSubtiles) continue;
                        #pragma unroll
                        for (int f = 0; f < kNFragments; ++f) {
                            #pragma unroll
                            for (int p = 0; p < 2; ++p) {
                                const int j = p * 2;
                                FloatPair pair{acc[m][f][j], acc[m][f][j + 1]};
                                const FloatPair weights{col_scale[f][j], col_scale[f][j + 1]};
                                // The accumulators have no consumers outside this
                                // epilogue. Reuse their registers for the scaled values.
                                asm("v_pk_mul_f32 %0, %0, %1" : "+&v"(pair) : "v"(weights));
                                acc[m][f][j] = pair[0];
                                acc[m][f][j + 1] = pair[1];
                                if constexpr (kPlaneReturn) {
                                    asm("v_max3_f32 %0, |%1|, |%2|, %0"
                                        : "+v"(amax[i]) : "v"(pair[0]), "v"(pair[1]));
                                } else {
                                    amax[i] = fmaxf(amax[i], fmaxf(fabsf(pair[0]), fabsf(pair[1])));
                                }
                            }
                        }
                    }
                    // Each half-wave reduces one of the two M16 panels.
                    // The first shuffle exchanges the other panel's local max.
                    const bool owns_second = (lane_id & 32) != 0;
                    const int owned = owns_second ? 1 : 0;
                    const float send = owns_second ? amax[0] : amax[1];
                    float peak = fmaxf(owns_second ? amax[1] : amax[0],
                                       __shfl_xor(send, 32, 64));
                    peak = fmaxf(peak, __shfl_xor(peak, 16, 64));
                    const int owned_m = b * kBandSubtiles + sub + owned;
                    const bool owned_valid =
                        owned_m < kMSubtiles && ((kOnlyLastPartial && owned_m + 1 < kMSubtiles) ||
                             full_block_valid || owned_m * kMmacRows + lane_row < valid_rows);
                    float owned_inv = 0.0f;
                    if (owned_valid) {
                        const float row_scale = kFixedScale ? fixed_ht_activation_unit : SMEM_SCALE_ROW(owned_m)[0];
                        if constexpr (kS64HT) {
                            owned_inv = (peak > 0.0f)
                                ? qmax * __frcp_rn(peak) : 0.0f;
                        } else {
                            owned_inv = (peak > 0.0f && row_scale != 0.0f)
                                ? (row_scale >= 0.0f ? qmax : -qmax) * __frcp_rn(peak) : 0.0f;
                        }
                        asm volatile("" : "+v"(owned_inv));
                        if ((lane_id & 16) == 0) {
                            const int row = (sub + owned) * kMmacRows + lane_row;
                            if constexpr (kDirectInt8Return) {
                                return_scale_lds[(band_row_base + row) * 16 + warp_id] = peak * row_scale;
                            } else {
                                scale_lds[row * kScaleStride + warp_id] = peak * fabsf(row_scale) * (1.0f / qmax);
                            }
                        }
                    }
                    const float peer_inv = __shfl_xor(owned_inv, 32, 64);
                    const float inv[2] = {
                        owns_second ? peer_inv : owned_inv,
                        owns_second ? owned_inv : peer_inv
                    };
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int m = b * kBandSubtiles + sub + i;
                        if (m >= kMSubtiles) continue;
                        if ((kOnlyLastPartial && m + 1 < kMSubtiles) || full_block_valid ||
                                m * kMmacRows + lane_row < valid_rows) {
                            const int row = (sub + i) * kMmacRows + lane_row;
                            const FloatPair multiplier{inv[i], inv[i]};
                            vec4_u32 packed_group;
                            #pragma unroll
                            for (int f = 0; f < kNFragments; ++f) {
                                const int lo = kPlaneReturn ? (f & ~1) : f;
                                const int hi = kPlaneReturn ? (f | 1) : f;
                                const int j = kPlaneReturn ? (f & 1) * 2 : 0;
                                const int k = kPlaneReturn ? j : 2;
                                FloatPair low{acc[m][lo][j], acc[m][lo][j + 1]};
                                FloatPair high{acc[m][hi][k], acc[m][hi][k + 1]};
                                uint32_t pk;
                                if constexpr (kS64HT && !kFp8Return) {
                                    pk = pack_s64_return(low, high, multiplier);
                                } else {
                                    asm("v_pk_mul_f32 %0, %0, %2\n\t"
                                        "v_pk_mul_f32 %1, %1, %2"
                                        : "+&v"(low), "+&v"(high) : "v"(multiplier));
                                    if constexpr (kFp8Return) {
                                        const uint32_t lo = __builtin_hcu_cvt_pk_fp8_f32(low[0], low[1], 0u, false);
                                        pk = __builtin_hcu_cvt_pk_fp8_f32(high[0], high[1], lo, true);
                                    } else {
                                        pk = pack_int8(low, high);
                                    }
                                }
                                if constexpr (kDirectInt8Return) {
                                    packed_group[f] = pk;
                                } else {
                                    const int logical = warp_id * 64 + fragment_column(f, lane_group);
                                    const int column = kMmacReturnOrder ? mmac_return_column<Weight::paired>(logical) : logical;
                                    *reinterpret_cast<uint32_t*>(band_lds + band_offset(row, column)) = pk;
                                }
                            }
                            if constexpr (kDirectInt8Return) {
                                static_assert(kMmacReturnOrder);
                                const int column = warp_id * 64 + lane_group * 16;
                                const uint64_t addr = reinterpret_cast<uint64_t>(
                                    smem_dst_row_ptr[band_row_base + row]) + dst_payload_base + column;
                                asm volatile("global_store_dwordx4 %0, %1, off slc"
                                             :: "v"(addr), "v"(packed_group) : "memory");
                            }
                        }
                    }
                }
            } else {
            #pragma unroll
            for (int sub = 0; sub < kBandSubtiles; ++sub) {
                const int m_loop = b * kBandSubtiles + sub;
                const int lds_row = sub * kMmacRows + lane_row;
                if (m_loop < kMSubtiles &&
                    (full_block_valid || m_loop * kMmacRows + lane_row < valid_rows)) {
                    // Keep the scalar FP8 reduction for short M tails.
                    constexpr bool kPackedDynamicQuant =
                        !kIsInt8 && !kFixedUnitReturn && (kPackedScale || kS64HT) &&
                        (!kFp8Return || (kS64HT && kBand64) || BLOCK_M == kHTL2ScratchBlockM);
                    FloatPair scaled[kNFragments][2];
                    float inv_u;
                    if constexpr (kFixedUnitReturn) {
                        // Normalize signed INT8 return to 1/64 of the L1 activation unit.
                        inv_u = kFixedReturnInv;
                    } else {
                        const float input_scale = kFixedScale ? fixed_ht_activation_unit : SMEM_SCALE_ROW(m_loop)[0];
                        // Step5 folds the row into the accumulator before reduction.
                        const float row_scale = kGroupwisePacked ? 1.0f : input_scale;
                        float amax = 0.0f;
                        #pragma unroll
                        for (int f = 0; f < kNFragments; ++f) {
                            if constexpr (kGroupwisePacked) {
                                // Reuse the same scaled value for peak and packing.
                                // Preserve the register writer's (acc * row) * column order.
                                #pragma unroll
                                for (int i = 0; i < kMmacVgprs; ++i) {
                                    acc[m_loop][f][i] = (acc[m_loop][f][i] * input_scale) * col_scale[f][i];
                                    amax = fmaxf(amax, fabsf(acc[m_loop][f][i]));
                                }
                            } else if constexpr (kPackedDynamicQuant) {
                                #pragma unroll
                                for (int p = 0; p < 2; ++p) {
                                    const int i = p * 2;
                                    FloatPair values{acc[m_loop][f][i], acc[m_loop][f][i + 1]};
                                    const FloatPair weights{col_scale[f][i], col_scale[f][i + 1]};
                                    asm("v_pk_mul_f32 %0, %0, %1" : "+&v"(values) : "v"(weights));
                                    scaled[f][p] = values;
                                    amax = fmaxf(amax, fmaxf(fabsf(values[0]), fabsf(values[1])));
                                }
                            } else {
                                #pragma unroll
                                for (int i = 0; i < kMmacVgprs; ++i) {
                                    const float u = MmaT::to_float(acc[m_loop][f][i]) *
                                                    col_scale[f][i];
                                    amax = fmaxf(amax, fabsf(u));
                                }
                            }
                        }
                        // Reduce row amax across the 4 lane_groups holding this row's 64 cols.
                        amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
                        amax = fmaxf(amax, __shfl_xor(amax, 32, 64));
                        constexpr float qmax = kFp8Return ? 448.0f : 127.0f;
                        const float scale = kS64HT ? amax * row_scale : amax * fabsf(row_scale) * (1.0f / qmax);
                        if constexpr (kS64HT) {
                            inv_u = (amax > 0.0f)
                                ? (qmax * __frcp_rn(amax))
                                : 0.0f;
                        } else {
                            inv_u = (amax > 0.0f && row_scale != 0.0f)
                                ? ((row_scale >= 0.0f ? qmax : -qmax) * __frcp_rn(amax))
                                : 0.0f;
                        }
                        asm volatile("" : "+v"(inv_u));
                        if (lane_group == 0) {
                            scale_lds[lds_row * kScaleStride + warp_id] = scale;
                        }
                    }
                    #pragma unroll
                    for (int f = 0; f < kNFragments; ++f) {
                        const int local_col = warp_id * 64 + fragment_column(f, lane_group);
                        uint32_t pk;
                        if constexpr (kFixedUnitReturn) {
                            FloatPair low{acc[m_loop][f][0], acc[m_loop][f][1]};
                            FloatPair high{acc[m_loop][f][2], acc[m_loop][f][3]};
                            const FloatPair low_scale{col_scale[f][0], col_scale[f][1]};
                            const FloatPair high_scale{col_scale[f][2], col_scale[f][3]};
                            const FloatPair multiplier{inv_u, inv_u};
                            asm("v_pk_mul_f32 %0, %0, %2\n\t"
                                "v_pk_mul_f32 %1, %1, %3\n\t"
                                "v_pk_mul_f32 %0, %0, %4\n\t"
                                "v_pk_mul_f32 %1, %1, %4"
                                : "+&v"(low), "+&v"(high)
                                : "v"(low_scale), "v"(high_scale), "v"(multiplier));
                            pk = pack_int8(low, high);
                        } else if constexpr (kFp8Return && kPackedDynamicQuant && kBand64 &&
                                      DG_MEGA_QUANT_NOCLAMP) {
                            // Keep the row amax, reciprocal and conversion unchanged.
                            // Each packed lane multiplies one value of the same row.
                            FloatPair low = scaled[f][0];
                            FloatPair high = scaled[f][1];
                            const FloatPair multiplier{inv_u, inv_u};
                            asm("v_pk_mul_f32 %0, %0, %2\n\t"
                                "v_pk_mul_f32 %1, %1, %2"
                                : "+&v"(low), "+&v"(high) : "v"(multiplier));
                            const uint32_t lo = __builtin_hcu_cvt_pk_fp8_f32(low[0], low[1], 0u, false);
                            pk = __builtin_hcu_cvt_pk_fp8_f32(high[0], high[1], lo, true);
                        } else if constexpr (kFp8Return) {
                            float q[4];
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float v = kPackedDynamicQuant
                                    ? scaled[f][i / 2][i % 2]
                                    : MmaT::to_float(acc[m_loop][f][i]) * col_scale[f][i];
                                q[i] = quant_clamp<false>(v * inv_u, 448.0f);
                            }
                            const uint32_t lo = __builtin_hcu_cvt_pk_fp8_f32(q[0], q[1], 0u, false);
                            pk = __builtin_hcu_cvt_pk_fp8_f32(q[2], q[3], lo, true);
                        } else if constexpr (kPackedDynamicQuant) {
                            FloatPair low = scaled[f][0];
                            FloatPair high = scaled[f][1];
                            const FloatPair multiplier{inv_u, inv_u};
                            if constexpr (kS64HT && !kFp8Return) {
                                pk = pack_s64_return(low, high, multiplier);
                            } else {
                                asm("v_pk_mul_f32 %0, %0, %2\n\t"
                                    "v_pk_mul_f32 %1, %1, %2"
                                    : "+&v"(low), "+&v"(high) : "v"(multiplier));
                                pk = pack_int8(low, high);
                            }
                        } else if constexpr (!kIsInt8) {
                            // Shift into the FP32 binade with ULP=1. RNE then
                            // puts the signed INT8 bits in the mantissa low byte.
                            const auto quant = [&](int i) {
                                const float q = kGroupwisePacked
                                    ? acc[m_loop][f][i] * inv_u
                                    : acc[m_loop][f][i] * col_scale[f][i] * inv_u;
                                return fminf(fmaxf(q, -127.0f), 127.0f);
                            };
                            const auto rounded_byte = [&](int i) {
                                float q = quant(i);
                                asm volatile("v_add_f32 %0, %0, %1"
                                             : "+v"(q) : "v"(0x1.8p23f));
                                return __builtin_bit_cast(uint32_t, q);
                            };
                            const uint32_t q0 = rounded_byte(0);
                            const uint32_t q1 = rounded_byte(1);
                            const uint32_t q2 = rounded_byte(2);
                            const uint32_t q3 = rounded_byte(3);
                            const uint32_t q01 = __builtin_amdgcn_perm(q1, q0, 0x00000400u);
                            const uint32_t q23 = __builtin_amdgcn_perm(q3, q2, 0x00000400u);
                            pk = __builtin_amdgcn_perm(q23, q01, 0x05040100u);
                        } else {
                            const int32_t q0 = min(127, max(-127, __float2int_rn(MmaT::to_float(acc[m_loop][f][0]) * col_scale[f][0] * inv_u)));
                            const int32_t q1 = min(127, max(-127, __float2int_rn(MmaT::to_float(acc[m_loop][f][1]) * col_scale[f][1] * inv_u)));
                            const int32_t q2 = min(127, max(-127, __float2int_rn(MmaT::to_float(acc[m_loop][f][2]) * col_scale[f][2] * inv_u)));
                            const int32_t q3 = min(127, max(-127, __float2int_rn(MmaT::to_float(acc[m_loop][f][3]) * col_scale[f][3] * inv_u)));
                            pk =
                                (static_cast<uint32_t>(q0) & 0xffu) |
                                ((static_cast<uint32_t>(q1) & 0xffu) << 8) |
                                ((static_cast<uint32_t>(q2) & 0xffu) << 16) |
                                ((static_cast<uint32_t>(q3) & 0xffu) << 24);
                        }
                        *reinterpret_cast<uint32_t*>(
                            band_lds + band_offset(lds_row, kMmacReturnOrder
                                ? mmac_return_column<Weight::paired>(local_col) : local_col)) = pk;
                    }
                }
            }

            }

            if (kS64HT && b == kNumBands - 1 && threadIdx.x == 0) {
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                asm volatile("" : "+v"(next));
                *next_slot = next;
            }
            if constexpr (kDirectInt8Return) {
                if (b + 1 == kNumBands) {
                    constexpr int kVectors = BLOCK_N / 256;
                    const int row = scatter_tid / kVectors;
                    const int vec = scatter_tid % kVectors;
                    uint64_t dst = row < valid_rows
                        ? reinterpret_cast<uint64_t>(smem_dst_row_ptr[row]) + dst_scale_base + vec * 16 : 0;
                    asm volatile("" : "+v"(dst));
                    epi_barrier();
                    if (row < valid_rows) {
                        const auto scales = *reinterpret_cast<const vec4i*>(
                            return_scale_lds + row * 16 + vec * 4);
                        asm volatile("global_store_dwordx4 %0, %1, off slc"
                                     :: "v"(dst), "v"(scales) : "memory");
                    }
                }
                continue;
            }
            epi_barrier();

            if constexpr (kFixedUnitReturn) {
                // HT keeps its fixed quantization unit. Publish it in the
                // same scale slots as the dynamic INT8 writers in LL and BM64.
                static_assert(kInterleavedReturnScales && BLOCK_N % 256 == 0);
                constexpr int kPasses = (kBandRows + NUM_WARPS - 1) / NUM_WARPS;
                constexpr int kDataVecs = BLOCK_N / 16;
                constexpr int kScaleVecs = BLOCK_N / 256;
                const int32_t unit = __builtin_bit_cast(int32_t, fixed_ht_activation_unit / kFixedReturnInv);
                const vec4i scales{unit, unit, unit, unit};
                #pragma unroll
                for (int pass = 0; pass < kPasses; ++pass) {
                    const int offset = pass * NUM_WARPS + s_warp_id;
                    const int row = band_row_base + offset;
                    if (offset < kBandRows && row < valid_rows) {
                        const uint64_t dst = reinterpret_cast<uint64_t>(smem_dst_row_ptr[row]);
                        if (s_lane_id < kDataVecs) {
                            const int col = s_lane_id * 16;
                            const auto* src = reinterpret_cast<const vec4i*>(
                                band_lds + band_offset(offset, col));
                            const uint32_t column = n_block_start + col;
                            const uint32_t payload_offset = BLOCK_N == kInterleavedReturnTileN
                                ? dst_payload_base + col
                                : column + packed_return_payload_padding(column);
                            const vec4i packed = *src;
                            const uint64_t addr = dst + payload_offset;
                            asm volatile("global_store_dwordx4 %0, %1, off\n\t"
                                         :: "v"(addr), "v"(packed));
                        }
                        if (s_lane_id < kScaleVecs) {
                            const uint32_t group = n_block_start / 64 + s_lane_id * 4;
                            const uint64_t addr = dst + packed_return_scale_offset(N, group);
                            asm volatile("global_store_dwordx4 %0, %1, off\n\t"
                                         :: "v"(addr), "v"(scales));
                        }
                    }
                }
            } else if constexpr (kBand64 && kInterleavedReturnScales) {
                // A wave holds all 48 data vectors and the three scale
                // vectors for a row. They share one linear remote store.
                constexpr int kRowsPerWavePass = NUM_WARPS;
                constexpr int kWavePasses = (kBandRows + kRowsPerWavePass - 1) / kRowsPerWavePass;
                constexpr int kDataVecs = BLOCK_N / 16;
                constexpr int kScaleVecs = (BLOCK_N / 64) * sizeof(float) / 16;
                #pragma unroll
                for (int pass = 0; pass < kWavePasses; ++pass) {
                    const int offset = pass * kRowsPerWavePass + s_warp_id;
                    const int row = band_row_base + offset;
                    if (offset < kBandRows && row < valid_rows && s_lane_id < kDataVecs + kScaleVecs) {
                        const int col = s_lane_id * 16;
                        const char* src = s_lane_id < kDataVecs
                            ? reinterpret_cast<const char*>(band_lds + band_offset(offset, col))
                            : reinterpret_cast<const char*>(scale_lds + offset * kScaleStride) + col - BLOCK_N;
                        const vec4i packed = *reinterpret_cast<const vec4i*>(src);
                        const uint64_t dst = reinterpret_cast<uint64_t>(smem_dst_row_ptr[row]);
                        const uint64_t address = dst + dst_payload_base + col;
                        asm volatile("global_store_dwordx4 %0, %1, off slc"
                                     :: "v"(address), "v"(packed));
                    }
                }
            } else if constexpr (kLargeBand) {
                // Stream four 16-row passes to keep output vectors and peer
                // addresses from growing with the band size.
                #pragma unroll
                for (int pass = 0; pass < kScatterPasses; ++pass) {
                    const int r_in_band = r_off0 + pass * kRowsPerPass;
                    const int r_global = band_row_base + r_in_band;
                    constexpr bool kAllBandsComplete = BLOCK_M % kBandRows == 0;
                    const bool complete_band = kAllBandsComplete || (b + 1) * kBandRows <= BLOCK_M;
                    if ((full_block_valid && complete_band) || r_global < valid_rows) {
                        const vec4i packed = *reinterpret_cast<const vec4i*>(
                            band_lds + band_offset(r_in_band, c_off0 * 16));
                        const auto dst = reinterpret_cast<uint64_t>(smem_dst_row_ptr[r_global]);
                        const uint64_t addr = dst + static_cast<uint64_t>(dst_byte_col);
                        asm volatile("global_store_dwordx4 %0, %1, off"
                                     :: "v"(addr), "v"(packed));
                    }
                }
                if constexpr (kBand64) {
                    // Each scale wave writes one 16-row sub-band.
                    const int vec = s_lane_id & 3;
                    const int lds_row = s_warp_id * 16 + (s_lane_id >> 2);
                    const int row = band_row_base + lds_row;
                    if (s_warp_id < kBandSubtiles && vec < 3 && row < valid_rows) {
                        const vec4i scale = *reinterpret_cast<const vec4i*>(scale_lds + lds_row * kScaleStride + vec * 4);
                        const auto ptr = reinterpret_cast<uint64_t>(smem_dst_row_ptr[row]);
                        const uint64_t address = ptr + dst_scale_base + vec * 16;
                        asm volatile("global_store_dwordx4 %0, %1, off" :: "v"(address), "v"(scale));
                    }
                }
            } else if (full_block_valid && (b + 1) * (kGroupwisePacked ? kBandSubtiles : 2) <= kMSubtiles) {
                vec4i p[kScatterPasses];
                uint8_t* dst_p[kScatterPasses];
                #pragma unroll
                for (int pass = 0; pass < kScatterPasses; ++pass) {
                    const int r_in_band = r_off0 + pass * kRowsPerPass;
                    const int r_global = band_row_base + r_in_band;
                    p[pass] = *reinterpret_cast<const vec4i*>(
                        band_lds + band_offset(r_in_band, c_off0 * 16));
                    dst_p[pass] = smem_dst_row_ptr[r_global];
                }
                #pragma unroll
                for (int pass = 0; pass < kScatterPasses; ++pass) {
                    const uint64_t gaddr = reinterpret_cast<uint64_t>(dst_p[pass]) +
                                           static_cast<uint64_t>(dst_byte_col);
                    asm volatile("global_store_dwordx4 %0, %1, off\n\t"
                                 :: "v"(gaddr), "v"(p[pass]));
                }
                if constexpr (!kFixedUnitReturn) {
                    if (CombineLayout::writes_scale(s_warp_id, s_lane_id)) {
                        const int s_row = CombineLayout::scale_row(s_warp_id, s_lane_id);
                        const int s_vec = CombineLayout::scale_vec(s_lane_id);
                        const vec4i sv = *reinterpret_cast<const vec4i*>(
                            &scale_lds[s_row * kScaleStride + s_vec * 4]);
                        uint8_t* sp = smem_dst_row_ptr[band_row_base + s_row];
                        const uint64_t saddr = reinterpret_cast<uint64_t>(sp) + scale_store_offset(s_vec);
                        asm volatile("global_store_dwordx4 %0, %1, off\n\t"
                                     :: "v"(saddr), "v"(sv));
                    }
                }
            } else if (band_row_base < valid_rows) {
                #pragma unroll
                for (int pass = 0; pass < kScatterPasses; ++pass) {
                    const int r_in_band = r_off0 + pass * kRowsPerPass;
                    const int r_global = band_row_base + r_in_band;
                    if (r_global < valid_rows) {
                        const vec4i packed = *reinterpret_cast<const vec4i*>(
                            band_lds + band_offset(r_in_band, c_off0 * 16));
                        uint8_t* dp = smem_dst_row_ptr[r_global];
                        const uint64_t gaddr = reinterpret_cast<uint64_t>(dp) +
                                               static_cast<uint64_t>(dst_byte_col);
                        asm volatile("global_store_dwordx4 %0, %1, off\n\t"
                                     :: "v"(gaddr), "v"(packed));
                    }
                }
                if constexpr (!kFixedUnitReturn) {
                    if (CombineLayout::writes_scale(s_warp_id, s_lane_id)) {
                        const int s_row = CombineLayout::scale_row(s_warp_id, s_lane_id);
                        const int s_vec = CombineLayout::scale_vec(s_lane_id);
                        const int r_global = band_row_base + s_row;
                        if (r_global < valid_rows) {
                            const vec4i sv = *reinterpret_cast<const vec4i*>(
                                &scale_lds[s_row * kScaleStride + s_vec * 4]);
                            uint8_t* sp = smem_dst_row_ptr[r_global];
                            const uint64_t saddr = reinterpret_cast<uint64_t>(sp) + scale_store_offset(s_vec);
                            asm volatile("global_store_dwordx4 %0, %1, off\n\t"
                                         :: "v"(saddr), "v"(sv));
                        }
                    }
                }
            }

            if (b + 1 < kNumBands) {
                epi_barrier();
            }
        }
    } else if constexpr (kDirectScatter) {
        // D2 Step 2: Banded SMEM transpose direct scatter via dead a_lds.
        // Uses explicit ds_read_b64 for cached destination row pointers,
        // warp-aligned HSL bursts (zero /96 split-row warps), and issues
        // remote stores AFTER freeing band_lds so stores overlap next band.
        constexpr int kBandStrideBf16 = BLOCK_N + 8;
        static_assert(kALdsCapacityBytes >=
                          kMmacRows * kBandStrideBf16 * static_cast<int>(sizeof(hip_bfloat16)),
                      "a_lds must hold 16 rows x (BLOCK_N+8) BF16 for direct scatter");
        constexpr int kChunksPerRow = BLOCK_N / 8;  // 8 bf16 = 16B vec4i
        constexpr int kTotalLanes = NUM_WARPS * kWarpSize;
        static_assert((kTotalLanes % kChunksPerRow) == 0,
                      "NUM_WARPS*64 must be a multiple of BLOCK_N/8");
        constexpr bool kWarpAlignedBurst =
            (BLOCK_N == 768 && NUM_WARPS == 12) || (BLOCK_N == 512 && NUM_WARPS == 8);
        constexpr int kRowsPerPass =
            kWarpAlignedBurst ? 8 : (kTotalLanes / kChunksPerRow);
        static_assert((kMmacRows % kRowsPerPass) == 0,
                      "16 rows must divide evenly by kRowsPerPass");
        constexpr int kScatterPasses = kMmacRows / kRowsPerPass;
        using vec4i = __attribute__((__vector_size__(16))) int32_t;
        hip_bfloat16* const band_lds = reinterpret_cast<hip_bfloat16*>(a_lds);

        int r_off0, c_off0;
        if constexpr (BLOCK_N == 768 && NUM_WARPS == 12) {
            r_off0 = (warp_id < 8) ? warp_id : ((warp_id - 8) * 2 + (lane_id >> 5));
            c_off0 = (warp_id < 8) ? lane_id : (64 + (lane_id & 31));
        } else if constexpr (BLOCK_N == 512 && NUM_WARPS == 8) {
            r_off0 = warp_id;
            c_off0 = lane_id;
        } else {
            const int flat_tid = warp_id * kWarpSize + lane_id;
            r_off0 = flat_tid / kChunksPerRow;
            c_off0 = flat_tid % kChunksPerRow;
        }
        const int valid_rows = (valid_m_u < M) ? valid_m_u : M;
        const int dst_vec4_col = (n_block_start / 8) + c_off0;

        auto load_dst_ptr_lds = [&](int r_global) -> uint8_t* {
            uint64_t raw;
            const uint32_t lds_addr =
                smem_dst_row_ptr_lds + static_cast<uint32_t>(r_global) * 8u;
            asm volatile("ds_read_b64 %0, %1\n\t"
                         : "=v"(raw)
                         : "v"(lds_addr)
                         : "memory");
            return reinterpret_cast<uint8_t*>(raw);
        };

        auto epi_barrier = [&]() {
            if constexpr (kAllWaveBarrier)
                wait_lgkmcnt0_all_barrier_ht();
            else
                wait_lgkmcnt0_subset_barrier_ht(p_bar_count, p_bar_sense, NUM_WARPS);
        };

        // Pre-hoist s_last row scales before the band loop and use explicit
        // global_store_dwordx4 so LLVM emits zero s_waitcnt vmcnt(0) between bands.
        float row_scales[kMSubtiles];
        #pragma unroll
        for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
            row_scales[m_loop] =
                (full_block_valid || (m_loop * kMmacRows + lane_row < valid_rows))
                    ? SMEM_SCALE_ROW(m_loop)[0]
                    : 0.0f;
        }

        // Drain final K-tile a_lds reads before band 0 writes a_lds.
        epi_barrier();

        if (full_block_valid) {
            // Fast path (94%+ of 4K..16K tiles): 100% branch-free across all 8
            // bands, with remote global_store_dwordx4 BEFORE epi_barrier() so
            // SIInsertWaitcnts inserts ZERO s_waitcnt vmcnt(0) between bands and
            // HSL writes overlap epi_barrier() + next band's BF16 packing.
            #pragma unroll
            for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
                const float row_scale = row_scales[m_loop];
                #pragma unroll
                for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
                    const int local_col = warp_id * kNFragments * kMmacCols +
                                          fragment_column(n_frag, lane_group);
                    const float v0 = MmaT::to_float(acc[m_loop][n_frag][0]) * row_scale * col_scale[n_frag][0];
                    const float v1 = MmaT::to_float(acc[m_loop][n_frag][1]) * row_scale * col_scale[n_frag][1];
                    const float v2 = MmaT::to_float(acc[m_loop][n_frag][2]) * row_scale * col_scale[n_frag][2];
                    const float v3 = MmaT::to_float(acc[m_loop][n_frag][3]) * row_scale * col_scale[n_frag][3];
                    *reinterpret_cast<uint64_t*>(
                        band_lds + lane_row * kBandStrideBf16 + local_col) =
                        pack_bf16x4_ht(v0, v1, v2, v3);
                }
                epi_barrier();
                vec4i p[kScatterPasses];
                uint8_t* dst_p[kScatterPasses];
                #pragma unroll
                for (int pass = 0; pass < kScatterPasses; ++pass) {
                    const int r_in_band = r_off0 + pass * kRowsPerPass;
                    const int r_global = m_loop * kMmacRows + r_in_band;
                    p[pass] = *reinterpret_cast<const vec4i*>(
                        band_lds + r_in_band * kBandStrideBf16 + c_off0 * 8);
                    dst_p[pass] = smem_dst_row_ptr[r_global];
                }
                #pragma unroll
                for (int pass = 0; pass < kScatterPasses; ++pass) {
                    const uint64_t gaddr = reinterpret_cast<uint64_t>(dst_p[pass]) +
                                           static_cast<uint64_t>(dst_vec4_col) * 16ull;
                    asm volatile("global_store_dwordx4 %0, %1, off\n\t"
                                 :
                                 : "v"(gaddr), "v"(p[pass]));
                }
                if (m_loop + 1 < kMSubtiles) {
                    epi_barrier();
                }
            }
        } else {
            #pragma unroll
            for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
                const int band_row_base = m_loop * kMmacRows;
                if (band_row_base < valid_rows) {
                    if (band_row_base + lane_row < valid_rows) {
                        const float row_scale = row_scales[m_loop];
                        #pragma unroll
                        for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
                            const int local_col = warp_id * kNFragments * kMmacCols +
                                                  fragment_column(n_frag, lane_group);
                            const float v0 = MmaT::to_float(acc[m_loop][n_frag][0]) * row_scale * col_scale[n_frag][0];
                            const float v1 = MmaT::to_float(acc[m_loop][n_frag][1]) * row_scale * col_scale[n_frag][1];
                            const float v2 = MmaT::to_float(acc[m_loop][n_frag][2]) * row_scale * col_scale[n_frag][2];
                            const float v3 = MmaT::to_float(acc[m_loop][n_frag][3]) * row_scale * col_scale[n_frag][3];
                            *reinterpret_cast<uint64_t*>(
                                band_lds + lane_row * kBandStrideBf16 + local_col) =
                                pack_bf16x4_ht(v0, v1, v2, v3);
                        }
                    }
                }
                epi_barrier();
                if (band_row_base < valid_rows) {
                    #pragma unroll
                    for (int pass = 0; pass < kScatterPasses; ++pass) {
                        const int r_in_band = r_off0 + pass * kRowsPerPass;
                        const int r_global = band_row_base + r_in_band;
                        if (r_global < valid_rows) {
                            const vec4i packed = *reinterpret_cast<const vec4i*>(
                                band_lds + r_in_band * kBandStrideBf16 + c_off0 * 8);
                            uint8_t* dp = smem_dst_row_ptr[r_global];
                            const uint64_t gaddr = reinterpret_cast<uint64_t>(dp) +
                                                   static_cast<uint64_t>(dst_vec4_col) * 16ull;
                            asm volatile("global_store_dwordx4 %0, %1, off\n\t"
                                         :
                                         : "v"(gaddr), "v"(packed));
                        }
                    }
                }
                if (m_loop + 1 < kMSubtiles) {
                    epi_barrier();
                }
            }
        }
    } else {
        const int output_col_base = C_stride == BLOCK_N ? 0 : n_block_start;
        #pragma unroll
        for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
            if (m_loop * kMmacRows >= valid_m_u) break;
            const int row = m_block_start + m_loop * kMmacRows + lane_row;
            if (!full_block_valid &&
                (row >= M || m_loop * kMmacRows + lane_row >= valid_m)) {
                continue;
            }
            const float row_scale = SMEM_SCALE_ROW(m_loop)[0];  // slot 0 = s_last
            #pragma unroll
            for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
                const int col_base = output_col_base +
                                     warp_id * kNFragments * kMmacCols +
                                     fragment_column(n_frag, lane_group);
                const float v0 = MmaT::to_float(acc[m_loop][n_frag][0]) * row_scale * col_scale[n_frag][0];
                const float v1 = MmaT::to_float(acc[m_loop][n_frag][1]) * row_scale * col_scale[n_frag][1];
                const float v2 = MmaT::to_float(acc[m_loop][n_frag][2]) * row_scale * col_scale[n_frag][2];
                const float v3 = MmaT::to_float(acc[m_loop][n_frag][3]) * row_scale * col_scale[n_frag][3];
                *reinterpret_cast<uint64_t*>(
                    MatrixC + static_cast<int64_t>(row) * C_stride + col_base) =
                    pack_bf16x4_ht(v0, v1, v2, v3);
            }
        }
    }

    #undef B_EVEN_AT_HT
    #undef B_ODD_AT_HT
    #undef LOAD_A_TILE_PAIR_HT
    #undef LOAD_B_FRAG_GW_HT
    #undef LOAD_B_TILE_HT
    #undef MFMA_M_BLOCK_GW_HT
    #undef COMPUTE_M_GW_HT
    #undef COMPUTE_TILE_GW_HT_LEGACY
    #undef COMPUTE_TILE_GW_HT
    #undef SMEM_SCALE_ROW
    #undef RESCALE_GW_M
    #undef RESCALE_GW
}

// ===========================================================================
// Dedicated BLOCK_M=256 GEMM for split-HT (gfx938), L1 SwiGLU+quant variant.
//
// Warp layout: 8 math warps (like the proven BM128/8-warp mapping); each
// warp covers ALL 256 rows (16 M-subtiles) x 32 N columns, holding
// acc[16][2] = 128 acc VGPRs.  The earlier 16-warp 2x8-panel variant kept
// acc at 64 VGPRs but fetched every B tile twice (both panels share the
// same 32-col set) and measured ~2.3x slower than BM128 at 16384 tokens.
// Fewer math warps also raise the per-thread VGPR budget (768-thread
// launch -> up to 256 VGPR/thread), which acc[16][2] needs.
//
// BM256-specific structure:
//   - A-LDS is 2-stage (32KB; 3 stages would not fit LDS with the other
//     kernel buffers).  Each warp issues TWO matrix_load_64x16 ops per
//     stage: subtiles w*16 and w*16+128.
//   - Pipeline: A prefetch depth 1 / B depth 2.  Stage s((k+1)&1) is only
//     refilled after the top-of-tile barrier guarantees every warp's
//     compute(k-1) reads are done; vmcnt(2) at the barrier drains the two
//     A(k+1) matrix_loads while allowing the newest B(k+2) pair to stay
//     in flight.
//   - B tiles are fetched once per column set (8 warps x 32 cols = 256).
//
// Epilogue: identical SwiGLU + group quant to the BM128 variant; every
// warp owns all 16 row subtiles.  smem_amax holds NUM_WARPS*BLOCK_M =
// 8*256 = 2048 floats (8KB).
// ===========================================================================
template <int32_t N, int K,
          int BLOCK_N = 256, int BLOCK_K = 64,
          bool kIsInt8 = false>
__device__ void gemm_ht_tile_bm256_bk64_silu_quant(
    const char* __restrict__ matrixA,
    const char* __restrict__ matrixB_w6,
    int expert_b_base,
    const float* __restrict__ matrixA_scale,
    const float* __restrict__ matrixB_scale,
    const int32_t tile_m,
    const int32_t tile_n,
    const int32_t valid_m,
    const int32_t M,
    const uint32_t math_warp_offset,
    uint8_t* __restrict__ l2_token_out,
    float* __restrict__ l2_sf,
    const int32_t m_idx,
    const int32_t sf_stride,
    const int32_t ih,
    float* __restrict__ smem_amax,
    char* a_lds,
    volatile uint32_t* p_bar_count,
    volatile uint32_t* p_bar_sense,
    const float activation_clamp,
    const bool fast_math)
{
    constexpr int kMmacRows = 16;
    constexpr int kMmacCols = 16;
    constexpr int kMmacVgprs = 4;
    constexpr int BLOCK_M = 256;
    // 16 math warps, N-split: each warp owns a distinct 16-col set
    // (1 fragment) and computes ALL 256 rows (16 subtiles), so
    // acc[16][1] = 64 VGPRs -- same per-lane accumulator profile as the
    // proven BM128 kernel.  B is loaded once per column set: the old
    // 2x8 M-panel layout duplicated every B tile (2x GMEM/L2 traffic),
    // and the 8-warp all-rows variant needed acc[16][2] = 128 regs and
    // spilled ~932B/thread (456ms @16384).
    constexpr int NUM_WARPS = 16;
    static_assert(BLOCK_M % kMmacRows == 0 && BLOCK_N % (NUM_WARPS * kMmacCols) == 0 &&
                  BLOCK_K % 64 == 0 && N % kMmacCols == 0,
                  "tile dims must divide evenly by the MMA fragment sizes");
    constexpr int kMSubtiles = BLOCK_M / kMmacRows;      // 16
    constexpr int kK64Tile = 64;
    constexpr int kNFragments = BLOCK_N / (NUM_WARPS * kMmacCols);  // 1
    constexpr int kAStageBytes = BLOCK_M * BLOCK_K;    // 16KB
    constexpr int kAStages = 2;
    constexpr int kALdsTileBytes = kMmacRows * BLOCK_K;        // 1KB
    constexpr int kALdsRowPairStride = 128;

    static_assert(BLOCK_K == kK64Tile, "BM256 path expects BK=64");
    static_assert(kNFragments == 1, "BM256 path expects BN=256 (1 frag/warp)");
    static_assert(NUM_WARPS * kNFragments * 8 == BLOCK_N / 2,
                  "warps must exactly cover the SwiGLU output width");
    constexpr int kGS = BLOCK_N / 2;  // one group per call's output width

    // stage_sync leaves the newest 2 loads (the B(k+1) pair) in flight across
    // the barrier; s_barrier only waits for wave arrival, not the counters.
    // stage_sync_drain is for the last tile, whose own loads must all be
    // resident before compute.
    auto stage_sync = [&]() { wait_vmcnt_all_barrier_ht<2>(); };
    auto stage_sync_drain = [&]() { wait_vmcnt_all_barrier_ht<0>(); };

    const uint32_t math_tid = threadIdx.x - math_warp_offset;
    const int warp_id = broadcast_lane0(math_tid / kWarpSize);   // 0..15
    const int lane_id = math_tid % kWarpSize;
    const int lane_row = lane_id & 15;
    const int lane_group = lane_id >> 4;
    const int n_warp = warp_id;                 // 0..15: N-column owner

    const int n_block_start = tile_n * BLOCK_N;
    const int m_block_start = tile_m * BLOCK_M;
    const int k_tiles = K / BLOCK_K;
    const int b_n_tiles = N / kMmacCols;

    // Each warp matrix_loads exactly one 16-row subtile (w*16); 16 warps
    // cover all 256 rows.
    const int a_lds_base_addr = static_cast<int>(reinterpret_cast<size_t>(a_lds));
    const int a_load_m0 = warp_id * kMmacRows;
    const int a_lds_write_bytes0 = a_load_m0 * BLOCK_K;

    // N base for this warp (each warp owns a distinct 16-col set)
    const int logical_n_base =
        n_block_start + n_warp * kNFragments * kMmacCols + (lane_id & 15);

    using MmaT = GemmMmaTraits<kIsInt8>;
    typename MmaT::acc_t acc[kMSubtiles][kNFragments];
    #pragma unroll
    for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
        #pragma unroll
        for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
            acc[m_loop][n_frag] = MmaT::zero();
        }
    }

    const int a_lane_row_pair = (lane_id & 15) >> 1;
    const int a_lane_col_group = lane_id >> 4;
    const int a_col_swizzle = (a_lane_row_pair + a_lane_col_group) & 3;
    const int a_lane_odd_k = (lane_id & 1) * kK64Tile;

    BOperandHT b_even0, b_even1;
    BOperandHT b_odd0, b_odd1;

    #define B_EVEN_AT_BM256(IDX) ((IDX) == 0 ? b_even0 : b_even1)
    #define B_ODD_AT_BM256(IDX) ((IDX) == 0 ? b_odd0 : b_odd1)

    const char* a_ptr_base0 =
        matrixA + static_cast<int64_t>(m_block_start + a_load_m0) * K;

    // One matrix_load per warp per stage: subtile w*16.
    #define LOAD_A_TILE_BM256(STAGE_BASE, K_OFFSET) \
        do { \
            const char* a0 = a_ptr_base0 + static_cast<int64_t>(K_OFFSET); \
            vec4_u32 srsrc0 = make_matrix_resource_ht(a0, K); \
            MATRIX_LOAD_64X16_B8_T_LDS_HT((STAGE_BASE) + a_lds_write_bytes0, srsrc0); \
        } while (0)

    #define LOAD_B_TILE_BM256(KT, B_SEL) \
        do { \
            _Pragma("unroll") \
            for (int n_frag = 0; n_frag < kNFragments; ++n_frag) { \
                const int logical_n = logical_n_base + n_frag * kMmacCols; \
                const int n_band = logical_n / kMmacCols; \
                const int n_inner = logical_n & (kMmacCols - 1); \
                const int b_k = (KT) * BLOCK_K + lane_group * 16; \
                const int b_k_band = b_k / kK64Tile; \
                const int b_k_mid = (b_k & (kK64Tile - 1)) / 16; \
                const int b_k_inner = b_k & 15; \
                const int b_tile = \
                    (b_k_band * b_n_tiles + n_band) * 4 + b_k_mid; \
                const int b_offset = expert_b_base + \
                    (b_tile * kMmacCols + n_inner) * 16 + b_k_inner; \
                /* Plain compiler-visible vector load.  The inline-asm \
                   buffer_load_dwordx4 used by the BM128 path miscompiled \
                   under this 16-warp/1024-thread instantiation (B operand \
                   regs came back overwritten with stale data incl. 0x80 \
                   FNUZ-NaN bytes), so keep the plain load here. */ \
                B_SEL(n_frag).i32x4 = *reinterpret_cast<const vec4_i32*>( \
                    matrixB_w6 + b_offset); \
            } \
        } while (0)

    // Compute one K-tile from stage (KT & 1): all 16 subtiles live in the
    // shared 16KB stage.  Same proven 2-slot A-frag ping-pong as BM128.
    #define COMPUTE_TILE_BM256(KT, B_SEL) \
        do { \
            const int a_stage_base_c = a_lds_base_addr + \
                ((KT) & 1) * kAStageBytes; \
            AOperandHT a_regs[2]; \
            DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, 0, a_regs[0]); \
            wait_lgkmcnt_zero_ht(); \
            wait_vmcnt5_zero_ht(); \
            _Pragma("unroll") \
            for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) { \
                const int compute_slot = m_loop & 1; \
                const int load_slot = compute_slot ^ 1; \
                if (m_loop + 1 < kMSubtiles) { \
                    DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, m_loop + 1, \
                                              a_regs[load_slot]); \
                } \
                _Pragma("unroll") \
                for (int n_frag = 0; n_frag < kNFragments; ++n_frag) { \
                    const BOperandHT& b_reg = B_SEL(n_frag); \
                    acc[m_loop][n_frag] = MmaT::mma( \
                        a_regs[compute_slot].fp8x8[0], b_reg.fp8x8[0], \
                        acc[m_loop][n_frag]); \
                    acc[m_loop][n_frag] = MmaT::mma( \
                        a_regs[compute_slot].fp8x8[1], b_reg.fp8x8[1], \
                        acc[m_loop][n_frag]); \
                } \
                if (m_loop + 1 < kMSubtiles) { \
                    wait_lgkmcnt_zero_ht(); \
                } \
            } \
        } while (0)

    // =========================================================================
    // Prologue: A(0)->s0, B(0)->even, B(1)->odd (B kept two tiles deep).
    // =========================================================================
    LOAD_A_TILE_BM256(a_lds_base_addr, 0);
    LOAD_B_TILE_BM256(0, B_EVEN_AT_BM256);
    if (k_tiles > 1) {
        LOAD_B_TILE_BM256(1, B_ODD_AT_BM256);
    }

    // =========================================================================
    // Main loop: 2-stage A pipeline, one barrier per K-tile.  The barrier at
    // the top of iteration k guarantees all warps finished compute(k-1), so
    // stage s((k+1)&1) is safe to refill with A(k+1).
    // =========================================================================
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        // vmcnt(2) leaves the B(k+1) pair (the newest ops) in flight and
        // drains A(k); on the last tile no B(k+1) was issued, so A(k) would
        // be among the two newest and could stay unlanded -- drain fully.
        if (k_tile + 1 < k_tiles) {
            stage_sync();
        } else {
            stage_sync_drain();
        }
        if (k_tile + 1 < k_tiles) {
            LOAD_A_TILE_BM256(
                a_lds_base_addr + (((k_tile + 1) & 1) * kAStageBytes),
                (k_tile + 1) * BLOCK_K);
        }
        if (k_tile & 1) {
            COMPUTE_TILE_BM256(k_tile, B_ODD_AT_BM256);
        } else {
            COMPUTE_TILE_BM256(k_tile, B_EVEN_AT_BM256);
        }
        if (k_tile + 2 < k_tiles) {
            if (k_tile & 1) {
                LOAD_B_TILE_BM256(k_tile + 2, B_ODD_AT_BM256);
            } else {
                LOAD_B_TILE_BM256(k_tile + 2, B_EVEN_AT_BM256);
            }
        }
    }

    // =========================================================================
    // Fused SwiGLU + group-wise FP8 quant epilogue (full-tile mapping)
    // Fragment (m_loop, n_frag): row = m_block_start + m_loop*16 +
    // lane_row; raw cols n_warp*32 + n_frag*16 + lane_group*4.
    // =========================================================================
    constexpr int kOutPerWarp = kNFragments * 8;         // 16 out cols
    static_assert(kGS % kOutPerWarp == 0, "quant group must cover a whole number of warps");
    constexpr int kWarpsPerGroup = kGS / kOutPerWarp;    // 8 = NUM_WARPS
    const int out_base = tile_n * (BLOCK_N / 2);
    const int group_warp_base = 0;                       // all warps, one group
    const int group_idx = out_base / kGS;                // == tile_n

    constexpr int kFragHalf = (kNFragments + 1) / 2;
    float part[kMSubtiles];
    uint64_t silu_pk[kMSubtiles][kNFragments];
    #pragma unroll
    for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) part[m_loop] = 0.0f;
    #pragma unroll
    for (int half = 0; half * kFragHalf < kNFragments; ++half) {
        #pragma unroll
        for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
            const int row_local = m_loop * kMmacRows + lane_row;
            const int row_blk = row_local;
            const int row = m_block_start + row_blk;
            const bool row_ok = (row_blk < valid_m) && (row < M);
            const float row_scale = row_ok ? matrixA_scale[row] : 0.0f;
            #pragma unroll
            for (int n_frag = half * kFragHalf;
                 n_frag < min((half + 1) * kFragHalf, kNFragments); ++n_frag) {
                const int col_base = n_block_start +
                    n_warp * kNFragments * kMmacCols +
                    n_frag * kMmacCols + lane_group * kMmacVgprs;
                uint64_t sv;
                #pragma unroll
                for (int i = 0; i < kMmacVgprs; ++i) {
                    const float v = MmaT::to_float(acc[m_loop][n_frag][i])
                        * row_scale * matrixB_scale[col_base + i];
                    const float partner = __shfl_xor(v, 32);
                    const float g = (lane_group < 2) ? v : partner;
                    const float u = (lane_group < 2) ? partner : v;
                    const float s = swiglu_nv(g, u, activation_clamp, fast_math);
                    part[m_loop] = fmaxf(part[m_loop], fabsf(s));
                    reinterpret_cast<hip_bfloat16*>(&sv)[i] = hip_bfloat16(s);
                }
                silu_pk[m_loop][n_frag] = sv;
            }
        }
    }
    // Row-amax reduction via a 256-entry atomic-max table (1KB, overlaid
    // on the count/amax scratch): 16 warps x 256 rows as a [warp][row]
    // table would need 16KB which does not fit the SMEM budget.  p >= 0,
    // so unsigned compare == float compare.
    uint32_t* const amax_u = reinterpret_cast<uint32_t*>(smem_amax);
    for (int i = math_tid; i < BLOCK_M; i += NUM_WARPS * kWarpSize) {
        amax_u[i] = 0;
    }
    wait_lgkmcnt0_all_barrier_ht();
    #pragma unroll
    for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
        const int row_local = m_loop * kMmacRows + lane_row;
        const int row_blk = row_local;
        const int row = m_block_start + row_blk;
        const bool row_ok = (row_blk < valid_m) && (row < M);
        float p = row_ok ? part[m_loop] : 0.0f;
        p = fmaxf(p, __shfl_xor(p, 16));
        p = fmaxf(p, __shfl_xor(p, 32));
        if (lane_id < 16) {
            atomicMax(amax_u + row_local, __float_as_uint(p));
        }
    }

    // Publish the amax table to all warps.
    wait_lgkmcnt0_all_barrier_ht();

#ifndef DG_MEGA_L1_NOQUANT
    #pragma unroll
    for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
        const int row_local = m_loop * kMmacRows + lane_row;
        const int row_blk = row_local;
        const int row = m_block_start + row_blk;
        const bool row_ok = (row_blk < valid_m) && (row < M);
        const float row_amax = __uint_as_float(amax_u[row_local]);
        const float qmax = kIsInt8 ? 127.0f : 448.0f;
        const float clamped_amax = fmaxf(row_amax, kIsInt8 ? 1.0e-6f : 1.0e-4f);
        const float scale = clamped_amax / qmax;
        const float inv_scale = qmax / clamped_amax;

        uint32_t packed[kNFragments];
        #pragma unroll
        for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
            const hip_bfloat16* svb =
                reinterpret_cast<const hip_bfloat16*>(&silu_pk[m_loop][n_frag]);
            float q[kMmacVgprs];
            #pragma unroll
            for (int i = 0; i < kMmacVgprs; ++i) {
                const float s = static_cast<float>(svb[i]);
                q[i] = quant_clamp<kIsInt8>(s * inv_scale, qmax);
            }
            uint32_t p = 0;
            if constexpr (kIsInt8) {
                #pragma unroll
                for (int i = 0; i < kMmacVgprs; ++i) {
                    p |= (static_cast<uint32_t>(static_cast<uint8_t>(
                              static_cast<int8_t>(__float2int_rn(q[i]))))
                          << (i * 8));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < kMmacVgprs; i += 2) {
                    float2 f2{q[i], q[i + 1]};
                    auto fp8x2 = __hip_cvt_float2_to_fp8x2(
                        f2, __HIP_SATFINITE, __HIP_E4M3);
                    p |= (static_cast<uint32_t>(
                              *reinterpret_cast<uint16_t*>(&fp8x2)) << (i * 8));
                }
            }
            packed[n_frag] = p;
        }

        if (row_ok) {
            if constexpr (kNFragments == 1) {
                // 8 output cols per warp = one 8B store per row.
                uint2 v2;
                v2.x = __shfl(packed[0], lane_id);
                v2.y = __shfl(packed[0], lane_id + 16);
                if (lane_id < 16) {
                    *reinterpret_cast<uint2*>(
                        l2_token_out +
                        static_cast<int64_t>(m_idx + row_blk) * ih +
                        out_base + n_warp * kOutPerWarp) = v2;
                }
            } else {
            #pragma unroll
            for (int chunk = 0; chunk < kOutPerWarp / 16; ++chunk) {
                uint4 v4;
                v4.x = __shfl(packed[chunk * 2 + 0], lane_id);
                v4.y = __shfl(packed[chunk * 2 + 0], lane_id + 16);
                v4.z = __shfl(packed[chunk * 2 + 1], lane_id);
                v4.w = __shfl(packed[chunk * 2 + 1], lane_id + 16);
                if (lane_id < 16) {
                    *reinterpret_cast<uint4*>(
                        l2_token_out +
                        static_cast<int64_t>(m_idx + row_blk) * ih +
                        out_base + n_warp * kOutPerWarp + chunk * 16) = v4;
                }
            }
            }
        }
        if (lane_id < 16 && row_ok && warp_id == 0) {
            l2_sf[static_cast<int64_t>(m_idx + row_blk) * sf_stride
                  + group_idx] = scale;
        }
    }
#else
    (void)silu_pk; (void)group_warp_base; (void)kWarpsPerGroup;
#endif

    #undef B_EVEN_AT_BM256
    #undef B_ODD_AT_BM256
    #undef LOAD_A_TILE_BM256
    #undef LOAD_B_TILE_BM256
    #undef COMPUTE_TILE_BM256
    (void)p_bar_count; (void)p_bar_sense;
}

// ===========================================================================
// Dedicated BLOCK_M=256 group-wise dequant GEMM for the split-HT L2 GEMM.
// Same 8-math-warp organization as gemm_ht_tile_bm256_bk64_silu_quant
// (each warp covers all 256 rows x 32 cols, acc[16][2] = 128 VGPRs,
// 2-stage A-LDS, A-depth-1/B-depth-2 pipeline, single B fetch).
//
// Unlike the BM128 variant the per-row boundary-ratio table is NOT
// pre-staged in SMEM (a [256x24] float table would not fit the LDS budget);
// the ratios r_g = s_{g-1}/s_g are read straight from the global l2_sf
// buffer via matrixA_scale (layout [row][K_OUT_ITERS]).  Slot 0 semantics
// are preserved by reading s_last = s[K_OUT_ITERS-1] in the epilogue.
//
// Output is a COMPACT [BLOCK_M x BLOCK_N] BF16 tile: the caller passes
// C_stride == BLOCK_N and MatrixC already offset for this n-tile.
// ===========================================================================
template <int32_t N, int K, int32_t GROUP_SIZE,
          int BLOCK_N = 256, int BLOCK_K = 64,
          bool kIsInt8 = false>
__device__ void gemm_ht_tile_bm256_bk64_groupwise(
    const char* __restrict__ matrixA,
    const char* __restrict__ matrixB_w6,
    int expert_b_base,
    const float* __restrict__ matrixA_scale,   // [rows, K_OUT_ITERS] group sf
    const float* __restrict__ matrixB_scale,
    const int32_t tile_m,
    const int32_t tile_n,
    const int32_t valid_m,
    hip_bfloat16* __restrict__ MatrixC,
    const int32_t M,
    const uint32_t math_warp_offset,
    const int32_t C_stride,
    char* a_lds,
    volatile uint32_t* p_bar_count,
    volatile uint32_t* p_bar_sense)
{
    constexpr int kMmacRows = 16;
    constexpr int kMmacCols = 16;
    constexpr int kMmacVgprs = 4;
    constexpr int BLOCK_M = 256;
    // 16 math warps, N-split: each warp owns a distinct 16-col set
    // (1 fragment) and computes all 256 rows -> acc[16][1] = 64 VGPRs.
    // B is loaded once per column set (no panel duplication).
    constexpr int NUM_WARPS = 16;
    static_assert(BLOCK_M % kMmacRows == 0 && BLOCK_N % (NUM_WARPS * kMmacCols) == 0 &&
                  BLOCK_K % 64 == 0 && N % kMmacCols == 0,
                  "tile dims must divide evenly by the MMA fragment sizes");
    constexpr int kMSubtiles = BLOCK_M / kMmacRows;      // 16
    constexpr int kK64Tile = 64;
    constexpr int kNFragments = BLOCK_N / (NUM_WARPS * kMmacCols);  // 1
    constexpr int kAStageBytes = BLOCK_M * BLOCK_K;
    constexpr int kALdsTileBytes = kMmacRows * BLOCK_K;
    constexpr int kALdsRowPairStride = 128;
    constexpr int K_OUT_ITERS = K / GROUP_SIZE;        // 24
    static_assert(GROUP_SIZE % BLOCK_K == 0 && K % GROUP_SIZE == 0,
                  "K/GROUP_SIZE/BLOCK_K must tile evenly");
    constexpr int K_IN_ITERS = GROUP_SIZE / BLOCK_K;   // 2

    static_assert(BLOCK_K == kK64Tile, "BM256 path expects BK=64");
    static_assert(BLOCK_N == 256, "BM256 path expects BN=256");
    static_assert(K_IN_ITERS == 2, "expects GROUP_SIZE=2*BLOCK_K");

    // Same 2-deep B-in-flight semantics as the channelwise variant above,
    // on the all-wave s_barrier mirrored by the non-math warps.
    auto stage_sync = [&]() {
        wait_vmcnt_all_barrier_ht<2>();
    };
    auto stage_sync_drain = [&]() {
        wait_vmcnt_all_barrier_ht<0>();
    };

    const uint32_t math_tid = threadIdx.x - math_warp_offset;
    const int warp_id = broadcast_lane0(math_tid / kWarpSize);
    const int lane_id = math_tid % kWarpSize;
    const int lane_row = lane_id & 15;
    const int lane_group = lane_id >> 4;
    const int n_warp = warp_id;

    const int n_block_start = tile_n * BLOCK_N;
    const int m_block_start = tile_m * BLOCK_M;
    const int k_tiles = K / BLOCK_K;
    const int b_n_tiles = N / kMmacCols;

    // Each warp matrix_loads exactly one 16-row subtile (w*16).
    const int a_lds_base_addr = static_cast<int>(reinterpret_cast<size_t>(a_lds));
    const int a_load_m0 = warp_id * kMmacRows;
    const int a_lds_write_bytes0 = a_load_m0 * BLOCK_K;

    const int logical_n_base =
        n_block_start + n_warp * kNFragments * kMmacCols + (lane_id & 15);

    using MmaT = GemmMmaTraits<kIsInt8>;
    typename MmaT::acc_t acc[kMSubtiles][kNFragments];
    #pragma unroll
    for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
        #pragma unroll
        for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
            acc[m_loop][n_frag] = MmaT::zero();
        }
    }

    const int a_lane_row_pair = (lane_id & 15) >> 1;
    const int a_lane_col_group = lane_id >> 4;
    const int a_col_swizzle = (a_lane_row_pair + a_lane_col_group) & 3;
    const int a_lane_odd_k = (lane_id & 1) * kK64Tile;

    BOperandHT b_even0, b_even1;
    BOperandHT b_odd0, b_odd1;

    #define B_EVEN_AT_BM256(IDX) ((IDX) == 0 ? b_even0 : b_even1)
    #define B_ODD_AT_BM256(IDX) ((IDX) == 0 ? b_odd0 : b_odd1)

    const char* a_ptr_base0 =
        matrixA + static_cast<int64_t>(m_block_start + a_load_m0) * K;

    #define LOAD_A_TILE_BM256(STAGE_BASE, K_OFFSET) \
        do { \
            const char* a0 = a_ptr_base0 + static_cast<int64_t>(K_OFFSET); \
            vec4_u32 srsrc0 = make_matrix_resource_ht(a0, K); \
            MATRIX_LOAD_64X16_B8_T_LDS_HT((STAGE_BASE) + a_lds_write_bytes0, srsrc0); \
        } while (0)

    // Group-wise scale reads go straight to GMEM (the l2_sf table), no SMEM
    // staging: r_g = s_{g-1}/s_g per row; s_last = s[K_OUT_ITERS-1].
    #define GW_ROW_SF(m) \
        (matrixA_scale + \
         ((m) * kMmacRows + lane_row) * K_OUT_ITERS)
    #define GW_RG(m, g) (GW_ROW_SF(m)[(g) - 1] / GW_ROW_SF(m)[g])

    #define RESCALE_GW_M_BM256(m, rg) \
        do { \
            _Pragma("unroll") \
            for (int f = 0; f < kNFragments; ++f) { \
                _Pragma("unroll") \
                for (int i = 0; i < kMmacVgprs; ++i) { \
                    acc[m][f][i] = MmaT::rescale(acc[m][f][i], rg); \
                } \
            } \
        } while (0)

    #define LOAD_B_TILE_BM256(KT, B_SEL) \
        do { \
            _Pragma("unroll") \
            for (int n_frag = 0; n_frag < kNFragments; ++n_frag) { \
                const int logical_n = logical_n_base + n_frag * kMmacCols; \
                const int n_band = logical_n / kMmacCols; \
                const int n_inner = logical_n & (kMmacCols - 1); \
                const int b_k = (KT) * BLOCK_K + lane_group * 16; \
                const int b_k_band = b_k / kK64Tile; \
                const int b_k_mid = (b_k & (kK64Tile - 1)) / 16; \
                const int b_k_inner = b_k & 15; \
                const int b_tile = \
                    (b_k_band * b_n_tiles + n_band) * 4 + b_k_mid; \
                const int b_offset = expert_b_base + \
                    (b_tile * kMmacCols + n_inner) * 16 + b_k_inner; \
                /* Plain compiler-visible vector load -- the BM128 inline-asm \
                   buffer_load_dwordx4 miscompiles under the 16-warp/1024- \
                   thread instantiation (B regs return stale/NaN data). */ \
                B_SEL(n_frag).i32x4 = *reinterpret_cast<const vec4_i32*>( \
                    matrixB_w6 + b_offset); \
            } \
        } while (0)

    #define COMPUTE_TILE_GW_BM256(KT, B_SEL, GW_BOUNDARY) \
        do { \
            const int a_stage_base_c = a_lds_base_addr + \
                ((KT) & 1) * kAStageBytes; \
            AOperandHT a_regs[2]; \
            DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, 0, a_regs[0]); \
            wait_lgkmcnt_zero_ht(); \
            wait_vmcnt5_zero_ht(); \
            _Pragma("unroll") \
            for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) { \
                const int compute_slot = m_loop & 1; \
                const int load_slot = compute_slot ^ 1; \
                if (m_loop + 1 < kMSubtiles) { \
                    DS_READ_A_M16_FROM_LDS_HT(a_stage_base_c, m_loop + 1, \
                                              a_regs[load_slot]); \
                } \
                if (GW_BOUNDARY) { \
                    RESCALE_GW_M_BM256(m_loop, gw_rg[m_loop]); \
                } \
                _Pragma("unroll") \
                for (int n_frag = 0; n_frag < kNFragments; ++n_frag) { \
                    const BOperandHT& b_reg = B_SEL(n_frag); \
                    acc[m_loop][n_frag] = MmaT::mma( \
                        a_regs[compute_slot].fp8x8[0], b_reg.fp8x8[0], \
                        acc[m_loop][n_frag]); \
                    acc[m_loop][n_frag] = MmaT::mma( \
                        a_regs[compute_slot].fp8x8[1], b_reg.fp8x8[1], \
                        acc[m_loop][n_frag]); \
                } \
                if (m_loop + 1 < kMSubtiles) { \
                    wait_lgkmcnt_zero_ht(); \
                } \
            } \
        } while (0)

    LOAD_A_TILE_BM256(a_lds_base_addr, 0);
    LOAD_B_TILE_BM256(0, B_EVEN_AT_BM256);
    if (k_tiles > 1) {
        LOAD_B_TILE_BM256(1, B_ODD_AT_BM256);
    }

    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        if (k_tile + 1 < k_tiles) {
            stage_sync();
        } else {
            stage_sync_drain();
        }
        if (k_tile + 1 < k_tiles) {
            LOAD_A_TILE_BM256(
                a_lds_base_addr + (((k_tile + 1) & 1) * kAStageBytes),
                (k_tile + 1) * BLOCK_K);
        }
        // A group boundary can only land on an even tile (K_IN_ITERS == 2).
        const bool gw_boundary =
            (k_tile > 0 && (k_tile % K_IN_ITERS) == 0);
        float gw_rg[kMSubtiles];
        if (gw_boundary) {
            const int g = k_tile / K_IN_ITERS;
            #pragma unroll
            for (int m = 0; m < kMSubtiles; ++m) {
                const int row_blk_g =
                    m * kMmacRows + lane_row;
                const int row_g = m_block_start + row_blk_g;
                gw_rg[m] =
                    (row_blk_g < valid_m && row_g < M) ? GW_RG(m, g) : 1.0f;
            }
        }
        if (k_tile & 1) {
            COMPUTE_TILE_GW_BM256(k_tile, B_ODD_AT_BM256, gw_boundary);
        } else {
            COMPUTE_TILE_GW_BM256(k_tile, B_EVEN_AT_BM256, gw_boundary);
        }
        if (k_tile + 2 < k_tiles) {
            if (k_tile & 1) {
                LOAD_B_TILE_BM256(k_tile + 2, B_ODD_AT_BM256);
            } else {
                LOAD_B_TILE_BM256(k_tile + 2, B_EVEN_AT_BM256);
            }
        }
    }

    // =========================================================================
    // Dequant and output: acc * s_last(row) * col_scale -> BF16, compact tile
    // =========================================================================
    const bool full_block_valid =
        (m_block_start + BLOCK_M <= M) && (valid_m >= BLOCK_M);

    float col_scale[kNFragments][kMmacVgprs];
    #pragma unroll
    for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
        const int col_base = n_warp * kNFragments * kMmacCols +
                             n_frag * kMmacCols + lane_group * kMmacVgprs;
        #pragma unroll
        for (int elem = 0; elem < kMmacVgprs; ++elem) {
            col_scale[n_frag][elem] = matrixB_scale[n_block_start + col_base + elem];
        }
    }

    #pragma unroll
    for (int m_loop = 0; m_loop < kMSubtiles; ++m_loop) {
        const int row_blk = m_loop * kMmacRows + lane_row;
        const int row = m_block_start + row_blk;
        if (!full_block_valid &&
            (row >= M || row_blk >= valid_m)) {
            continue;
        }
        const float row_scale = GW_ROW_SF(m_loop)[K_OUT_ITERS - 1];  // s_last
        #pragma unroll
        for (int n_frag = 0; n_frag < kNFragments; ++n_frag) {
            const int col_base = n_warp * kNFragments * kMmacCols +
                                 n_frag * kMmacCols + lane_group * kMmacVgprs;
            const float v0 = MmaT::to_float(acc[m_loop][n_frag][0]) * row_scale * col_scale[n_frag][0];
            const float v1 = MmaT::to_float(acc[m_loop][n_frag][1]) * row_scale * col_scale[n_frag][1];
            const float v2 = MmaT::to_float(acc[m_loop][n_frag][2]) * row_scale * col_scale[n_frag][2];
            const float v3 = MmaT::to_float(acc[m_loop][n_frag][3]) * row_scale * col_scale[n_frag][3];
            *reinterpret_cast<uint64_t*>(
                MatrixC + static_cast<int64_t>(row_blk) * C_stride + col_base) =
                pack_bf16x4_ht(v0, v1, v2, v3);
        }
    }

    #undef B_EVEN_AT_BM256
    #undef B_ODD_AT_BM256
    #undef LOAD_A_TILE_BM256
    #undef LOAD_B_TILE_BM256
    #undef COMPUTE_TILE_GW_BM256
    #undef GW_ROW_SF
    #undef GW_RG
    #undef RESCALE_GW_M_BM256
    (void)math_warp_offset;
}

} // namespace deep_gemm::mega::hcu
