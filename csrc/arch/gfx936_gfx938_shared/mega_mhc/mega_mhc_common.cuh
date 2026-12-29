// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// mega_mhc 的公共契约：问题常量、向量与位级转换、参数结构体。
#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <type_traits>

#include "mega_mhc_launch_args.h"

namespace deepgemm::mega_mhc
{
  // ---- 公共类型、转换与参数 ----

  // ---------------------------------------------------------------------------
  // 问题常量（官方契约）
  // ---------------------------------------------------------------------------
  constexpr int kHiddenPerSF = 128;  // 一个 int32 装 4 个 UE8M0 字节（gran_k 32）

  // ---------------------------------------------------------------------------
  // launch 形状与资源分块
  // ---------------------------------------------------------------------------
  // 每个 CTA 的两个 MMAC M tile 复用同一份 packed-Fn；A tile 按 route 分块存入 LDS。
  constexpr int kMGroups = kBlockM / 16;
  constexpr int kThreadsPerToken = kNumThreads / kBlockM; // 负责一个 token 的 post-mix 线程数
  constexpr int kMmacK = 16;                      // MMAC 的 K
  constexpr int kNumWaves = kNumThreads / 64;
  constexpr int kChunkK = kNumRoutes * kChunkH;        // 每次迭代 128 个 k
  constexpr int kSqRSlot = kNumHCOutputs;              // 24
  constexpr int kSqUSlot = kNumHCOutputs + 1;          // 25
  constexpr int kNumSlotsUsed = kNumHCOutputs + 2;     // 26

  // Z 的 bank 相位混洗：把行号的四个低位按 8 B 粒度散到列下标的 bit2..5。
  // 行 stride 是 128 bf16 = 256 B = 2 x LDS bank 周期（128 B），不混洗时同一 wave 里的
  // 8 个 token（写）/16 行（读）共用同一相位。映射取 row bit0 → k bit5（64 B 相位）、
  // row bit1..3 → k bit2..4（8/16/32 B 相位），相位每 16 行重复一次：16 行的 8 B 片段
  // 因此覆盖全部 16 个两-bank 组合。只 XOR bit2..5 ⇒ 低两位不动，每个 4-bf16 组（8 B）
  // 仍连续且对齐、逐行仍是 0..127 的排列、两组 M16 的同一片段距离仍是 4096 B，LDS 不增。
  __device__ __forceinline__ int z_swz_row_phase(int row)
  {
    return ((row & 1) << 5) | ((row & 14) << 1);
  }

  using bf16 = __hip_bfloat16;
  static_assert(sizeof(bf16) == kBf16Bytes);
  // Fn 加载指令的字节偏移固定为 0、1024 和 2048。
  static_assert(kPackedFnOperandBytes == 1024);
  using fp32x4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;
  using f32x2 = float __attribute__((ext_vector_type(2)));  // dwordx2 的目的/源
  using bf16x4 = __attribute__((__vector_size__(4 * sizeof(uint16_t)))) uint16_t;
  struct BF16P16Pair
  {
    bf16x4 half0;
    bf16x4 half1;
  };

  using bf16x8 = __attribute__((__vector_size__(8 * sizeof(uint16_t)))) uint16_t;

  // BF16 与 FP32 的位级表示转换；向量载荷先整体读入，再按元素解包。
  union Bf16x4Bits
  {
    bf16x4 v;
    uint16_t s[4];
  };

  // 16 B 载荷按 bf16 元素读出（M16/H128 main 的 Z/U 一 lane 一条 dwordx4）。
  union Bf16x8Bits
  {
    bf16x8 v;
    uint16_t s[8];
  };

  union F32x4Parts
  {
    fp32x4 v;
    float f[4];
  };

  __device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits)
  {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
  }

  // ---------------------------------------------------------------------------
  // 转换
  // ---------------------------------------------------------------------------

  // FP32 转 BF16，采用就近舍入到偶数（RNE）。
  __device__ __forceinline__ uint16_t f32_to_bf16_rne_bits(float x)
  {
    uint32_t bits = __builtin_bit_cast(uint32_t, x);
    if (~bits & 0x7f800000u)
    {
      bits += 0x7fffu + ((bits >> 16) & 1u);
    }
    else if (bits & 0xffffu)
    {
      bits |= 0x10000u; // 保持 signalling NaN 仍是 NaN
    }
    return static_cast<uint16_t>(bits >> 16);
  }

  // 有限 FP32 值按 RNE 转 BF16（整数位技巧，无分支）。与 f32_to_bf16_rne_bits 在有限输入上
  // 逐位一致；差异只在 Inf/NaN 的处理（NaN 载荷可能进位成 Inf），因此只用于 post-mix 的
  // Z/U（输入是有限乘积和），输出通路的转换仍走 IEEE 版本。
  __device__ __forceinline__ uint16_t f32_to_bf16_rne_fast(float x)
  {
    const uint32_t bits = __builtin_bit_cast(uint32_t, x);
    const uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7fffu + lsb) >> 16);
  }

  // gfx938 每次转换两个相邻元素。软件路径按原顺序逐元素转换并消费。
  template <int Count, auto SoftwareRne, class Producer, class Consumer>
  __device__ __forceinline__ void convert_bf16_rne(Producer value, Consumer consume)
  {
#if defined(__gfx938__)
    static_assert(Count % 2 == 0);
#pragma unroll
    for (int i = 0; i < Count; i += 2)
    {
      const float lo = value(i);
      const float hi = value(i + 1);
      uint32_t packed;
      asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(packed) : "v"(lo), "v"(hi));
      consume(i, static_cast<uint16_t>(packed));
      consume(i + 1, static_cast<uint16_t>(packed >> 16));
    }
#else
#pragma unroll
    for (int i = 0; i < Count; ++i)
      consume(i, SoftwareRne(value(i)));
#endif
  }

  // 软件 E4M3FN 编码：RNE 舍入、次正规数与带符号零；超出编码范围时返回 NaN。
  __device__ __forceinline__ uint8_t f32_to_e4m3fn(float x)
  {
    uint32_t b = __builtin_bit_cast(uint32_t, x);
    uint32_t sign = (b >> 24) & 0x80u;
    uint32_t ax = b & 0x7fffffffu;
    if (ax > 0x7f800000u)
      return static_cast<uint8_t>(sign | 0x7fu);
    int32_t e = static_cast<int32_t>(ax >> 23) - 127;
    uint32_t mant = ax & 0x7fffffu;
    int32_t E = e + 7;
    if (E >= 1)
    {
      uint32_t m3 = mant >> 20;
      uint32_t rest = mant & 0xfffffu;
      if (rest > 0x80000u || (rest == 0x80000u && (m3 & 1u)))
      {
        m3 += 1u;
        if (m3 == 8u)
        {
          m3 = 0u;
          E += 1;
        }
      }
      if (E > 15)
        return static_cast<uint8_t>(sign | 0x7fu); // 溢出 -> NaN
      return static_cast<uint8_t>(sign | (static_cast<uint32_t>(E) << 3) | m3);
    }
    // 次正规数的量子为 2^-9，右移量为 21-E。移位数不小于32时结果直接舍入为带符号零。
    uint32_t full = (1u << 23) | mant;
    const int32_t rem_bits = 21 - E;
    if (rem_bits >= 32)
      return static_cast<uint8_t>(sign);
    uint32_t base = full >> rem_bits;
    uint32_t rem = full & ((1u << rem_bits) - 1u);
    const uint32_t halfway = 1u << (rem_bits - 1);
    if (rem > halfway || (rem == halfway && (base & 1u)))
      base += 1u;
    if (base >= 8u)
      return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | base);
  }

  // 有限 FP32 值按 RNE 编码 E4M3FN（无分支）。与 f32_to_e4m3fn 在所有有限输入上
  // 逐位一致，包括次正规数、带符号零和超出编码范围的 NaN。NaN/Inf 仍走 f32_to_e4m3fn。
  __device__ __forceinline__ uint8_t f32_to_e4m3fn_finite(float x)
  {
    const uint32_t b = __builtin_bit_cast(uint32_t, x);
    const uint32_t sign = (b >> 24) & 0x80u;
    const uint32_t ax = b & 0x7fffffffu;
    // 正规数（|x| >= 2^-6）：E4M3 指数 E = FP32 指数 - 120。把 E 和尾数放进同一
    // 整数，低位加 0x7ffff 与尾数最低位实现 RNE，尾数进位自然进入指数。
    uint32_t norm_code =
        ((ax - 0x3c000000u) + 0x7ffffu + ((ax >> 20) & 1u)) >> 20;
    // 超出编码范围时原实现返回 NaN；钳位保持同样的 0x7f 编码。
    norm_code = norm_code < 0x7fu ? norm_code : 0x7fu;
    // 次正规数（|x| < 2^-6）：加 2^14 的魔数偏置，让 FP32 的 RNE 直接完成 2^-9
    // 量子化（含半数舍入到偶数以及 7.5 * 2^-9 进位到最小正规数）。
    const float biased = __uint_as_float(ax) + 0x1p14f;
    const uint32_t sub_code =
        __builtin_bit_cast(uint32_t, biased) - 0x46800000u;
    const uint32_t code = ax < 0x3c800000u ? sub_code : norm_code;
    return static_cast<uint8_t>(sign | code);
  }

  // amax 是下限为 1e-4 的 BF16 幅值。除以
  // 448（1.75 × 2^8）后，尾数超过 1.75 时向上取整 UE8M0 指数。
  // BF16 的间距使相邻输入避开 FP32 舍入边界。
  __device__ __forceinline__ uint8_t bf16_amax_to_ue8m0_exponent(float amax)
  {
    const uint32_t bits = __builtin_bit_cast(uint32_t, amax);
    if (bits >= 0x7f800000u)
      return 254;
    return static_cast<uint8_t>(((bits + 0x1fffffu) >> 23) - 8u);
  }

  __device__ __forceinline__ float ue8m0_inverse_scale(uint8_t exp)
  {
    // 最大支持指数对应的缩放因子倒数为 2^-127。
    return __uint_as_float(exp == 254 ? 0x00400000u : (254u - exp) << 23);
  }

  // ---------------------------------------------------------------------------
  // 参数 / workspace 结构体
  // ---------------------------------------------------------------------------
  struct MainParams
  {
    const bf16 *__restrict__ x;         // [T, H]
    const bf16 *__restrict__ residual;  // [T, 4, H]
    const float *__restrict__ post_mix; // [T, 4]
    const float *__restrict__ comb_mix; // [T, 4, 4]（输入路 i -> 输出路 j）
    const float *__restrict__ prev_mix; // [T, 4] 或空（normal）
    const bf16 *__restrict__ fn_packed;     // 打包布局见 mega_mhc_launch_args.h。
    bf16 *__restrict__ new_residual;    // [T, 4, H]
    bf16 *__restrict__ u_out;           // [T, H] 未归一化的 collapse（仅 shifted）
    float *__restrict__ partial;        // [T, num_slots, 32]
    int num_tokens;
    int hidden;
    int num_splits;
    int num_slots;
    int frames_per_split;
  };

  struct ReduceParams
  {
    const float *__restrict__ partial;       // [T, num_slots, 32]
    const float *__restrict__ mix_scales;    // [3]
    const float *__restrict__ mix_bases;     // [24]
    const bf16 *__restrict__ rmsnorm_weight; // [H]
    const bf16 *__restrict__ new_residual;   // [T, 4, H]（normal 时作为 Z 的来源）
    bf16 *__restrict__ u_io;                 // [T, H]：先写入，再原地归一化
    float *__restrict__ new_prev_mix;        // [T, 4] 或空
    float *__restrict__ new_post_mix;        // [T, 4]
    float *__restrict__ new_comb_mix;        // [T, 4, 4]
    uint8_t *__restrict__ y_fp8;             // [T, H] 或空
    int *__restrict__ y_gemm_sf;            // 可选的列主序 [T, H/128]，列步长为 gemm_sf_stride1。
    int *__restrict__ y_routed_sf;          // 可选的连续 [T, H/128]。
    int *__restrict__ y_shared_sf;          // 可选的 [T, H/128]，行顺序已重排。
    int num_tokens;
    int hidden;
    int num_slots;
    int gemm_sf_stride1; // 每个 SF 列的元素数
    int shared_sf_block_m;
    int shared_sf_stride1;
    float hc_norm_eps;
    float hc_pre_eps;
    float hc_post_scale;
    float sinkhorn_eps;
    int num_sinkhorn_iters;
    float rmsnorm_eps;
    float rmsnorm_scale;
    bool is_shifted;
    int flags;  // 来自 MegaMhcLaunchArgs 的输出标志。
    int normal_split_width;  // Normal Split-H 每 CTA 的列数。
  };

}  // namespace deepgemm::mega_mhc
