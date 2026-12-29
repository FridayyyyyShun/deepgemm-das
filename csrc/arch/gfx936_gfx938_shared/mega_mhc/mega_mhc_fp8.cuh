// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "mega_mhc_common.cuh"
#include "mega_mhc_math.cuh"

namespace deepgemm::mega_mhc
{
#if defined(__gfx938__)
  template <bool kCompact>
  __device__ __forceinline__ uint32_t pack_scaled_fp8(const uint16_t *bf16_y, float inv)
  {
    const float a = bf16_bits_to_f32(bf16_y[0]) * inv;
    const float b = bf16_bits_to_f32(bf16_y[1]) * inv;
    const float c = bf16_bits_to_f32(bf16_y[2]) * inv;
    const float d = bf16_bits_to_f32(bf16_y[3]) * inv;
    // 缩放因子向上取整，使缩放后的有限值不超过 448。
    // 非有限 BF16 值使用软件转换，保留 NaN 的符号位。
    if (((bf16_y[0] & 0x7f80u) != 0x7f80u) &&
        ((bf16_y[1] & 0x7f80u) != 0x7f80u) &&
        ((bf16_y[2] & 0x7f80u) != 0x7f80u) &&
        ((bf16_y[3] & 0x7f80u) != 0x7f80u))
    {
      const int lo = __builtin_hcu_cvt_pk_fp8_f32(a, b, 0, false);
      return __builtin_bit_cast(uint32_t, __builtin_hcu_cvt_pk_fp8_f32(c, d, lo, true));
    }
    return static_cast<uint32_t>(f32_to_e4m3fn(a)) |
           (static_cast<uint32_t>(f32_to_e4m3fn(b)) << 8) |
           (static_cast<uint32_t>(f32_to_e4m3fn(c)) << 16) |
           (static_cast<uint32_t>(f32_to_e4m3fn(d)) << 24);
  }
#elif defined(__gfx936__)
  template <bool kCompact>
  __device__ __forceinline__ uint32_t pack_scaled_fp8(const uint16_t *bf16_y, float inv)
  {
    const float a = bf16_bits_to_f32(bf16_y[0]) * inv;
    const float b = bf16_bits_to_f32(bf16_y[1]) * inv;
    const float c = bf16_bits_to_f32(bf16_y[2]) * inv;
    const float d = bf16_bits_to_f32(bf16_y[3]) * inv;
    // 紧凑路径中，非有限输入的指数也会被 norm_code 钳位为 0x7f，保留符号位。
    if (kCompact || (((bf16_y[0] & 0x7f80u) != 0x7f80u) &&
        ((bf16_y[1] & 0x7f80u) != 0x7f80u) &&
        ((bf16_y[2] & 0x7f80u) != 0x7f80u) &&
        ((bf16_y[3] & 0x7f80u) != 0x7f80u)))
    {
      const uint32_t q0 = static_cast<uint32_t>(f32_to_e4m3fn_finite(a));
      const uint32_t q1 = static_cast<uint32_t>(f32_to_e4m3fn_finite(b));
      const uint32_t q2 = static_cast<uint32_t>(f32_to_e4m3fn_finite(c));
      const uint32_t q3 = static_cast<uint32_t>(f32_to_e4m3fn_finite(d));
      // v_perm_b32 的每个选择字节对应一个输出字节；三路置换把 4 个低字节打包。
      const uint32_t lo = __builtin_amdgcn_perm(q0, q1, 0x04000400u);
      const uint32_t hi = __builtin_amdgcn_perm(q2, q3, 0x04000400u);
      return __builtin_amdgcn_perm(lo, hi, 0x00010405u);
    }
    return static_cast<uint32_t>(f32_to_e4m3fn(a)) |
           (static_cast<uint32_t>(f32_to_e4m3fn(b)) << 8) |
           (static_cast<uint32_t>(f32_to_e4m3fn(c)) << 16) |
           (static_cast<uint32_t>(f32_to_e4m3fn(d)) << 24);
  }
#endif

  // 将每个 lane 的 8 个 BF16 舍入值量化，并汇集 4 个缩放字节。
  // 公式（每 32 元素 = 4 lane × 8 elem 一组）：
  //   amax = max(max(|y|), 1e-4)，scale = ceil_ue8m0(amax / 448)，y_fp8 = e4m3fn(y / scale)
  //   每 128 元素（16 lane）将 4 个 UE8M0 指数打包为 1 个 uint32_t SF。
  template <bool kCompact = false>
  __device__ __forceinline__ uint32_t encode_fp8_word(
      uint2 &encoded, const uint16_t *out, int lane)
  {
    float amax = fabsf(bf16_bits_to_f32(out[0]));
#pragma unroll
    for (int e = 1; e < 8; ++e)
      amax = fmaxf(amax, fabsf(bf16_bits_to_f32(out[e])));
#if defined(__gfx938__) || defined(__gfx936__)
    // 四路置换交换的 lane 与 XOR-1、XOR-2 相同。
    amax = fmaxf(amax, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
        __builtin_bit_cast(int, amax), 0xb1, 0xf, 0xf, true)));
    amax = fmaxf(amax, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
        __builtin_bit_cast(int, amax), 0x4e, 0xf, 0xf, true)));
#else
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
#endif
    amax = fmaxf(amax, 1e-4f);
    const uint8_t exp = bf16_amax_to_ue8m0_exponent(amax);
    const float inv = ue8m0_inverse_scale(exp);
#if defined(__gfx938__) || defined(__gfx936__)
    const uint2 v8 = make_uint2(pack_scaled_fp8<kCompact>(out, inv), pack_scaled_fp8<kCompact>(out + 4, inv));
#else
    uint32_t q0 = 0;
    uint32_t q1 = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e)
    {
      q0 |= static_cast<uint32_t>(f32_to_e4m3fn(bf16_bits_to_f32(out[e]) * inv)) << (8 * e);
      q1 |= static_cast<uint32_t>(f32_to_e4m3fn(bf16_bits_to_f32(out[e + 4]) * inv)) << (8 * e);
    }
    const uint2 v8 = make_uint2(q0, q1);
#endif
    encoded = v8;
    uint32_t word = static_cast<uint32_t>(exp) << (8 * ((lane & 15) / 4));
#if defined(__gfx938__) || defined(__gfx936__)
    // 先合并相隔 8 个 lane 的分组，再按 4 个 lane 轮转，汇集 4 个指数字节。
    word |= __builtin_bit_cast(uint32_t, __builtin_amdgcn_mov_dpp(
        __builtin_bit_cast(int, word), 0x128, 0xf, 0xf, true));
    word |= __builtin_bit_cast(uint32_t, __builtin_amdgcn_mov_dpp(
        __builtin_bit_cast(int, word), 0x124, 0xf, 0xf, true));
#else
    word |= __shfl_xor(word, 4);
    word |= __shfl_xor(word, 8);
#endif
    return word;
  }
}  // namespace deepgemm::mega_mhc
