// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "mega_mhc_common.cuh"

namespace deepgemm::mega_mhc
{
  constexpr int kPackedLdsValues = kPackedFnOperands * kPackedFnValuesPerOperand;
  constexpr int kPackThreads = kPackedFnOperands * kPackedFnLanes;
  // 下方 lane 映射依赖此布局固定的位移与步长。
  static_assert(kChunkH == 32 && kNumRoutes == 4);
  static_assert(kPackedFnOperands == 3 && kPackedFnLanes == 64);
  static_assert(kPackedFnValuesPerLane == 8 && kPackedFnValuesPerHalf == 4);

  __device__ __forceinline__ int p16_phi(int l) { return l ^ ((l >> 4) << 1); }

  // 一个 CTA 打包一路的一个 H32 块。
  // 每个 lane 将两个 K16 半片写入同一条 16 字节记录。
  // 操作数 0 和 1 分别存放投影第 0 至 15 行的 BF16 高位项和残差项，操作数 2 存放第 16 至 23 行的两项。
  // 生产线程将数据按重排后的下标写入 LDS。
  // 屏障之后，消费线程从 LDS 取出数据，按 lane 顺序写出打包结果。
  // 使用内部链接，使各架构的 HIP 发射桩留在各自的编译单元内。
  static __global__ void pack_fn_kernel(const float *__restrict__ fn, bf16 *__restrict__ packed,
                                        int hidden)
  {
    __shared__ bf16 lds[kPackedLdsValues];
    const int nb = hidden >> 5;
    const int b = static_cast<int>(blockIdx.x) % nb;
    const int r = static_cast<int>(blockIdx.x) / nb;
    const int s = static_cast<int>(threadIdx.x);
    // 连续视图的存储偏移也可能不满足向量对齐。
    const bool fn_aligned = (reinterpret_cast<uintptr_t>(fn) & 15u) == 0u;
    {
      const int o = s >> 3;
      const int q = s & 7;
      const int k = 32 * b + 4 * q;
      const int a = q >> 2;
      const int g = q & 3;
      const float *src = fn + static_cast<int64_t>(o) * (4 * hidden) +
                         static_cast<int64_t>(r) * hidden + k;
      float v[4];
      if (fn_aligned)
      {
        const float4 raw = *reinterpret_cast<const float4 *>(src);
        v[0] = raw.x;
        v[1] = raw.y;
        v[2] = raw.z;
        v[3] = raw.w;
      }
      else
      {
        v[0] = src[0];
        v[1] = src[1];
        v[2] = src[2];
        v[3] = src[3];
      }
      bf16x4 hi4;
      bf16x4 lo4;
      convert_bf16_rne<4, f32_to_bf16_rne_bits>(
          [&](int j) { return v[j]; },
          [&](int j, uint16_t bits) { hi4[j] = bits; });
      convert_bf16_rne<4, f32_to_bf16_rne_bits>(
          [&](int j) { return v[j] - bf16_bits_to_f32(hi4[j]); },
          [&](int j, uint16_t bits) { lo4[j] = bits; });
      int p_hi;
      int p_lo;
      int n_hi;
      int n_lo;
      if (o < 16)
      {
        p_hi = 0;
        n_hi = o;
        p_lo = 1;
        n_lo = o;
      }
      else
      {
        p_hi = 2;
        n_hi = o - 16;
        p_lo = 2;
        n_lo = o - 8;
      }
      *reinterpret_cast<bf16x4 *>(lds + p_hi * kPackedFnValuesPerOperand +
                                  p16_phi(16 * g + n_hi) * 8 + a * 4) = hi4;
      *reinterpret_cast<bf16x4 *>(lds + p_lo * kPackedFnValuesPerOperand +
                                  p16_phi(16 * g + n_lo) * 8 + a * 4) = lo4;
    }
    __syncthreads();
    {
      const int p = s >> 6;
      const int l = s & 63;
      const bf16x4 lo_half =
          *reinterpret_cast<const bf16x4 *>(lds + p * kPackedFnValuesPerOperand + p16_phi(l) * 8);
      const bf16x4 hi_half =
          *reinterpret_cast<const bf16x4 *>(lds + p * kPackedFnValuesPerOperand + p16_phi(l) * 8 + 4);
      bf16 *dst = packed + (static_cast<int64_t>(b * 4 + r) * 3 + p) * kPackedFnValuesPerOperand +
                  static_cast<int64_t>(l) * 8;
      *reinterpret_cast<bf16x4 *>(dst) = lo_half;
      *reinterpret_cast<bf16x4 *>(dst + 4) = hi_half;
    }
  }

  static void pack_fn_only(const MegaMhcLaunchArgs &a)
  {
    const hipStream_t stream = reinterpret_cast<hipStream_t>(a.stream);
    const int64_t blocks = static_cast<int64_t>(a.hidden >> 5) * kNumRoutes;
    pack_fn_kernel<<<dim3(static_cast<unsigned>(blocks), 1, 1), kPackThreads, 0, stream>>>(
        reinterpret_cast<const float *>(a.fn), reinterpret_cast<bf16 *>(a.fn_packed), a.hidden);
  }
}  // namespace deepgemm::mega_mhc
