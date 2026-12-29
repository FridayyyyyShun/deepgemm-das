// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// mega_mhc 的 M16/H128 main kernel：16 token × 128 列的 tile。
#pragma once

#include <type_traits>

#include "mega_mhc_common.cuh"
#include "mega_mhc_intrinsics.cuh"
#include "mega_mhc_m16_intrinsics.cuh"
#include "mega_mhc_math.cuh"

namespace deepgemm::mega_mhc
{
  // ---------------------------------------------------------------------------
  // 主核：M16/H128。
  // ---------------------------------------------------------------------------
  // 几何：一个 CTA 负责 16 个 token（一个原生 MMA M16）× 128 个 hidden 列；
  //       split 数 = H/128，每个 CTA 处理其中一列 frame。
  // 所有权（w = threadIdx.x/64、l = threadIdx.x%64）：
  //   * 生产 / RX：wave w 负责 token 4w..4w+3；l 的 token = 4w + l/16、
  //     hidden = 8*(l%16)..+7。一条 dwordx4 直写搬 4 token × 128 列 = 1024 B。
  //   * 投影 MMA：wave w 只算 route w 对全部 16 行的贡献；row = l%16、
  //     K16 片内起点 = 4*(l/16)。
  //   * partial 发布：C 的分量组 e = w、行 = l%16。
  // 每个等待的立即数由同 wave、同域的请求前缀推导，来源写在门旁边。
  //
  // kGrouped 选择 CTA 编号，并据此固定 Fn 回填、Z/U 写回与 ACC 收尾读的排布：
  //   true ：grid (8, M, S/8)，m_block = blockIdx.y、split = 8*blockIdx.z + blockIdx.x。
  //          下一段 Fn 的 p0/p1 在第四条 MMAC 之后回填、p2 在第六条之后回填；
  //          Z0/Z1 与 Z2/Z3 分列第五、第六条 MMAC 两侧；ACC 收尾读把常量偏移折进立即数。
  //   false：grid (M, S, 1)，m_block = blockIdx.x、split = blockIdx.y；下一段 Fn 在
  //          第六条 MMAC 之后一次回填；四条 Z（与 shifted 的 U）都在末两次 MMAC 之前
  //          写出；ACC 收尾读按 wave/tile 现算八条地址。S 不能八分组时走这一支。
  // 两支只改逻辑任务编号与上述排布，partial 仍按逻辑 split 写 slot。
  //
  // 入口：满块（两种 grid 共用）先把整块 comb/post/pre 收到 arena 的 mix scratch 前
  //   1536 B —— comb 由 wave 0 的 64 lane 搬 1024 B、post 由 wave 1 的 16 lane 搬 256 B、
  //   shifted 的 pre 同形状由 wave 2 搬 —— 各 wave 再发自己的 X/R0，退出 lane 掩码后
  //   只等 VM2（交出本 wave 的系数直写、留 X/R0 在飞）并做一次 CTA 会合；会合后先读
  //   共享的 C0/post、再发 R1，五读块用同一条 asm 的 vmcnt(1) 交出私有 X/R0、只留 R1，
  //   随后在 LGKM3 之前发 R2/R3 直写。尾块仍走逐 wave 私有系数（comb/post/pre 各一份）
  //   与原 VM1 门。
  // 消费阶梯（normal 满块八分组，kStagedRx）：VM2 → DS R1 → F0.p0/p1（F0-late）→
  //   LGKM0 交出 R1 与三路 comb 余项 → 16 条 packed FMA 算 a1 → VM3 → DS R2 → a2 →
  //   VM2 → DS R3 → 按 route 消费 R3 并继续发 F0.p2/F1.p0p1/F1.p2。
  //   F0 的 p2 仍留在 route 0 之后，其他满块保留既有的后批四读与 F0/F1 原位。
  // q0（kStagedRx）：两个等待门与四条 MMAC 收进同一个 asm，直接吃 A/Fn 的 raw 半片。
  // 平方和（满块八分组，kSqDpp）：前两级 DPP 在 Z 写之前出 quad 小计；Z 发布与 F2、四条
  //   A0/A1 读之后再做 row_shr:4/8 两级，归一化到 16-lane 组的 lane 15（shifted 的 R 在
  //   lane 14、U 在 lane 15），不占 LGKM 也不新增 SQ 等待。
  // Fn 满块槽位：0=F0（q0 第 6 条 MMAC 之后改存 F3）、1=F1、2=F2（Z 发布后装载）；
  //   尾块只有 0/1 两槽，按既有布局回填。Fn 合计 12 笔，F2 与 F3 各出现一次。
  struct M16TokenTile
  {
    int m_base, wave, lane, mma_row, column, h0;
    int valid_rows, producer_row;
    bool producer_valid, wave_produces;
  };

  template <bool kFullBlock>
  __device__ __forceinline__ M16TokenTile m16_token_tile(const MainParams &p, int m_block)
  {
    const int m_base = m_block * kBlockM16;
    const int lane = threadIdx.x & 63;
    const int wave = threadIdx.x >> 6;
    const int column = lane >> 4;
    const int producer_row = 4 * wave + column;
    const int valid_rows = kFullBlock ? kBlockM16 : min(kBlockM16, p.num_tokens - m_base);
    return {m_base, wave, lane, lane & 15, column, 8 * (lane & 15), valid_rows, producer_row,
            kFullBlock || producer_row < valid_rows, kFullBlock || 4 * wave < valid_rows};
  }

  struct M16InputBuffers
  {
    BufRsrc residual, x, fn, comb, post, pre;
  };

  template <bool kShifted>
  __device__ __forceinline__ M16InputBuffers m16_input_buffers(const MainParams &p, int m_base)
  {
    const int64_t token = m_base;
    return {
        make_buffer_rsrc(p.residual + token * kNumRoutes * p.hidden),
        make_buffer_rsrc(p.x + token * p.hidden),
        make_buffer_rsrc(p.fn_packed),
        make_buffer_rsrc(p.comb_mix + token * kNumRoutes * kNumRoutes),
        make_buffer_rsrc(p.post_mix + token * kNumRoutes),
        make_buffer_rsrc((kShifted ? p.prev_mix : p.post_mix) + token * kNumRoutes),
    };
  }

  // 仅在多帧编译单元中定义，保持代码对象隔离。
  // kOverlapTail：把最后一个尾 CTA 的 base 前移到最后 16 行（T>=16 且 T%16!=0），
  // 全 16 行读安全、只写本块真正拥有的尾行，这样不必同时内联满块/尾块两份主体。
  template <int kShifted, bool kFullBlock, bool kGrouped, bool kOverlapTail = false>
  __device__ __forceinline__ void run_m16_multi_frame(
      const MainParams &p, uint8_t *arena, int cta_m_block, int cta_split);

  template <int kShifted, bool kFullTokens, bool kGrouped>
  static __global__ void __launch_bounds__(kNumThreads)
      mega_mhc_main_m16_kernel(const MainParams p)
  {
    // 手排 LDS 访问使用固定偏移，要求 arena 从 LDS 地址零开始。
    constexpr bool kCompactArena = (kShifted != 0) && kFullTokens && kGrouped;
    constexpr int kArenaBytes = kCompactArena ? kM16CompactArenaBytes : kM16ArenaBytes;
    __shared__ __align__(16) uint8_t arena[kArenaBytes];
    const int m_block = kGrouped ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int split = kGrouped
        ? 8 * static_cast<int>(blockIdx.z) + static_cast<int>(blockIdx.x)
        : static_cast<int>(blockIdx.y);

    auto run = [&](auto full_tag) {
      constexpr bool kFullBlock = decltype(full_tag)::value;
      run_m16_multi_frame<kShifted, kFullBlock, kGrouped>(p, arena, m_block, split);
    };

    if constexpr (kFullTokens)
      run(std::true_type{});
    else if (m_block < p.num_tokens / kBlockM16)
      run(std::true_type{});
    else
      run(std::false_type{});
  }

  // T>=16 且 T%16!=0 的 Shifted Overlap-Tail：只有一份 kFullBlock=true 主体。
  template <int kShifted, bool kGrouped>
  static __global__ void __launch_bounds__(kNumThreads)
      mega_mhc_main_m16_overlap_tail_kernel(const MainParams p)
  {
    constexpr bool kCompactArena = (kShifted != 0) && kGrouped;
    constexpr int kArenaBytes = kCompactArena ? kM16CompactArenaBytes : kM16ArenaBytes;
    __shared__ __align__(16) uint8_t arena[kArenaBytes];
    const int m_block = kGrouped ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int split = kGrouped
        ? 8 * static_cast<int>(blockIdx.z) + static_cast<int>(blockIdx.x)
        : static_cast<int>(blockIdx.y);
    run_m16_multi_frame<kShifted, true, kGrouped, true>(p, arena, m_block, split);
  }
}  // namespace deepgemm::mega_mhc
