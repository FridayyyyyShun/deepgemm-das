// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "mega_mhc_main_m1_h64.cuh"

namespace deepgemm::mega_mhc
{
  // 独立编译使 M1/H64 的指令布局不随大 tile 实例变化。
  // M1/H64 的 T=1 main：grid = (S, 1, 1)，S = ceil(H/64)，每 CTA 64 列 hidden。
  // kHasTail 由 host 按 H 判定：H 不是 64 的倍数时最后一块只有 32 列，走同一 kernel 内的 H32 片。
  // 收尾仍由既有的 reduce kernel 完成（与 T>1 共用同一套 epilogue 与实例选择）。
  template <int kShifted>
  inline void launch_m1_h64_main(const MainParams &main, dim3 grid_main, bool has_tail,
                                 hipStream_t stream)
  {
    if (has_tail)
      mega_mhc_main_m1_h64_kernel<kShifted, true>
          <<<grid_main, kNumThreads, 0, stream>>>(main);
    else
      mega_mhc_main_m1_h64_kernel<kShifted, false>
          <<<grid_main, kNumThreads, 0, stream>>>(main);
  }

  void launch_m1_h64(const MainParams &main, dim3 grid, hipStream_t stream,
                            bool shifted)
  {
    const bool has_tail = main.hidden % kM1H64ColsFull != 0;
    if (shifted)
      launch_m1_h64_main<1>(main, grid, has_tail, stream);
    else
      launch_m1_h64_main<0>(main, grid, has_tail, stream);
  }
}
