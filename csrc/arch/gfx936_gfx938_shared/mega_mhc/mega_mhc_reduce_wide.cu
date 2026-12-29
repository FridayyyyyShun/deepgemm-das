// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "mega_mhc_epilogue.cuh"

namespace deepgemm::mega_mhc
{
  template <bool kEmitFp8>
  static inline void launch_wide_impl(const ReduceParams &reduce, const ReducePlan &plan,
                                      dim3 grid, hipStream_t stream)
  {
    if (reduce.is_shifted)
      mega_mhc_reduce_wide_shifted_kernel<2, kEmitFp8>
          <<<grid, kWideReduceThreads, 0, stream>>>(reduce);
    else if (plan.rounds == 1)
      launch_wide_normal<kEmitFp8, 1>(reduce, plan.partial, grid, stream);
    else
      launch_wide_normal<kEmitFp8, 2>(reduce, plan.partial, grid, stream);
  }

  // Wide 实例单独编译，与主核分属不同的代码对象。
  void launch_wide_reduce(const ReduceParams &reduce, const ReducePlan &plan,
                          dim3 grid, hipStream_t stream)
  {
    if (reduce.flags & kOutputFp8Flag)
      launch_wide_impl<true>(reduce, plan, grid, stream);
    else
      launch_wide_impl<false>(reduce, plan, grid, stream);
  }
}  // namespace deepgemm::mega_mhc
