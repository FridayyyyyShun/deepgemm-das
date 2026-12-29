// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// mega_mhc 的实例选择与发射：32-token tile、M16/H128 与架构共用入口。
#pragma once

#include "mega_mhc_common.cuh"
#include "mega_mhc_math.cuh"
#include "mega_mhc_pack_fn.cuh"
#include "mega_mhc_main.cuh"
#include "mega_mhc_main_m16.cuh"
#include "mega_mhc_epilogue.cuh"

namespace deepgemm::mega_mhc
{
  // 实现在独立编译的多帧目标文件中。
  void launch_m16_multi_frame(const MainParams &main, dim3 grid, hipStream_t stream,
                              bool shifted, bool full_tokens, bool grouped);

  // ---- 架构共用的 launch ----

  void launch_m1_h64(const MainParams &main, dim3 grid, hipStream_t stream,
                     bool shifted);

  // 分配临时工作区前已选定 ReducePlan。
  // 此处根据计划发射对应的内核实例。
  void launch_wide_reduce(const ReduceParams &reduce, const ReducePlan &plan,
                          dim3 grid, hipStream_t stream);

  // 每个分支都必须发射一个 kernel：漏发会让该 token 的输出停在调用方的初值，
  // 而不是报错。计划里出现没有实例的轮数时由 default 落到动态循环。
  template <bool kShifted, bool kEmitFp8, PartialMode kPartial>
  static inline void launch_standard_reduce(const ReduceParams &reduce, const ReducePlan &plan,
                                    dim3 grid, hipStream_t stream)
  {
    switch (plan.rounds)
    {
      case 2:
        mega_mhc_reduce_kernel<kShifted, kEmitFp8, kPartial, 2>
            <<<grid, kNumThreads, plan.lds_bytes, stream>>>(reduce);
        return;
      case 3:
        mega_mhc_reduce_kernel<kShifted, kEmitFp8, kPartial, 3>
            <<<grid, kNumThreads, plan.lds_bytes, stream>>>(reduce);
        return;
      case 4:
        mega_mhc_reduce_kernel<kShifted, kEmitFp8, kPartial, 4>
            <<<grid, kNumThreads, plan.lds_bytes, stream>>>(reduce);
        return;
      case 5:
        mega_mhc_reduce_kernel<kShifted, kEmitFp8, kPartial, 5>
            <<<grid, kNumThreads, plan.lds_bytes, stream>>>(reduce);
        return;
      default:
        mega_mhc_reduce_kernel<kShifted, kEmitFp8, kPartial, 0>
            <<<grid, kNumThreads, 0, stream>>>(reduce);
    }
  }

  template <bool kEmitFp8, PartialMode kPartial>
  static inline void launch_normal_split_h(const ReduceParams &reduce, const ReducePlan &plan,
                                           dim3 grid, hipStream_t stream)
  {
    if (plan.rounds == 1)
      mega_mhc_reduce_normal_split_h_kernel<kEmitFp8, kPartial, 1>
          <<<grid, kWideReduceThreads, 0, stream>>>(reduce);
    else
      mega_mhc_reduce_normal_split_h_kernel<kEmitFp8, kPartial, 2>
          <<<grid, kWideReduceThreads, 0, stream>>>(reduce);
  }

  template <bool kShifted, bool kEmitFp8>
  static inline void launch_reduce(const ReduceParams &reduce, const ReducePlan &plan, hipStream_t stream)
  {
    const dim3 grid(reduce.num_tokens);
    if (plan.tile == ReduceTile::SplitH)
    {
      if constexpr (kShifted)
      {
        const dim3 split_grid(grid.x, kShiftedReduceSplits + 1);
        if (plan.partial == PartialMode::Direct)
          mega_mhc_reduce_shifted_split_h_kernel<PartialMode::Direct, kEmitFp8>
              <<<split_grid, kNumThreads, 0, stream>>>(reduce);
        else
          mega_mhc_reduce_shifted_split_h_kernel<PartialMode::Grouped, kEmitFp8>
              <<<split_grid, kNumThreads, 0, stream>>>(reduce);
        return;
      }
      else
      {
        const dim3 split_grid(grid.x, plan.splits);
        if (plan.partial == PartialMode::Direct)
          launch_normal_split_h<kEmitFp8, PartialMode::Direct>(reduce, plan, split_grid, stream);
        else
          launch_normal_split_h<kEmitFp8, PartialMode::Grouped>(reduce, plan, split_grid, stream);
        return;
      }
    }
    if (plan.tile == ReduceTile::Wide)
    {
      launch_wide_reduce(reduce, plan, grid, stream);
      return;
    }
    if constexpr (kShifted)
    {
      if (plan.tile == ReduceTile::Wave4)
      {
        const dim3 wave_grid((static_cast<uint64_t>(reduce.num_tokens) + 3) / 4);
        if (plan.partial == PartialMode::Direct)
        {
          mega_mhc_reduce_shifted_wave4_kernel<kEmitFp8, PartialMode::Direct>
              <<<wave_grid, 64, 0, stream>>>(reduce);
          return;
        }
        if constexpr (kEmitFp8)
        {
          mega_mhc_reduce_shifted_wave4_kernel<true, PartialMode::Grouped>
              <<<wave_grid, 64, 0, stream>>>(reduce);
          return;
        }
        // Grouped + BF16-only 没有 Wave4 实例：交给下面的通用 CTA，
        // 不能在这里 return（否则一个 kernel 都不会发射）。
      }
    }
    if (plan.partial == PartialMode::Direct)
      launch_standard_reduce<kShifted, kEmitFp8, PartialMode::Direct>(reduce, plan, grid, stream);
    else
      launch_standard_reduce<kShifted, kEmitFp8, PartialMode::Grouped>(reduce, plan, grid, stream);
  }

  template <int kShifted, bool kFull>
  static inline void launch_main(const MainParams &main, const MainPlan &plan,
                                 hipStream_t stream)
  {
    const dim3 grid(plan.grid_x, plan.grid_y, plan.grid_z);
    if (plan.tile == MainTile::M1H64)
    {
      launch_m1_h64(main, grid, stream, kShifted != 0);
      return;
    }
    if (plan.tile == MainTile::M16)
    {
      launch_m16_multi_frame(main, grid, stream, kShifted != 0, kFull, plan.grouped);
      return;
    }
    mega_mhc_main_kernel<kShifted, kFull><<<grid, kNumThreads, 0, stream>>>(main);
  }

  template <int kShifted>
  static inline void launch_forward(const MainParams &main, const ReduceParams &reduce,
                             const MegaMhcLaunchArgs &args, hipStream_t stream)
  {
    if (args.main.full_tokens)
      launch_main<kShifted, true>(main, args.main, stream);
    else
      launch_main<kShifted, false>(main, args.main, stream);
    if (args.flags & kOutputFp8Flag)
      launch_reduce<(kShifted != 0), true>(reduce, args.reduce, stream);
    else
      launch_reduce<(kShifted != 0), false>(reduce, args.reduce, stream);
  }

  static inline void mega_mhc_launch_common(const MegaMhcLaunchArgs &a)
  {
    hipStream_t stream = reinterpret_cast<hipStream_t>(a.stream);

    MainParams main{};
    main.x = reinterpret_cast<const bf16 *>(a.x);
    main.residual = reinterpret_cast<const bf16 *>(a.residual);
    main.post_mix = reinterpret_cast<const float *>(a.post_mix);
    main.comb_mix = reinterpret_cast<const float *>(a.comb_mix);
    main.prev_mix = reinterpret_cast<const float *>(a.prev_mix);
    main.fn_packed = reinterpret_cast<const bf16 *>(a.fn_packed);
    main.new_residual = reinterpret_cast<bf16 *>(a.new_residual);
    main.u_out = reinterpret_cast<bf16 *>(a.u_io);
    main.partial = reinterpret_cast<float *>(a.partial);
    main.num_tokens = a.num_tokens;
    main.hidden = a.hidden;
    main.num_splits = a.main.num_splits;
    main.num_slots = a.main.num_splits;
    main.frames_per_split = a.main.frames_per_split;

    ReduceParams reduce{};
    reduce.partial = reinterpret_cast<const float *>(a.partial);
    reduce.mix_scales = reinterpret_cast<const float *>(a.mix_scales);
    reduce.mix_bases = reinterpret_cast<const float *>(a.mix_bases);
    reduce.rmsnorm_weight = reinterpret_cast<const bf16 *>(a.rmsnorm_weight);
    reduce.new_residual = reinterpret_cast<const bf16 *>(a.new_residual);
    reduce.u_io = reinterpret_cast<bf16 *>(a.u_io);
    reduce.new_prev_mix = reinterpret_cast<float *>(a.new_prev_mix);
    reduce.new_post_mix = reinterpret_cast<float *>(a.new_post_mix);
    reduce.new_comb_mix = reinterpret_cast<float *>(a.new_comb_mix);
    reduce.y_fp8 = reinterpret_cast<uint8_t *>(a.y_fp8);
    reduce.y_gemm_sf = reinterpret_cast<int *>(a.y_gemm_sf);
    reduce.y_routed_sf = reinterpret_cast<int *>(a.y_routed_sf);
    reduce.y_shared_sf = reinterpret_cast<int *>(a.y_shared_sf);
    reduce.num_tokens = a.num_tokens;
    reduce.hidden = a.hidden;
    reduce.num_slots = a.main.num_splits;
    reduce.normal_split_width = a.hidden / (a.reduce.splits > 1 ? a.reduce.splits : 1);
    reduce.gemm_sf_stride1 = a.gemm_sf_stride1;
    reduce.shared_sf_block_m = a.shared_sf_block_m;
    reduce.shared_sf_stride1 = a.shared_sf_stride1;
    reduce.hc_norm_eps = a.hc_norm_eps;
    reduce.hc_pre_eps = a.hc_pre_eps;
    reduce.hc_post_scale = a.hc_post_scale;
    reduce.sinkhorn_eps = a.sinkhorn_eps;
    reduce.num_sinkhorn_iters = a.num_sinkhorn_iters;
    reduce.rmsnorm_eps = a.rmsnorm_eps;
    reduce.rmsnorm_scale = a.rmsnorm_scale;
    reduce.is_shifted = a.is_shifted;
    reduce.flags = a.flags;

    // 把 fn 打包成 packed 布局。已经用 `mega_mhc_prepare_fn` 备好权重的调用方
    // 会把 pack_fn 置 0，于是这一步整个跳过。
    if (a.pack_fn)
      pack_fn_only(a);

    if (a.is_shifted)
      launch_forward<1>(main, reduce, a, stream);
    else
      launch_forward<0>(main, reduce, a, stream);
  }
}  // namespace deepgemm::mega_mhc
