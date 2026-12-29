// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// 校验张量参数，并选择和发射 Mega-MHC 内核。

#include "arch_dispatch.h"

#include "mega_mhc.h"
#include "mega_mhc_launch_args.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace deepgemm::mega_mhc {

namespace {

constexpr int kMinHiddenHost = 32;
constexpr int kMaxHiddenHost = 32768;
constexpr int kMaxSlotsHost = 160;
// 每个 lane 用一条 16 字节加载指令读取打包记录。
constexpr int kPackedFnAlignment = kPackedFnLaneBytes;

constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

// 打包与校验共用同一权重布局。
std::array<int64_t, 6> packed_fn_shape(int64_t hidden) {
  return {hidden / kChunkH, kNumRoutes, kPackedFnOperands,
          kPackedFnLanes, kPackedFnHalves, kPackedFnValuesPerHalf};
}

bool has_packed_fn_shape(const torch::Tensor& tensor, int64_t hidden) {
  const auto shape = packed_fn_shape(hidden);
  if (tensor.dim() != static_cast<int64_t>(shape.size())) return false;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (tensor.size(static_cast<int64_t>(i)) != shape[i]) return false;
  }
  return true;
}

// ---- 归约实例的形状约束 ----

constexpr int kStandardColsPerRound = kNumThreads * kReduceVectorWidth;
// Shifted 归约中由一个 wave 执行门控。
constexpr int kShiftedColsPerRound =
    (kNumThreads - kReduceGateThreads) * kReduceVectorWidth;
constexpr int kWideNormalColsPerRound = kWideReduceThreads * kReduceVectorWidth;
constexpr int kWideShiftedColsPerRound =
    (kWideReduceThreads - kReduceGateThreads) * kReduceVectorWidth;
constexpr int kWave4ColsPerRound = 64 * kReduceVectorWidth;

// 与 launch_standard_reduce 的实例保持一致。轮数为 0 时使用运行时循环。
constexpr int kNormalRoundsInstances = 5;
constexpr int kShiftedRoundsInstances = 5;

constexpr bool rounds_instance_available(int rounds, bool shifted) {
  const int limit = shifted ? kShiftedRoundsInstances : kNormalRoundsInstances;
  return rounds >= 2 && rounds <= limit;
}

constexpr int standard_rounds(int hidden, bool shifted) {
  return ceil_div(hidden, shifted ? kShiftedColsPerRound : kStandardColsPerRound);
}

// 每个分片应在一轮内处理完，并保留完整的 FP8 缩放分组。
constexpr bool split_h_fits(int hidden, bool emit_fp8) {
  if (hidden > kShiftedReduceSplits * kStandardColsPerRound) return false;
  if (hidden % (kShiftedReduceSplits * kReduceVectorWidth) != 0) return false;
  return !emit_fp8 || hidden % (kShiftedReduceSplits * 128) == 0;
}

// Normal Split-H 每 token 的 CTA 数：优先大分片以增加并行度，但每 token 的
// 完整 collapse 会被复制，总 CTA 数不超过 num_sms 以避免吞吐回退。
constexpr int choose_normal_split_h(int hidden, int num_tokens, int num_sms, bool emit_fp8) {
  const int unit = emit_fp8 ? 128 : 8;
  // H=4096 的归一化只有一轮，增加分片只摊薄尾部；4 路以上收益不足以抵消复制的 collapse。
  const int max_splits = hidden <= kWideNormalColsPerRound ? 4 : kMaxNormalReduceSplits;
  for (int splits = max_splits; splits >= 2; splits >>= 1) {
    if (hidden % (splits * unit) != 0) continue;
    if (static_cast<int64_t>(num_tokens) * splits > num_sms) continue;
    return splits;
  }
  return 1;
}

// Wide Normal 提供一轮和两轮实例。
constexpr bool wide_normal_fits(int hidden) {
  return hidden <= 2 * kWideNormalColsPerRound;
}

// Wide Shifted 只在第二轮屏蔽越界元素，第一轮必须是完整块。
constexpr bool wide_shifted_fits(int hidden) {
  return hidden > kWideShiftedColsPerRound && hidden <= 2 * kWideShiftedColsPerRound;
}

// 每个 wave 处理完整轮次及对应的全部缩放分组。
constexpr bool wave4_fits(int hidden) { return hidden % kWave4ColsPerRound == 0; }

// ---- 分派阈值 ----

constexpr int kSplitHMinCols = 4096;
constexpr int kWideMinCtasPerCu = 1;
constexpr int kMediumBatchMaxTokens = 256;
constexpr int kWave4MinTokens = 8192;
constexpr int kUnrollMinTokens = 64;
constexpr int kResidencyLdsBytes = 8 * 1024;
constexpr int kResidencyMaxTokens = 8192;
// M16 的 split 数（= 每 token 的 partial 槽数）：下限 kMinM16Slots；上限由
// m_blocks * slots 覆盖 kM16CtasPerCu * num_sms 个 CTA 决定；每 CTA 至少
// kMinFramesPerCta 帧，否则保持满拆（每 CTA 一帧）。
constexpr int kMinM16Slots = 4;
constexpr int kM16CtasPerCu = 2;
constexpr int kMinFramesPerCta = 4;

int choose_m16_slots(int m_blocks, int total_frames, int num_sms, bool full_tokens) {
  const int64_t target = static_cast<int64_t>(kM16CtasPerCu) * num_sms;
  // 原规则先取“刚好填满 2 CTA/CU 目标”的槽数；保留它用于 grouped full-block
  // 路径（full_tokens + 整块分片，grid 会排成 8-CTA 组），该路径的 shared-entry
  // 调度与 grouped 发射在 sweep 中仍是最快的，不切换到线性 grid。
  int current = total_frames;
  for (int slots = std::min(kMinM16Slots, total_frames); slots <= total_frames; ++slots) {
    if (total_frames % slots != 0) continue;
    if (total_frames / slots < kMinFramesPerCta) break;
    if (static_cast<int64_t>(m_blocks) * slots >= target) {
      current = slots;
      break;
    }
  }
  if (full_tokens && current == total_frames && total_frames >= 8 &&
      total_frames % 8 == 0)
    return current;

  // 波填充成本：一个 CTA 处理 frames 帧，wave 数为 ceil(CTAs / (2*SM))。
  // 用整数运算表示 waves * (frames + 0.5)（0.5 是每波固定的 CTA 调度开销），
  // 避免低填充末波；不使用针对某个 T/H 的白名单。
  int best_cost = 1 << 30;
  for (int slots = std::min(kMinM16Slots, total_frames); slots <= total_frames; ++slots) {
    if (total_frames % slots != 0) continue;
    const int frames = total_frames / slots;
    const int64_t ctas = static_cast<int64_t>(m_blocks) * slots;
    const int waves = static_cast<int>((ctas + target - 1) / target);
    const int cost = waves * (2 * frames + 1);
    if (cost < best_cost) best_cost = cost;
  }
  int best_full = 0;
  int best_any = 0;
  for (int slots = std::min(kMinM16Slots, total_frames); slots <= total_frames; ++slots) {
    if (total_frames % slots != 0) continue;
    const int frames = total_frames / slots;
    const int64_t ctas = static_cast<int64_t>(m_blocks) * slots;
    const int waves = static_cast<int>((ctas + target - 1) / target);
    if (waves * (2 * frames + 1) != best_cost) continue;
    if (best_any == 0 || slots < best_any) best_any = slots;
    if (ctas >= target && (best_full == 0 || slots < best_full)) best_full = slots;
  }
  // 成本并列时优先满足目标驻留 CTA 数的更小槽位。
  return best_full != 0 ? best_full : best_any;
}

// 按 H32 块等分，使 CTA 数接近目标值。
int choose_splits(int hidden, int num_m_blocks, int num_sms) {
  const int total = hidden / kChunkH;
  const int target = std::max(1, (8 * num_sms + num_m_blocks - 1) / num_m_blocks);
  // token 网格较小时，提高目标 CTA 数以增加并行度。
  const int floor_splits = num_m_blocks <= 2 ? num_sms : (num_m_blocks <= 64 ? num_sms / 2 : 1);
  const int want = std::max(target, floor_splits);
  // 输入至少有两块时，每个 CTA 至少处理两块。
  const int cap = std::min(kMaxSlotsHost, std::max(1, total / 2));
  int best = 1;
  for (int d = 1; d <= total && d <= cap; ++d) {
    if (total % d != 0) continue;
    best = d;
    if (d >= want) break;
  }
  return best;
}

template <typename GridSize>
MainPlan select_main_plan(int num_tokens, int hidden, int num_sms, bool m1_aligned,
                          const GridSize (&max_grid_size)[3]) {
  const int num_m_blocks = ceil_div(num_tokens, kBlockM16);
  if (num_tokens == 1 && m1_aligned) {
    constexpr int kFrameM1H64Host = 64;
    const int splits = ceil_div(hidden, kFrameM1H64Host);
    return {MainTile::M1H64, splits, 1, splits, 1, 1, false, true};
  }
  // M16 按 H128 帧分片，无法整分或超出槽数上限时由 M32 按 H32 分片。
  const int m16_frames = hidden % kFrameM16 == 0 ? hidden / kFrameM16 : 0;
  if (m16_frames >= 1 && m16_frames <= kMaxSlotsHost) {
    const bool full_tokens = num_tokens % kBlockM16 == 0;
    int m16_splits = choose_m16_slots(num_m_blocks, m16_frames, num_sms, full_tokens);
    // For a non-full M16 tile whose tail occupies at least half a block, the
    // overlap-tail kernel is compiled from the single full-block body. Prefer
    // the full-frame grouped layout (when 8-CTA grouping is legal) so that
    // instance keeps its 2 CTA/CU occupancy instead of a linear 1 CTA/CU layout.
    const int tail_rows_for_slots = num_tokens % kBlockM16;
    if (tail_rows_for_slots >= kBlockM16 / 2 &&
        m16_frames >= 8 && m16_frames % 8 == 0 && max_grid_size[0] >= 8 &&
        static_cast<int64_t>(max_grid_size[1]) >= num_m_blocks &&
        static_cast<int64_t>(max_grid_size[2]) >= m16_frames / 8)
      m16_splits = m16_frames;
    const int frames = m16_frames / m16_splits;
    // 设备网格尺寸允许时，将 M16 CTA 按八个一组组织。
    const bool grouped = m16_splits == m16_frames && m16_splits >= 8 &&
        m16_splits % 8 == 0 && max_grid_size[0] >= 8 &&
        static_cast<int64_t>(max_grid_size[1]) >= num_m_blocks &&
        static_cast<int64_t>(max_grid_size[2]) >= m16_splits / 8;
    if (grouped)
      return {MainTile::M16, m16_splits, frames, 8, num_m_blocks, m16_splits / 8, true, full_tokens};
    return {MainTile::M16, m16_splits, frames, num_m_blocks, m16_splits, 1, false, full_tokens};
  }
  const int m32_splits = choose_splits(hidden, num_m_blocks, num_sms);
  const int m32 = static_cast<int>((int64_t(num_tokens) + kBlockM - 1) / kBlockM);
  return {MainTile::M32, m32_splits, 1, m32, m32_splits, 1, false,
          num_tokens % kBlockM == 0};
}

constexpr int reduce_rounds(int hidden, int workers) {
  const int stride = workers * kReduceVectorWidth;
  return (hidden + stride - 1) / stride;
}

// Grouped 路径为部分输出模式预留 LDS，以限制驻留度。
bool grouped_wants_lds_reserve(int hidden, bool shifted, bool emit_fp8) {
  if (!(!emit_fp8 || shifted)) return false;
  return hidden != 5120 || (shifted && emit_fp8);
}

ReducePlan select_reduce_plan(int num_tokens, int hidden, int num_sms, int num_slots,
                              bool shifted, bool emit_fp8, bool write_bf16,
                              bool vector_aligned) {
  const PartialMode partial =
      num_slots <= kMaxDirectSlots ? PartialMode::Direct : PartialMode::Grouped;
  if (shifted && vector_aligned) {
    if (num_tokens <= num_sms && hidden >= kSplitHMinCols && split_h_fits(hidden, emit_fp8))
      return {ReduceTile::SplitH, partial, 0, 0, !write_bf16};
    if (num_tokens > kWideMinCtasPerCu * num_sms &&
        num_tokens <= kMediumBatchMaxTokens && partial == PartialMode::Grouped &&
        wide_shifted_fits(hidden))
      return {ReduceTile::Wide, partial,
              reduce_rounds(hidden, kWideReduceThreads - kReduceGateThreads), 0, !write_bf16};
    if (num_tokens >= kWave4MinTokens && wave4_fits(hidden) &&
        (emit_fp8 || partial == PartialMode::Direct))
      return {ReduceTile::Wave4, partial, 0, 0, !write_bf16};
  }
  if (!shifted && vector_aligned && hidden >= kSplitHMinCols &&
      hidden <= 2 * kWideNormalColsPerRound && split_h_fits(hidden, emit_fp8)) {
    const int splits = choose_normal_split_h(hidden, num_tokens, num_sms, emit_fp8);
    if (splits > 1) {
      return {ReduceTile::SplitH, partial, reduce_rounds(hidden, kWideReduceThreads), 0,
              !write_bf16, splits};
    }
  }
  if (!shifted && num_tokens <= kMediumBatchMaxTokens && wide_normal_fits(hidden))
    return {ReduceTile::Wide, partial, reduce_rounds(hidden, kWideReduceThreads), 0, false};
  const int std_rounds = standard_rounds(hidden, shifted);
  const bool unroll = rounds_instance_available(std_rounds, shifted) &&
      (num_tokens >= kUnrollMinTokens || (!shifted && std_rounds == 2));
  const int rounds = unroll ? std_rounds : 0;
  int lds_bytes = 0;
  if (rounds != 0) {
    const bool reserve = partial == PartialMode::Direct
        ? num_tokens < kResidencyMaxTokens
        : grouped_wants_lds_reserve(hidden, shifted, emit_fp8);
    if (reserve) lds_bytes = kResidencyLdsBytes;
  }
  const bool needs_bf16_scratch = !write_bf16 && (shifted || rounds == 0);
  return {ReduceTile::Standard, partial, rounds, lds_bytes, needs_bf16_scratch};
}

// 16 字节向量读写的对齐要求。
bool aligned_16b(const void* ptr) {
  return ptr == nullptr || (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

}  // namespace

void mega_mhc(const torch::Tensor& x,
              const torch::Tensor& residual,
              const std::optional<torch::Tensor>& shifted_prev_mix,
              const torch::Tensor& post_mix,
              const torch::Tensor& comb_res_mix,
              const torch::Tensor& fn,
              const torch::Tensor& mix_scales,
              const torch::Tensor& mix_bases,
              const int& hc_mult,
              const float& hc_norm_eps,
              const float& hc_pre_eps,
              const float& hc_post_scale,
              const float& sinkhorn_eps,
              const int& num_sinkhorn_iters,
              const torch::Tensor& rmsnorm_weight,
              const float& rmsnorm_eps,
              const float& rmsnorm_scale,
              const torch::Tensor& new_residual,
              const std::optional<torch::Tensor>& new_prev_mix,
              const torch::Tensor& new_post_mix,
              const torch::Tensor& new_comb_res_mix,
              const std::optional<torch::Tensor>& y_bf16,
              const std::optional<torch::Tensor>& y_fp8,
              const std::optional<torch::Tensor>& y_gemm_sf,
              const std::optional<torch::Tensor>& y_routed_sf,
              const std::optional<torch::Tensor>& y_shared_sf,
              const std::optional<torch::Tensor>& fn_packed,
              const int& shared_sf_block_m) {
  const bool is_shifted = shifted_prev_mix.has_value();
  TORCH_CHECK(is_shifted == new_prev_mix.has_value(),
              "mega_mhc: shifted_prev_mix and new_prev_mix must both be given or both be None");
  TORCH_CHECK(y_routed_sf.has_value() == y_shared_sf.has_value(),
              "mega_mhc: y_routed_sf and y_shared_sf must be given together");
  TORCH_CHECK(!(y_gemm_sf.has_value() && y_routed_sf.has_value()),
              "mega_mhc: supply either y_gemm_sf or (y_routed_sf, y_shared_sf)");
  TORCH_CHECK(y_bf16.has_value() || y_fp8.has_value(),
              "mega_mhc: at least one of y_bf16 / y_fp8 must be requested");
  TORCH_CHECK(y_fp8.has_value() == (y_gemm_sf.has_value() || y_routed_sf.has_value()),
              "mega_mhc: the FP8 output requires its scaling factors");
  TORCH_CHECK(y_shared_sf.has_value() ? shared_sf_block_m > 0 : shared_sf_block_m == 0,
              "mega_mhc: shared_sf_block_m must be > 0 exactly when y_shared_sf is given");

  const int num_tokens = static_cast<int>(x.size(0));
  const int hidden = static_cast<int>(x.size(1));
  TORCH_CHECK(x.is_cuda(), "mega_mhc: tensors must be on a HIP device");
  TORCH_CHECK(x.dim() == 2, "mega_mhc: x must be [T, H]");
  TORCH_CHECK(hidden > 0, "mega_mhc: H must be positive");
  if (num_tokens == 0) return;

  // 在输入所在设备上查询设备属性和当前流。
  const c10::cuda::CUDAGuard device_guard(x.device());

  TORCH_CHECK(hc_mult == kNumRoutes, "mega_mhc: hc_mult must be 4, got ", hc_mult);
  TORCH_CHECK(residual.dim() == 3 && residual.size(0) == num_tokens &&
                  residual.size(1) == hc_mult && residual.size(2) == hidden,
              "mega_mhc: residual must be [T, hc_mult, H] matching x");
  TORCH_CHECK(post_mix.sizes() == torch::IntArrayRef({num_tokens, hc_mult, 1}),
              "mega_mhc: post_mix must be [T, hc_mult, 1]");
  TORCH_CHECK(comb_res_mix.sizes() ==
                  torch::IntArrayRef({num_tokens, hc_mult, hc_mult}),
              "mega_mhc: comb_res_mix must be [T, hc_mult, hc_mult]");
  TORCH_CHECK(fn.sizes() == torch::IntArrayRef({kNumHCOutputs, kNumRoutes * hidden}),
              "mega_mhc: fn must be [hc_mult*(hc_mult+2), hc_mult*H]");
  TORCH_CHECK(mix_scales.numel() == 3, "mega_mhc: mix_scales must be [3]");
  TORCH_CHECK(mix_bases.numel() == kNumHCOutputs,
              "mega_mhc: mix_bases must be [hc_mult*(hc_mult+2)]");
  TORCH_CHECK(rmsnorm_weight.numel() == hidden, "mega_mhc: rmsnorm_weight must be [H]");
  TORCH_CHECK(num_sinkhorn_iters >= 1, "mega_mhc: num_sinkhorn_iters must be >= 1");
  TORCH_CHECK(hidden % kChunkH == 0,
              "mega_mhc: H must be a multiple of ", kChunkH, ", got ", hidden);
  TORCH_CHECK(hidden <= kMaxHiddenHost, "mega_mhc: H must be <= ", kMaxHiddenHost,
              " (sanity bound), got ", hidden);
  TORCH_CHECK(new_residual.sizes() == residual.sizes(),
              "mega_mhc: new_residual must have the residual shape");
  TORCH_CHECK(new_post_mix.sizes() == post_mix.sizes(),
              "mega_mhc: new_post_mix must have the post_mix shape");
  TORCH_CHECK(new_comb_res_mix.sizes() == comb_res_mix.sizes(),
              "mega_mhc: new_comb_res_mix must have the comb_res_mix shape");
  if (is_shifted) {
    const auto& prev = shifted_prev_mix.value();
    TORCH_CHECK(prev.dim() == 3 && prev.size(0) == num_tokens &&
                    prev.size(1) == hc_mult && prev.size(2) == 1,
                "mega_mhc: shifted_prev_mix must be [T, hc_mult, 1]");
    TORCH_CHECK(new_prev_mix->sizes() == prev.sizes(),
                "mega_mhc: new_prev_mix must have the shifted_prev_mix shape");
  }

  const auto device = x.device();
  const auto check_dense = [&](const torch::Tensor& tensor, const torch::ScalarType& dtype,
                               const char* name) {
    TORCH_CHECK(tensor.scalar_type() == dtype, "mega_mhc: ", name, " has the wrong dtype");
    TORCH_CHECK(tensor.is_contiguous(), "mega_mhc: ", name, " must be contiguous");
    TORCH_CHECK(tensor.device() == device, "mega_mhc: ", name, " is on another device");
  };
  check_dense(x, torch::kBFloat16, "x");
  check_dense(residual, torch::kBFloat16, "residual");
  check_dense(new_residual, torch::kBFloat16, "new_residual");
  check_dense(post_mix, torch::kFloat, "post_mix");
  check_dense(comb_res_mix, torch::kFloat, "comb_res_mix");
  check_dense(fn, torch::kFloat, "fn");
  check_dense(mix_scales, torch::kFloat, "mix_scales");
  check_dense(mix_bases, torch::kFloat, "mix_bases");
  check_dense(new_post_mix, torch::kFloat, "new_post_mix");
  check_dense(new_comb_res_mix, torch::kFloat, "new_comb_res_mix");
  check_dense(rmsnorm_weight, torch::kBFloat16, "rmsnorm_weight");
  if (is_shifted) {
    check_dense(shifted_prev_mix.value(), torch::kFloat, "shifted_prev_mix");
    check_dense(new_prev_mix.value(), torch::kFloat, "new_prev_mix");
  }
  if (y_bf16.has_value()) {
    TORCH_CHECK(y_bf16->sizes() == x.sizes(), "mega_mhc: y_bf16 must be [T, H]");
    check_dense(y_bf16.value(), torch::kBFloat16, "y_bf16");
  }
  if (y_fp8.has_value()) {
    TORCH_CHECK(y_fp8->sizes() == x.sizes(), "mega_mhc: y_fp8 must be [T, H]");
    check_dense(y_fp8.value(), torch::kFloat8_e4m3fn, "y_fp8");
    TORCH_CHECK(hidden % kNumThreads == 0 && hidden % 128 == 0,
                "mega_mhc: the FP8 path needs H divisible by 256 and 128, got ", hidden);
  }
  const auto check_sf = [&](const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.dim() == 2 && tensor.size(0) == num_tokens &&
                    tensor.size(1) == hidden / 128,
                "mega_mhc: ", name, " must be [T, H/128]");
    TORCH_CHECK(tensor.scalar_type() == torch::kInt, "mega_mhc: ", name, " must be int32");
    TORCH_CHECK(tensor.device() == device, "mega_mhc: ", name, " is on another device");
  };
  if (y_gemm_sf.has_value()) {
    check_sf(y_gemm_sf.value(), "y_gemm_sf");
    TORCH_CHECK(y_gemm_sf->stride(0) == 1 && y_gemm_sf->stride(1) >= num_tokens,
                "mega_mhc: y_gemm_sf must be column-major with stride(1) >= T");
  }
  if (y_routed_sf.has_value()) {
    check_sf(y_routed_sf.value(), "y_routed_sf");
    TORCH_CHECK(y_routed_sf->is_contiguous(), "mega_mhc: y_routed_sf must be contiguous");
  }
  int shared_sf_stride1 = 0;
  if (y_shared_sf.has_value()) {
    check_sf(y_shared_sf.value(), "y_shared_sf");
    const int64_t align_block = ((shared_sf_block_m + 127) / 128) * 128;
    const int64_t required_rows =
        ((num_tokens + shared_sf_block_m - 1) / shared_sf_block_m) * align_block;
    TORCH_CHECK(y_shared_sf->stride(0) == 1 && y_shared_sf->stride(1) >= required_rows,
                "mega_mhc: y_shared_sf must be column-major with stride(1) >= required rows (",
                required_rows, ")");
    const int64_t required_elements =
        y_shared_sf->storage_offset() + required_rows +
        (hidden / 128 - 1) * y_shared_sf->stride(1);
    TORCH_CHECK(static_cast<uint64_t>(required_elements) * y_shared_sf->element_size() <=
                    y_shared_sf->storage().nbytes(),
                "mega_mhc: y_shared_sf storage is too small for the shared SF layout");
    shared_sf_stride1 = static_cast<int>(y_shared_sf->stride(1));
  }

  if (fn_packed.has_value()) {
    const auto& packed = fn_packed.value();
    TORCH_CHECK(packed.device() == x.device(), "mega_mhc: fn_packed is on another device");
    TORCH_CHECK(packed.scalar_type() == torch::kBFloat16 && packed.is_contiguous() &&
                    has_packed_fn_shape(packed, hidden),
                "mega_mhc: invalid fn_packed; regenerate it with mega_mhc_prepare_fn");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(packed.data_ptr()) & (kPackedFnAlignment - 1)) == 0u,
                "mega_mhc: fn_packed must be 16-byte aligned; regenerate it with "
                "mega_mhc_prepare_fn");
  }

  // 校验输入后确定发射尺寸。
  const auto* device_prop = at::cuda::getCurrentDeviceProperties();
  const int num_sms = device_prop->multiProcessorCount;
  const auto dg_arch = ::deepgemm::arch::from_name(device_prop->gcnArchName);
  const bool gfx936 = dg_arch == ::deepgemm::arch::Arch::kGfx936;
  const bool gfx938 = dg_arch == ::deepgemm::arch::Arch::kGfx938;

  // 全 H 融合核借用 BF16 输出暂存 U。仅 FP8 或不满足向量对齐时走分离路径。
  constexpr int kMinFullHTokens = 2560;
  const bool full_h_candidate =
      (gfx936 || gfx938) && is_shifted && y_bf16.has_value() &&
      (!y_fp8.has_value() || (reinterpret_cast<uintptr_t>(y_fp8->data_ptr()) & 7) == 0) &&
      (hidden == 4096 || hidden == 7168) && num_tokens >= kMinFullHTokens &&
      num_tokens % kBlockM16 == 0 && num_tokens / kBlockM16 <= device_prop->maxGridSize[0];
  bool aligned = false;
  if ((gfx936 || gfx938) && (num_tokens == 1 || full_h_candidate)) {
    aligned = aligned_16b(x.data_ptr()) && aligned_16b(residual.data_ptr()) &&
              aligned_16b(new_residual.data_ptr()) && aligned_16b(post_mix.data_ptr()) &&
              aligned_16b(comb_res_mix.data_ptr()) && aligned_16b(rmsnorm_weight.data_ptr());
    if (aligned && is_shifted) aligned = aligned_16b(shifted_prev_mix->data_ptr());
    if (aligned && is_shifted && y_bf16.has_value()) aligned = aligned_16b(y_bf16->data_ptr());
  }
  const bool fused = full_h_candidate && aligned;
  const MainPlan main = fused
      ? MainPlan{MainTile::M16, 1, hidden / kFrameM16, num_tokens / kBlockM16, 1, 1, false, true}
      : select_main_plan(num_tokens, hidden, num_sms, aligned,
                         device_prop->maxGridSize);
  // M1/H64 可在末尾使用 32 列分片。
  TORCH_CHECK(main.tile == MainTile::M1H64 || hidden % (main.num_splits * kChunkH) == 0,
              "mega_mhc: internal split selection produced an illegal split count");

  // ---- 临时工作区 ----
  const int num_slots = fused ? 0 : main.num_splits;
  const int64_t partial_bytes =
      static_cast<int64_t>(num_tokens) * num_slots * kSlotsPerToken * sizeof(float);
  // 临时工作区满足向量对齐。单独检查调用方提供的输出视图。
  const bool vector_aligned = aligned_16b(rmsnorm_weight.data_ptr()) &&
      (!y_bf16.has_value() || aligned_16b(y_bf16->data_ptr())) &&
      (!y_fp8.has_value() || (reinterpret_cast<uintptr_t>(y_fp8->data_ptr()) & 7) == 0);
  const ReducePlan reduce = fused
      ? ReducePlan{}
      : select_reduce_plan(num_tokens, hidden, num_sms, num_slots, is_shifted,
                           y_fp8.has_value(), y_bf16.has_value(), vector_aligned);
  const int64_t bf16_scratch_bytes =
      reduce.needs_bf16_scratch ? static_cast<int64_t>(num_tokens) * hidden * kBf16Bytes : 0;
  // 只为逐次打包路径预留打包缓冲。
  const int64_t fn_packed_bytes = fn_packed.has_value()
      ? 0
      : (static_cast<int64_t>(hidden) / kChunkH) * kPackedFnChunkBytes;
  // 融合路径无需 partial，调用方已打包 Fn 时也无需申请工作区。
  torch::Tensor scratch;
  if (!fused || !fn_packed.has_value()) {
    scratch = torch::empty({partial_bytes + bf16_scratch_bytes + kPackedFnAlignment +
                            fn_packed_bytes}, x.options().dtype(torch::kByte));
  }
  void* partial_ptr = fused ? nullptr : scratch.data_ptr();
  void* u_io_ptr = nullptr;
  if (y_bf16.has_value())
    u_io_ptr = y_bf16->data_ptr();
  else if (reduce.needs_bf16_scratch)
    u_io_ptr = static_cast<char*>(scratch.data_ptr()) + partial_bytes;

  MegaMhcLaunchArgs args{};
  args.x = x.data_ptr();
  args.residual = residual.data_ptr();
  args.prev_mix = is_shifted ? shifted_prev_mix->data_ptr() : nullptr;
  args.post_mix = post_mix.data_ptr();
  args.comb_mix = comb_res_mix.data_ptr();
  args.fn = fn.data_ptr();
  args.mix_scales = mix_scales.data_ptr();
  args.mix_bases = mix_bases.data_ptr();
  args.rmsnorm_weight = rmsnorm_weight.data_ptr();
  args.new_residual = new_residual.data_ptr();
  args.u_io = u_io_ptr;
  args.new_prev_mix = is_shifted ? new_prev_mix->data_ptr() : nullptr;
  args.new_post_mix = new_post_mix.data_ptr();
  args.new_comb_mix = new_comb_res_mix.data_ptr();
  args.y_fp8 = y_fp8.has_value() ? y_fp8->data_ptr() : nullptr;
  args.y_gemm_sf = y_gemm_sf.has_value() ? y_gemm_sf->data_ptr() : nullptr;
  args.y_routed_sf = y_routed_sf.has_value() ? y_routed_sf->data_ptr() : nullptr;
  args.y_shared_sf = y_shared_sf.has_value() ? y_shared_sf->data_ptr() : nullptr;
  const int64_t fn_off =
      ((partial_bytes + bf16_scratch_bytes + kPackedFnAlignment - 1) / kPackedFnAlignment) *
      kPackedFnAlignment;
  args.fn_packed = fn_packed.has_value()
                      ? const_cast<void*>(fn_packed->data_ptr())
                      : static_cast<void*>(static_cast<char*>(scratch.data_ptr()) + fn_off);
  args.pack_fn = fn_packed.has_value() ? 0 : 1;
  args.partial = partial_ptr;
  args.num_tokens = num_tokens;
  args.hidden = hidden;
  args.main = main;
  args.reduce = reduce;
  args.gemm_sf_stride1 = y_gemm_sf.has_value() ? static_cast<int>(y_gemm_sf->stride(1)) : 0;
  args.shared_sf_block_m = shared_sf_block_m;
  args.shared_sf_stride1 = shared_sf_stride1;
  args.num_sinkhorn_iters = num_sinkhorn_iters;
  args.hc_norm_eps = hc_norm_eps;
  args.hc_pre_eps = hc_pre_eps;
  args.hc_post_scale = hc_post_scale;
  args.sinkhorn_eps = sinkhorn_eps;
  args.rmsnorm_eps = rmsnorm_eps;
  args.rmsnorm_scale = rmsnorm_scale;
  args.is_shifted = is_shifted;
  args.flags = (y_fp8.has_value() ? kOutputFp8Flag : 0) |
               (y_bf16.has_value() ? kOutputBf16Flag : 0);
  args.stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();

#if defined(DEEPGEMM_ENABLE_GFX936)
  if (gfx936) {
    if (fused)
      mega_mhc_launch_full_h(args);
    else
      mega_mhc_launch_gfx936(args);
    return;
  }
#endif
#if defined(DEEPGEMM_ENABLE_GFX938)
  if (gfx938) {
    if (fused)
      mega_mhc_launch_full_h(args);
    else
      mega_mhc_launch_gfx938(args);
    return;
  }
#endif
  ::deepgemm::arch::unsupported("mega_mhc");
}

torch::Tensor mega_mhc_prepare_fn(const torch::Tensor& fn) {
  TORCH_CHECK(fn.is_cuda(), "mega_mhc_prepare_fn: fn must be on a HIP device");
  TORCH_CHECK(fn.scalar_type() == torch::kFloat && fn.is_contiguous(),
              "mega_mhc_prepare_fn: fn must be a contiguous float32 tensor");
  TORCH_CHECK(fn.dim() == 2 && fn.size(0) == kNumHCOutputs,
              "mega_mhc_prepare_fn: fn must be [", kNumHCOutputs, ", 4H]");
  TORCH_CHECK(fn.size(1) > 0 && fn.size(1) % kNumRoutes == 0,
              "mega_mhc_prepare_fn: fn.shape[1] must be 4H");
  const int64_t hidden64 = fn.size(1) / kNumRoutes;
  TORCH_CHECK(hidden64 >= kMinHiddenHost && hidden64 <= kMaxHiddenHost &&
                  hidden64 % kChunkH == 0,
              "mega_mhc_prepare_fn: H must be a multiple of ", kChunkH, " in [",
              kMinHiddenHost, ", ", kMaxHiddenHost, "], got ", hidden64);
  const int hidden = static_cast<int>(hidden64);
  const c10::cuda::CUDAGuard device_guard(fn.device());

  const auto shape = packed_fn_shape(hidden64);
  const std::vector<int64_t> shape_vec(shape.begin(), shape.end());
  auto packed = torch::empty(shape_vec, fn.options().dtype(torch::kBFloat16));
  MegaMhcLaunchArgs args{};
  args.fn = static_cast<const void*>(fn.data_ptr());
  args.fn_packed = static_cast<void*>(packed.data_ptr());
  args.hidden = hidden;
  args.pack_fn = 1;
  args.stream = at::cuda::getCurrentCUDAStream(fn.get_device()).stream();

#if defined(DEEPGEMM_ENABLE_GFX936) || defined(DEEPGEMM_ENABLE_GFX938)
  const auto dg_arch = ::deepgemm::arch::current();
#if defined(DEEPGEMM_ENABLE_GFX936)
  if (dg_arch == ::deepgemm::arch::Arch::kGfx936) {
    mega_mhc_pack_fn_gfx936(args);
    return packed;
  }
#endif
#if defined(DEEPGEMM_ENABLE_GFX938)
  if (dg_arch == ::deepgemm::arch::Arch::kGfx938) {
    mega_mhc_pack_fn_gfx938(args);
    return packed;
  }
#endif
#endif
  ::deepgemm::arch::unsupported("mega_mhc_prepare_fn");
}

}  // namespace deepgemm::mega_mhc
