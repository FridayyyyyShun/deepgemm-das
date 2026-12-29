// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

namespace deepgemm::mega_mhc {

// 主机和设备内核共用的投影与部分和布局。
constexpr int kNumRoutes = 4;
constexpr int kNumHCOutputs = kNumRoutes * (kNumRoutes + 2);
constexpr int kSlotsPerToken = 32;  // 投影、两个平方和以及填充。

// Fn 以 BF16 打包，维度为 [H / kChunkH, 路, 操作数, lane, 半片, 元素]。
constexpr int kBf16Bytes = 2;
constexpr int kPackedFnOperands = 3;
constexpr int kPackedFnLanes = 64;
constexpr int kPackedFnHalves = 2;
constexpr int kPackedFnValuesPerHalf = 4;
constexpr int kPackedFnValuesPerLane = kPackedFnHalves * kPackedFnValuesPerHalf;
constexpr int kPackedFnValuesPerOperand = kPackedFnLanes * kPackedFnValuesPerLane;
constexpr int kPackedFnLaneBytes = kPackedFnValuesPerLane * kBf16Bytes;
constexpr int kPackedFnOperandBytes = kPackedFnLanes * kPackedFnLaneBytes;
constexpr int kPackedFnRouteBytes = kPackedFnOperands * kPackedFnOperandBytes;
constexpr int kPackedFnChunkBytes = kNumRoutes * kPackedFnRouteBytes;

constexpr int kOutputFp8Flag = 1;  // 同时输出所请求的缩放因子。
constexpr int kOutputBf16Flag = 2;

constexpr int kBlockM = 32;
constexpr int kBlockM16 = 16;
constexpr int kFrameM16 = 128;
constexpr int kChunkH = 32;
constexpr int kNumThreads = 256;
constexpr int kMaxDirectSlots = 8;
constexpr int kShiftedReduceSplits = 4;
constexpr int kMaxNormalReduceSplits = 8;
constexpr int kWideReduceThreads = 512;
constexpr int kReduceVectorWidth = 8;
constexpr int kReduceGateThreads = 64;

// 主机根据目标架构选择发射方案。
enum class MainTile { M32, M16, M1H64 };
enum class PartialMode { Direct, Grouped };
enum class ReduceTile { Standard, SplitH, Wide, Wave4 };

struct MainPlan {
  MainTile tile;
  int num_splits;
  int frames_per_split;
  int grid_x;
  int grid_y;
  int grid_z;
  bool grouped;
  bool full_tokens;
};

struct ReducePlan {
  ReduceTile tile;
  PartialMode partial;
  int rounds;  // 轮数为 0 时使用运行时循环。
  int lds_bytes;
  bool needs_bf16_scratch;
  int splits = 1;  // Normal Split-H 的每 token CTA 数。
};

// 各架构的发射入口将这些字段转换为设备内核参数。
struct MegaMhcLaunchArgs {
  const void* x;
  const void* residual;
  const void* prev_mix;  // Normal 模式为空。
  const void* post_mix;
  const void* comb_mix;
  const void* fn;
  const void* mix_scales;
  const void* mix_bases;
  const void* rmsnorm_weight;
  void* new_residual;
  void* u_io;  // BF16 输出或 Shifted 模式临时缓冲。两者均不需要时为空。
  void* new_prev_mix;
  void* new_post_mix;
  void* new_comb_mix;
  void* y_fp8;
  void* y_gemm_sf;
  void* y_routed_sf;
  void* y_shared_sf;
  void* partial;  // FP32 部分和 [tokens, num_slots, kSlotsPerToken]。
  void* fn_packed;
  int pack_fn;  // fn_packed 已包含打包权重时为 0。
  int num_tokens;
  int hidden;
  MainPlan main;
  ReducePlan reduce;
  int gemm_sf_stride1;
  int shared_sf_block_m;
  int shared_sf_stride1;
  int num_sinkhorn_iters;
  float hc_norm_eps;
  float hc_pre_eps;
  float hc_post_scale;
  float sinkhorn_eps;
  float rmsnorm_eps;
  float rmsnorm_scale;
  bool is_shifted;
  int flags;  // 输出标志 kOutputFp8Flag 和 kOutputBf16Flag。
  void* stream;
};

void mega_mhc_launch_gfx936(const MegaMhcLaunchArgs& args);
void mega_mhc_launch_full_h(const MegaMhcLaunchArgs& args);
void mega_mhc_pack_fn_gfx936(const MegaMhcLaunchArgs& args);
void mega_mhc_launch_gfx938(const MegaMhcLaunchArgs& args);
void mega_mhc_pack_fn_gfx938(const MegaMhcLaunchArgs& args);

}  // namespace deepgemm::mega_mhc
