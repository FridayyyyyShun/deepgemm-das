// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Two FP4 Paged MQA Logits schemes coexist in deepgemm-das:
//
//   Scheme 1 (DeepGEMM native FP8-MMAC, 8 CTAs/CU, gfx938):
//     Files:   csrc/arch/gfx938/paged_mqa_logits/paged_mqa_logits_fp4_fp8.{hpp,cu}
//              csrc/arch/gfx936_gfx938_shared/include/paged_mqa_logits/paged_mqa_logits_fp4_impl.hpp
//              csrc/arch/gfx936_gfx938_shared/paged_mqa_logits/paged_mqa_logits_fp4.cu (gfx936 FP16)
//     Kernels: paged_mqa_fp4_bf8_direct_kernel
//              paged_mqa_fp4_bf8_direct_kv_reuse_kernel
//              paged_mqa_fp4_bf8_extent_kernel
//              paged_mqa_fp4_bf8_persistent_kv_reuse_kernel
//     Math:    E2M1 -> E5M2 (bf8) via __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts
//     ABI:     deepgemm::fp8_fp4_paged_mqa_logits / get_paged_mqa_logits_metadata
//              kv_cache [pages, block_kv, 1, 68] where block_kv matches table_block_size
//     Best at: dense decode (rpr=1, table_block_size=64), ~22% faster than Scheme 2 on gfx938 64CU.
//
//   Scheme 2 (Migrated from lightop commit 8e7a8eb1, 4-CTA/CU + row reuse / req6):
//     File:    csrc/arch/gfx936_gfx938_shared/paged_mqa_logits/paged_mqa_logits_fp4_row_reuse.cu
//     Kernels: dg_fp4_paged_logits_metadata
//              dg_fp4_paged_logits_persistent
//              dg_fp4_paged_logits_grid
//              dg_fp4_paged_logits_row_reuse
//              dg_fp4_paged_logits_req6_gfx938
//     Math:    E2M1 -> E4M3 (gfx938) / BF16 MMAC fallback, exact per-row/tile exponent pivot
//     Opt:     4 CTAs/CU & reuse_dense_rows=true on BOTH 64-CU (256 CTAs) and 72-CU (288 CTAs)
//              gfx938; generalized balance_row_schedule, active_sms (<1152 -> 144, balanced -> 3/4),
//              and max_ctas (short/paired fallback -> 144).
//     ABI:     deepgemm::paged_mqa_logits_fp4 / get_paged_mqa_logits_fp4_metadata (LightOp ABI v3)
//              kv_cache [pages, 64, 1, 68] for both table_block_size=64 (dense) and 8 (sparse)
//     Best at: verify (rpr=6, req6), draft (rpr=5, row_reuse), and sparse candidate (tb=8).
//
// BF16 output requires Scheme 2 (auto or row_reuse). Forcing bf8 raises an error.
// FP32 dispatch for paged_mqa_logits_fp4:
//   DG_FP4_PAGED_MQA_KERNEL = auto (default) | row_reuse | bf8
//     - row_reuse: always use Scheme 2 (bit-exact with lightop)
//     - bf8:       force Scheme 1 when shape/layout compatible (tb=64, rpr=1, out=None)
//     - auto:      use Scheme 1 for dense decode (tb=64, rpr=1, out=None, gfx938);
//                  use Scheme 2 for verify/draft (rpr>1), sparse (tb=8), and preallocated out.
#pragma once

#include <cstdint>
#include <optional>
#include <torch/extension.h>

namespace deepgemm {

inline constexpr int64_t kPagedMqaLogitsFp4Abi = 3;
inline constexpr int64_t kPagedMqaLogitsFp4PairMinRequests = 8;
inline constexpr int64_t kPagedMqaLogitsFp4MaxScheduleRows = 16384;

torch::Tensor paged_mqa_logits_fp4(
    const torch::Tensor& q, const torch::Tensor& q_sf, const torch::Tensor& kv_cache,
    const torch::Tensor& weights, const torch::Tensor& context_lens, const torch::Tensor& block_table,
    const std::optional<torch::Tensor>& schedule_meta, int64_t max_context_len,
    int64_t table_block_size = 64, std::optional<torch::Tensor> out = std::nullopt,
    int64_t rows_per_request = 1, std::optional<at::ScalarType> out_dtype = std::nullopt);

torch::Tensor get_paged_mqa_logits_fp4_metadata(
    const torch::Tensor& context_lens, int64_t block_kv, int64_t num_sms,
    int64_t rows_per_request = 1);

} // namespace deepgemm
