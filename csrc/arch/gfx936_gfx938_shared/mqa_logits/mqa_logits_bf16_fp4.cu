// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "mqa_logits/common/backend.hpp"
#include "mqa_logits/common/validation.hpp"
#include "mqa_logits_bf16_fp4_impl.hpp"

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cstdint>

namespace deepgemm::mqa::bf16_fp4 {
namespace {

template <int HeadDim, int BM, int HeadBatch>
torch::Tensor launch_tiled(
    const torch::Tensor& q, const torch::Tensor& kv, const torch::Tensor& scales,
    const torch::Tensor& w, const torch::Tensor& ks, const torch::Tensor& ke,
    int max_seqlen_k) {
    constexpr int BN = 256;
    const int seq_len = q.size(0), seq_len_kv = kv.size(0), num_heads = q.size(1);
    auto out = common::allocate_logits(q, seq_len, max_seqlen_k);
    if (!seq_len || !seq_len_kv) return out;

    const dim3 grid(1 + (seq_len_kv - 1) / BN, 1 + (seq_len - 1) / BM);
    const auto stream = at::hip::getCurrentHIPStream();
    const auto* q_fp = reinterpret_cast<const bf16_t*>(q.data_ptr());
    const auto* kv_fp = reinterpret_cast<const uint8_t*>(kv.data_ptr());
    const auto* kv_sf = scales.data_ptr<int32_t>();
    const auto* weights = w.data_ptr<float>();
    const auto* cu_seq_len_k_start = ks.data_ptr<int32_t>();
    const auto* cu_seq_len_k_end = ke.data_ptr<int32_t>();
    auto* logits = out.data_ptr<float>();
    const int64_t stride_logits = out.stride(0);
    const bool even_m = (seq_len % BM == 0);
    const bool even_n = (seq_len_kv % BN == 0);
    if (even_m && even_n)
        bf16_fp4_tiled_kernel<HeadDim, BM, HeadBatch, true, true><<<grid, 256, 0, stream>>>(
            q_fp, kv_fp, kv_sf, weights, cu_seq_len_k_start, cu_seq_len_k_end, logits,
            seq_len, seq_len_kv, num_heads, max_seqlen_k, stride_logits);
    else if (even_m)
        bf16_fp4_tiled_kernel<HeadDim, BM, HeadBatch, true, false><<<grid, 256, 0, stream>>>(
            q_fp, kv_fp, kv_sf, weights, cu_seq_len_k_start, cu_seq_len_k_end, logits,
            seq_len, seq_len_kv, num_heads, max_seqlen_k, stride_logits);
    else if (even_n)
        bf16_fp4_tiled_kernel<HeadDim, BM, HeadBatch, false, true><<<grid, 256, 0, stream>>>(
            q_fp, kv_fp, kv_sf, weights, cu_seq_len_k_start, cu_seq_len_k_end, logits,
            seq_len, seq_len_kv, num_heads, max_seqlen_k, stride_logits);
    else
        bf16_fp4_tiled_kernel<HeadDim, BM, HeadBatch, false, false><<<grid, 256, 0, stream>>>(
            q_fp, kv_fp, kv_sf, weights, cu_seq_len_k_start, cu_seq_len_k_end, logits,
            seq_len, seq_len_kv, num_heads, max_seqlen_k, stride_logits);
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "mqa_logits BF16/FP4 launch failed: ", hipGetErrorString(status));
    return out;
}

}  // namespace

torch::Tensor mqa_logits_bf16_fp4(
    const torch::Tensor& q_fp, const torch::Tensor& kv_fp,
    const torch::Tensor& weights, const torch::Tensor& cu_seq_len_k_start,
    const torch::Tensor& cu_seq_len_k_end, const torch::Tensor& kv_sf,
    int64_t max_seqlen_k) {
    TORCH_CHECK(q_fp.scalar_type() == at::kBFloat16,
                "mqa_logits_bf16_fp4: Q must be BF16");
    TORCH_CHECK(q_fp.is_cuda() && q_fp.dim() == 3 &&
                (q_fp.size(2) == 64 || q_fp.size(2) == 128) &&
                q_fp.is_contiguous(),
                "q must be contiguous BF16 [T,H,64|128] on HIP");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q_fp.data_ptr()) % 4 == 0,
                "q data pointer must be 4-byte aligned for buffer_load_dwordx4");
    const int64_t seq_len = q_fp.size(0), num_heads = q_fp.size(1), head_dim = q_fp.size(2);
    const int64_t kv_packed_cols = head_dim / 2;  // Two E2M1 values per byte.
    TORCH_CHECK(num_heads > 0 && num_heads <= INT_MAX / (head_dim * 2),
                "head count must be positive and fit BF16 Q buffer offset limits");
    TORCH_CHECK(kv_fp.is_cuda() && kv_fp.device() == q_fp.device() &&
                kv_fp.scalar_type() == at::kChar && kv_fp.dim() == 2 &&
                kv_fp.size(1) == kv_packed_cols && kv_fp.is_contiguous(),
                "K must be contiguous packed E2M1 FP4 int8 [L,D/2]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(kv_fp.data_ptr()) % 4 == 0,
                "K data pointer must be 4-byte aligned for buffer_load_dwordx4");
    const int64_t seq_len_kv = kv_fp.size(0);
    TORCH_CHECK(kv_sf.is_cuda() && kv_sf.device() == q_fp.device() &&
                kv_sf.scalar_type() == at::kInt && kv_sf.dim() == 1 &&
                kv_sf.size(0) == seq_len_kv && kv_sf.is_contiguous(),
                "K scale must be packed UE8M0 int32 [L]");
    TORCH_CHECK(weights.is_cuda() && weights.device() == q_fp.device() &&
                weights.scalar_type() == at::kFloat && weights.dim() == 2 &&
                weights.size(0) == seq_len && weights.size(1) == num_heads &&
                weights.is_contiguous(), "weights must be contiguous FP32 [T,H]");
    TORCH_CHECK(cu_seq_len_k_start.is_cuda() && cu_seq_len_k_end.is_cuda() &&
                    cu_seq_len_k_start.device() == q_fp.device() && cu_seq_len_k_end.device() == q_fp.device() &&
                    cu_seq_len_k_start.scalar_type() == at::kInt && cu_seq_len_k_end.scalar_type() == at::kInt &&
                    cu_seq_len_k_start.dim() == 1 && cu_seq_len_k_end.dim() == 1 &&
                    cu_seq_len_k_start.size(0) == seq_len && cu_seq_len_k_end.size(0) == seq_len &&
                    cu_seq_len_k_start.is_contiguous() && cu_seq_len_k_end.is_contiguous(),
                "ks/ke must be contiguous int32 [T]");
    TORCH_CHECK(max_seqlen_k > 0 &&
                max_seqlen_k <= INT_MAX, "max_seqlen_k must be positive and int32-sized");
    TORCH_CHECK(seq_len_kv <= INT_MAX / kv_packed_cols && seq_len <= INT_MAX / (num_heads * head_dim * 2),
                "shape exceeds buffer offset limits");

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q_fp.device());
    const auto* prop = at::cuda::getDeviceProperties(q_fp.get_device());
    common::check_arch(prop->gcnArchName, "mqa_logits BF16/FP4");

    if (head_dim == 128)
        return launch_tiled<128, 32, 1>(q_fp, kv_fp, kv_sf, weights, cu_seq_len_k_start,
                                        cu_seq_len_k_end, max_seqlen_k);
    if ((num_heads & 1) == 0 && seq_len * seq_len_kv <= 64LL * 1024 * 1024)
        return launch_tiled<64, 32, 2>(q_fp, kv_fp, kv_sf, weights, cu_seq_len_k_start,
                                       cu_seq_len_k_end, max_seqlen_k);
    return launch_tiled<64, 64, 1>(q_fp, kv_fp, kv_sf, weights, cu_seq_len_k_start,
                                   cu_seq_len_k_end, max_seqlen_k);
}

}  // namespace deepgemm::mqa::bf16_fp4
