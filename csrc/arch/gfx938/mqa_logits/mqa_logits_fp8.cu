// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "mqa_logits/common/backend.hpp"
#include "mqa_logits/common/dispatch_config.hpp"
#include "mqa_logits/common/validation.hpp"
#include "mqa_logits_fp8_impl.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cstring>

namespace deepgemm::mqa::fp8 {
namespace {
using common::check_tensor;
constexpr const char *kBackend = "mqa_logits FP8";

// The caller allocates logits and returns early if M or N is zero.
MqaFp8Params check_inputs(
    const torch::Tensor &q_fp, const torch::Tensor &kv_fp, const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    const torch::optional<torch::Tensor> &kv_sf, bool scaled) {
    TORCH_CHECK(q_fp.stride(2) == 1 && q_fp.stride(1) == head_dim &&
                    q_fp.stride(0) == int64_t(num_heads) * head_dim &&
                    kv_fp.stride(1) == 1 && kv_fp.stride(0) == head_dim,
                "mqa_logits FP8: Q/K require contiguous D layout; got strides ",
                q_fp.strides(), " and ", kv_fp.strides());
    const int64_t stride_weights = weights.stride(0);
    TORCH_CHECK(weights.stride(1) == 1 && stride_weights >= num_heads,
                "mqa_logits FP8: weights need contiguous columns and nonoverlapping rows; ",
                "got strides ", weights.strides());
    const auto *q_fp_ptr = static_cast<const uint8_t *>(q_fp.data_ptr());
    const auto *kv_fp_ptr = static_cast<const uint8_t *>(kv_fp.data_ptr());
    const auto *weights_ptr = weights.data_ptr<float>();
    const auto *cu_seq_len_k_start_ptr = cu_seq_len_k_start.data_ptr<int32_t>();
    const auto *cu_seq_len_k_end_ptr = cu_seq_len_k_end.data_ptr<int32_t>();
    const float *kv_sf_ptr = scaled ? kv_sf->data_ptr<float>() : nullptr;
    uintptr_t input_addresses = reinterpret_cast<uintptr_t>(q_fp_ptr) |
        reinterpret_cast<uintptr_t>(kv_fp_ptr) | reinterpret_cast<uintptr_t>(weights_ptr) |
        reinterpret_cast<uintptr_t>(cu_seq_len_k_start_ptr) |
                  reinterpret_cast<uintptr_t>(cu_seq_len_k_end_ptr);
    if (scaled)
        input_addresses |= reinterpret_cast<uintptr_t>(kv_sf_ptr);
    TORCH_CHECK((input_addresses & 3) == 0,
                "mqa_logits FP8: inputs require 4-byte pointer alignment");
    const int64_t weight_rows = std::min(seq_len, 64);
    TORCH_CHECK(weight_rows <= 1 ||
                    stride_weights <= (int64_t(UINT32_MAX) / 4 - num_heads) / (weight_rows - 1),
                "mqa_logits FP8: weights CTA span must fit the 32-bit buffer offset");

    MqaFp8Params p{};
    p.q = q_fp_ptr;
    p.kv = kv_fp_ptr;
    p.weights = weights_ptr;
    p.kv_sf = kv_sf_ptr;
    p.seq_len = seq_len;
    p.seq_len_kv = seq_len_kv;
    p.num_heads = num_heads;
    p.head_dim = head_dim;
    p.stride_weights = stride_weights;
    p.cu_seq_len_k_start = cu_seq_len_k_start_ptr;
    p.cu_seq_len_k_end = cu_seq_len_k_end_ptr;
    return p;
}

hipError_t launch_mqa_logits_fp8(const MqaFp8Params &p, hipStream_t stream, uint32_t max_grid_x,
                                 uint32_t max_grid_y) {
    common::LaunchGrid grid;
    if (!common::make_tiled_grid(p, common::kM64BlockM, common::kM64BlockN, max_grid_x,
                                 max_grid_y, grid))
        return hipErrorInvalidValue;
    if (!grid.x || !grid.y)
        return hipSuccess;
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
    const common::Kernel kernel = select_m64<false>(p, int(p.head_dim));
    if (!kernel)
        return hipErrorInvalidValue;
    hipLaunchKernelGGL(kernel, dim3(grid.x, grid.y), dim3(common::kTiledThreads), 0, stream, p);
    return hipGetLastError();
#else
    return hipErrorInvalidDeviceFunction;
#endif
}
} // namespace

// FP8 Tensor adapter for [M,W] output with align(W,256) row stride.
torch::Tensor mqa_logits_fp8(
    const torch::Tensor &q_fp, const torch::Tensor &kv_fp, const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    const torch::optional<torch::Tensor> &kv_sf, int64_t max_seqlen_k) {
    TORCH_CHECK(q_fp.defined() && q_fp.is_cuda(), "mqa_logits FP8 requires CUDA/HIP Q");
    TORCH_CHECK(q_fp.scalar_type() == at::ScalarType::Float8_e4m3fn,
                "mqa_logits FP8 supports FP8 E4M3FN only");
    check_tensor(kv_fp, q_fp, at::ScalarType::Float8_e4m3fn, "K", kBackend);
    check_tensor(weights, q_fp, at::kFloat, "weights", kBackend);
    check_tensor(cu_seq_len_k_start, q_fp, at::kInt, "ks", kBackend);
    check_tensor(cu_seq_len_k_end, q_fp, at::kInt, "ke", kBackend);
    TORCH_CHECK(seq_len >= 0 && seq_len_kv >= 0 && num_heads >= 1 && num_heads <= 128 &&
                    !(num_heads & (num_heads - 1)) &&
                    (head_dim == 32 || head_dim == 64 || head_dim == 128),
                "mqa_logits FP8 requires M,N>=0, D in {32,64,128} and power-of-two H in [1,128]");
    TORCH_CHECK(q_fp.dim() == 3 && q_fp.size(0) == seq_len &&
                    q_fp.size(1) == num_heads && q_fp.size(2) == head_dim &&
                    kv_fp.dim() == 2 && kv_fp.size(0) == seq_len_kv && kv_fp.size(1) == head_dim,
                "mqa_logits FP8: explicit M/N/H/D must match Q and K shapes");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == seq_len && weights.size(1) == num_heads,
                "mqa_logits FP8: weights must have shape [M,H]");
    TORCH_CHECK(
        cu_seq_len_k_start.dim() == 1 && cu_seq_len_k_end.dim() == 1 &&
            cu_seq_len_k_start.numel() >= seq_len && cu_seq_len_k_end.numel() >= seq_len &&
            cu_seq_len_k_start.is_contiguous() && cu_seq_len_k_end.is_contiguous(),
        "mqa_logits FP8: ks/ke must be contiguous int32 vectors with at least M elements");
    const bool scaled = kv_sf.has_value() && kv_sf->defined();
    if (scaled) {
        check_tensor(*kv_sf, q_fp, at::kFloat, "kv_scale", kBackend);
        TORCH_CHECK(kv_sf->dim() == 1 && kv_sf->is_contiguous() && kv_sf->numel() >= seq_len_kv,
                    "mqa_logits FP8: kv_scale must be a contiguous vector with at least N elements");
    }
    const c10::cuda::CUDAGuard guard(q_fp.device());
    const auto *prop = at::cuda::getDeviceProperties(q_fp.get_device());
    TORCH_CHECK(std::strncmp(prop->gcnArchName, "gfx938", 6) == 0 && prop->warpSize == 64,
                "mqa_logits FP8 requires gfx938/wave64");
    const int64_t checked_max_seqlen_k = deepgemm::mqa::common::checked_logits_width(max_seqlen_k);
    auto logits = deepgemm::mqa::common::allocate_logits(q_fp, seq_len, checked_max_seqlen_k);
    if (!seq_len || !seq_len_kv)
        return logits;
    auto p = check_inputs(q_fp, kv_fp, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                          seq_len, seq_len_kv, num_heads, head_dim, kv_sf, scaled);
    p.logits = logits.data_ptr<float>();
    p.stride_logits = logits.stride(0);
    p.max_seqlen_k = uint32_t(checked_max_seqlen_k);
    const auto stream = at::cuda::getCurrentCUDAStream(q_fp.get_device());
    auto status = launch_mqa_logits_fp8(p, stream, prop->maxGridSize[0], prop->maxGridSize[1]);
    TORCH_CHECK(status == hipSuccess,
                "mqa_logits FP8 launch/configuration failed: ", hipGetErrorString(status));
    return logits;
}
} // namespace deepgemm::mqa::fp8
