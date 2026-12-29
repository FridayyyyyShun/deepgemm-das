// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "mqa_logits/common/backend.hpp"
#include "mqa_logits/common/dispatch_config.hpp"
#include "mqa_logits/common/validation.hpp"
#include "mqa_logits_int8_impl.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace deepgemm::mqa::int8 {
namespace {
using common::check_tensor;
using common::checked_pointer;
constexpr const char *kBackend = "mqa_logits INT8";

// The caller allocates logits and returns early if M or N is zero.
MqaInt8Params check_inputs(
    const torch::Tensor &q_fp, const torch::Tensor &kv_fp, const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    const torch::Tensor &kv_sf) {
    TORCH_CHECK(q_fp.stride(2) == 1 && q_fp.stride(1) == head_dim &&
                    q_fp.stride(0) == int64_t(num_heads) * head_dim &&
                    kv_fp.stride(1) == 1 && kv_fp.stride(0) == head_dim,
                "mqa_logits INT8: Q/K require contiguous D layout; got strides ", q_fp.strides(),
                " and ", kv_fp.strides());
    const int64_t stride_weights = weights.stride(0);
    TORCH_CHECK(weights.stride(1) == 1 && stride_weights >= num_heads,
                "mqa_logits INT8: weights need contiguous columns and nonoverlapping rows; ",
                "got strides ", weights.strides());
    const auto *q_fp_ptr = checked_pointer<1>(
        [&] { return static_cast<const uint8_t *>(q_fp.data_ptr()); }, seq_len, int64_t(num_heads) * head_dim,
        int64_t(num_heads) * head_dim, "Q", kBackend);
    const auto *kv_fp_ptr = checked_pointer<1>(
        [&] { return static_cast<const uint8_t *>(kv_fp.data_ptr()); },
        seq_len_kv, head_dim, head_dim, "K", kBackend);
    const auto *weights_ptr = checked_pointer<4>(
        [&] { return weights.data_ptr<float>(); }, seq_len, stride_weights, num_heads, "weights", kBackend);
    const auto *cu_seq_len_k_start_ptr = checked_pointer<4>(
        [&] { return cu_seq_len_k_start.data_ptr<int32_t>(); }, 1, seq_len, seq_len, "ks", kBackend);
    const auto *cu_seq_len_k_end_ptr = checked_pointer<4>(
        [&] { return cu_seq_len_k_end.data_ptr<int32_t>(); }, 1, seq_len, seq_len, "ke", kBackend);
    const auto *kv_sf_ptr = checked_pointer<4>(
        [&] { return kv_sf.data_ptr<float>(); }, 1, seq_len_kv, seq_len_kv, "kv_scale", kBackend);

    MqaInt8Params p{};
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

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
using common::Kernel;

template <int HeadDim, int BM, int HeadBatch, bool UseSwiz2D>
Kernel select_opt(const MqaInt8Params &p) {
    const bool even_n = p.seq_len_kv % common::kM64BlockN == 0;
    if (p.seq_len % BM == 0)
        return even_n ? tiled_opt<HeadDim, BM, HeadBatch, UseSwiz2D, true, true>
                      : tiled_opt<HeadDim, BM, HeadBatch, UseSwiz2D, true, false>;
    return even_n ? tiled_opt<HeadDim, BM, HeadBatch, UseSwiz2D, false, true>
                  : tiled_opt<HeadDim, BM, HeadBatch, UseSwiz2D, false, false>;
}

int select_block_m(const MqaInt8Params &p) {
    if (p.head_dim == 128 && p.num_heads >= 2 && (p.seq_len * p.seq_len_kv <= 64LL * 1024 * 1024))
        return 32;
    if (p.head_dim == 64 && p.num_heads >= 4 && (p.seq_len * p.seq_len_kv <= 64LL * 1024 * 1024))
        return 32;
    return 64;
}

Kernel select_tile(const MqaInt8Params &p, int bm) {
    switch (p.head_dim) {
    case 32:
        return (p.num_heads >= 4) ? select_opt<32, 64, 4, false>(p)
                          : select_opt<32, 64, 1, false>(p);
    case 64:
        if (bm == 32)
            return select_opt<64, 32, 4, true>(p);
        return (p.num_heads >= 2) ? select_opt<64, 64, 2, false>(p)
                          : select_opt<64, 64, 1, false>(p);
    case 128:
        if (bm == 32)
            return select_opt<128, 32, 2, true>(p);
        return select_opt<128, 64, 1, false>(p);
    }
    return nullptr;
}
#endif

hipError_t launch_mqa_logits_int8(const MqaInt8Params &p, hipStream_t stream, uint32_t max_grid_x,
                                  uint32_t max_grid_y) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
    const int bm = select_block_m(p);
    common::LaunchGrid grid;
    if (p.stride_weights < p.num_heads || p.stride_weights > kMaxM64WeightStride ||
        !common::make_tiled_grid(p, bm, common::kM64BlockN, max_grid_x, max_grid_y, grid))
        return hipErrorInvalidValue;
    if (!grid.x || !grid.y)
        return hipSuccess;
    const Kernel kernel = select_tile(p, bm);
    if (!kernel)
        return hipErrorInvalidValue;
    hipLaunchKernelGGL(kernel, dim3(grid.x, grid.y), dim3(common::kTiledThreads), 0, stream, p);
    return hipGetLastError();
#else
    return hipErrorInvalidDeviceFunction;
#endif
}

// Pack unusually wide weight rows after validating the original storage spans.
hipError_t launch_with_weights(const MqaInt8Params &p, const torch::Tensor &weights,
                               hipStream_t stream, uint32_t max_grid_x, uint32_t max_grid_y) {
    if (p.stride_weights <= kMaxM64WeightStride)
        return launch_mqa_logits_int8(p, stream, max_grid_x, max_grid_y);
    const auto packed = weights.contiguous();
    auto params = p;
    params.weights = packed.data_ptr<float>();
    params.stride_weights = p.num_heads;
    return launch_mqa_logits_int8(params, stream, max_grid_x, max_grid_y);
}
} // namespace

// INT8 Tensor adapter for [M,W] output with align(W,256) row stride.
torch::Tensor mqa_logits_int8(
    const torch::Tensor &q_fp, const torch::Tensor &kv_fp, const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    const torch::optional<torch::Tensor> &kv_sf, int64_t max_seqlen_k) {
    TORCH_CHECK(q_fp.defined() && q_fp.is_cuda(), "mqa_logits INT8 requires CUDA/HIP Q");
    // The public dtype dispatcher selects this adapter only for INT8 Q.
    check_tensor(kv_fp, q_fp, at::kChar, "K", kBackend);
    check_tensor(weights, q_fp, at::kFloat, "weights", kBackend);
    check_tensor(cu_seq_len_k_start, q_fp, at::kInt, "ks", kBackend);
    check_tensor(cu_seq_len_k_end, q_fp, at::kInt, "ke", kBackend);
    TORCH_CHECK(seq_len >= 0 && seq_len_kv >= 0 && num_heads >= 1 && num_heads <= 128 &&
                    !(num_heads & (num_heads - 1)) &&
                    (head_dim == 32 || head_dim == 64 || head_dim == 128),
                "mqa_logits INT8 requires M,N>=0, D in {32,64,128} and power-of-two H in [1,128]");
    TORCH_CHECK(q_fp.dim() == 3 && q_fp.size(0) == seq_len &&
                    q_fp.size(1) == num_heads && q_fp.size(2) == head_dim &&
                    kv_fp.dim() == 2 && kv_fp.size(0) == seq_len_kv && kv_fp.size(1) == head_dim,
                "mqa_logits INT8: explicit M/N/H/D must match Q and K shapes");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == seq_len && weights.size(1) == num_heads,
                "mqa_logits INT8: weights must have shape [M,H]");
    TORCH_CHECK(cu_seq_len_k_start.dim() == 1 && cu_seq_len_k_end.dim() == 1 &&
                    cu_seq_len_k_start.numel() >= seq_len && cu_seq_len_k_end.numel() >= seq_len &&
                    cu_seq_len_k_start.is_contiguous() && cu_seq_len_k_end.is_contiguous(),
                "mqa_logits INT8: ks/ke must be contiguous int32 vectors with at least M elements");
    TORCH_CHECK(kv_sf.has_value() && kv_sf->defined(), "mqa_logits INT8 requires kv_scale");
    check_tensor(*kv_sf, q_fp, at::kFloat, "kv_scale", kBackend);
    TORCH_CHECK(kv_sf->dim() == 1 && kv_sf->is_contiguous() && kv_sf->numel() >= seq_len_kv,
                "mqa_logits INT8: kv_scale must be a contiguous vector with at least N elements");
    const c10::cuda::CUDAGuard guard(q_fp.device());
    const auto *prop = at::cuda::getDeviceProperties(q_fp.get_device());
    common::check_device(*prop, kBackend);
    const int64_t checked_max_seqlen_k = deepgemm::mqa::common::checked_logits_width(max_seqlen_k);
    auto logits = deepgemm::mqa::common::allocate_logits(q_fp, seq_len, checked_max_seqlen_k);
    if (!seq_len || !seq_len_kv)
        return logits;
    auto p = check_inputs(q_fp, kv_fp, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                          seq_len, seq_len_kv, num_heads, head_dim, *kv_sf);
    p.logits = logits.data_ptr<float>();
    p.stride_logits = logits.stride(0);
    p.max_seqlen_k = uint32_t(checked_max_seqlen_k);
    const auto stream = at::cuda::getCurrentCUDAStream(q_fp.get_device());
    auto status = launch_with_weights(p, weights, stream, prop->maxGridSize[0], prop->maxGridSize[1]);
    TORCH_CHECK(status == hipSuccess,
                "mqa_logits INT8 launch/configuration failed: ", hipGetErrorString(status));
    return logits;
}
} // namespace deepgemm::mqa::int8
