// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// The BF16 adapter validates inputs, allocates logits, packs MqaBf16Params
// and launches the selected kernel.

#include "mqa_logits/common/backend.hpp"
#include "mqa_logits/common/dispatch_config.hpp"
#include "mqa_logits/common/validation.hpp"
#include "mqa_logits_bf16_impl.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <limits>

namespace deepgemm::mqa::bf16 {
namespace {
using common::check_tensor;
using common::checked_pointer;
constexpr const char *kBackend = "mqa_logits BF16";

// The caller allocates logits and returns early if M or N is zero.
MqaBf16Params check_inputs(
    const torch::Tensor &q_fp, const torch::Tensor &kv_fp, const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim) {
    TORCH_CHECK(q_fp.stride(2) == 1 && q_fp.stride(1) == head_dim &&
                    q_fp.stride(0) == int64_t(num_heads) * head_dim &&
                    kv_fp.stride(1) == 1 && kv_fp.stride(0) == head_dim,
                "mqa_logits BF16: Q/K require contiguous D layout; got strides ", q_fp.strides(),
                " and ", kv_fp.strides());
    const int64_t stride_weights = weights.stride(0);
    TORCH_CHECK(weights.stride(1) == 1 && stride_weights >= num_heads,
                "mqa_logits BF16: weights need contiguous columns and nonoverlapping rows; ",
                "got strides ", weights.strides());
    const auto *q_fp_ptr = checked_pointer<2, 16>(
        [&] { return static_cast<const uint8_t *>(q_fp.data_ptr()); }, seq_len, int64_t(num_heads) * head_dim,
        int64_t(num_heads) * head_dim, "Q", kBackend);
    const auto *kv_fp_ptr = checked_pointer<2, 16>(
        [&] { return static_cast<const uint8_t *>(kv_fp.data_ptr()); },
        seq_len_kv, head_dim, head_dim, "K", kBackend);
    const auto *weights_ptr = checked_pointer<4, 4>(
        [&] { return weights.data_ptr<float>(); }, seq_len, stride_weights, num_heads, "weights", kBackend);
    const auto *cu_seq_len_k_start_ptr = checked_pointer<4, 4>(
        [&] { return cu_seq_len_k_start.data_ptr<int32_t>(); }, 1, seq_len, seq_len, "ks", kBackend);
    const auto *cu_seq_len_k_end_ptr = checked_pointer<4, 4>(
        [&] { return cu_seq_len_k_end.data_ptr<int32_t>(); }, 1, seq_len, seq_len, "ke", kBackend);
    // Match the FP8 maximum weight-row span.
    const int64_t weight_rows = std::min(seq_len, 64);
    TORCH_CHECK(weight_rows <= 1 ||
                    stride_weights <= (int64_t(UINT32_MAX) / 4 - num_heads) / (weight_rows - 1),
                "mqa_logits BF16: weights CTA span must fit the 32-bit buffer offset");

    MqaBf16Params p{};
    p.q = q_fp_ptr;
    p.kv = kv_fp_ptr;
    p.weights = weights_ptr;
    p.seq_len = seq_len;
    p.seq_len_kv = seq_len_kv;
    p.num_heads = num_heads;
    p.head_dim = head_dim;
    // MqaParams strides are in tensor elements, including BF16 Q/K.
    p.kv_sf = nullptr;
    p.stride_weights = stride_weights;
    p.cu_seq_len_k_start = cu_seq_len_k_start_ptr;
    p.cu_seq_len_k_end = cu_seq_len_k_end_ptr;
    return p;
}

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
template <int HeadDim, int BM, int HeadBatch>
common::Kernel select_opt(const MqaBf16Params &p) {
    const bool even_n = p.seq_len_kv % kBlockN == 0;
    if (p.seq_len % BM == 0)
        return even_n ? tiled_opt<HeadDim, BM, HeadBatch, true, true>
                      : tiled_opt<HeadDim, BM, HeadBatch, true, false>;
    return even_n ? tiled_opt<HeadDim, BM, HeadBatch, false, true>
                  : tiled_opt<HeadDim, BM, HeadBatch, false, false>;
}

int select_block_m(const MqaBf16Params &p) {
    if (p.head_dim == 32)
        return (p.num_heads >= 4 && p.seq_len * p.seq_len_kv <= 64LL * 1024 * 1024) ? 32 : 64;
    if (p.head_dim == 64)
        return (p.num_heads >= 2 && p.seq_len * p.seq_len_kv <= 64LL * 1024 * 1024) ? 32 : 64;
    return 32;
}

common::Kernel select_tile(const MqaBf16Params &p, int bm) {
    switch (p.head_dim) {
    case 32:
        if (bm == 32)
            return select_opt<32, 32, 4>(p);
        return (p.num_heads >= 2) ? select_opt<32, 64, 2>(p) : select_opt<32, 64, 1>(p);
    case 64:
        return (bm == 32) ? select_opt<64, 32, 2>(p) : select_opt<64, 64, 1>(p);
    case 128:
        return select_opt<128, 32, 1>(p);
    }
    return nullptr;
}
#endif

hipError_t launch_mqa_logits_bf16(const MqaBf16Params &p, hipStream_t stream, uint32_t max_grid_x,
                                  uint32_t max_grid_y) {
    constexpr int64_t max_dim = std::numeric_limits<int32_t>::max();
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
    const int bm = select_block_m(p);
    common::LaunchGrid grid;
    if (p.seq_len > max_dim || p.seq_len_kv > max_dim ||
        !common::make_tiled_grid(p, bm, kBlockN, max_grid_x, max_grid_y, grid))
        return hipErrorInvalidValue;
    if (!grid.x || !grid.y)
        return hipSuccess;
    const common::Kernel kernel = select_tile(p, bm);
    if (!kernel)
        return hipErrorInvalidValue;
    hipLaunchKernelGGL(kernel, dim3(grid.x, grid.y), dim3(common::kTiledThreads), 0, stream, p);
    return hipGetLastError();
#else
    return hipErrorInvalidDeviceFunction;
#endif
}
} // namespace

torch::Tensor mqa_logits_bf16(
    const torch::Tensor &q_fp, const torch::Tensor &kv_fp, const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    const torch::optional<torch::Tensor> &kv_sf, int64_t max_seqlen_k) {
    TORCH_CHECK(q_fp.defined() && q_fp.is_cuda(), "mqa_logits BF16 requires CUDA/HIP Q");
    TORCH_CHECK(q_fp.scalar_type() == at::kBFloat16, "mqa_logits BF16 requires BF16 Q/K dtype");
    const c10::cuda::CUDAGuard guard(q_fp.device());
    const auto *prop = at::cuda::getDeviceProperties(q_fp.get_device());
    common::check_device(*prop, kBackend);
    check_tensor(kv_fp, q_fp, at::kBFloat16, "K", kBackend);
    check_tensor(weights, q_fp, at::kFloat, "weights", kBackend);
    check_tensor(cu_seq_len_k_start, q_fp, at::kInt, "ks", kBackend);
    check_tensor(cu_seq_len_k_end, q_fp, at::kInt, "ke", kBackend);
    TORCH_CHECK(seq_len >= 0 && seq_len_kv >= 0 && num_heads >= 1 && num_heads <= 128 &&
                    !(num_heads & (num_heads - 1)) &&
                    (head_dim == 32 || head_dim == 64 || head_dim == 128),
                "mqa_logits BF16 requires M,N>=0, D in {32,64,128} and power-of-two H in [1,128]");
    TORCH_CHECK(q_fp.dim() == 3 && q_fp.size(0) == seq_len &&
                    q_fp.size(1) == num_heads && q_fp.size(2) == head_dim &&
                    kv_fp.dim() == 2 && kv_fp.size(0) == seq_len_kv && kv_fp.size(1) == head_dim,
                "mqa_logits BF16: explicit M/N/H/D must match Q and K shapes");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == seq_len && weights.size(1) == num_heads,
                "mqa_logits BF16: weights must have shape [M,H]");
    TORCH_CHECK(cu_seq_len_k_start.dim() == 1 && cu_seq_len_k_end.dim() == 1 &&
                    cu_seq_len_k_start.numel() >= seq_len && cu_seq_len_k_end.numel() >= seq_len &&
                    cu_seq_len_k_start.is_contiguous() && cu_seq_len_k_end.is_contiguous(),
                "mqa_logits BF16: ks/ke must be contiguous int32 vectors with at least M elements");
    TORCH_CHECK(!kv_sf.has_value() || !kv_sf->defined(),
                "mqa_logits BF16 does not accept kv_scale");
    const int64_t checked_max_seqlen_k = common::checked_logits_width(max_seqlen_k);
    auto logits = common::allocate_logits(q_fp, seq_len, checked_max_seqlen_k);
    if (!seq_len || !seq_len_kv)
        return logits;
    auto p = check_inputs(q_fp, kv_fp, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                          seq_len, seq_len_kv, num_heads, head_dim);
    p.logits = logits.data_ptr<float>();
    p.stride_logits = logits.stride(0);
    p.max_seqlen_k = uint32_t(checked_max_seqlen_k);
    const auto stream = at::cuda::getCurrentCUDAStream(q_fp.get_device());
    auto status = launch_mqa_logits_bf16(p, stream, prop->maxGridSize[0], prop->maxGridSize[1]);
    TORCH_CHECK(status == hipSuccess,
                "mqa_logits BF16 launch/configuration failed: ", hipGetErrorString(status));
    return logits;
}
} // namespace deepgemm::mqa::bf16
