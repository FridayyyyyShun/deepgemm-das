// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// MX logits use FP8 MMAC on gfx938 and INT8 MMAC for MXFP4 on gfx936
// when the grid and group scales allow it. Both architectures share the BF16
// implementation and the raw MX fallback for exceptional scales.

#include "mqa_logits/common/backend.hpp"
#include "mqa_logits/common/dispatch_config.hpp"
#include "mqa_logits/common/output.hpp"
#include "mqa_logits/common/validation.hpp"
#include "mqa_logits_mx_impl.hpp"

// Keep the host stub for a combined build, but emit INT8 MXFP4 code only for gfx936.
#if defined(DEEPGEMM_ENABLE_GFX936) && (!defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__))
#include "mqa_logits_mx_int8_impl.hpp"
#define DEEPGEMM_MQA_MX_INT8 1
#endif
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <limits>

namespace deepgemm::mqa::mx {
namespace {
using common::check_tensor;
using MxKernel = void (*)(MqaMxParams);
constexpr const char *kBackend = "mqa_logits MX";
constexpr int kBlockN256 = 256;

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
template <int HeadDim, int BM, int HeadBatch, bool Bf16IO>
MxKernel select_opt(const MqaMxParams &p) {
    const bool even_n = p.seq_len_kv % kBlockN256 == 0;
    if (p.seq_len % BM == 0)
        return even_n ? tiled_opt_mx<HeadDim, BM, HeadBatch, Bf16IO, true, true>
                      : tiled_opt_mx<HeadDim, BM, HeadBatch, Bf16IO, true, false>;
    return even_n ? tiled_opt_mx<HeadDim, BM, HeadBatch, Bf16IO, false, true>
                  : tiled_opt_mx<HeadDim, BM, HeadBatch, Bf16IO, false, false>;
}

int select_block_m(const MqaMxParams &p, bool w_aligned4, bool w_aligned8) {
    const bool small_or_med = (p.seq_len * p.seq_len_kv <= 64LL * 1024 * 1024);
    if (p.head_dim == 32)
        return (p.num_heads % 4 == 0 && w_aligned8 && small_or_med) ? 32 : 64;
    if (p.head_dim == 64)
        return (p.num_heads % 2 == 0 && w_aligned4 && small_or_med) ? 32 : 64;
    return 32;
}

template <bool Bf16IO>
MxKernel select_tile(const MqaMxParams &p, int bm, bool w_aligned4) {
    switch (p.head_dim) {
    case 32:
        if (bm == 32)
            return select_opt<32, 32, 4, Bf16IO>(p);
        return (p.num_heads % 2 == 0 && w_aligned4) ? select_opt<32, 64, 2, Bf16IO>(p)
                                            : select_opt<32, 64, 1, Bf16IO>(p);
    case 64:
        return (bm == 32) ? select_opt<64, 32, 2, Bf16IO>(p) : select_opt<64, 64, 1, Bf16IO>(p);
    case 128:
        return select_opt<128, 32, 1, Bf16IO>(p);
    }
    return nullptr;
}

template <int HeadDim, bool IsFP4>
void launch_dequant_pair(DequantRows q, DequantRows k, int32_t *extreme_flag,
                         uint32_t max_grid_x, bool fuse_qk, hipStream_t stream) {
    // Each thread expands 8 elements. Round Q and K up separately so a CTA
    // never straddles the boundary between the two inputs.
    constexpr uint64_t rows_per_block = 256 / (HeadDim / 8);
    const uint64_t q_blocks = (uint64_t(q.rows) + rows_per_block - 1) / rows_per_block;
    const uint64_t k_blocks = (uint64_t(k.rows) + rows_per_block - 1) / rows_per_block;
    if constexpr (!IsFP4) {
        if (fuse_qk && q_blocks + k_blocks <= max_grid_x) {
            hipLaunchKernelGGL((dequant_mxfp8_qk<HeadDim>), dim3(uint32_t(q_blocks + k_blocks)),
                               dim3(256), 0, stream, q, k, extreme_flag, uint32_t(q_blocks));
            return;
        }
    }

    // Retain the grid-stride kernels when the combined grid exceeds the device limit.
    auto launch_one = [&](DequantRows input, uint64_t blocks) {
        const uint32_t gx = uint32_t(std::min<uint64_t>(blocks, max_grid_x));
        if (gx > 0)
            hipLaunchKernelGGL((dequant_mx_to_bf16<HeadDim, IsFP4>), dim3(gx), dim3(256), 0, stream,
                               input.src, input.sf, input.dst, extreme_flag, input.rows);
    };
    launch_one(q, q_blocks);
    launch_one(k, k_blocks);
}

void launch_dequant(int head_dim, bool is_fp4, DequantRows q, DequantRows k, int32_t *extreme_flag,
                    uint32_t max_grid_x, bool fuse_qk, hipStream_t stream) {
    if (is_fp4) {
        if (head_dim == 64)
            launch_dequant_pair<64, true>(q, k, extreme_flag, max_grid_x, false, stream);
        else
            launch_dequant_pair<128, true>(q, k, extreme_flag, max_grid_x, false, stream);
    } else {
        if (head_dim == 32)
            launch_dequant_pair<32, false>(q, k, extreme_flag, max_grid_x, fuse_qk, stream);
        else if (head_dim == 64)
            launch_dequant_pair<64, false>(q, k, extreme_flag, max_grid_x, fuse_qk, stream);
        else
            launch_dequant_pair<128, false>(q, k, extreme_flag, max_grid_x, fuse_qk, stream);
    }
}

void launch_cold_fallback(int head_dim, bool bf16_io, const MqaMxColdParams &cp, hipStream_t stream) {
    constexpr uint32_t kPersistentBlocks = 320;
    if (bf16_io) {
        if (head_dim == 32)
            hipLaunchKernelGGL((mx_cold_ordered_fallback_kernel<32, true>), dim3(kPersistentBlocks),
                               dim3(256), 0, stream, cp);
        else if (head_dim == 64)
            hipLaunchKernelGGL((mx_cold_ordered_fallback_kernel<64, true>), dim3(kPersistentBlocks),
                               dim3(256), 0, stream, cp);
        else
            hipLaunchKernelGGL((mx_cold_ordered_fallback_kernel<128, true>), dim3(kPersistentBlocks),
                               dim3(256), 0, stream, cp);
    } else {
        if (head_dim == 32)
            hipLaunchKernelGGL((mx_cold_ordered_fallback_kernel<32, false>), dim3(kPersistentBlocks),
                               dim3(256), 0, stream, cp);
        else if (head_dim == 64)
            hipLaunchKernelGGL((mx_cold_ordered_fallback_kernel<64, false>), dim3(kPersistentBlocks),
                               dim3(256), 0, stream, cp);
        else
            hipLaunchKernelGGL((mx_cold_ordered_fallback_kernel<128, false>), dim3(kPersistentBlocks),
                               dim3(256), 0, stream, cp);
    }
    auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess,
                "mqa_logits MX cold fallback launch failed: ", hipGetErrorString(status));
}

#ifdef DEEPGEMM_MQA_MX_INT8
using MxInt8Kernel = void (*)(MqaMxInt8Params);

template <int HeadDim, int BM, int HeadBatch, bool UseSwiz2D, bool Bf16Out>
MxInt8Kernel select_i8(int seq_len, int seq_len_kv) {
    const bool even_n = (seq_len_kv % kBlockN256 == 0);
    if (seq_len % BM == 0)
        return even_n ? tiled_opt_mx_i8<HeadDim, BM, HeadBatch, UseSwiz2D, Bf16Out, true, true>
                      : tiled_opt_mx_i8<HeadDim, BM, HeadBatch, UseSwiz2D, Bf16Out, true, false>;
    return even_n ? tiled_opt_mx_i8<HeadDim, BM, HeadBatch, UseSwiz2D, Bf16Out, false, true>
                  : tiled_opt_mx_i8<HeadDim, BM, HeadBatch, UseSwiz2D, Bf16Out, false, false>;
}

template <bool Bf16Out>
MxInt8Kernel select_i8_kernel(int seq_len, int seq_len_kv, int head_dim, int bm, int hb) {
    if (head_dim == 128) {
        if (bm == 64)
            return select_i8<128, 64, 1, false, Bf16Out>(seq_len, seq_len_kv);
        return (hb == 2) ? select_i8<128, 32, 2, true, Bf16Out>(seq_len, seq_len_kv)
                         : select_i8<128, 32, 1, true, Bf16Out>(seq_len, seq_len_kv);
    }
    if (bm == 64)
        return (hb == 2) ? select_i8<64, 64, 2, false, Bf16Out>(seq_len, seq_len_kv)
                         : select_i8<64, 64, 1, false, Bf16Out>(seq_len, seq_len_kv);
    return (hb == 4) ? select_i8<64, 32, 4, true, Bf16Out>(seq_len, seq_len_kv)
                     : select_i8<64, 32, 2, true, Bf16Out>(seq_len, seq_len_kv);
}

template <int HeadDim, bool Bf16W>
void launch_stage1_fp4_i8(const uint8_t *q_raw, const int32_t *q_sf, const void *weights_ptr,
                          int64_t stride_weights, int num_heads, int8_t *q_i8, float *w_eff,
                          int64_t stride_weights_eff, int64_t q_rows,
                          const uint8_t *kv_raw, const int32_t *kv_sf, int8_t *k_i8, float *kv_scales,
                          int64_t k_rows, int32_t *flag_ptr, uint32_t max_gx, hipStream_t stream) {
    constexpr int G = HeadDim / 32;
    const uint32_t gq = uint32_t(std::min<uint64_t>((uint64_t(q_rows) * G * 2 + 255ULL) / 256ULL, max_gx));
    const uint32_t gk = uint32_t(std::min<uint64_t>((uint64_t(k_rows) * G * 2 + 255ULL) / 256ULL, max_gx));
    if (gq > 0)
        hipLaunchKernelGGL((stage1_mxfp4_to_int8<HeadDim, true, Bf16W>), dim3(gq), dim3(256), 0, stream,
                           q_raw, q_sf, weights_ptr, stride_weights, num_heads, q_i8, w_eff,
                           stride_weights_eff, flag_ptr, q_rows);
    if (gk > 0)
        hipLaunchKernelGGL((stage1_mxfp4_to_int8<HeadDim, false, Bf16W>), dim3(gk), dim3(256), 0, stream,
                           kv_raw, kv_sf, nullptr, int64_t(0), 0, k_i8, kv_scales, int64_t(0), flag_ptr, k_rows);
}

bool try_launch_mx_int8_gfx936(
    const torch::Tensor &q_fp, const uint8_t *q_raw, const int32_t *q_sf,
    const torch::Tensor &kv_fp, const uint8_t *kv_raw, const int32_t *kv_sf,
    const void *weights_ptr, int64_t stride_weights,
    const int32_t *cu_seq_len_k_start_ptr, const int32_t *cu_seq_len_k_end_ptr,
    torch::Tensor &logits, int32_t *flag_ptr,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    int64_t max_seqlen_k, bool bf16_io,
    uint32_t max_gx, uint32_t max_gy, hipStream_t stream) {
    if (head_dim != 64 && head_dim != 128)
        return false;
    const bool large_mn = (int64_t(seq_len) * int64_t(seq_len_kv) > 64LL * 1024 * 1024);
    int bm = 32;
    int hb = 1;
    if (head_dim == 128) {
        if (large_mn) {
            bm = 64;
            hb = 1;
        } else {
            bm = 32;
            hb = (num_heads % 2 == 0) ? 2 : 1;
        }
    } else {
        if (large_mn) {
            bm = 64;
            hb = (num_heads % 2 == 0) ? 2 : 1;
        } else if (num_heads % 4 == 0) {
            bm = 32;
            hb = 4;
        } else if (num_heads % 2 == 0) {
            bm = 32;
            hb = 2;
        } else {
            bm = 64;
            hb = 1;
        }
    }
    const uint64_t gx = (uint64_t(seq_len_kv) + 255ULL) / 256ULL;
    const uint64_t gy = (uint64_t(seq_len) + uint64_t(bm - 1)) / uint64_t(bm);
    if (seq_len_kv < kBlockN256 || gx * gy < 64ULL || gx > max_gx || gy > max_gy)
        return false;

    const int64_t stride_weights_eff = (int64_t(num_heads) + 3) & ~int64_t(3);
    auto q_i8 = torch::empty({seq_len, num_heads, head_dim}, q_fp.options().dtype(at::kChar));
    auto k_i8 = torch::empty({seq_len_kv, head_dim}, kv_fp.options().dtype(at::kChar));
    auto w_eff = torch::empty({seq_len, stride_weights_eff}, q_fp.options().dtype(at::kFloat));
    auto kv_scales = torch::empty({seq_len_kv}, kv_fp.options().dtype(at::kFloat));

    auto *q_i8_ptr = q_i8.data_ptr<int8_t>();
    auto *k_i8_ptr = k_i8.data_ptr<int8_t>();
    auto *w_eff_ptr = w_eff.data_ptr<float>();
    auto *kv_scales_ptr = kv_scales.data_ptr<float>();

    if (head_dim == 64) {
        if (bf16_io)
            launch_stage1_fp4_i8<64, true>(
                q_raw, q_sf, weights_ptr, stride_weights, num_heads,
                q_i8_ptr, w_eff_ptr, stride_weights_eff, int64_t(seq_len) * num_heads,
                kv_raw, kv_sf, k_i8_ptr, kv_scales_ptr, int64_t(seq_len_kv), flag_ptr, max_gx, stream);
        else
            launch_stage1_fp4_i8<64, false>(
                q_raw, q_sf, weights_ptr, stride_weights, num_heads,
                q_i8_ptr, w_eff_ptr, stride_weights_eff, int64_t(seq_len) * num_heads,
                kv_raw, kv_sf, k_i8_ptr, kv_scales_ptr, int64_t(seq_len_kv), flag_ptr, max_gx, stream);
    } else {
        if (bf16_io)
            launch_stage1_fp4_i8<128, true>(
                q_raw, q_sf, weights_ptr, stride_weights, num_heads,
                q_i8_ptr, w_eff_ptr, stride_weights_eff, int64_t(seq_len) * num_heads,
                kv_raw, kv_sf, k_i8_ptr, kv_scales_ptr, int64_t(seq_len_kv), flag_ptr, max_gx, stream);
        else
            launch_stage1_fp4_i8<128, false>(
                q_raw, q_sf, weights_ptr, stride_weights, num_heads,
                q_i8_ptr, w_eff_ptr, stride_weights_eff, int64_t(seq_len) * num_heads,
                kv_raw, kv_sf, k_i8_ptr, kv_scales_ptr, int64_t(seq_len_kv), flag_ptr, max_gx, stream);
    }

    MqaMxInt8Params ip{};
    ip.max_seqlen_k = uint32_t(max_seqlen_k);
    ip.q = q_i8_ptr;
    ip.kv = k_i8_ptr;
    ip.weights = w_eff_ptr;
    ip.kv_sf = kv_scales_ptr;
    ip.fallback_flag = flag_ptr;
    ip.logits = logits.data_ptr();
    ip.cu_seq_len_k_start = cu_seq_len_k_start_ptr;
    ip.cu_seq_len_k_end = cu_seq_len_k_end_ptr;
    ip.seq_len = seq_len;
    ip.seq_len_kv = seq_len_kv;
    ip.num_heads = num_heads;
    ip.stride_weights = stride_weights_eff;
    ip.stride_logits = logits.stride(0);

    const MxInt8Kernel kernel = bf16_io ? select_i8_kernel<true>(seq_len, seq_len_kv, head_dim, bm, hb)
                                        : select_i8_kernel<false>(seq_len, seq_len_kv, head_dim, bm, hb);
    hipLaunchKernelGGL(kernel, dim3(uint32_t(gx), uint32_t(gy)), dim3(256), 0, stream, ip);
    auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess,
                "mqa_logits MX INT8 launch failed: ", hipGetErrorString(status));
    return true;
}
#endif // DEEPGEMM_MQA_MX_INT8
#endif
} // namespace

torch::Tensor mqa_logits_mx(
    const torch::Tensor &q_fp, const torch::Tensor &q_sf,
    const torch::Tensor &kv_fp, const torch::Tensor &kv_sf,
    const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    int seq_len, int seq_len_kv, int num_heads, int head_dim, int64_t max_seqlen_k) {
    TORCH_CHECK(q_fp.defined() && q_fp.is_cuda(), "mqa_logits MX requires CUDA/HIP Q");
    const bool is_fp4 = (q_fp.scalar_type() == at::kChar);
    TORCH_CHECK(is_fp4 || q_fp.scalar_type() == at::kFloat8_e4m3fn,
                "mqa_logits MX requires FP8 E4M3FN or packed FP4 int8 Q");
    const c10::cuda::CUDAGuard guard(q_fp.device());
    const auto *prop = at::cuda::getDeviceProperties(q_fp.get_device());
    const auto arch = common::check_device(*prop, kBackend);
    const bool is_gfx936 = arch == common::MqaArch::Gfx936;

    check_tensor(kv_fp, q_fp, q_fp.scalar_type(), "K", kBackend);
    check_tensor(q_sf, q_fp, at::kInt, "q_scale", kBackend);
    check_tensor(kv_sf, q_fp, at::kInt, "kv_scale", kBackend);
    check_tensor(cu_seq_len_k_start, q_fp, at::kInt, "ks", kBackend);
    check_tensor(cu_seq_len_k_end, q_fp, at::kInt, "ke", kBackend);
    const bool bf16_io = (weights.scalar_type() == at::kBFloat16);
    TORCH_CHECK(bf16_io || weights.scalar_type() == at::kFloat,
                "mqa_logits MX weights must be bfloat16 or float32");
    check_tensor(weights, q_fp, weights.scalar_type(), "weights", kBackend);

    TORCH_CHECK(seq_len >= 0 && seq_len_kv >= 0 && num_heads >= 1 && num_heads <= 128 &&
                    (is_fp4 ? (head_dim == 64 || head_dim == 128)
                            : (head_dim == 32 || head_dim == 64 || head_dim == 128)),
                "mqa_logits MX requires M,N>=0, H in [1,128], D in {32,64,128} (FP4: {64,128})");
    const int stored_head_dim = is_fp4 ? (head_dim / 2) : head_dim;
    TORCH_CHECK(q_fp.dim() == 3 && q_fp.size(0) == seq_len &&
                    q_fp.size(1) == num_heads && q_fp.size(2) == stored_head_dim &&
                    q_fp.is_contiguous(),
                "mqa_logits MX: Q must be contiguous [M,H,D] (or [M,H,D/2] for MXFP4)");
    TORCH_CHECK(kv_fp.dim() == 2 && kv_fp.size(0) == seq_len_kv &&
                    kv_fp.size(1) == stored_head_dim && kv_fp.is_contiguous(),
                "mqa_logits MX: K must be contiguous [N,D] (or [N,D/2] for MXFP4)");
    TORCH_CHECK(q_sf.dim() == 2 && q_sf.size(0) == seq_len && q_sf.size(1) == num_heads &&
                    q_sf.is_contiguous(),
                "mqa_logits MX: q_scale must be contiguous int32 [M,H]");
    TORCH_CHECK(kv_sf.dim() == 1 && kv_sf.size(0) == seq_len_kv && kv_sf.is_contiguous(),
                "mqa_logits MX: kv_scale must be contiguous int32 [N]");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == seq_len && weights.size(1) == num_heads &&
                    weights.stride(1) == 1 && weights.stride(0) >= num_heads,
                "mqa_logits MX: weights must have shape [M,H] with contiguous columns");
    TORCH_CHECK(cu_seq_len_k_start.dim() == 1 && cu_seq_len_k_end.dim() == 1 &&
                    cu_seq_len_k_start.numel() >= seq_len && cu_seq_len_k_end.numel() >= seq_len &&
                    cu_seq_len_k_start.is_contiguous() && cu_seq_len_k_end.is_contiguous(),
                "mqa_logits MX: ks/ke must be contiguous int32 vectors with at least M elements");

    const int64_t checked_max_seqlen_k = common::checked_logits_width(max_seqlen_k);
    auto logits = bf16_io ? common::allocate_logits<at::kBFloat16>(q_fp, seq_len, checked_max_seqlen_k)
                          : common::allocate_logits(q_fp, seq_len, checked_max_seqlen_k);
    if (!seq_len || !seq_len_kv)
        return logits;

    const int64_t stride_weights = weights.stride(0);
    const int64_t w_elem_bytes = bf16_io ? 2 : 4;
    const int64_t weight_rows = std::min(seq_len, 64);
    TORCH_CHECK(weight_rows <= 1 ||
                    stride_weights <= (int64_t(UINT32_MAX) / w_elem_bytes - num_heads) / (weight_rows - 1),
                "mqa_logits MX: weights CTA span must fit the 32-bit buffer offset");

    const auto *q_raw = static_cast<const uint8_t *>(q_fp.data_ptr());
    const auto *kv_raw = static_cast<const uint8_t *>(kv_fp.data_ptr());
    const auto *q_sf_ptr = q_sf.data_ptr<int32_t>();
    const auto *kv_sf_ptr = kv_sf.data_ptr<int32_t>();
    const auto *cu_seq_len_k_start_ptr = cu_seq_len_k_start.data_ptr<int32_t>();
    const auto *cu_seq_len_k_end_ptr = cu_seq_len_k_end.data_ptr<int32_t>();
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(q_raw) | reinterpret_cast<uintptr_t>(kv_raw) |
                  reinterpret_cast<uintptr_t>(q_sf_ptr) | reinterpret_cast<uintptr_t>(kv_sf_ptr) |
                  reinterpret_cast<uintptr_t>(cu_seq_len_k_start_ptr) |
                  reinterpret_cast<uintptr_t>(cu_seq_len_k_end_ptr)) & 3) == 0,
                "mqa_logits MX: Q/K/scales/ks/ke require 4-byte alignment");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(weights.data_ptr()) & (w_elem_bytes - 1)) == 0,
                "mqa_logits MX: weights pointer alignment mismatch");

    const auto stream = at::cuda::getCurrentCUDAStream(q_fp.get_device());
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
    MqaMxColdParams cp{};
    cp.max_seqlen_k = uint32_t(checked_max_seqlen_k);
    cp.is_fp4 = is_fp4 ? 1 : 0;
    cp.q_raw = q_raw;
    cp.kv_raw = kv_raw;
    cp.q_sf = q_sf_ptr;
    cp.kv_sf = kv_sf_ptr;
    cp.fallback_flag = nullptr;
    cp.weights = weights.data_ptr();
    cp.logits = logits.data_ptr();
    cp.cu_seq_len_k_start = cu_seq_len_k_start_ptr;
    cp.cu_seq_len_k_end = cu_seq_len_k_end_ptr;
    cp.seq_len = seq_len;
    cp.seq_len_kv = seq_len_kv;
    cp.num_heads = num_heads;
    cp.stride_weights = stride_weights;
    cp.stride_logits = logits.stride(0);

#ifdef DEEPGEMM_ENABLE_GFX938
    torch::Tensor mx_fp8_ws;
    if (arch == common::MqaArch::Gfx938 && mx_fp8::try_launch_mqa_logits_mx_fp8(
                         q_fp, q_sf, kv_fp, kv_sf, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                         logits, mx_fp8_ws,
                         seq_len, seq_len_kv, num_heads, head_dim, checked_max_seqlen_k, is_fp4, bf16_io)) {
        cp.fallback_flag = mx_fp8_ws.data_ptr<int32_t>();
        launch_cold_fallback(head_dim, bf16_io, cp, stream);
        return logits;
    }
#endif

    auto fallback_flag = torch::empty({1}, q_fp.options().dtype(at::kInt));
    TORCH_CHECK(hipMemsetAsync(fallback_flag.data_ptr(), 0, sizeof(int32_t), stream) == hipSuccess,
                "mqa_logits MX: hipMemsetAsync failed");
    auto *flag_ptr = fallback_flag.data_ptr<int32_t>();
    cp.fallback_flag = flag_ptr;

#ifdef DEEPGEMM_MQA_MX_INT8
    if (is_gfx936 && is_fp4 &&
        try_launch_mx_int8_gfx936(q_fp, q_raw, q_sf_ptr, kv_fp, kv_raw, kv_sf_ptr, weights.data_ptr(),
                                  stride_weights, cu_seq_len_k_start_ptr, cu_seq_len_k_end_ptr, logits, flag_ptr,
                                  seq_len, seq_len_kv, num_heads, head_dim, checked_max_seqlen_k, bf16_io,
                                  uint32_t(prop->maxGridSize[0]), uint32_t(prop->maxGridSize[1]),
                                  stream)) {
        launch_cold_fallback(head_dim, bf16_io, cp, stream);
        return logits;
    }
#endif

    // Shared 2-stage UE8M0 -> BF16 MMAC path (all gfx936 MXFP8 + small-grid shapes on both cards).
    auto q_bf16 = torch::empty({seq_len, num_heads, head_dim}, q_fp.options().dtype(at::kBFloat16));
    auto k_bf16 = torch::empty({seq_len_kv, head_dim}, kv_fp.options().dtype(at::kBFloat16));
    auto *q_bf16_ptr = reinterpret_cast<uint16_t *>(q_bf16.data_ptr());
    auto *k_bf16_ptr = reinterpret_cast<uint16_t *>(k_bf16.data_ptr());

    launch_dequant(head_dim, is_fp4, {q_raw, q_sf_ptr, q_bf16_ptr, int64_t(seq_len) * num_heads},
                   {kv_raw, kv_sf_ptr, k_bf16_ptr, int64_t(seq_len_kv)}, flag_ptr,
                   prop->maxGridSize[0], is_gfx936, stream);

    MqaMxParams p{};
    p.max_seqlen_k = uint32_t(checked_max_seqlen_k);
    p.is_fp4 = is_fp4 ? 1 : 0;
    p.q_bf16 = q_bf16_ptr;
    p.k_bf16 = k_bf16_ptr;
    p.q_raw = q_raw;
    p.kv_raw = kv_raw;
    p.q_sf = q_sf_ptr;
    p.kv_sf = kv_sf_ptr;
    p.extreme_flag = flag_ptr;
    p.weights = weights.data_ptr();
    p.logits = logits.data_ptr();
    p.cu_seq_len_k_start = cu_seq_len_k_start_ptr;
    p.cu_seq_len_k_end = cu_seq_len_k_end_ptr;
    p.seq_len = seq_len;
    p.seq_len_kv = seq_len_kv;
    p.num_heads = num_heads;
    p.head_dim = head_dim;
    p.stride_weights = stride_weights;
    p.stride_logits = logits.stride(0);

    const uintptr_t w_addr = reinterpret_cast<uintptr_t>(weights.data_ptr());
    const bool w_aligned4 = !bf16_io || (((w_addr & 3u) == 0u) && ((stride_weights & 1) == 0));
    const bool w_aligned8 = !bf16_io || (((w_addr & 7u) == 0u) && ((stride_weights & 3) == 0));
    const int bm = select_block_m(p, w_aligned4, w_aligned8);
    common::LaunchGrid grid;
    TORCH_CHECK(common::make_tiled_grid(seq_len, seq_len_kv, bm, kBlockN256,
                                        prop->maxGridSize[0], prop->maxGridSize[1], grid),
                "mqa_logits MX: grid dimensions exceed device limits");
    const MxKernel kernel = bf16_io ? select_tile<true>(p, bm, w_aligned4)
                                    : select_tile<false>(p, bm, w_aligned4);
    TORCH_CHECK(kernel != nullptr, "mqa_logits MX: unsupported kernel config");
    hipLaunchKernelGGL(kernel, dim3(grid.x, grid.y), dim3(common::kTiledThreads), 0, stream, p);
    auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess,
                "mqa_logits MX launch failed: ", hipGetErrorString(status));
    return logits;
#else
    TORCH_CHECK(false, "mqa_logits MX requires gfx936/gfx938");
    return logits;
#endif
}
} // namespace deepgemm::mqa::mx
