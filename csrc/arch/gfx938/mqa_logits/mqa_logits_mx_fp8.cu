// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// gfx938 SM100 MXFP8 / MXFP4 Single-Scale FP8 MMAC launcher.

#include "mqa_logits/common/backend.hpp"
#include "mqa_logits_mx_fp8_impl.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cstring>

namespace deepgemm::mqa::mx_fp8 {
namespace {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
using Stage2Kernel = void (*)(MxFp8Stage2Params);

// The caller owns the allocation. All paths use word 0 for the fallback flag.
// Only multi-group MXFP8 needs the row/column repair lists.
struct RepairWorkspace {
    int32_t *fallback_flag;
    int32_t *q_bad_cnt = nullptr;
    int32_t *k_bad_cnt = nullptr;
    uint32_t *q_row_seen = nullptr;
    uint32_t *q_bad_hmask = nullptr;
    uint32_t *q_bad_rows = nullptr;
    uint32_t *k_bad_cols = nullptr;
};

RepairWorkspace allocate_workspace(torch::Tensor &storage, const torch::Tensor &q_fp, int seq_len,
                                    bool needs_repair, hipStream_t stream) {
    constexpr int64_t header_words = 3;  // fallback flag, Q count, K count
    const int64_t seen_words = (int64_t(seq_len) + 31) / 32;
    const int64_t mask_words = int64_t(seq_len) * kHeadMaskWords;
    const int64_t prefix = needs_repair ? (header_words + seen_words + mask_words + 3) / 4 * 4 : 1;
    const int64_t words = prefix + (needs_repair ? kMaxBadQRows + kMaxBadKCols : 0);
    storage = torch::empty({words}, q_fp.options().dtype(at::kInt));
    auto *base = storage.data_ptr<int32_t>();
    // The lists are populated before use and bounded by the counters.
    TORCH_CHECK(hipMemsetAsync(base, 0, size_t(prefix) * sizeof(int32_t), stream) == hipSuccess,
                "mqa_logits MX FP8: hipMemsetAsync failed");
    RepairWorkspace ws{base};
    if (needs_repair) {
        ws.q_bad_cnt = base + 1;
        ws.k_bad_cnt = base + 2;
        ws.q_row_seen = reinterpret_cast<uint32_t *>(base + header_words);
        ws.q_bad_hmask = ws.q_row_seen + seen_words;
        ws.q_bad_rows = reinterpret_cast<uint32_t *>(base + prefix);
        ws.k_bad_cols = ws.q_bad_rows + kMaxBadQRows;
    }
    return ws;
}

template <int HeadDim, bool Bf16W>
void launch_stage1(MxFp8Stage1Params &sp, bool is_fp4, uint32_t max_gx, hipStream_t stream) {
    constexpr int G = HeadDim / 32;
    // FP4 launches Q and K separately. FP8 uses one combined grid.
    const uint32_t limit = is_fp4 ? max_gx : std::max(1u, max_gx / 2);
    const auto blocks = [=](int64_t rows) {
        return uint32_t(std::min<uint64_t>((uint64_t(rows) * G * 2 + 255) / 256, limit));
    };
    sp.q_blocks = blocks(sp.q_rows);
    sp.k_blocks = blocks(sp.k_rows);
    if (is_fp4) {
        hipLaunchKernelGGL((stage1_mxfp4_to_fp8<HeadDim, true, Bf16W>),
                           dim3(sp.q_blocks), dim3(256), 0, stream,
                           sp.q_raw, sp.q_sf, sp.weights, sp.stride_weights, sp.num_heads, sp.q_fp8,
                           sp.w_eff, sp.stride_weights_eff, sp.fallback_flag, sp.q_rows);
        hipLaunchKernelGGL((stage1_mxfp4_to_fp8<HeadDim, false, Bf16W>),
                           dim3(sp.k_blocks), dim3(256), 0, stream,
                           sp.kv_raw, sp.kv_sf, nullptr, int64_t(0), 0, sp.k_fp8,
                           sp.kv_scales, int64_t(0), sp.fallback_flag, sp.k_rows);
    } else {
        hipLaunchKernelGGL((stage1_mxfp8_realign_qk<HeadDim, Bf16W>),
                           dim3(sp.q_blocks + sp.k_blocks), dim3(256), 0, stream, sp);
    }
}

template <int HeadDim, bool Bf16IO>
void launch_repair_q(const MxFp8QRepairParams &qp, bool even_n, uint32_t blocks, hipStream_t stream) {
    if (even_n)
        hipLaunchKernelGGL((repair_mxfp8_bad_q_rows<HeadDim, true, Bf16IO>), dim3(blocks), dim3(256), 0, stream, qp);
    else
        hipLaunchKernelGGL((repair_mxfp8_bad_q_rows<HeadDim, false, Bf16IO>), dim3(blocks), dim3(256), 0, stream, qp);
}

template <int HeadDim, bool Bf16IO>
void launch_repair_k(const MxFp8KRepairParams &kp, uint32_t blocks, hipStream_t stream) {
    hipLaunchKernelGGL((repair_mxfp8_bad_k_cols<HeadDim, Bf16IO>), dim3(blocks), dim3(256), 0, stream, kp);
}
#endif
} // namespace

bool try_launch_mqa_logits_mx_fp8(
    const torch::Tensor &q_fp, const torch::Tensor &q_sf,
    const torch::Tensor &kv_fp, const torch::Tensor &kv_sf,
    const torch::Tensor &weights,
    const torch::Tensor &cu_seq_len_k_start, const torch::Tensor &cu_seq_len_k_end,
    torch::Tensor &logits, torch::Tensor &flag_buf,
    int seq_len, int seq_len_kv, int num_heads, int head_dim,
    int64_t max_seqlen_k, bool is_fp4, bool bf16_io) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
    const auto *prop = at::cuda::getDeviceProperties(q_fp.get_device());
    if (std::strncmp(prop->gcnArchName, "gfx938", 6) != 0 || prop->warpSize != 64)
        return false;

    const uint64_t gx = (uint64_t(seq_len_kv) + 255ULL) / 256ULL;
    const uint64_t gy = (uint64_t(seq_len) + 63ULL) / 64ULL;
    // Below 64 blocks on 72-CU BW1100, BM=32 BF16 fills more CUs than BM=64 FP8.
    if (gx * gy < 64ULL || gx > prop->maxGridSize[0] || gy > prop->maxGridSize[1])
        return false;

    const auto stream = at::cuda::getCurrentCUDAStream(q_fp.get_device());
    const uint32_t max_gx = uint32_t(prop->maxGridSize[0]);
    const int64_t q_rows = int64_t(seq_len) * num_heads;
    const int64_t k_rows = int64_t(seq_len_kv);
    const int64_t stride_weights_eff = (int64_t(num_heads) + 3) & ~int64_t(3);

    auto w_eff = torch::empty({seq_len, stride_weights_eff}, q_fp.options().dtype(at::kFloat));
    auto kv_scales = torch::empty({seq_len_kv}, kv_fp.options().dtype(at::kFloat));

    const auto *q_raw = static_cast<const uint8_t *>(q_fp.data_ptr());
    const auto *kv_raw = static_cast<const uint8_t *>(kv_fp.data_ptr());
    const auto *q_sf_ptr = q_sf.data_ptr<int32_t>();
    const auto *kv_sf_ptr = kv_sf.data_ptr<int32_t>();
    const void *weights_ptr = weights.data_ptr();
    const int64_t stride_weights = weights.stride(0);
    auto *w_eff_ptr = w_eff.data_ptr<float>();
    auto *kv_scales_ptr = kv_scales.data_ptr<float>();

    torch::Tensor q_fp8_buf, k_fp8_buf;
    const uint8_t *q_s2 = q_raw;
    const uint8_t *k_s2 = kv_raw;

    const bool needs_repair = !is_fp4 && head_dim != 32;
    const auto ws = allocate_workspace(flag_buf, q_fp, seq_len, needs_repair, stream);
    if (!is_fp4 && head_dim == 32) {
        // D=32 has a single scale group. Reuse Q and K without realignment.
        const uint64_t max_rows = std::max<uint64_t>(uint64_t(q_rows), uint64_t(k_rows));
        const uint32_t g1 = uint32_t(std::min<uint64_t>((max_rows + 255ULL) / 256ULL, max_gx));
        if (g1 > 0) {
            if (bf16_io)
                hipLaunchKernelGGL((stage1_mxfp8_d32_scales<true>), dim3(g1), dim3(256), 0, stream,
                                   q_sf_ptr, weights_ptr, stride_weights, num_heads, w_eff_ptr,
                                   stride_weights_eff, q_rows,
                                   kv_sf_ptr, kv_scales_ptr, k_rows, ws.fallback_flag);
            else
                hipLaunchKernelGGL((stage1_mxfp8_d32_scales<false>), dim3(g1), dim3(256), 0, stream,
                                   q_sf_ptr, weights_ptr, stride_weights, num_heads, w_eff_ptr,
                                   stride_weights_eff, q_rows,
                                   kv_sf_ptr, kv_scales_ptr, k_rows, ws.fallback_flag);
        }
    } else {
        q_fp8_buf = torch::empty({seq_len, num_heads, head_dim}, q_fp.options().dtype(at::kByte));
        // The converted K workspace consists of complete 16-key tiles.
        k_fp8_buf = torch::empty({(k_rows + 15) / 16 * 16, head_dim}, kv_fp.options().dtype(at::kByte));
        auto *q_fp8_ptr = q_fp8_buf.data_ptr<uint8_t>();
        auto *k_fp8_ptr = k_fp8_buf.data_ptr<uint8_t>();
        q_s2 = q_fp8_ptr;
        k_s2 = k_fp8_ptr;

        MxFp8Stage1Params sp{};
        sp.q_raw = q_raw;
        sp.q_sf = q_sf_ptr;
        sp.weights = weights_ptr;
        sp.q_fp8 = q_fp8_ptr;
        sp.w_eff = w_eff_ptr;
        sp.kv_raw = kv_raw;
        sp.kv_sf = kv_sf_ptr;
        sp.k_fp8 = k_fp8_ptr;
        sp.kv_scales = kv_scales_ptr;
        sp.fallback_flag = ws.fallback_flag;
        sp.q_bad_cnt = ws.q_bad_cnt;
        sp.q_bad_rows = ws.q_bad_rows;
        sp.q_row_seen = ws.q_row_seen;
        sp.q_bad_hmask = ws.q_bad_hmask;
        sp.k_bad_cnt = ws.k_bad_cnt;
        sp.k_bad_cols = ws.k_bad_cols;
        sp.q_rows = q_rows;
        sp.k_rows = k_rows;
        sp.stride_weights = stride_weights;
        sp.stride_weights_eff = stride_weights_eff;
        sp.num_heads = num_heads;

        if (head_dim == 64) {
            if (bf16_io)
                launch_stage1<64, true>(sp, is_fp4, max_gx, stream);
            else
                launch_stage1<64, false>(sp, is_fp4, max_gx, stream);
        } else {
            if (bf16_io)
                launch_stage1<128, true>(sp, is_fp4, max_gx, stream);
            else
                launch_stage1<128, false>(sp, is_fp4, max_gx, stream);
        }
    }

    MxFp8Stage2Params p{};
    p.q = q_s2;
    p.kv = k_s2;
    p.weights = w_eff_ptr;
    p.kv_sf = kv_scales_ptr;
    p.cu_seq_len_k_start = cu_seq_len_k_start.data_ptr<int32_t>();
    p.cu_seq_len_k_end = cu_seq_len_k_end.data_ptr<int32_t>();
    p.logits = logits.data_ptr();
    p.fallback_flag = ws.fallback_flag;
    p.seq_len = seq_len;
    p.seq_len_kv = seq_len_kv;
    p.num_heads = num_heads;
    p.stride_weights = stride_weights_eff;
    p.stride_logits = logits.stride(0);
    p.max_seqlen_k = uint32_t(max_seqlen_k);

    const Stage2Kernel kernel = bf16_io ? fp8::select_m64<true>(p, head_dim)
                                        : fp8::select_m64<false>(p, head_dim);
    TORCH_CHECK(kernel != nullptr, "mqa_logits MX FP8: unsupported kernel config");
    hipLaunchKernelGGL(kernel, dim3(uint32_t(gx), uint32_t(gy)), dim3(256), 0, stream, p);
    auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "mqa_logits MX FP8 launch failed: ", hipGetErrorString(status));

    if (needs_repair) {
        MxFp8QRepairParams qp{};
        qp.q_fp8 = q_s2;
        qp.k_fp8 = k_s2;
        qp.w_eff = w_eff_ptr;
        qp.kv_sf = kv_scales_ptr;
        qp.q_raw = q_raw;
        qp.q_sf = q_sf_ptr;
        qp.weights_raw = weights_ptr;
        qp.cu_seq_len_k_start = cu_seq_len_k_start.data_ptr<int32_t>();
        qp.cu_seq_len_k_end = cu_seq_len_k_end.data_ptr<int32_t>();
        qp.logits = logits.data_ptr();
        qp.fallback_flag = ws.fallback_flag;
        qp.q_bad_cnt = ws.q_bad_cnt;
        qp.q_bad_rows = ws.q_bad_rows;
        qp.q_bad_hmask = ws.q_bad_hmask;
        qp.seq_len = seq_len;
        qp.seq_len_kv = seq_len_kv;
        qp.num_heads = num_heads;
        qp.stride_weights_eff = stride_weights_eff;
        qp.stride_weights_raw = stride_weights;
        qp.stride_logits = logits.stride(0);
        qp.max_seqlen_k = uint32_t(max_seqlen_k);

        MxFp8KRepairParams kp{};
        kp.q_raw = q_raw;
        kp.kv_raw = kv_raw;
        kp.q_sf = q_sf_ptr;
        kp.kv_sf = kv_sf_ptr;
        kp.weights_raw = weights_ptr;
        kp.cu_seq_len_k_start = cu_seq_len_k_start.data_ptr<int32_t>();
        kp.cu_seq_len_k_end = cu_seq_len_k_end.data_ptr<int32_t>();
        kp.logits = logits.data_ptr();
        kp.fallback_flag = ws.fallback_flag;
        kp.k_bad_cnt = ws.k_bad_cnt;
        kp.k_bad_cols = ws.k_bad_cols;
        kp.seq_len = seq_len;
        kp.seq_len_kv = seq_len_kv;
        kp.num_heads = num_heads;
        kp.stride_weights_raw = stride_weights;
        kp.stride_logits = logits.stride(0);
        kp.max_seqlen_k = uint32_t(max_seqlen_k);

        const bool even_n = (seq_len_kv % 256 == 0);
        const uint32_t q_blocks = uint32_t(std::min<uint64_t>(288ULL, gx * gy));
        const uint32_t k_blocks = 144u;
        if (head_dim == 64) {
            if (bf16_io) {
                launch_repair_q<64, true>(qp, even_n, q_blocks, stream);
                launch_repair_k<64, true>(kp, k_blocks, stream);
            } else {
                launch_repair_q<64, false>(qp, even_n, q_blocks, stream);
                launch_repair_k<64, false>(kp, k_blocks, stream);
            }
        } else {
            if (bf16_io) {
                launch_repair_q<128, true>(qp, even_n, q_blocks, stream);
                launch_repair_k<128, true>(kp, k_blocks, stream);
            } else {
                launch_repair_q<128, false>(qp, even_n, q_blocks, stream);
                launch_repair_k<128, false>(kp, k_blocks, stream);
            }
        }
        status = hipGetLastError();
        TORCH_CHECK(status == hipSuccess, "mqa_logits MX FP8 repair launch failed: ", hipGetErrorString(status));
    }
    return true;
#else
    (void)q_fp; (void)q_sf; (void)kv_fp; (void)kv_sf; (void)weights;
    (void)cu_seq_len_k_start; (void)cu_seq_len_k_end;
    (void)logits; (void)flag_buf; (void)seq_len; (void)seq_len_kv;
    (void)num_heads; (void)head_dim; (void)max_seqlen_k;
    (void)is_fp4; (void)bf16_io;
    return false;
#endif
}
} // namespace deepgemm::mqa::mx_fp8
