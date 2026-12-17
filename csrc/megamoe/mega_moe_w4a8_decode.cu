// Host launcher + torch bindings for HCU MegaMoE W4A8 phased decode (Wave 5).
//
// Universal EP8 + Supernode EP32 design:
//   - kSmallEPR=true (kExpertsPerLane=1) for all EPR <= 64 (EP8/EP16/EP32/EP64)
//   - expected_m-driven BM selection (BM=16/32/48)
//   - DecodeG1Schedule::Wide (g1=256, register gate/up pairing)
//   - kDynamicSched=true (dynamic atomicAdd work-stealing for G1 & G2)
//   - DG_MEGA_DECODE_PEER_STORE=0|1 A/B toggle on BM=32

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <torch/python.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>

#include "kernels/params.h"
#include "kernels/workspace.cuh"
#include "kernels/buffer_layout.cuh"
#include "kernels/decode_phased/decode_kernel.cuh"

namespace deep_gemm::mega::w4a8 {

using namespace deep_gemm::mega::hcu;

static void w4a8_decode_mega_moe_launch(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights,
    const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf,
    const torch::Tensor& l2_weights_sf,
    const torch::Tensor& sym_buffer,
    const torch::Tensor& local_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const std::vector<int64_t>& signal_ptrs,
    int rank_idx,
    int num_max_tokens_per_rank,
    int num_experts,
    int num_topk,
    float activation_clamp,
    bool fast_math,
    bool tile256_gate_up) {
    TORCH_CHECK(y.is_cuda() && l1_weights.is_cuda() && l2_weights.is_cuda(),
                "W4A8 decode: tensors must be CUDA");
    TORCH_CHECK(y.scalar_type() == torch::kBFloat16, "W4A8 decode: y must be BF16");
    TORCH_CHECK(l1_weights.scalar_type() == torch::kInt8 &&
                l2_weights.scalar_type() == torch::kInt8,
                "W4A8 decode: weights must be INT8 packed W4");
    TORCH_CHECK(l1_weights_sf.scalar_type() == torch::kFloat32 &&
                l2_weights_sf.scalar_type() == torch::kFloat32,
                "W4A8 decode: weight scales must be FP32");
    TORCH_CHECK(l1_weights.dim() == 3 && l2_weights.dim() == 3,
                "W4A8 decode: weights must be 3D [EPR, N, K/2]");
    TORCH_CHECK(tile256_gate_up,
                "W4A8 decode: currently requires tile256_gate_up=True");

    const int num_tokens = static_cast<int>(y.size(0));
    const int hidden = static_cast<int>(y.size(1));
    const int intermediate_hidden = static_cast<int>(l2_weights.size(2) * 2);
    const int num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    TORCH_CHECK(num_ranks > 0 && num_ranks <= static_cast<int>(kWarpSize),
                "W4A8 decode: num_ranks must be in [1, 64]");
    TORCH_CHECK(num_experts > 0 && num_experts % num_ranks == 0,
                "W4A8 decode: num_experts must be divisible by num_ranks");
    const int num_experts_per_rank = num_experts / num_ranks;
    TORCH_CHECK(num_experts_per_rank <= static_cast<int>(kMaxExpertsPerRank),
                "W4A8 decode: experts_per_rank exceeds kMaxExpertsPerRank");
    TORCH_CHECK(num_tokens <= num_max_tokens_per_rank,
                "W4A8 decode: num_tokens exceeds num_max_tokens_per_rank");
    TORCH_CHECK(l1_weights.size(0) == num_experts_per_rank &&
                l1_weights.size(1) == 2 * intermediate_hidden &&
                l1_weights.size(2) == hidden / 2,
                "W4A8 decode: l1_weights shape mismatch");
    TORCH_CHECK(l2_weights.size(0) == num_experts_per_rank &&
                l2_weights.size(1) == hidden &&
                l2_weights.size(2) == intermediate_hidden / 2,
                "W4A8 decode: l2_weights shape mismatch");
    TORCH_CHECK(hidden == 5120 && intermediate_hidden == 2304 &&
                (num_topk == 6 || num_topk == 3),
                "W4A8 decode: supported shapes are (H=5120, IH=2304, topk=6|3), got (",
                hidden, ", ", intermediate_hidden, ", ", num_topk, ")");

    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props != nullptr, "W4A8 decode: device properties unavailable");
    const int num_sms = static_cast<int>(props->multiProcessorCount);
    TORCH_CHECK(num_sms == 64 || num_sms == 72,
                "W4A8 decode: unsupported CU count ", num_sms, " (expected 64 or 72)");

    const float expected_m =
        static_cast<float>(num_ranks) * static_cast<float>(num_tokens) * static_cast<float>(num_topk)
        / static_cast<float>(num_experts);

    // Enable only the measured EP8 verify/draft shapes and EP32 verify shape.
    // Explicit BM selection still takes priority. Read before graph capture.
    const char* peer_env = std::getenv("DG_MEGA_DECODE_PEER_STORE");
    const bool use_peer_store = (peer_env != nullptr && peer_env[0] == '1');
    const bool small_epr = (num_experts_per_rank <= static_cast<int>(kWarpSize));
    const auto enabled = [](const char* name) {
        const char* env = std::getenv(name);
        return env && std::strcmp(env, "1") == 0;
    };
    // The compact descriptors store source token and expert ordinal in 24 bits.
    const bool can_pack = small_epr && !use_peer_store && num_max_tokens_per_rank > 0 &&
        static_cast<uint64_t>(num_max_tokens_per_rank) * num_ranks * num_topk < (1ull << 24);
    const bool main72 = can_pack && num_sms == 72 && enabled("DG_MEGA_DECODE_OPT72") &&
        num_topk == 6 && num_tokens == 192 && ((num_ranks == 8 && num_experts_per_rank == 56) ||
                                             (num_ranks == 32 && num_experts_per_rank == 15));
    const bool draft72 = can_pack && num_sms == 72 && enabled("DG_MEGA_DECODE_DRAFT_OPT72") &&
        num_topk == 3 && num_tokens == 160 && num_ranks == 8 && num_experts_per_rank == 24;

    const char* bm_env = (num_topk == 3 && std::getenv("DG_MEGA_DECODE_DRAFT_BM") != nullptr)
        ? std::getenv("DG_MEGA_DECODE_DRAFT_BM")
        : std::getenv("DG_MEGA_DECODE_BM");
    const int decode_bm = [&]() -> int {
        if (bm_env != nullptr && bm_env[0] != '\0') {
            const int req = std::atoi(bm_env);
            TORCH_CHECK(req == 16 || req == 32 || req == 48,
                        "DG_MEGA_DECODE_BM must be 16, 32 or 48, got ", bm_env);
            return req;
        }
        if (main72 || draft72) return 48;
        if (expected_m >= 32.0f) return 48;
        if (expected_m >= 6.0f) return 32;
        return 16;
    }();

    const bool legacy = can_pack && enabled("DG_MEGA_DECODE_EP32_OPT") &&
        num_ranks == 32 && num_topk == 6 && decode_bm == 48;
    const bool compact = legacy || ((main72 || draft72) && (decode_bm == 32 || decode_bm == 48));

    int** d_signal_ptrs = reinterpret_cast<int**>(
        get_peer_signal_ptrs(static_cast<uint8_t*>(sym_buffer.data_ptr()), num_ranks));
    (void)signal_ptrs;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto* y_ptr = reinterpret_cast<hip_bfloat16*>(y.data_ptr());
    auto* w1_ptr = reinterpret_cast<const char*>(l1_weights.data_ptr());
    auto* w2_ptr = reinterpret_cast<const char*>(l2_weights.data_ptr());
    auto* sf1_ptr = l1_weights_sf.data_ptr<float>();
    auto* sf2_ptr = l2_weights_sf.data_ptr<float>();
    auto* sym_ptr = static_cast<uint8_t*>(sym_buffer.data_ptr());
    auto* local_ptr = static_cast<uint8_t*>(local_buffer.data_ptr());

    static bool logged_main = false;
    static bool logged_draft = false;
    bool& logged = (num_topk == 6) ? logged_main : logged_draft;
    if (!logged && rank_idx == 0) {
        logged = true;
        printf("[HOST] W4A8 DECODE_PHASED v5 (dyn=1) launch: topk=%d H=%d IH=%d E=%d EPR=%d "
               "ranks=%d tokens=%d E[m]=%.2f cap=%d BM=%d peer=%d small_epr=%d SMs=%d compact_w4=%d\n",
               num_topk, hidden, intermediate_hidden, num_experts,
               num_experts_per_rank, num_ranks, num_tokens, expected_m,
               num_max_tokens_per_rank, decode_bm, use_peer_store ? 1 : 0, small_epr ? 1 : 0, num_sms, compact ? 1 : 0);
        fflush(stdout);
    }

#define LAUNCH_W4A8_DECODE_IMPL(NUM_SMS, TOPK_, BM_, SMALL_EPR_, PEER_, OPT_)                              \
    do {                                                                                                   \
        constexpr uint32_t ctas_per_cu = (BM_ == 48) ? kDecodeBM48CTAsPerCU : 3u;                          \
        constexpr uint32_t threads = (BM_ == 48 ? 8u : 4u) * kWarpSize;                                    \
        constexpr uint32_t blocks = ctas_per_cu * static_cast<uint32_t>(NUM_SMS);                          \
        constexpr size_t smem = PEER_ ? (static_cast<size_t>(BM_) * 256u)                                  \
                                      : (static_cast<size_t>(BM_) * 256u * sizeof(hip_bfloat16));          \
        auto kernel =                                                                                      \
            mega_moe_fp8_kernel_decode_phased<TOPK_, 5120, 2304, 0, 0, blocks, BM_,                        \
                                              DecodeG1Schedule::Wide, true, true, true, true, true,        \
                                              SMALL_EPR_, ctas_per_cu, 256, PEER_, true, OPT_>;            \
        int resident = 0;                                                                                  \
        TORCH_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, threads, smem) ==      \
                            hipSuccess &&                                                                  \
                        resident >= static_cast<int>(ctas_per_cu),                                         \
                    "W4A8 decode phased kernel needs ", ctas_per_cu, " resident CTAs/CU (got ", resident,  \
                    ")");                                                                                  \
        hipLaunchKernelGGL(kernel, dim3(blocks), dim3(threads), smem, stream, y_ptr, w1_ptr, w2_ptr,       \
                           sf1_ptr, sf2_ptr, sym_ptr, local_ptr, d_signal_ptrs, rank_idx,                  \
                           num_experts_per_rank, num_ranks, num_tokens, num_max_tokens_per_rank,           \
                           activation_clamp, fast_math, static_cast<uint64_t *>(nullptr));                 \
        const auto err = hipGetLastError();                                                                \
        TORCH_CHECK(err == hipSuccess, "W4A8 decode launch failed: ", hipGetErrorString(err));             \
    } while (0)

#define LAUNCH_W4A8_DECODE_BM(NUM_SMS, TOPK_, SMALL_EPR_)                                                  \
    do {                                                                                                   \
        if (decode_bm == 48) {                                                                             \
            LAUNCH_W4A8_DECODE_IMPL(NUM_SMS, TOPK_, 48, SMALL_EPR_, false, false);                         \
        } else if (decode_bm == 32) {                                                                      \
            if (use_peer_store) {                                                                          \
                LAUNCH_W4A8_DECODE_IMPL(NUM_SMS, TOPK_, 32, SMALL_EPR_, true, false);                      \
            } else {                                                                                       \
                LAUNCH_W4A8_DECODE_IMPL(NUM_SMS, TOPK_, 32, SMALL_EPR_, false, false);                     \
            }                                                                                              \
        } else {                                                                                           \
            LAUNCH_W4A8_DECODE_IMPL(NUM_SMS, TOPK_, 16, SMALL_EPR_, false, false);                         \
        }                                                                                                  \
    } while (0)

#define LAUNCH_W4A8_DECODE_EPR(NUM_SMS, TOPK_)                                                             \
    do {                                                                                                   \
        if (small_epr) {                                                                                   \
            LAUNCH_W4A8_DECODE_BM(NUM_SMS, TOPK_, true);                                                   \
        } else {                                                                                           \
            LAUNCH_W4A8_DECODE_BM(NUM_SMS, TOPK_, false);                                                  \
        }                                                                                                  \
    } while (0)

    if (num_sms == 64) {
        if (compact) { LAUNCH_W4A8_DECODE_IMPL(64, 6, 48, true, false, true); }
        else if (num_topk == 6) { LAUNCH_W4A8_DECODE_EPR(64, 6); }
        else { LAUNCH_W4A8_DECODE_EPR(64, 3); }
    } else {
        if (compact && num_topk == 3 && decode_bm == 32) { LAUNCH_W4A8_DECODE_IMPL(72, 3, 32, true, false, true); }
        else if (compact && num_topk == 3) { LAUNCH_W4A8_DECODE_IMPL(72, 3, 48, true, false, true); }
        else if (compact && decode_bm == 32) { LAUNCH_W4A8_DECODE_IMPL(72, 6, 32, true, false, true); }
        else if (compact) { LAUNCH_W4A8_DECODE_IMPL(72, 6, 48, true, false, true); }
        else if (num_topk == 6) { LAUNCH_W4A8_DECODE_EPR(72, 6); }
        else { LAUNCH_W4A8_DECODE_EPR(72, 3); }
    }

#undef LAUNCH_W4A8_DECODE_EPR
#undef LAUNCH_W4A8_DECODE_BM
#undef LAUNCH_W4A8_DECODE_IMPL
}

void register_w4a8_decode_bindings(pybind11::module& m) {
    m.def("w4a8_decode_mega_moe", &w4a8_decode_mega_moe_launch,
          pybind11::arg("y"),
          pybind11::arg("l1_weights"), pybind11::arg("l2_weights"),
          pybind11::arg("l1_weights_sf"), pybind11::arg("l2_weights_sf"),
          pybind11::arg("sym_buffer"), pybind11::arg("local_buffer"),
          pybind11::arg("sym_buffer_ptrs"), pybind11::arg("signal_ptrs"),
          pybind11::arg("rank_idx"), pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_experts"), pybind11::arg("num_topk"),
          pybind11::arg("activation_clamp") = 10.0f,
          pybind11::arg("fast_math") = true,
          pybind11::arg("tile256_gate_up") = true,
          pybind11::call_guard<pybind11::gil_scoped_release>());
}

} // namespace deep_gemm::mega::w4a8
