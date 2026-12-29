// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "bm128_bn256_bk128.inc.cuh"

namespace gfx92a::deepgemm {

torch::Tensor m_grouped_marlin_w4a8_gemm_nt_contiguous_hipc(
  torch::Tensor input,
  torch::Tensor b_qweight,
  torch::Tensor output,
  torch::Tensor a_scale,
  torch::Tensor b_scale,
  torch::Tensor m_indices,
  int mode) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));

  TORCH_CHECK(mode == 1002 || mode == 1006,
              "unsupported contiguous W4A8 mode: ", mode);

  auto result = m_grouped_w4a8_gemm_nt_contiguous_hipc_pipeline_bm128_bn256_nloop4::run(
      input, b_qweight, output, a_scale, b_scale, m_indices, 128, 256, 4);
  const auto error = hipGetLastError();
  TORCH_CHECK(error == hipSuccess, "W4A8 WASP launch failed: ", hipGetErrorString(error));
  return result;
}

}  // namespace gfx92a::deepgemm
