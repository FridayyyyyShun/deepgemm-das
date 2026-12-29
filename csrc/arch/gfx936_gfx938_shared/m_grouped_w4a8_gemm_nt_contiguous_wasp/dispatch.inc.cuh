// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "bm128_bn512_bk64.inc.cuh"

namespace gfx936_gfx938_shared::deepgemm {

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

  return m_grouped_w4a8_gemm_nt_contiguous_wasp_bm128_bn512_bk64::run(
      input, b_qweight, output, a_scale, b_scale, m_indices);
}

}  // namespace gfx936_gfx938_shared::deepgemm
