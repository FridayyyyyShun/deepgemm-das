// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// gfx936 的 mega_mhc 实例化入口，使用 K16 HCU MMAC。
// 同时实例化通用的 32-token tile 与 M16/H128 的 main。
#include "../../gfx936_gfx938_shared/mega_mhc.cuh"

namespace deepgemm::mega_mhc {

void mega_mhc_launch_gfx936(const MegaMhcLaunchArgs& args) {
  mega_mhc_launch_common(args);
}

void mega_mhc_pack_fn_gfx936(const MegaMhcLaunchArgs& args) {
  pack_fn_only(args);
}

}  // namespace deepgemm::mega_mhc
