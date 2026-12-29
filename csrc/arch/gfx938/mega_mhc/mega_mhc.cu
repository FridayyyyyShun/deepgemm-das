// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// gfx938 的 mega_mhc 实例化入口，使用 lit/lts K16 HCU MMAC。

#include "../../gfx936_gfx938_shared/mega_mhc.cuh"

namespace deepgemm::mega_mhc {

void mega_mhc_launch_gfx938(const MegaMhcLaunchArgs& args) {
  mega_mhc_launch_common(args);
}

void mega_mhc_pack_fn_gfx938(const MegaMhcLaunchArgs& args) {
  pack_fn_only(args);
}

}  // namespace deepgemm::mega_mhc
