// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// mega_mhc 的 gfx936/gfx938 共用实现入口。
// Python 接口在 deepgemm/mega_mhc.py。host 契约和 workspace 在 mega_mhc_dispatch.cu。
// 两个架构共用发射计划。M1、M16、Wide 和全 H 融合核分别在共享编译单元中实例化。
#pragma once

#include "mega_mhc/mega_mhc_common.cuh"
#include "mega_mhc/mega_mhc_intrinsics.cuh"
#include "mega_mhc/mega_mhc_math.cuh"
#include "mega_mhc/mega_mhc_pack_fn.cuh"
#include "mega_mhc/mega_mhc_epilogue.cuh"
#include "mega_mhc/mega_mhc_main.cuh"
#include "mega_mhc/mega_mhc_main_m16.cuh"
#include "mega_mhc/mega_mhc_launch.cuh"
