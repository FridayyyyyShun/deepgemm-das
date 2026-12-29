// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// mega_mhc 的 M1/H64 main 生产体：T=1、每 CTA 64 列 hidden、四波各认一路 route。
//
// 几何：S = ceil(H/64)，grid = (S, 1, 1)，每块 256 线程；s = blockIdx.x、h0 = 64*s。
// 第 s 块处理 min(64, H-h0) 列：满块 64 列用 kCols=64 的展开，最后一块只有 32 列时
// 走同一 kernel 内的 kCols=32 展开（H32 片）。CU 内：
//   w = threadIdx.x/64 搬 R[w]、算 Z[w]、投影 Z[w] 在 Fn 的第 w 路；
//   l = threadIdx.x&63：lane 0..kDataLanes-1 管 X/R/Z/U 的数据（各 8 个连续 BF16，
//   h = h0 + 8l + i），投影阶段用满 64 lane（m = l&15、g = l>>4）。
//
// 流水（每一处等待都只交出到它为止已发射的请求）：
//   入口：本波共享直写（X/post/comb/pre 之一）→ 本波 R → F0.p0/p1 → V(2) → DS R[w] → L(0)
//         → 本波 R 解包成 FP32 → s_barrier B0；
//   B0 后：post[w]、C[0..3,w]、X、三条远端 R 共九条 DS → L(3/2/1/0) 阶梯消费 a0..a2 →
//         a3 + BF16 RNE 分四对，按表穿插 F0.p2、F1.p0/p1、F1.p2 → DS 写 Z；
//   投影：L(0) → A 的 b64（满块四条、H32 片两条）→ MMAC（满块 12 条、H32 片 6 条）
//         → ACC b128 + 平方和 b32 → L(0) → s_barrier B1；
//   收尾：wave 0 读四波 Acc（LGKM0 合并）→ 自己的 Z 全局 x4 → 一条 dword 写 partial；
//         shifted 的 wave 1 另做 pre/Z0..Z3 五读 → U（从 0 累加）→ U 全局 x4 + sqU。
//
// 尾块（kCols=32）只发 F0 的三片与 q0 的两条 A 读、运行 q0 的 6 条 MMAC；X、四路 R/Z 与
// shifted 的 U 只由 lane 0..3 每 lane 处理 8 个 BF16。F0 fragment 仍按原全 wave 布局取数。
#pragma once

#include <type_traits>

#include "mega_mhc_common.cuh"
#include "mega_mhc_intrinsics.cuh"
#include "mega_mhc_m16_intrinsics.cuh"
#include "mega_mhc_math.cuh"

namespace deepgemm::mega_mhc
{
  // ---------------------------------------------------------------------------
  // arena 的相对字节布局（左闭右开，账面 2048 B；H32 片只用各平面的前半条）：
  //   [0x000 + D*r, +128)   R_lds[r]：route r 的 64 个 hidden（128 B）
  //   [0x240, +128)         X_lds
  //   [0x2C0, +64)          C_lds：comb[r][w] 在 16*r + 4*w
  //   [0x300, +16)          Post_lds：post[0..3]
  //   [0x310, +16)          Pre_lds：pre[0..3]（shifted）
  //   [0x340 + D*w, +128)   Z_lds[w]：按 hidden 线性写（64 列 128 B、32 列 64 B）
  //   [0x580 + 160*w, +160) Acc_lds[w]：32*g 起两条 b128（投影），+152 是 sqR[w]
  // D = 128：平面间距固定，两种列数都落在同一个 2048 B arena 内。
  // ---------------------------------------------------------------------------
  constexpr int kM1H64ArenaBytes = 2048;
  constexpr int kM1H64RBase = 0x000;
  constexpr int kM1H64XBase = 0x240;
  constexpr int kM1H64CBase = 0x2C0;
  constexpr int kM1H64PostBase = 0x300;
  constexpr int kM1H64PreBase = 0x310;
  constexpr int kM1H64ZBase = 0x340;
  constexpr int kM1H64AccBase = 0x580;
  constexpr int kM1H64AccStride = 160;
  constexpr int kM1H64AccSqOff = 152;
  constexpr int kM1H64PlaneBytes = 128;  // R/Z 平面间距
  constexpr int kM1H64ColsFull = 64;     // 满块的 hidden 列数
  constexpr int kM1H64ColsTail = 32;     // 尾块（H32 片）的 hidden 列数
  constexpr int kM1H64PerLane = 8;       // 每个数据 lane 的 BF16 元素数

  // ---- 本路径专用的访存与等待封装 -------------------------------------------

  // 单 dword 的 DS 读（post / comb：wave 内 8 个生产 lane 读同一 dword）。
  __device__ __forceinline__ void ds_read_b32_asm(unsigned lds_addr, int32_t &dst)
  {
    asm_pin();
    asm volatile("ds_read_b32 %0, %1\n" : "=&v"(dst) : "v"(lds_addr) : "memory");
    asm_pin();
  }

  // 单 dword 的 DS 写（平方和槽）。
  __device__ __forceinline__ void ds_write_b32_asm(unsigned lds_addr, float v)
  {
    asm_pin();
    asm volatile("ds_write_b32 %0, %1\n" ::"v"(lds_addr), "v"(v) : "memory");
    asm_pin();
  }

  // BF16x8 → FP32x8 的位型拓宽：低半字左移 16 位、高半字清低 16 位。
  __device__ __forceinline__ void widen_bf16x8(u32x4 raw, float (&out)[8])
  {
    const bf16x8 v = __builtin_bit_cast(bf16x8, raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = bf16_bits_to_f32(v[i]);
  }

  // `lgkmcnt(kN)` 与一路 R 的拓宽放进同一个有序 asm：等待之后才产生真实 FP32，
  // 消费者依赖这些输出寄存器（early-clobber，不与输入重叠）。
  template <int kN>
  __device__ __forceinline__ void lgkm_gate_widen(u32x4 raw, float (&out)[8])
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%8)\n\t"
                 "v_lshlrev_b32 %0, 16, %9\n\t"
                 "v_and_b32 %1, 0xffff0000, %9\n\t"
                 "v_lshlrev_b32 %2, 16, %10\n\t"
                 "v_and_b32 %3, 0xffff0000, %10\n\t"
                 "v_lshlrev_b32 %4, 16, %11\n\t"
                 "v_and_b32 %5, 0xffff0000, %11\n\t"
                 "v_lshlrev_b32 %6, 16, %12\n\t"
                 "v_and_b32 %7, 0xffff0000, %12\n"
                 : "=&v"(out[0]), "=&v"(out[1]), "=&v"(out[2]), "=&v"(out[3]), "=&v"(out[4]),
                   "=&v"(out[5]), "=&v"(out[6]), "=&v"(out[7])
                 : "n"(kN), "v"(raw[0]), "v"(raw[1]), "v"(raw[2]), "v"(raw[3])
                 : "memory");
    asm_pin();
  }

  // 只结清 LGKM 域：交出共享输入（post/C/X）或兜底，不搬运数据。
  template <int kN>
  __device__ __forceinline__ void lgkm_gate_only()
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(kN) : "memory");
    asm_pin();
  }

  // pre 的 4 个 FP32（同一 dwordx4）在门后物化。
  template <int kN>
  __device__ __forceinline__ void lgkm_gate_pre4(u32x4 raw, float (&out)[4])
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%4)\n\t"
                 "v_mov_b32 %0, %5\n\t"
                 "v_mov_b32 %1, %6\n\t"
                 "v_mov_b32 %2, %7\n\t"
                 "v_mov_b32 %3, %8\n"
                 : "=&v"(out[0]), "=&v"(out[1]), "=&v"(out[2]), "=&v"(out[3])
                 : "n"(kN), "v"(raw[0]), "v"(raw[1]), "v"(raw[2]), "v"(raw[3])
                 : "memory");
    asm_pin();
  }

  // ---- 投影：A 的 b64 与 12 条 MMAC 的门即消费 ------------------------------

  // A 的四条 b64（A0.lo → A0.hi → A1.lo → A1.hi）：只发不等，交给 MMAC 的门。
  __device__ __forceinline__ void issue_a4_b64(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                               u32x2 &o0, u32x2 &o1, u32x2 &o2, u32x2 &o3)
  {
    asm_pin();
    asm volatile("ds_read_b64 %0, %4\n\t"
                 "ds_read_b64 %1, %5\n\t"
                 "ds_read_b64 %2, %6\n\t"
                 "ds_read_b64 %3, %7\n"
                 : "=&v"(o0), "=&v"(o1), "=&v"(o2), "=&v"(o3)
                 : "v"(a0), "v"(a1), "v"(a2), "v"(a3)
                 : "memory");
    asm_pin();
  }

  // H32 片的 A 两条 b64（q0 的 lo/hi 半片）：同样只发不等。
  __device__ __forceinline__ void issue_a2_b64(unsigned a0, unsigned a1, u32x2 &o0, u32x2 &o1)
  {
    asm_pin();
    asm volatile("ds_read_b64 %0, %2\n\t"
                 "ds_read_b64 %1, %3\n"
                 : "=&v"(o0), "=&v"(o1)
                 : "v"(a0), "v"(a1)
                 : "memory");
    asm_pin();
  }

  // 一段的 p0/p1 四条 MMAC：两个等待门与 MMAC 同一 asm，直接吃 A/Fn 的 raw 半片。
  template <int kLgkm, int kVm>
  __device__ __forceinline__ void mmac4_gate(u32x2 a_lo, u32x2 a_hi, u32x4 p0_raw, u32x4 p1_raw,
                                             fp32x4 &acc)
  {
    const u32x2 p0_lo = __builtin_shufflevector(p0_raw, p0_raw, 0, 1);
    const u32x2 p0_hi = __builtin_shufflevector(p0_raw, p0_raw, 2, 3);
    const u32x2 p1_lo = __builtin_shufflevector(p1_raw, p1_raw, 0, 1);
    const u32x2 p1_hi = __builtin_shufflevector(p1_raw, p1_raw, 2, 3);
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%7)\n\t"
                 "s_waitcnt vmcnt(%8)\n\t"
                 "v_mmac_f32_16x16x16_bf16 %0, %1, %3, %0\n\t"
                 "v_mmac_f32_16x16x16_bf16 %0, %1, %5, %0\n\t"
                 "v_mmac_f32_16x16x16_bf16 %0, %2, %4, %0\n\t"
                 "v_mmac_f32_16x16x16_bf16 %0, %2, %6, %0\n"
                 : "+v"(acc)
                 : "v"(a_lo), "v"(a_hi), "v"(p0_lo), "v"(p0_hi), "v"(p1_lo), "v"(p1_hi),
                   "n"(kLgkm), "n"(kVm)
                 : "memory");
    asm_pin();
  }

  // 一段的 p2 两条 MMAC（hi/lo 折叠进 Acc1）。
  template <int kVm>
  __device__ __forceinline__ void mmac2_p2_gate(u32x2 a_lo, u32x2 a_hi, u32x4 p2_raw,
                                                fp32x4 &acc)
  {
    const u32x2 p2_lo = __builtin_shufflevector(p2_raw, p2_raw, 0, 1);
    const u32x2 p2_hi = __builtin_shufflevector(p2_raw, p2_raw, 2, 3);
    asm_pin();
    asm volatile("s_waitcnt vmcnt(%5)\n\t"
                 "v_mmac_f32_16x16x16_bf16 %0, %1, %3, %0\n\t"
                 "v_mmac_f32_16x16x16_bf16 %0, %2, %4, %0\n"
                 : "+v"(acc)
                 : "v"(a_lo), "v"(a_hi), "v"(p2_lo), "v"(p2_hi), "n"(kVm)
                 : "memory");
    asm_pin();
  }

  // 跨波 Acc 的四条 b32 读（一次发完，门在合并处）。
  __device__ __forceinline__ void issue_acc4_b32(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                 int32_t (&r)[4])
  {
    asm_pin();
    asm volatile("ds_read_b32 %0, %4\n\t"
                 "ds_read_b32 %1, %5\n\t"
                 "ds_read_b32 %2, %6\n\t"
                 "ds_read_b32 %3, %7\n"
                 : "=&v"(r[0]), "=&v"(r[1]), "=&v"(r[2]), "=&v"(r[3])
                 : "v"(a0), "v"(a1), "v"(a2), "v"(a3)
                 : "memory");
    asm_pin();
  }

  // 等待四条 LDS 读取，然后按 wave 编号顺序累加各 wave 的和。
  // 累加和等待放在同一 asm 块内，保证累加读取的是就绪值。
  template <int kN>
  __device__ __forceinline__ void finish_acc4_sum(int32_t (&r)[4], float &out)
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%1)\n\t"
                 "v_add_f32 %0, %2, %3\n\t"
                 "v_add_f32 %0, %0, %4\n\t"
                 "v_add_f32 %0, %0, %5\n"
                 : "=&v"(out)
                 : "n"(kN), "v"(r[0]), "v"(r[1]), "v"(r[2]), "v"(r[3])
                 : "memory");
    asm_pin();
  }


  // ---------------------------------------------------------------------------
  // 主核生产体（main kernel 使用；T>1 走 M16/M32 的既有路径）
  // kShifted 为 0 对应 Normal 模式，为 1 对应 Shifted 模式。
  //   kCols    ：本 CTA 实际处理的 hidden 列数，64（满块）或 32（H32 片）
  // arena 由调用方在自己的共享分配里给出（16 B 对齐、至少 kM1H64ArenaBytes 字节）；
  // 生产体结束于各波自己 store 的 V(0)，跨 CTA 会合由调用方在返回后安排。
  // ---------------------------------------------------------------------------
  template <int kShifted, int kCols>
  __device__ __forceinline__ void m1_h64_produce_body(const MainParams &p, uint8_t *arena)
  {
    static_assert(kCols == kM1H64ColsFull || kCols == kM1H64ColsTail,
                  "the H64 body handles 64 columns or the 32-column tail piece");
    constexpr bool kShiftedMode = (kShifted != 0);
    constexpr int kDataLanes = kCols / kM1H64PerLane;  // 8 或 4
    constexpr int kQBlocks = kCols / 32;               // 2 或 1
    constexpr bool kFullBlock = (kCols == kM1H64ColsFull);

    const int s = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int g = lane >> 4;  // 投影分组 0..3
    const int m = lane & 15;  // 投影行
    const bool data_lane = lane < kDataLanes;
    const int hidden = p.hidden;
    const int h0 = kM1H64ColsFull * s;

    // ---- 描述符：基址按元素偏移并入（T=1，没有 m_block 偏移）------------------
    const BufRsrc x_rsrc = make_buffer_rsrc(p.x);
    const BufRsrc res_rsrc = make_buffer_rsrc(p.residual);
    const BufRsrc comb_rsrc = make_buffer_rsrc(p.comb_mix);
    const BufRsrc post_rsrc = make_buffer_rsrc(p.post_mix);
    // pre 只在 shifted 使用；normal 用 post_mix 占位，`if constexpr` 后不会发出。
    const BufRsrc pre_rsrc = make_buffer_rsrc(kShiftedMode ? p.prev_mix : p.post_mix);
    const BufRsrc fn_rsrc = make_buffer_rsrc(p.fn_packed);
    const BufRsrc nres_rsrc = make_buffer_rsrc(p.new_residual);
    const BufRsrc u_rsrc = make_buffer_rsrc(kShiftedMode ? p.u_out : nullptr);

    // ---- 地址：soffset 只放 wave 均匀项，voffset 只放 per-lane 项 --------------
    const unsigned wave_soff = 2u * static_cast<unsigned>(wave * hidden + h0);  // R 与 Z 共用
    const unsigned x_soff = 2u * static_cast<unsigned>(h0);
    const int data_voff = 16 * lane;
    // Fn 按实际 H32 片编号寻址：满块吃 2s、2s+1 两片，H32 片只吃 2s。
    const unsigned fn_soff_q0 =
        static_cast<unsigned>(2 * s) * static_cast<unsigned>(kPackedFnChunkBytes) +
        static_cast<unsigned>(wave) * static_cast<unsigned>(kPackedFnRouteBytes);
    const unsigned fn_soff_q1 = fn_soff_q0 + static_cast<unsigned>(kPackedFnChunkBytes);
    const int fn_voff = kPackedFnLaneBytes * lane;

    // ---- LDS 地址 ------------------------------------------------------------
    const unsigned arena_lds = static_cast<unsigned>(reinterpret_cast<uint64_t>(arena));
    const unsigned r_base = arena_lds + static_cast<unsigned>(kM1H64RBase);
    const unsigned z_base = arena_lds + static_cast<unsigned>(kM1H64ZBase);
    const unsigned r_lds_w =
        r_base + static_cast<unsigned>(kM1H64PlaneBytes) * static_cast<unsigned>(wave);
    const unsigned z_lds_w =
        z_base + static_cast<unsigned>(kM1H64PlaneBytes) * static_cast<unsigned>(wave);
    const unsigned acc_lds_w = arena_lds + static_cast<unsigned>(kM1H64AccBase) +
                               static_cast<unsigned>(kM1H64AccStride) * static_cast<unsigned>(wave);
    const unsigned x_lds = arena_lds + static_cast<unsigned>(kM1H64XBase);
    const unsigned c_lds = arena_lds + static_cast<unsigned>(kM1H64CBase);
    const unsigned post_lds = arena_lds + static_cast<unsigned>(kM1H64PostBase);
    const unsigned pre_lds = arena_lds + static_cast<unsigned>(kM1H64PreBase);
    const unsigned lane16 = static_cast<unsigned>(lane) * 16u;

    // ---- Fn 槽位：0 = F0（q0 三个 operand）、1 = F1（q1 三个 operand）--------
    u32x4 fn_raw[2][3];
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
      for (int j = 0; j < 3; ++j) fn_raw[q][j] = u32x4{0, 0, 0, 0};
    u32x4 zraw = u32x4{0, 0, 0, 0};
    u32x4 uraw = u32x4{0, 0, 0, 0};
    u32x4 own_raw = u32x4{0, 0, 0, 0};
    float own[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) own[i] = 0.0f;

    // ===== 入口：本波共享直写 → 本波 R → F0.p0/p1 → V(2) → DS R[w] → L(0) ========
    // 每波的共享直写（wave 均匀）：0 = X、1 = post、2 = comb、3 = pre（仅 shifted）。
    if (wave == 0 && data_lane) buf_load_lds_x4(x_rsrc, x_soff, data_voff, x_lds);
    if (wave == 1 && lane == 0) buf_load_lds_x4(post_rsrc, 0u, 0, post_lds);
    if (wave == 2 && lane < 4) buf_load_lds_x4(comb_rsrc, 0u, 16 * lane, c_lds);
    if constexpr (kShiftedMode)
    {
      if (wave == 3 && lane == 0) buf_load_lds_x4(pre_rsrc, 0u, 0, pre_lds);
    }
    if (data_lane) buf_load_lds_x4(res_rsrc, wave_soff, data_voff, r_lds_w);
    // 本波的 F0.p0/p1（完整掩码；V(2) 之前的两个更年轻请求）。
    buf_load_fn_half01(fn_raw[0][0], fn_raw[0][1], fn_rsrc, fn_soff_q0, fn_voff);

    // V(2) 交出本波 R 与共享直写，只留两条 Fn。
    {
      const unsigned entry_head = wait_vm_ready_bank<2>(r_lds_w);
      if (data_lane) issue_ds_b128_1(entry_head + static_cast<unsigned>(data_voff), own_raw);
    }

    // L(0) 与首批真实解包同一个 asm，输出交给 B0 之后的 FMA。
    if (data_lane) lgkm_gate_widen<0>(own_raw, own);

    // 四波共享输入发布。
    sync_only_pinned();

    // ===== B0 后：本波角色的固定展开 ===========================================
    // 每 waves 的角色（route 次序与等待）都是编译期常量：一次 wave 均匀选择进入固定展开。
    auto run_route = [&](auto route_tag) {
      constexpr int kW = decltype(route_tag)::value;
      // 远端 route 的读位置固定为 7/8/9（route 编号递增）；本地 route 不出现在这批里。
      constexpr int kPos1 = (kW == 1) ? 0 : (8 - (kW < 1 ? 1 : 0));
      constexpr int kPos2 = (kW == 2) ? 0 : (9 - (kW < 2 ? 1 : 0));
      constexpr int kPos3 = (kW == 3) ? 0 : 9;
      // 每一步的门 = 交出到该 route 的读为止的全部请求（9 - 读位置）；本地 route 无门。
      constexpr int kGate0 = (kW == 0) ? 3 : 2;
      constexpr int kGate1 = (kW == 1) ? -1 : 9 - kPos1;
      constexpr int kGate2 = (kW == 2) ? -1 : 9 - kPos2;
      constexpr int kGate3 = (kW == 3) ? -1 : 9 - kPos3;

      u32x4 r_raw[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) r_raw[r] = u32x4{0, 0, 0, 0};
      int32_t c_raw[4] = {0, 0, 0, 0};
      int32_t post_raw = 0;
      u32x4 x_raw = u32x4{0, 0, 0, 0};

      // ---- 首批九条 DS：post[w]、C[0..3,w]、X、三条远端 R --------------------
      if (data_lane)
      {
        ds_read_b32_asm(post_lds + 4u * static_cast<unsigned>(kW), post_raw);
        ds_read_b32_asm(c_lds + 4u * static_cast<unsigned>(kW), c_raw[0]);
        ds_read_b32_asm(c_lds + 16u + 4u * static_cast<unsigned>(kW), c_raw[1]);
        ds_read_b32_asm(c_lds + 32u + 4u * static_cast<unsigned>(kW), c_raw[2]);
        ds_read_b32_asm(c_lds + 48u + 4u * static_cast<unsigned>(kW), c_raw[3]);
        issue_ds_b128_1(x_lds + lane16, x_raw);
        if constexpr (kW != 0) issue_ds_b128_1(r_base + lane16, r_raw[0]);
        if constexpr (kW != 1)
          issue_ds_b128_1(r_base + static_cast<unsigned>(kM1H64PlaneBytes) + lane16, r_raw[1]);
        if constexpr (kW != 2)
          issue_ds_b128_1(r_base + static_cast<unsigned>(2 * kM1H64PlaneBytes) + lane16, r_raw[2]);
        if constexpr (kW != 3)
          issue_ds_b128_1(r_base + static_cast<unsigned>(3 * kM1H64PlaneBytes) + lane16, r_raw[3]);
      }

      float mix[8];
      float rv[8];
      float xfv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
      {
        mix[i] = 0.0f;
        rv[i] = 0.0f;
        xfv[i] = 0.0f;
      }

      // widen_for(K)：该 route 的门 + 拓宽到 rv（本地 route 直接沿用已拓宽的 own[]）。
      auto widen_for = [&](auto stage_tag) {
        constexpr int K = decltype(stage_tag)::value;
        constexpr int kGate =
            (K == 0) ? kGate0 : ((K == 1) ? kGate1 : ((K == 2) ? kGate2 : kGate3));
        if constexpr (K == kW)
        {
          if constexpr (K == 0) lgkm_gate_only<kGate0>();  // 共享输入仍需这一道门
#pragma unroll
          for (int i = 0; i < 8; ++i) rv[i] = own[i];
        }
        else
        {
          lgkm_gate_widen<kGate>(r_raw[K], rv);
        }
      };

      // a0 = post[w]*X + C[0,w]*R0
      widen_for(std::integral_constant<int, 0>{});
      widen_bf16x8(x_raw, xfv);
      {
        const float pv = __uint_as_float(post_raw);
        const float c0 = __uint_as_float(c_raw[0]);
#pragma unroll
        for (int i = 0; i < 8; ++i) mix[i] = __builtin_fmaf(pv, xfv[i], c0 * rv[i]);
      }
      // a1 = C[1,w]*R1 + a0
      widen_for(std::integral_constant<int, 1>{});
      {
        const float c1 = __uint_as_float(c_raw[1]);
#pragma unroll
        for (int i = 0; i < 8; ++i) mix[i] = __builtin_fmaf(c1, rv[i], mix[i]);
      }
      // a2 = C[2,w]*R2 + a1
      widen_for(std::integral_constant<int, 2>{});
      {
        const float c2 = __uint_as_float(c_raw[2]);
#pragma unroll
        for (int i = 0; i < 8; ++i) mix[i] = __builtin_fmaf(c2, rv[i], mix[i]);
      }
      // a3 = C[3,w]*R3 + a2 → BF16 RNE；剩余 Fn 按元素对穿插。
      widen_for(std::integral_constant<int, 3>{});
      const float c3 = __uint_as_float(c_raw[3]);
      Bf16x8Bits zb;
#pragma unroll
      for (int i = 0; i < 8; ++i) zb.s[i] = 0;
      auto finish_pair = [&](int base_i) {
        convert_bf16_rne<2, f32_to_bf16_rne_fast>(
            [&](int k) {
              const int i = base_i + k;
              const float v = __builtin_fmaf(c3, rv[i], mix[i]);
              return v;
            },
            [&](int k, uint16_t bits) {
              zb.s[base_i + k] = bits;
            });
      };
      // 已完成的 Z 元素 → 紧随其后的 Fn 发射；H32 片没有第二个 Fn 块（F1）。
      finish_pair(0);
      buf_load_fn_p2(fn_raw[0][2], fn_rsrc, fn_soff_q0, fn_voff);  // F0.p2
      finish_pair(2);
      if constexpr (kQBlocks > 1)
        buf_load_fn_half01(fn_raw[1][0], fn_raw[1][1], fn_rsrc, fn_soff_q1,
                           fn_voff);  // F1.p0/p1
      finish_pair(4);
      if constexpr (kQBlocks > 1)
        buf_load_fn_p2(fn_raw[1][2], fn_rsrc, fn_soff_q1, fn_voff);  // F1.p2
      finish_pair(6);
      zraw = __builtin_bit_cast(u32x4, zb.v);
      // 组好 Z 的 x4，进入 DS 写 Z（数据 lane）。
      if (data_lane) ds_write_b128_asm(z_lds_w + lane16, zraw);
    };

    if (wave == 0)
      run_route(std::integral_constant<int, 0>{});
    else if (wave == 1)
      run_route(std::integral_constant<int, 1>{});
    else if (wave == 2)
      run_route(std::integral_constant<int, 2>{});
    else
      run_route(std::integral_constant<int, 3>{});

    // ===== Z 的 LDS 发布位点：地址与 accumulator 初始化 → L(0) → A 读 ==========
    const unsigned za_base = z_lds_w + static_cast<unsigned>(8 * g);
    auto za_addr = [&](int q, int a) {
      return za_base + static_cast<unsigned>(64 * q + 32 * a);
    };
    fp32x4 acc0 = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
    fp32x4 acc1 = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};

    lgkm_gate_only<0>();

    // 平方和累加器：满块与 H32 片都在两条 ACC 写之后累加（与混合/归约同序）。
    float sq = 0.0f;
    u32x2 a_raw[4];
    if constexpr (kQBlocks > 1)
      issue_a4_b64(za_addr(0, 0), za_addr(0, 1), za_addr(1, 0), za_addr(1, 1), a_raw[0], a_raw[1],
                   a_raw[2], a_raw[3]);
    else
      issue_a2_b64(za_addr(0, 0), za_addr(0, 1), a_raw[0], a_raw[1]);

    // ===== 投影：q0 → q1，12 条 MMAC（H32 片只有 q0 的 6 条）===================
    if constexpr (kQBlocks > 1)
    {
      mmac4_gate<2, 4>(a_raw[0], a_raw[1], fn_raw[0][0], fn_raw[0][1], acc0);
      mmac2_p2_gate<3>(a_raw[0], a_raw[1], fn_raw[0][2], acc1);
      mmac4_gate<0, 1>(a_raw[2], a_raw[3], fn_raw[1][0], fn_raw[1][1], acc0);
      mmac2_p2_gate<0>(a_raw[2], a_raw[3], fn_raw[1][2], acc1);
    }
    else
    {
      // H32 片：先交出仅有的两条 A 读（L(0)），保留 F0.p2（V(1)）；最后交出 F0.p2（V(0)）。
      mmac4_gate<0, 1>(a_raw[0], a_raw[1], fn_raw[0][0], fn_raw[0][1], acc0);
      mmac2_p2_gate<0>(a_raw[0], a_raw[1], fn_raw[0][2], acc1);
    }

    // Acc1 的 hi/lo 折叠：[c0 + c2, c1 + c3, 0, 0]，两项对应 16+g、20+g。
    {
      F32x4Parts t;
      t.v = acc1;
      acc1 = fp32x4{t.f[0] + t.f[2], t.f[1] + t.f[3], 0.0f, 0.0f};
    }

    // ===== ACC 发布：两条 b128（lane 0/16/32/48）→ 平方和 DPP → b32 ============
    if (m == 0)
    {
      ds_write_b128_asm(acc_lds_w + 32u * static_cast<unsigned>(g),
                        __builtin_bit_cast(u32x4, acc0));
      ds_write_b128_asm(acc_lds_w + 32u * static_cast<unsigned>(g) + 16u,
                        __builtin_bit_cast(u32x4, acc1));
    }
    // 平方和：基于 RNE 后的 BF16 Z（八项全部落在两条 ACC 写之后）。
    if (data_lane)
    {
      const bf16x8 zv = __builtin_bit_cast(bf16x8, zraw);
#pragma unroll
      for (int i = 0; i < 8; ++i)
      {
        const float zr = bf16_bits_to_f32(zv[i]);
        sq = __builtin_fmaf(zr, zr, sq);
      }
    }
    sq = dpp_row_add<1>(sq);
    sq = dpp_row_add<2>(sq);
    if constexpr (kFullBlock)
    {
      sq = dpp_row_add<4>(sq);
    }
    if (lane == kDataLanes - 1)
      ds_write_b32_asm(acc_lds_w + static_cast<unsigned>(kM1H64AccSqOff), sq);

    // 四波的 Z 与 ACC 对跨波消费者发布。
    drain_lgkm_pinned();
    sync_only_pinned();

    // ===== 跨波收尾：LGKM 与 VM 两个域的独立工作覆盖收尾延迟 ===================
    float *const partial = p.partial + static_cast<int64_t>(s) * kSlotsPerToken;
    if (wave == 0)
    {
      // 四条 b32：lane o<24 读 Acc[w]+32*(o&3)+4*(o>>2)，lane 24 读 +152 的平方和。
      int32_t acc_r[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) acc_r[r] = 0;
      const unsigned rd_off = (lane == 24) ? static_cast<unsigned>(kM1H64AccSqOff)
                                           : (32u * static_cast<unsigned>(lane & 3) +
                                              4u * static_cast<unsigned>(lane >> 2));
      if (lane < 25)
      {
        const unsigned acc_base = arena_lds + static_cast<unsigned>(kM1H64AccBase);
        issue_acc4_b32(acc_base + rd_off,
                       acc_base + static_cast<unsigned>(kM1H64AccStride) + rd_off,
                       acc_base + static_cast<unsigned>(2 * kM1H64AccStride) + rd_off,
                       acc_base + static_cast<unsigned>(3 * kM1H64AccStride) + rd_off, acc_r);
      }
      // 自己的 Z 全局 x4（wave 级发射计数：normal 5 条 / shifted 7 条之一）。
      if (data_lane) buf_store_x4(zraw, nres_rsrc, wave_soff, data_voff);
      float proj = 0.0f;
      if (lane < 25) finish_acc4_sum<0>(acc_r, proj);
      // normal：lane 0..31 全写（25..31 为 0）；shifted：lane 25 让给 wave 1 的 sqU。
      const bool part_store = (lane < 32) && !(kShiftedMode && lane == 25);
      if (part_store) gst_partial1(partial + lane, proj);
    }
    else if (wave == 1)
    {
      if constexpr (kShiftedMode)
      {
        // pre b128 → Z0..Z3 b128（均由数据 lane 发），随后发自己的 Z 全局 x4。
        u32x4 pre_raw = u32x4{0, 0, 0, 0};
        u32x4 z_raw[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) z_raw[r] = u32x4{0, 0, 0, 0};
        if (data_lane)
        {
          issue_ds_b128_1(pre_lds, pre_raw);
#pragma unroll
          for (int r = 0; r < 4; ++r)
            issue_ds_b128_1(
                z_base + static_cast<unsigned>(kM1H64PlaneBytes) * static_cast<unsigned>(r) + lane16,
                z_raw[r]);
          buf_store_x4(zraw, nres_rsrc, wave_soff, data_voff);
        }
        // U 从 FP32 的 0 累加：pre/Z0 由 L(3) 交出，后三路 Z 依次 L(2)/L(1)/L(0)。
        if (data_lane)
        {
          float pre4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          float zf[8];
          float uacc[8];
#pragma unroll
          for (int i = 0; i < 8; ++i)
          {
            zf[i] = 0.0f;
            uacc[i] = 0.0f;
          }
          lgkm_gate_pre4<3>(pre_raw, pre4);
          lgkm_gate_widen<3>(z_raw[0], zf);
#pragma unroll
          for (int i = 0; i < 8; ++i) uacc[i] = __builtin_fmaf(pre4[0], zf[i], 0.0f);
          lgkm_gate_widen<2>(z_raw[1], zf);
#pragma unroll
          for (int i = 0; i < 8; ++i) uacc[i] = __builtin_fmaf(pre4[1], zf[i], uacc[i]);
          lgkm_gate_widen<1>(z_raw[2], zf);
#pragma unroll
          for (int i = 0; i < 8; ++i) uacc[i] = __builtin_fmaf(pre4[2], zf[i], uacc[i]);
          lgkm_gate_widen<0>(z_raw[3], zf);
#pragma unroll
          for (int i = 0; i < 8; ++i) uacc[i] = __builtin_fmaf(pre4[3], zf[i], uacc[i]);
          // 未归一化 U 的 BF16 RNE 与平方和（RNE 之后）。
          Bf16x8Bits ub;
          float su = 0.0f;
          convert_bf16_rne<8, f32_to_bf16_rne_fast>(
              [&](int i) {
                return uacc[i];
              },
              [&](int i, uint16_t bits) {
                ub.s[i] = bits;
                const float ur = bf16_bits_to_f32(bits);
                su = __builtin_fmaf(ur, ur, su);
              });
          uraw = __builtin_bit_cast(u32x4, ub.v);
          if (data_lane) buf_store_x4(uraw, u_rsrc, x_soff, data_voff);
          su = dpp_row_add<1>(su);
          su = dpp_row_add<2>(su);
          if constexpr (kFullBlock)
          {
            su = dpp_row_add<4>(su);
          }
          if (lane == kDataLanes - 1) gst_partial1(partial + kSqUSlot, su);
        }
      }
      else
      {
        if (data_lane) buf_store_x4(zraw, nres_rsrc, wave_soff, data_voff);
      }
    }
    else
    {
      if (data_lane) buf_store_x4(zraw, nres_rsrc, wave_soff, data_voff);
    }

    wait_vmcnt_only<0>();
  }
  // ---------------------------------------------------------------------------
  // 独立的 main kernel：T=1、grid=(S,1,1)、每 CTA 64 列 hidden（最后一块可能只有 32 列）。
  // 收尾仍由既有的 reduce kernel 完成（与 T>1 共用同一套 epilogue 与实例选择）。
  // ---------------------------------------------------------------------------
  template <int kShifted, bool kHasTail>
  static __global__ void __launch_bounds__(kNumThreads)
      mega_mhc_main_m1_h64_kernel(const MainParams p)
  {
    // arena 必须是第一个共享分配：手排 DS 地址由它的基址派生。
    __shared__ __align__(16) uint8_t arena[kM1H64ArenaBytes];
    if constexpr (kHasTail)
    {
      const int h_live = p.hidden - kM1H64ColsFull * static_cast<int>(blockIdx.x);
      if (h_live <= kM1H64ColsTail)
        m1_h64_produce_body<kShifted, kM1H64ColsTail>(p, arena);
      else
        m1_h64_produce_body<kShifted, kM1H64ColsFull>(p, arena);
    }
    else
    {
      m1_h64_produce_body<kShifted, kM1H64ColsFull>(p, arena);
    }
  }
}  // namespace deepgemm::mega_mhc