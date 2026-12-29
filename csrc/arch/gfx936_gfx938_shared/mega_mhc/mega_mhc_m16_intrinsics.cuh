// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// mega_mhc M16/H128 main 的 LDS 布局、访存与 ACC 归约封装。
#pragma once

#include "mega_mhc_common.cuh"
#include "mega_mhc_intrinsics.cuh"

namespace deepgemm::mega_mhc
{
  // ---------------------------------------------------------------------------
  // M16/H128 的 LDS 布局、RX 直写与 ACC 归约
  //
  // arena 相对字节范围（左闭右开）
  //   [5120w, 5120w+5120)  wave w：residual 平面 r=0..3（各 1024 B）+ x 平面（1024 B）
  //   [20480, 24576)       入口为每 wave 1 KiB 的 mix scratch，收尾为 ACC tile1
  // 每个 1024 B 平面 = 4 token × 256 B；每 token 256 B = 128 hidden × 2 B。
  // 入口时 residual 平面是原始 R，post-mix 之后原位变成 Z（行号与 route 平面不变）；
  // x 平面在四段 MMA 之后由 ACC tile0 接管，mix scratch 由 ACC tile1 接管。
  // ---------------------------------------------------------------------------
  constexpr int kM16ArenaBytes = 24576;
  constexpr int kM16WaveBytes = 5120;
  constexpr int kM16StreamBytes = 1024;
  constexpr int kM16TokenBytes = 256;
  constexpr int kM16MixBase = 20480;
  constexpr int kM16MixWaveBytes = 1024;
  constexpr int kM16AccOffset = 4096; // x 平面在 wave 块内的偏移 = 4 × 1024

  // Shifted 满块 grouped 的紧凑布局：X 不再落 LDS（直接进寄存器 rX）；
  // wave 只需 4 个 1024 B 的 R/Z 平面，收尾 ACC 复用这 16 KiB：
  //   [0, 4096)     acc tile0（4 wave × 1024 B）
  //   [4096, 8192)  acc tile1（4 wave × 1024 B）
  //   [16384, 17920) 共享 comb(1024) + post(256) + pre(256)
  constexpr int kM16CompactWaveBytes = 4096;
  constexpr int kM16CompactMixBase = 16384;
  constexpr int kM16CompactArenaBytes = 17920;
  constexpr int kM16CompactAccStride = 1024;
  constexpr int kM16CompactAcc1Base = 4096;

  // 一条 16 B 的 global→LDS 直写：m0 = 目的切片基址（wave 均匀），落点 = m0 + lane*16 B。
  // 64 lane × 16 B = 1024 B，恰好一个平面；直写数据的可读性由 VM 计数器门控。
  __device__ __forceinline__ void buf_load_lds_x4(const BufRsrc &rsrc, unsigned soff, int voff,
                                                  unsigned lds_dst)
  {
    asm_pin();
    asm volatile("s_mov_b32 m0, %1\n\t"
                 "buffer_load_dwordx4 %0, %2, %3, offen offset:0, lds\n" ::"v"(voff),
                 "s"(__builtin_amdgcn_readfirstlane(lds_dst)), "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  // ---------------------------------------------------------------------------
  // 入口分段：首批七条 b128 系数/RX 读 + 两段式消费
  //
  // 请求序固定 X、R0、comb0、post、comb1、comb2、comb3；`lgkmcnt(3)` 交出前四条
  // （首段 FMA 的操作数），三条 comb 允许在飞。后段再发 R1、R2、R3（shifted 加 pre），
  // 其 `lgkmcnt(0)` 同时覆盖此前那三条 comb。
  // ---------------------------------------------------------------------------
  __device__ __forceinline__ void issue_ds_b128_7(unsigned a0, unsigned a1, unsigned a2,
                                                  unsigned a3, unsigned a4, unsigned a5,
                                                  unsigned a6, u32x4 &o0, u32x4 &o1, u32x4 &o2,
                                                  u32x4 &o3, u32x4 &o4, u32x4 &o5, u32x4 &o6)
  {
    asm_pin();
    asm volatile("ds_read_b128 %0, %7\n\t"
                 "ds_read_b128 %1, %8\n\t"
                 "ds_read_b128 %2, %9\n\t"
                 "ds_read_b128 %3, %10\n\t"
                 "ds_read_b128 %4, %11\n\t"
                 "ds_read_b128 %5, %12\n\t"
                 "ds_read_b128 %6, %13\n"
                 : "=&v"(o0), "=&v"(o1), "=&v"(o2), "=&v"(o3), "=&v"(o4), "=&v"(o5), "=&v"(o6)
                 : "v"(a0), "v"(a1), "v"(a2), "v"(a3), "v"(a4), "v"(a5), "v"(a6)
                 : "memory");
    asm_pin();
  }

  // 连续发射 comb 和 post 读取。
  // 调用方用 lgkmcnt(3) 等待这两条读取，后续三条 comb 读取可以仍在途。
  __device__ __forceinline__ void issue_ds_b128_2(unsigned a0, unsigned a1, u32x4 &o0, u32x4 &o1)
  {
    asm_pin();
    asm volatile("ds_read_b128 %0, %2\n\t"
                 "ds_read_b128 %1, %3\n"
                 : "=&v"(o0), "=&v"(o1)
                 : "v"(a0), "v"(a1)
                 : "memory");
    asm_pin();
  }

  // 入口专用：vmcnt(1) 门与首批五条 b128 读合成一个块，门后零条指令即发读。
  // 地址由调用方在 R1 直写返回窗口内备好；VM1 交出私有的 X/R0，只留本 wave 的 R1。
  __device__ __forceinline__ void wait_vm1_five_b128(unsigned a_x, unsigned a_r0, unsigned a1,
                                                     unsigned a2, unsigned a3, u32x4 &o0,
                                                     u32x4 &o1, u32x4 &o2, u32x4 &o3,
                                                     u32x4 &o4)
  {
    asm_pin();
    asm volatile("s_waitcnt vmcnt(1)\n\t"
                 "ds_read_b128 %0, %5\n\t"
                 "ds_read_b128 %1, %6\n\t"
                 "ds_read_b128 %2, %7\n\t"
                 "ds_read_b128 %3, %8\n\t"
                 "ds_read_b128 %4, %9\n"
                 : "=&v"(o0), "=&v"(o1), "=&v"(o2), "=&v"(o3), "=&v"(o4)
                 : "v"(a_x), "v"(a_r0), "v"(a1), "v"(a2), "v"(a3)
                 : "memory");
    asm_pin();
  }

  // 紧凑布局入口：X 已经通过 buffer_load_dwordx4 直接落在寄存器 xraw，
  // 这里用同一个 vmcnt(1) 门把 X 物化并发出余下四条 b128 读（R0、C1..C3）。
  // 相比 wait_vm1_five_b128 少一条 X 的 ds_read_b128，并释放 X 的 1024 B LDS。
  __device__ __forceinline__ void wait_vm1_four_b128_x(
      u32x4 xraw, unsigned a_r0, unsigned a1, unsigned a2, unsigned a3,
      u32x2 &xlo, u32x2 &xhi, u32x4 &o0, u32x4 &o1, u32x4 &o2, u32x4 &o3)
  {
    const u32x2 xraw_lo = __builtin_shufflevector(xraw, xraw, 0, 1);
    const u32x2 xraw_hi = __builtin_shufflevector(xraw, xraw, 2, 3);
    asm_pin();
    asm volatile("s_waitcnt vmcnt(1)\n\t"
                 "v_mov_b64 %0, %6\n\t"
                 "v_mov_b64 %1, %7\n\t"
                 "ds_read_b128 %2, %8\n\t"
                 "ds_read_b128 %3, %9\n\t"
                 "ds_read_b128 %4, %10\n\t"
                 "ds_read_b128 %5, %11\n"
                 : "=&v"(xlo), "=&v"(xhi), "=&v"(o0), "=&v"(o1), "=&v"(o2), "=&v"(o3)
                 : "v"(xraw_lo), "v"(xraw_hi), "v"(a_r0), "v"(a1), "v"(a2), "v"(a3)
                 : "memory");
    asm_pin();
  }

  // q0 的 p0/p1 直接消费：两个等待门与四条 MMAC 在同一 asm 里，不生成 relay 的 v_mov_b64。
  // K_LGKM/K_VM 沿用 q0 原来的 lgkmcnt(2) 与 vmcnt(7)。
  template <int K_LGKM, int K_VM>
  __device__ __forceinline__ void mmac_q0_p01_direct(u32x2 a_lo, u32x2 a_hi, u32x4 p0_raw,
                                                     u32x4 p1_raw, fp32x4 &acc)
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
                   "n"(K_LGKM), "n"(K_VM)
                 : "memory");
    asm_pin();
  }

  // 单条 b128 的受控发射（分段消费用）：只发不等，等待由调用方的 LGKM 门收口。
  __device__ __forceinline__ void issue_ds_b128_1(unsigned a0, u32x4 &o0)
  {
    asm_pin();
    asm volatile("ds_read_b128 %0, %1\n" : "=&v"(o0) : "v"(a0) : "memory");
    asm_pin();
  }

  // 分段消费的早交接：一次 lgkmcnt(0) 交出 DS R1 与仍在飞的三路 comb 余项。
  __device__ __forceinline__ void ready_lgkm4_m16(u32x4 a, u32x4 b, u32x4 c, u32x4 d,
                                                  u32x2 &o0, u32x2 &o1, u32x2 &o2, u32x2 &o3,
                                                  u32x2 &o4, u32x2 &o5, u32x2 &o6, u32x2 &o7)
  {
    const u32x2 a0 = __builtin_shufflevector(a, a, 0, 1);
    const u32x2 a1 = __builtin_shufflevector(a, a, 2, 3);
    const u32x2 b0 = __builtin_shufflevector(b, b, 0, 1);
    const u32x2 b1 = __builtin_shufflevector(b, b, 2, 3);
    const u32x2 c0 = __builtin_shufflevector(c, c, 0, 1);
    const u32x2 c1 = __builtin_shufflevector(c, c, 2, 3);
    const u32x2 d0 = __builtin_shufflevector(d, d, 0, 1);
    const u32x2 d1 = __builtin_shufflevector(d, d, 2, 3);
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(0)\n\t"
                 "v_mov_b64 %0, %8\n\t"
                 "v_mov_b64 %1, %9\n\t"
                 "v_mov_b64 %2, %10\n\t"
                 "v_mov_b64 %3, %11\n\t"
                 "v_mov_b64 %4, %12\n\t"
                 "v_mov_b64 %5, %13\n\t"
                 "v_mov_b64 %6, %14\n\t"
                 "v_mov_b64 %7, %15\n"
                 : "=&v"(o0), "=&v"(o1), "=&v"(o2), "=&v"(o3), "=&v"(o4), "=&v"(o5), "=&v"(o6),
                   "=&v"(o7)
                 : "v"(a0), "v"(a1), "v"(b0), "v"(b1), "v"(c0), "v"(c1), "v"(d0), "v"(d1)
                 : "memory");
    asm_pin();
  }

  // 单个 b128 的 LGKM relay：只交出该读的两个 64-bit 半片（分段消费的 R2/R3 各只有一个真实读）。
  __device__ __forceinline__ void ready_lgkm_b128_m16(u32x4 raw, u32x2 &lo, u32x2 &hi)
  {
    const u32x2 raw_lo = __builtin_shufflevector(raw, raw, 0, 1);
    const u32x2 raw_hi = __builtin_shufflevector(raw, raw, 2, 3);
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(0)\n\t"
                 "v_mov_b64 %0, %2\n\t"
                 "v_mov_b64 %1, %3\n"
                 : "=&v"(lo), "=&v"(hi)
                 : "v"(raw_lo), "v"(raw_hi)
                 : "memory");
    asm_pin();
  }

  // a1 = C1 * R1 + a0，按 hidden 相邻对打包；一条 route 四条 packed FMA。
  __device__ __forceinline__ void mix_r1_route_m16(const f32x2 &c1p, const f32x2 &r0,
                                                   const f32x2 &r1, const f32x2 &r2,
                                                   const f32x2 &r3, const f32x2 &a0,
                                                   const f32x2 &a1, const f32x2 &a2,
                                                   const f32x2 &a3, f32x2 &o0, f32x2 &o1,
                                                   f32x2 &o2, f32x2 &o3)
  {
    asm_pin();
    asm volatile("v_pk_fma_f32 %0, %4, %5, %9\n\t"
                 "v_pk_fma_f32 %1, %4, %6, %10\n\t"
                 "v_pk_fma_f32 %2, %4, %7, %11\n\t"
                 "v_pk_fma_f32 %3, %4, %8, %12\n"
                 : "=&v"(o0), "=&v"(o1), "=&v"(o2), "=&v"(o3)
                 : "v"(c1p), "v"(r0), "v"(r1), "v"(r2), "v"(r3), "v"(a0), "v"(a1), "v"(a2),
                   "v"(a3));
    asm_pin();
  }

  // 后段四条 b128：R1、R2、R3（shifted 再加 pre），一条 asm 块内连发。
  __device__ __forceinline__ void issue_ds_b128_4(unsigned a0, unsigned a1, unsigned a2,
                                                  unsigned a3, u32x4 &o0, u32x4 &o1, u32x4 &o2,
                                                  u32x4 &o3)
  {
    asm_pin();
    asm volatile("ds_read_b128 %0, %4\n\t"
                 "ds_read_b128 %1, %5\n\t"
                 "ds_read_b128 %2, %6\n\t"
                 "ds_read_b128 %3, %7\n"
                 : "=&v"(o0), "=&v"(o1), "=&v"(o2), "=&v"(o3)
                 : "v"(a0), "v"(a1), "v"(a2), "v"(a3)
                 : "memory");
    asm_pin();
  }

  // `lgkmcnt(kN)` 交出最老的四条（前四个 u32x4），每条以两个 u32x2 输出，调用方拼回。
  template <int kN>
  __device__ __forceinline__ void ready_lgkm_four_of_seven(u32x4 i0, u32x4 i1, u32x4 i2,
                                                           u32x4 i3, u32x2 &o0a, u32x2 &o0b,
                                                           u32x2 &o1a, u32x2 &o1b, u32x2 &o2a,
                                                           u32x2 &o2b, u32x2 &o3a, u32x2 &o3b)
  {
    const u32x2 a0 = __builtin_shufflevector(i0, i0, 0, 1);
    const u32x2 a1 = __builtin_shufflevector(i0, i0, 2, 3);
    const u32x2 b0 = __builtin_shufflevector(i1, i1, 0, 1);
    const u32x2 b1 = __builtin_shufflevector(i1, i1, 2, 3);
    const u32x2 c0 = __builtin_shufflevector(i2, i2, 0, 1);
    const u32x2 c1 = __builtin_shufflevector(i2, i2, 2, 3);
    const u32x2 d0 = __builtin_shufflevector(i3, i3, 0, 1);
    const u32x2 d1 = __builtin_shufflevector(i3, i3, 2, 3);
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%8)\n\t"
                 "v_mov_b64 %0, %9\n\t"
                 "v_mov_b64 %1, %10\n\t"
                 "v_mov_b64 %2, %11\n\t"
                 "v_mov_b64 %3, %12\n\t"
                 "v_mov_b64 %4, %13\n\t"
                 "v_mov_b64 %5, %14\n\t"
                 "v_mov_b64 %6, %15\n\t"
                 "v_mov_b64 %7, %16\n"
                 : "=&v"(o0a), "=&v"(o0b), "=&v"(o1a), "=&v"(o1b), "=&v"(o2a), "=&v"(o2b),
                   "=&v"(o3a), "=&v"(o3b)
                 : "n"(kN), "v"(a0), "v"(a1), "v"(b0), "v"(b1), "v"(c0), "v"(c1), "v"(d0),
                   "v"(d1)
                 : "memory");
    asm_pin();
  }

  // 后段的 `lgkmcnt(0)`：交出 R1、R2、R3（shifted 再加 pre）四条 b128 读的 raw 值，
  // 同时把此前在飞的三条 comb 以 "+v" 标记为“在此就绪”（读写同值，不复制）。
  template <int kN>
  __device__ __forceinline__ void ready_lgkm0_late_rx(u32x4 r1, u32x4 r2, u32x4 r3, u32x4 rpre,
                                                      u32x4 &c1, u32x4 &c2, u32x4 &c3, u32x2 &o1a,
                                                      u32x2 &o1b, u32x2 &o2a, u32x2 &o2b,
                                                      u32x2 &o3a, u32x2 &o3b, u32x2 &opa,
                                                      u32x2 &opb)
  {
    const u32x2 a0 = __builtin_shufflevector(r1, r1, 0, 1);
    const u32x2 a1 = __builtin_shufflevector(r1, r1, 2, 3);
    const u32x2 b0 = __builtin_shufflevector(r2, r2, 0, 1);
    const u32x2 b1 = __builtin_shufflevector(r2, r2, 2, 3);
    const u32x2 c0 = __builtin_shufflevector(r3, r3, 0, 1);
    const u32x2 c1h = __builtin_shufflevector(r3, r3, 2, 3);
    const u32x2 d0 = __builtin_shufflevector(rpre, rpre, 0, 1);
    const u32x2 d1 = __builtin_shufflevector(rpre, rpre, 2, 3);
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%11)\n\t"
                 "v_mov_b64 %0, %12\n\t"
                 "v_mov_b64 %1, %13\n\t"
                 "v_mov_b64 %2, %14\n\t"
                 "v_mov_b64 %3, %15\n\t"
                 "v_mov_b64 %4, %16\n\t"
                 "v_mov_b64 %5, %17\n\t"
                 "v_mov_b64 %6, %18\n\t"
                 "v_mov_b64 %7, %19\n"
                 : "=&v"(o1a), "=&v"(o1b), "=&v"(o2a), "=&v"(o2b), "=&v"(o3a), "=&v"(o3b),
                   "=&v"(opa), "=&v"(opb), "+v"(c1), "+v"(c2), "+v"(c3)
                 : "n"(kN), "v"(a0), "v"(a1), "v"(b0), "v"(b1), "v"(c0), "v"(c1h), "v"(d0),
                   "v"(d1)
                 : "memory");
    asm_pin();
  }

  // 16-lane 平方和归约的一级：ds_bpermute 的结果在同一个 asm 块内以 lgkmcnt(0) 交出。
  template <int kMask>
  __device__ __forceinline__ float shfl_xor_lgkm0(float v)
  {
    const unsigned addr =
        (static_cast<unsigned>(threadIdx.x & 63) ^ static_cast<unsigned>(kMask)) * 4u;
    uint32_t r;
    asm_pin();
    asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                 "s_waitcnt lgkmcnt(0)\n"
                 : "=&v"(r)
                 : "v"(addr), "v"(__builtin_bit_cast(uint32_t, v))
                 : "memory");
    asm_pin();
    return __uint_as_float(r);
  }

  // ---- DPP 平方和归约 ----
  // 四路置换在每组四个 lane 内交换数据。
  // NOP 保证 DPP 读取及后续使用之间满足硬件间隔。
  // 在 asm_pin 限定的调度边界内保留整段指令。
  __device__ __forceinline__ float dpp_xor1_raw(float v)
  {
    float r;
    asm_pin();
    asm volatile("s_nop 1\n\t"
                 "v_mov_b32_dpp %0, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                 "s_nop 1\n"
                 : "=&v"(r)
                 : "v"(v));
    asm_pin();
    return r;
  }

  __device__ __forceinline__ float dpp_sum_xor1(float a)
  {
    float r;
    asm_pin();
    asm volatile("s_nop 1\n\t"
                 "v_mov_b32_dpp %0, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                 "s_nop 1\n\t"
                 "v_add_f32 %0, %1, %0\n"
                 : "=&v"(r)
                 : "v"(a));
    asm_pin();
    return r;
  }

  __device__ __forceinline__ float dpp_sum_xor2(float a)
  {
    float r;
    asm_pin();
    asm volatile("s_nop 1\n\t"
                 "v_mov_b32_dpp %0, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
                 "s_nop 1\n\t"
                 "v_add_f32 %0, %1, %0\n"
                 : "=&v"(r)
                 : "v"(a));
    asm_pin();
    return r;
  }

  // DPP 行移位沿用同样的间隔。AICC 要求 bound_ctrl 写在掩码之后。
  // 移入的行外元素按零处理。
  template <int kShift>
  __device__ __forceinline__ float dpp_row_add(float v)
  {
    static_assert(kShift == 1 || kShift == 2 || kShift == 4 || kShift == 8);
    float r;
    asm_pin();
    asm volatile("s_nop 1\n\t"
                 "v_add_f32 %0, %1, %1 row_shr:%2 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
                 "s_nop 1\n"
                 : "=&v"(r)
                 : "v"(v), "n"(kShift)
                 : "memory");
    asm_pin();
    return r;
  }

  // 平方和的 shifted 写回：每 token 由局部 lane 0（R）与 lane 4（U）各写一条 dword。
  // EXEC 只在这一条 store 的范围内收窄到给定位型，前后立即恢复。
  __device__ __forceinline__ void gst_sq_dword_masked(float *addr, float v, uint64_t mask)
  {
    uint64_t save;
    asm_pin();
    asm volatile("s_and_saveexec_b64 %0, %1\n\t"
                 "global_store_dword %2, %3, off\n\t"
                 "s_mov_b64 exec, %0\n"
                 : "=&s"(save)
                 : "s"(mask), "v"(addr), "v"(v)
                 : "memory");
    asm_pin();
  }

  // shifted 的一级：先发 SQ.R 再发 SQ.U，两条之后 lgkmcnt(1) 交出 R、lgkmcnt(0) 交出 U。
  template <int kMask>
  __device__ __forceinline__ void shfl_xor2_lgkm(float vr, float vu, float &out_r, float &out_u)
  {
    const unsigned addr =
        (static_cast<unsigned>(threadIdx.x & 63) ^ static_cast<unsigned>(kMask)) * 4u;
    uint32_t r;
    uint32_t u;
    asm_pin();
    asm volatile("ds_bpermute_b32 %0, %2, %4\n\t"
                 "ds_bpermute_b32 %1, %3, %5\n\t"
                 "s_waitcnt lgkmcnt(1)\n"
                 : "=&v"(r), "=&v"(u)
                 : "v"(addr), "v"(addr), "v"(__builtin_bit_cast(uint32_t, vr)),
                   "v"(__builtin_bit_cast(uint32_t, vu))
                 : "memory");
    out_r = __uint_as_float(r);
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(u) : : "memory");
    asm_pin();
    out_u = __uint_as_float(u);
  }

  // ACC 收尾读：八条 b32（4 source wave × 2 tile）。LGKM4 交出 tile0 的四条，
  // 按规定顺序相加后再 LGKM0 交出 tile1；求和顺序固定为 ((w0+w1)+w2)+w3。
  template <int kN>
  __device__ __forceinline__ void read_acc8_reduce(unsigned a0, unsigned a1, unsigned a2,
                                                   unsigned a3, unsigned b0, unsigned b1,
                                                   unsigned b2, unsigned b3, float &proj0,
                                                   float &proj1)
  {
    uint32_t r[8];
    asm_pin();
    asm volatile("ds_read_b32 %0, %8\n\t"
                 "ds_read_b32 %1, %9\n\t"
                 "ds_read_b32 %2, %10\n\t"
                 "ds_read_b32 %3, %11\n\t"
                 "ds_read_b32 %4, %12\n\t"
                 "ds_read_b32 %5, %13\n\t"
                 "ds_read_b32 %6, %14\n\t"
                 "ds_read_b32 %7, %15\n"
                 : "=&v"(r[0]), "=&v"(r[1]), "=&v"(r[2]), "=&v"(r[3]), "=&v"(r[4]), "=&v"(r[5]),
                   "=&v"(r[6]), "=&v"(r[7])
                 : "v"(a0), "v"(a1), "v"(a2), "v"(a3), "v"(b0), "v"(b1), "v"(b2), "v"(b3)
                 : "memory");
    asm_pin();
    // tile0 的门（4）用模板立即数，由调用点统一给出这一条等待的立即数。
    asm volatile("s_waitcnt lgkmcnt(%4)"
                 : "+v"(r[0]), "+v"(r[1]), "+v"(r[2]), "+v"(r[3])
                 : "n"(kN)
                 : "memory");
    asm_pin();
    proj0 = ((__uint_as_float(r[0]) + __uint_as_float(r[1])) + __uint_as_float(r[2])) +
            __uint_as_float(r[3]);
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(r[4]), "+v"(r[5]), "+v"(r[6]), "+v"(r[7]) : : "memory");
    asm_pin();
    proj1 = ((__uint_as_float(r[4]) + __uint_as_float(r[5])) + __uint_as_float(r[6])) +
            __uint_as_float(r[7]);
  }

  // ---------------------------------------------------------------------------
  // ACC 收尾读的立即数版：八个常量偏移折进 ds_read_b32 的提前量，同一 per-lane 基址
  // `arena_lds + acc_rd_off` 在 barrier 之前就能备好，因此 s_barrier 放行后的第一条
  // 指令就可以是 DS 读。
  //
  // 偏移：tile0 = kM16AccOffset + w*kM16WaveBytes（0x1000/0x2400/0x3800/0x4c00），
  //       tile1 = kM16MixBase + w*kM16MixWaveBytes（0x5000/0x5400/0x5800/0x5c00）。
  // 拆成 issue / finish 两半，两者之间只放与 DS 返回值无关的工作。
  // ---------------------------------------------------------------------------
  __device__ __forceinline__ void issue_acc8_reduce_imm(unsigned base, uint32_t (&r)[8])
  {
    // 八条读的立即数必须与 arena 布局常量严格一致：这些偏移只由编译期 LDS 布局决定，
    // 与 T/H/split/模式无关（per-lane 的 acc_rd_off 已在 base 里）。任何布局改动
    // 都必须让这里的静态断言先失败，避免"改布局但忘记改立即数"的静默错位。
    //
    // TODO: 将八条 ACC LDS 读偏移与布局常量统一维护。
    static_assert(kM16AccOffset + 0 * kM16WaveBytes == 0x1000, "acc read offset 0 drifted");
    static_assert(kM16AccOffset + 1 * kM16WaveBytes == 0x2400, "acc read offset 1 drifted");
    static_assert(kM16AccOffset + 2 * kM16WaveBytes == 0x3800, "acc read offset 2 drifted");
    static_assert(kM16AccOffset + 3 * kM16WaveBytes == 0x4c00, "acc read offset 3 drifted");
    static_assert(kM16MixBase + 0 * kM16MixWaveBytes == 0x5000, "acc read offset 4 drifted");
    static_assert(kM16MixBase + 1 * kM16MixWaveBytes == 0x5400, "acc read offset 5 drifted");
    static_assert(kM16MixBase + 2 * kM16MixWaveBytes == 0x5800, "acc read offset 6 drifted");
    static_assert(kM16MixBase + 3 * kM16MixWaveBytes == 0x5c00, "acc read offset 7 drifted");
    asm_pin();
    asm volatile("ds_read_b32 %0, %8 offset:0x1000\n\t"
                 "ds_read_b32 %1, %8 offset:0x2400\n\t"
                 "ds_read_b32 %2, %8 offset:0x3800\n\t"
                 "ds_read_b32 %3, %8 offset:0x4c00\n\t"
                 "ds_read_b32 %4, %8 offset:0x5000\n\t"
                 "ds_read_b32 %5, %8 offset:0x5400\n\t"
                 "ds_read_b32 %6, %8 offset:0x5800\n\t"
                 "ds_read_b32 %7, %8 offset:0x5c00\n"
                 : "=&v"(r[0]), "=&v"(r[1]), "=&v"(r[2]), "=&v"(r[3]), "=&v"(r[4]), "=&v"(r[5]),
                   "=&v"(r[6]), "=&v"(r[7])
                 : "v"(base)
                 : "memory");
    asm_pin();
  }

  // 紧凑布局的 ACC 立即数版：tile0 在 [0, 4096)、tile1 在 [4096, 8192)，
  // 每 wave stride 1024 B（与旧布局相同的 bank 相位）。
  __device__ __forceinline__ void issue_acc8_reduce_compact_imm(unsigned base,
                                                                uint32_t (&r)[8])
  {
    static_assert(0 * kM16CompactAccStride == 0x0000, "compact acc offset 0 drifted");
    static_assert(1 * kM16CompactAccStride == 0x0400, "compact acc offset 1 drifted");
    static_assert(2 * kM16CompactAccStride == 0x0800, "compact acc offset 2 drifted");
    static_assert(3 * kM16CompactAccStride == 0x0c00, "compact acc offset 3 drifted");
    static_assert(kM16CompactAcc1Base + 0 * kM16CompactAccStride == 0x1000,
                  "compact acc offset 4 drifted");
    static_assert(kM16CompactAcc1Base + 1 * kM16CompactAccStride == 0x1400,
                  "compact acc offset 5 drifted");
    static_assert(kM16CompactAcc1Base + 2 * kM16CompactAccStride == 0x1800,
                  "compact acc offset 6 drifted");
    static_assert(kM16CompactAcc1Base + 3 * kM16CompactAccStride == 0x1c00,
                  "compact acc offset 7 drifted");
    asm_pin();
    asm volatile("ds_read_b32 %0, %8 offset:0x0000\n\t"
                 "ds_read_b32 %1, %8 offset:0x0400\n\t"
                 "ds_read_b32 %2, %8 offset:0x0800\n\t"
                 "ds_read_b32 %3, %8 offset:0x0c00\n\t"
                 "ds_read_b32 %4, %8 offset:0x1000\n\t"
                 "ds_read_b32 %5, %8 offset:0x1400\n\t"
                 "ds_read_b32 %6, %8 offset:0x1800\n\t"
                 "ds_read_b32 %7, %8 offset:0x1c00\n"
                 : "=&v"(r[0]), "=&v"(r[1]), "=&v"(r[2]), "=&v"(r[3]), "=&v"(r[4]),
                   "=&v"(r[5]), "=&v"(r[6]), "=&v"(r[7])
                 : "v"(base)
                 : "memory");
    asm_pin();
  }

  template <int kN>
  __device__ __forceinline__ void finish_acc8_reduce_imm(uint32_t (&r)[8], float &proj0,
                                                         float &proj1)
  {
    // tile0 的门（4）用模板立即数，由调用点统一给出这一条等待的立即数。
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%4)"
                 : "+v"(r[0]), "+v"(r[1]), "+v"(r[2]), "+v"(r[3])
                 : "n"(kN)
                 : "memory");
    asm_pin();
    proj0 = ((__uint_as_float(r[0]) + __uint_as_float(r[1])) + __uint_as_float(r[2])) +
            __uint_as_float(r[3]);
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(r[4]), "+v"(r[5]), "+v"(r[6]), "+v"(r[7]) : : "memory");
    asm_pin();
    proj1 = ((__uint_as_float(r[4]) + __uint_as_float(r[5])) + __uint_as_float(r[6])) +
            __uint_as_float(r[7]);
  }

  // ---------------------------------------------------------------------------
  // Z 的跨 wave 发布与第三个 Fn 段的装载合成一个块：先结清本 wave 的 LGKM 账，
  // 会合后立刻发 F2 的三条 16 B（soffset 已是 +2*kFnQ1 的基址，组内立即数 0/1024/2048）。
  // 三条请求与 barrier 同块，vmcnt 的垫底由本块固定；q2 的门按「本段三条」的年轻请求计数。
  // ---------------------------------------------------------------------------
  __device__ __forceinline__ void publish_z_and_load_fn(u32x4 &p0, u32x4 &p1, u32x4 &p2,
                                                        const BufRsrc &rsrc, unsigned soff,
                                                        int voff)
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(0)\n\t"
                 "s_barrier\n\t"
                 "buffer_load_dwordx4 %0, %3, %4, %5, offen offset:0\n\t"
                 "buffer_load_dwordx4 %1, %3, %4, %5, offen offset:1024\n\t"
                 "buffer_load_dwordx4 %2, %3, %4, %5, offen offset:2048\n"
                 : "=&v"(p0), "=&v"(p1), "=&v"(p2)
                 : "v"(voff), "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  // 单帧和多帧调度按同一布局发布投影。
  template <bool kFullBlock, bool kGrouped, bool kCompact = false>
  __device__ __forceinline__ void publish_m16_partial(
      const MainParams &p, unsigned arena_lds, unsigned acc_wr0, unsigned acc_wr1,
      unsigned acc_rd_off, fp32x4 acc0, fp32x4 acc1, int m_base, int row_mma,
      int valid_rows, int split, int wave, int col)
  {
    constexpr int kGateAcc = 4;
    // ---- tile1 的 hi/lo 折叠 ----------------------------------------------------
    // p2 把 o=16+n 的 hi 放在 N 列 n<8、lo 放在 n>=8；lane 的四个 C 分量是
    // {col, 4+col, 8+col, 12+col}，hi 与 lo 正好同 lane 相差两个分量。
    {
      F32x4Parts t;
      t.v = acc1;
      acc1 = fp32x4{t.f[0] + t.f[2], t.f[1] + t.f[3], 0.0f, 0.0f};
    }

    // ---- ACC 发布：两条 b128 → LGKM0 → barrier ---------------------------------
    // 收尾读的公共 per-lane 基址在 barrier **之前**备好，这样 s_barrier 放行后的
    // 第一条指令就能是 DS 读（grouped 用立即数版，线性 grid 由它派生八条地址）。
    [[maybe_unused]] const unsigned acc_rd_base = arena_lds + acc_rd_off;
    ds_write_b128_asm(acc_wr0, __builtin_bit_cast(u32x4, acc0));
    ds_write_b128_asm(acc_wr1, __builtin_bit_cast(u32x4, acc1));
    drain_lgkm_pinned();
    sync_only_pinned();

    // ---- 跨 route 归约：tile0 四条（LGKM4）→ tile1 四条（LGKM0）-----------------
    float proj0;
    float proj1;
    if constexpr (kGrouped)
    {
      // 常量偏移折进立即数：基址已在 barrier 之前备好，放行后第一条指令就是 DS 读。
      uint32_t acc_r[8];
      if constexpr (kCompact)
        issue_acc8_reduce_compact_imm(acc_rd_base, acc_r);
      else
        issue_acc8_reduce_imm(acc_rd_base, acc_r);
      finish_acc8_reduce_imm<kGateAcc>(acc_r, proj0, proj1);
    }
    else
    {
      if constexpr (kCompact)
      {
        read_acc8_reduce<kGateAcc>(
            arena_lds + 0u * kM16CompactAccStride + acc_rd_off,
            arena_lds + 1u * kM16CompactAccStride + acc_rd_off,
            arena_lds + 2u * kM16CompactAccStride + acc_rd_off,
            arena_lds + 3u * kM16CompactAccStride + acc_rd_off,
            arena_lds + kM16CompactAcc1Base + 0u * kM16CompactAccStride + acc_rd_off,
            arena_lds + kM16CompactAcc1Base + 1u * kM16CompactAccStride + acc_rd_off,
            arena_lds + kM16CompactAcc1Base + 2u * kM16CompactAccStride + acc_rd_off,
            arena_lds + kM16CompactAcc1Base + 3u * kM16CompactAccStride + acc_rd_off,
            proj0, proj1);
      }
      else
      {
        // 线性 grid：八条读按 wave/tile 现算地址。
        read_acc8_reduce<kGateAcc>(arena_lds + 0u * kM16WaveBytes + kM16AccOffset + acc_rd_off,
                                   arena_lds + 1u * kM16WaveBytes + kM16AccOffset + acc_rd_off,
                                   arena_lds + 2u * kM16WaveBytes + kM16AccOffset + acc_rd_off,
                                   arena_lds + 3u * kM16WaveBytes + kM16AccOffset + acc_rd_off,
                                   arena_lds + kM16MixBase + 0u * kM16MixWaveBytes + acc_rd_off,
                                   arena_lds + kM16MixBase + 1u * kM16MixWaveBytes + acc_rd_off,
                                   arena_lds + kM16MixBase + 2u * kM16MixWaveBytes + acc_rd_off,
                                   arena_lds + kM16MixBase + 3u * kM16MixWaveBytes + acc_rd_off,
                                   proj0, proj1);
      }
    }

    // ---- 投影部分和 ----
    // projection0_o = 4*e + col、projection1_o = 16 + 4*e + col（e = wave < 2）。
    if (kFullBlock || row_mma < valid_rows)
    {
      float *dst = p.partial +
                   (static_cast<int64_t>(m_base + row_mma) * p.num_slots + split) *
                       kSlotsPerToken +
                   col;
      gst_partial1(dst + 4 * wave, proj0);
      if (wave < 2) gst_partial1(dst + 16 + 4 * wave, proj1);
    }

    // ---- 退出前按真实未完成 store 收口 -----------------------------------------
    wait_vmcnt_only<0>();
  }
} // namespace deepgemm::mega_mhc
