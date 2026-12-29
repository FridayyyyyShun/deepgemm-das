// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// mega_mhc 的访存与等待封装：MMAC、LDS/global 突发、waitcnt 与寄存器交接。
#pragma once

#include "mega_mhc_common.cuh"

namespace deepgemm::mega_mhc
{
  // ---------------------------------------------------------------------------
  // MMAC
  // ---------------------------------------------------------------------------
  __device__ __forceinline__ fp32x4 mmac_bf16_16x16x16(const bf16x4 &a, const bf16x4 &b,
                                                       fp32x4 acc)
  {
#if defined(__gfx936__) || defined(__gfx928__) || defined(__gfx92a__)
    return __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, acc);
#elif defined(__gfx938__)
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, acc, false, false);
#else
    return acc;
#endif
  }

  // ---------------------------------------------------------------------------
  // partial 发布的四槽暂存、占位会合与两条 global store 封装。
  // ---------------------------------------------------------------------------

  // 发射边界：把 asm 块与前后指令钉死，让 `s_waitcnt` 的 N 与源码发射序一致。
  // sched_barrier(0) 不产生指令，只约束调度器。
  __device__ __forceinline__ void asm_pin() { __builtin_amdgcn_sched_barrier(0); }

  // 全 CTA 会合。两种形式分工如下：
  //   * sync_lgkm0_pinned()：一条 volatile asm 同时做 LGKM 收口与 s_barrier，
  //     等待在会合之前结清，且不会被编译器额外插入重复等待。
  //   * sync_only_pinned()：只发 s_barrier，LGKM 由调用方先行结清（循环里是
  //     ready_lgkm_a<0>，epilogue 里是 drain_lgkm_pinned），保持“等待 → 会合”的次序。
  __device__ __forceinline__ void sync_lgkm0_pinned()
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    asm_pin();
  }

  // 只发 barrier；调用方必须已经结清对应的等待域。
  __device__ __forceinline__ void sync_only_pinned()
  {
    asm_pin();
    asm volatile("s_barrier" ::: "memory");
    asm_pin();
  }

  // barrier 前结清本 wave 的 LDS 账（只等 LGKM，不碰 VMEM）。跨 wave 的 LDS 读/写
  // 边界由调用方先发这一条。
  __device__ __forceinline__ void drain_lgkm_pinned()
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    asm_pin();
  }

  // partial 发布：四槽版里每个 wave 只写自己负责的 (tile, e) 组，一组一条 store。
  // 基址已含 e*4 + col，tile 1 相对 tile 0 的偏移固定为 16 个 slot。
  __device__ __forceinline__ void gst_partial1(float *addr, float v)
  {
    asm_pin();
    asm volatile("global_store_dword %0, %1, off\n" ::"v"(addr), "v"(v) : "memory");
    asm_pin();
  }

  // 平方和两个槽（kSqRSlot/kSqUSlot = 24/25，相邻且 8 B 对齐）合成一条 dwordx2。
  __device__ __forceinline__ void gst_sq_x2(float *addr, float a, float b)
  {
    const f32x2 v = {a, b};
    asm_pin();
    asm volatile("global_store_dwordx2 %0, %1, off\n" ::"v"(addr), "v"(v) : "memory");
    asm_pin();
  }

  // ---------------------------------------------------------------------------
  // 受控 ASM 访存层
  //
  // 主循环涉及的全部张量 global / LDS 访存都由下面这些入口发出：
  //   * 一个 asm 块只连发同一批请求，地址在块外算完；
  //   * 每个 asm 块两侧 asm_pin()（sched_barrier(0)）把发射点钉在源码发射序上，
  //     `s_waitcnt` 的 N 与源码推导一致；
  //   * 等待只用单域形式 `s_waitcnt vmcnt(N)` / `s_waitcnt lgkmcnt(N)`，
  //     另一域保持「不等待」编码；global→LDS 直写的可读性由 VM 保证，DS 操作自身由 LGKM 保证；
  //   * 输入侧的 wait 与「就绪后的物化」放进同一个 asm 块，并以 early-clobber 输出交出
  //     （ready_* relay），确保消费者依赖 asm 的输出。
  //
  // 地址口径统一为字节：soffset（"s" 约束）只放 wave 均匀项，voffset（"v"）只放 per-lane 项。
  // 对仅凭 s 约束仍可能分配 VGPR 的 aicc 版本，显式将 wave 均匀输入物化为
  // SGPR。每 lane 的地址仍由 voffset 提供。
  // ---------------------------------------------------------------------------
  using u32x2 = int32_t __attribute__((ext_vector_type(2)));
  using BufRsrc = int32_t __attribute__((ext_vector_type(4)));
  using u32x4 = BufRsrc; // 4 个连续 VGPR：dwordx4 的目的/源，与描述符同型

  // buffer 资源描述符（4 个 SGPR）：w0/w1 = 基址低/高 32 位，w2 = num_records，
  // w3 = config。w3 取 opus::buffer_default_config() 在 gfx936/gfx938 上的值 0x00020000；
  // stride = 0 即 raw buffer，地址 = base + voffset（48 位基址 + 32 位无符号偏移）。
  // 基址含完整 64 位大偏移：m_block 相关的元素偏移在此并进基址，不截断到 32 位 soffset。
  __device__ __forceinline__ BufRsrc make_buffer_rsrc(const void *ptr)
  {
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    BufRsrc r;
    r[0] = static_cast<int32_t>(static_cast<uint32_t>(addr));
    r[1] = static_cast<int32_t>(static_cast<uint32_t>(addr >> 32));
    r[2] = -1;         // num_records：stride = 0 的 raw buffer 不参与寻址
    r[3] = 0x00020000; // gfx936/gfx938 的 opus::buffer_default_config()。
    return r;
  }

  // 单域等待：只写所需字段，另一域保持「不等待」编码，不额外排空。
  // 两侧 asm_pin 把这条等待钉在源码发射序上；N 由同 wave、同域的请求数推导。
  template <int N>
  __device__ __forceinline__ void wait_vmcnt_only()
  {
    asm_pin();
    asm volatile("s_waitcnt vmcnt(%0)" : : "n"(N) : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void buf_store_x2(u32x2 src, const BufRsrc &rsrc, unsigned soff,
                                              int voff)
  {
    asm_pin();
    asm volatile("buffer_store_dwordx2 %0, %1, %2, %3, offen offset:0\n" ::"v"(src), "v"(voff),
                 "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  // ---------------------------------------------------------------------------
  // Fn 的三组突发：p0、p1、p2 各一条 16 B，共用一个 soffset（b 块基址）+
  // 立即数偏移 0/1024/2048（operand 步长）。一个 wave 只负责 route = wave。
  // 发射次序固定为 p0 → p1 → p2，等待计数按该次序绑定。
  // 输出使用 early-clobber（"=&v"），避免与输入寄存器重叠。
  // ---------------------------------------------------------------------------
  __device__ __forceinline__ void buf_load_fn_p16_burst(u32x4 &p0, u32x4 &p1, u32x4 &p2,
                                                       const BufRsrc &rsrc, unsigned soff, int voff)
  {
    asm_pin();
    asm volatile(
        "buffer_load_dwordx4 %0, %3, %4, %5, offen offset:0\n\t"
        "buffer_load_dwordx4 %1, %3, %4, %5, offen offset:1024\n\t"
        "buffer_load_dwordx4 %2, %3, %4, %5, offen offset:2048\n"
        : "=&v"(p0), "=&v"(p1), "=&v"(p2)
        : "v"(voff), "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff)));
    asm_pin();
  }

  // ---------------------------------------------------------------------------
  // 按最后使用点回填的三次发射。
  //   buf_load_fn_half01：p0、p1 两条（16 B/条，偏移 0/1024）——p0/p1 结束本轮全部使用后发；
  //   buf_load_fn_p2    ：p2 一条（偏移 2048）——tile1 的 MMA 结束后发。
  // 两条/一条各自独立成块（两侧 asm_pin），块内不夹其它指令；输出 early-clobber。
  // ---------------------------------------------------------------------------
  __device__ __forceinline__ void buf_load_fn_half01(u32x4 &p0, u32x4 &p1, const BufRsrc &rsrc,
                                                    unsigned soff, int voff)
  {
    asm_pin();
    asm volatile(
        "buffer_load_dwordx4 %0, %2, %3, %4, offen offset:0\n\t"
        "buffer_load_dwordx4 %1, %2, %3, %4, offen offset:1024\n"
        : "=&v"(p0), "=&v"(p1)
        : "v"(voff), "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff)));
    asm_pin();
  }

  __device__ __forceinline__ void buf_load_fn_p2(u32x4 &p2, const BufRsrc &rsrc, unsigned soff,
                                                int voff)
  {
    asm_pin();
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3, offen offset:2048\n"
                 : "=&v"(p2)
                 : "v"(voff), "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff)));
    asm_pin();
  }

  // ---------------------------------------------------------------------------
  // new_residual 的 4 条 dwordx2 突发：四个 soffset 先算完再连发。shifted 的第 5 条 U
  // 紧跟在这个块之后（由调用点那条 wave 均匀的 if (shifted) 承担），S 仍是 4 / 5。
  // ---------------------------------------------------------------------------
  __device__ __forceinline__ void buf_store_nres_burst(const u32x2 (&v)[kNumRoutes],
                                                      const BufRsrc &rsrc, unsigned soff,
                                                      unsigned soff_hc, int hid, int voff)
  {
    static_assert(kNumRoutes == 4, "store 突发按 4 条 new_residual 手排");
    const unsigned h2 = 2u * static_cast<unsigned>(hid);
    const unsigned s0 = soff + soff_hc;
    const unsigned s1 = s0 + h2;
    const unsigned s2 = s1 + h2;
    const unsigned s3 = s2 + h2;
    asm_pin();
    asm volatile(
        "buffer_store_dwordx2 %0, %4, %5, %6, offen offset:0\n\t"
        "buffer_store_dwordx2 %1, %4, %5, %7, offen offset:0\n\t"
        "buffer_store_dwordx2 %2, %4, %5, %8, offen offset:0\n\t"
        "buffer_store_dwordx2 %3, %4, %5, %9, offen offset:0\n" ::"v"(v[0]), "v"(v[1]),
        "v"(v[2]), "v"(v[3]), "v"(voff), "s"(rsrc), "s"(s0), "s"(s1), "s"(s2), "s"(s3)
        : "memory");
    asm_pin();
  }

  // 16 B 写回（P 的打包载荷）：一条 dwordx4 覆盖一个 route 的 8 个连续 bf16。
  __device__ __forceinline__ void buf_store_x4(u32x4 src, const BufRsrc &rsrc, unsigned soff,
                                               int voff)
  {
    asm_pin();
    asm volatile("buffer_store_dwordx4 %0, %1, %2, %3, offen offset:0\n" ::"v"(src), "v"(voff),
                 "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  // 四条 LDS 直读组成两份 16 B 打包载荷：每 lane 读自身列片，无邻 lane 交换。
  __device__ __forceinline__ void issue_pack_lds(unsigned a0, unsigned a0_4, unsigned a1,
                                                 unsigned a1_4, u32x2 &z0, u32x2 &z0h,
                                                 u32x2 &z1, u32x2 &z1h)
  {
    asm_pin();
    asm volatile("ds_read_b64 %0, %4\n\t"
                 "ds_read_b64 %1, %5\n\t"
                 "ds_read_b64 %2, %6\n\t"
                 "ds_read_b64 %3, %7\n"
                 : "=&v"(z0), "=&v"(z0h), "=&v"(z1), "=&v"(z1h)
                 : "v"(a0), "v"(a0_4), "v"(a1), "v"(a1_4)
                 : "memory");
    asm_pin();
  }

  template <int N>
  __device__ __forceinline__ void ready_lgkm_pair(u32x2 a, u32x2 b, u32x2 &ao, u32x2 &bo)
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%2)\n\t"
                 "v_mov_b64 %0, %3\n\t"
                 "v_mov_b64 %1, %4\n"
                 : "=&v"(ao), "=&v"(bo)
                 : "n"(N), "v"(a), "v"(b)
                 : "memory");
    asm_pin();
  }

  // Z tile 的 LDS 直写：一条 8 B 覆盖一个 route 的 4 个连续 bf16。
  __device__ __forceinline__ void ds_write_b64_asm(unsigned lds_addr, u32x2 src)
  {
    asm_pin();
    asm volatile("ds_write_b64 %0, %1\n" ::"v"(lds_addr), "v"(src) : "memory");
    asm_pin();
  }

  // A fragment 的 LDS 读（8 B = 一个 K16 块里的 4 个 bf16）；就绪由 lgkmcnt 收口。
  __device__ __forceinline__ void ds_read_b64_asm(unsigned lds_addr, u32x2 &dst)
  {
    asm_pin();
    asm volatile("ds_read_b64 %0, %1\n" : "=v"(dst) : "v"(lds_addr));
    asm_pin();
  }

  // 一条 16 B 的 LDS 写（ACC 四槽发布：一个 fp32x4 槽 = 一条 ds_write_b128）。
  __device__ __forceinline__ void ds_write_b128_asm(unsigned lds_addr, u32x4 src)
  {
    asm_pin();
    asm volatile("ds_write_b128 %0, %1\n" ::"v"(lds_addr), "v"(src) : "memory");
    asm_pin();
  }

  // ACC 归约读：8 条 ds_read_b32（4 个 source wave × 2 个 tile）与 LGKM 收口同块，
  // 结果以 [tile][wave] 交出。
  __device__ __forceinline__ void read_acc8(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                            unsigned b0, unsigned b1, unsigned b2, unsigned b3,
                                            float (&v)[2][4])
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
                 "ds_read_b32 %7, %15\n\t"
                 "s_waitcnt lgkmcnt(0)\n"
                 : "=&v"(r[0]), "=&v"(r[1]), "=&v"(r[2]), "=&v"(r[3]), "=&v"(r[4]),
                   "=&v"(r[5]), "=&v"(r[6]), "=&v"(r[7])
                 : "v"(a0), "v"(a1), "v"(a2), "v"(a3), "v"(b0), "v"(b1), "v"(b2), "v"(b3)
                 : "memory");
    asm_pin();
#pragma unroll
    for (int t = 0; t < 2; ++t)
    {
#pragma unroll
      for (int w = 0; w < 4; ++w) v[t][w] = __uint_as_float(r[t * 4 + w]);
    }
  }

  // ---------------------------------------------------------------------------
  // 28 KiB arena 与 RX 的 LDS 直写
  //
  // 相对字节范围（左闭右开）：
  //   [0, 10240)      RX0（bank 0）
  //   [10240, 20480)  RX1（bank 1）
  //   [20480, 28672)  Z（保留 XOR swizzle）
  // 每份 RX = 32 token × 5 stream × 32 列 × 2 B = 10240 B；每个 bank 内五个平面各
  // 2048 B（0–3 residual、4 x），每个 wave 占 512 B（64 lane × 8 B），lane 项由硬件按
  // `m0 + lane*8` 自己加 ⇒ m0 必须是 wave 均匀的切片基址。
  //
  // partial 收尾时 RX 已退出生命周期，ACC 接管 RX0 的前 8 KiB（编译 metadata 核对重合）。
  // ---------------------------------------------------------------------------
  constexpr int kArenaBytes = 28672;
  constexpr int kRxBankBytes = 10240;
  constexpr int kRxStreamBytes = 2048;
  constexpr int kRxWaveBytes = 512;
  constexpr int kZOffset = 20480;

  // 一条 8 B 的 global→LDS 直写：m0 = LDS 目的（wave 均匀），voffset/soffset 与普通
  // buffer_load 同口径（字节）。落点 = m0 + lane*8 B。
  // 直写数据的「可读」由 VM 计数器门控，消费前等 vmcnt。
  __device__ __forceinline__ void buf_load_lds_x2(const BufRsrc &rsrc, unsigned soff, int voff,
                                                 unsigned lds_dst)
  {
    asm_pin();
    asm volatile("s_mov_b32 m0, %1\n\t"
                 "buffer_load_dwordx2 %0, %2, %3, offen offset:0, lds\n" ::"v"(voff),
                 "s"(lds_dst), "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  // RX 的五条直写（4 条 residual + 1 条 x）：m0 逐个换平面，地址计算在块外算完。
  template <int StreamBytes = kRxStreamBytes>
  __device__ __forceinline__ void rx_lds_write(const BufRsrc &res_rsrc, const BufRsrc &x_rsrc,
                                              unsigned bank_lds, unsigned soff_res,
                                              unsigned soff_x, int hid, int h, int voff_res,
                                              int voff_x)
  {
    static_assert(kNumRoutes == 4, "RX 直写按 4 条 residual + 1 条 x 手排");
    const unsigned h2 = 2u * static_cast<unsigned>(hid);
    const unsigned s0 = soff_res + 2u * static_cast<unsigned>(h);
#pragma unroll
    for (int r = 0; r < kNumRoutes; ++r)
      buf_load_lds_x2(res_rsrc, s0 + r * h2, voff_res,
                      bank_lds + static_cast<unsigned>(r) * StreamBytes);
    buf_load_lds_x2(x_rsrc, soff_x + 2u * static_cast<unsigned>(h), voff_x,
                    bank_lds + static_cast<unsigned>(kNumRoutes) * StreamBytes);
  }

  // 发射五条 RX 读取。调用方通过 ready_lgkm_rx5 取得就绪值。
  __device__ __forceinline__ void issue_rx_reads(unsigned a0, unsigned a1, unsigned a2,
                                                 unsigned a3, unsigned a4, u32x2 &o0, u32x2 &o1,
                                                 u32x2 &o2, u32x2 &o3, u32x2 &o4)
  {
    asm_pin();
    asm volatile("ds_read_b64 %0, %5\n\t"
                 "ds_read_b64 %1, %6\n\t"
                 "ds_read_b64 %2, %7\n\t"
                 "ds_read_b64 %3, %8\n\t"
                 "ds_read_b64 %4, %9\n"
                 : "=&v"(o0), "=&v"(o1), "=&v"(o2), "=&v"(o3), "=&v"(o4)
                 : "v"(a0), "v"(a1), "v"(a2), "v"(a3), "v"(a4)
                 : "memory");
    asm_pin();
  }

  // 等待 LGKM 后，通过 asm 输出交出全部五个片段。
  template <int N>
  __device__ __forceinline__ void ready_lgkm_rx5(u32x2 i0, u32x2 i1, u32x2 i2, u32x2 i3, u32x2 i4,
                                                 u32x2 &o0, u32x2 &o1, u32x2 &o2, u32x2 &o3,
                                                 u32x2 &o4)
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%5)\n\t"
                 "v_mov_b64 %0, %6\n\t"
                 "v_mov_b64 %1, %7\n\t"
                 "v_mov_b64 %2, %8\n\t"
                 "v_mov_b64 %3, %9\n\t"
                 "v_mov_b64 %4, %10\n"
                 : "=&v"(o0), "=&v"(o1), "=&v"(o2), "=&v"(o3), "=&v"(o4)
                 : "n"(N), "v"(i0), "v"(i1), "v"(i2), "v"(i3), "v"(i4)
                 : "memory");
    asm_pin();
  }

  // ---------------------------------------------------------------------------
  // ready relay：wait 与「就绪后的物化」放进同一个 asm，并以输出交出。
  // 输出使用 early-clobber（"=&v"），避免与输入寄存器重叠。
  // ---------------------------------------------------------------------------
  // Fn 两组（p0、p1）的 relay：四个 half（各 2 个 dword）在 wait 之后物化。
  // half0 = 低 8 B（较低的 16 个 k）、half1 = 高 8 B（较高的 16 个 k），见 Fn 的 packed 布局。
  template <int N>
  __device__ __forceinline__ void ready_vm_fn2(u32x4 a, u32x4 b, u32x2 &a_lo, u32x2 &a_hi,
                                               u32x2 &b_lo, u32x2 &b_hi)
  {
    const u32x2 a0 = __builtin_shufflevector(a, a, 0, 1);
    const u32x2 a1 = __builtin_shufflevector(a, a, 2, 3);
    const u32x2 b0 = __builtin_shufflevector(b, b, 0, 1);
    const u32x2 b1 = __builtin_shufflevector(b, b, 2, 3);
    asm_pin();
    asm volatile("s_waitcnt vmcnt(%4)\n\t"
                 "v_mov_b64 %0, %5\n\t"
                 "v_mov_b64 %1, %6\n\t"
                 "v_mov_b64 %2, %7\n\t"
                 "v_mov_b64 %3, %8\n"
                 : "=&v"(a_lo), "=&v"(a_hi), "=&v"(b_lo), "=&v"(b_hi)
                 : "n"(N), "v"(a0), "v"(a1), "v"(b0), "v"(b1)
                 : "memory");
    asm_pin();
  }

  // Fn 单组（p2）的 relay：vmcnt(N) 后物化两个 half。
  template <int N>
  __device__ __forceinline__ void ready_vm_fn1(u32x4 a, u32x2 &a_lo, u32x2 &a_hi)
  {
    const u32x2 a0 = __builtin_shufflevector(a, a, 0, 1);
    const u32x2 a1 = __builtin_shufflevector(a, a, 2, 3);
    asm_pin();
    asm volatile("s_waitcnt vmcnt(%2)\n\t"
                 "v_mov_b64 %0, %3\n\t"
                 "v_mov_b64 %1, %4\n"
                 : "=&v"(a_lo), "=&v"(a_hi)
                 : "n"(N), "v"(a0), "v"(a1)
                 : "memory");
    asm_pin();
  }

  // A fragment 的 LGKM relay：wait 与两个 A 的物化同块，输出式交出。
  template <int N>
  __device__ __forceinline__ void ready_lgkm_a(u32x2 a, u32x2 b, u32x2 &ao, u32x2 &bo)
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%2)\n\t"
                 "v_mov_b64 %0, %3\n\t"
                 "v_mov_b64 %1, %4\n"
                 : "=&v"(ao), "=&v"(bo)
                 : "n"(N), "v"(a), "v"(b)
                 : "memory");
    asm_pin();
  }

  // 首轮输入按批发射，等待门通过寄存器输出连接到消费者。
  template <int N>
  __device__ __forceinline__ unsigned wait_vm_ready_bank(unsigned bank)
  {
    unsigned out;
    asm_pin();
    asm volatile("s_waitcnt vmcnt(%1)\n\t"
                 "s_mov_b32 %0, %2\n"
                 : "=&s"(out)
                 : "n"(N), "s"(__builtin_amdgcn_readfirstlane(bank))
                 : "memory");
    asm_pin();
    return out;
  }

  template <int N>
  __device__ __forceinline__ void ready_lgkm_one(u32x2 a, u32x2 &ao)
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%1)\n\t"
                 "v_mov_b64 %0, %2\n"
                 : "=&v"(ao)
                 : "n"(N), "v"(a)
                 : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void pin_input_addresses(unsigned &z_lds_, unsigned &za0, unsigned &za1,
                                           unsigned &za2, unsigned &za3, int &voff_fn_)
  {
    asm_pin();
    asm volatile("" : "+v"(z_lds_), "+v"(za0), "+v"(za1), "+v"(za2), "+v"(za3), "+v"(voff_fn_));
    asm_pin();
  }

  __device__ __forceinline__ void ds_read_rx2_only(unsigned addr_x, unsigned addr_r, u32x2 &xv,
                                                   u32x2 &rv)
  {
    asm_pin();
    asm volatile("ds_read_b64 %0, %2\n\t"
                 "ds_read_b64 %1, %3\n"
                 : "=&v"(xv), "=&v"(rv)
                 : "v"(addr_x), "v"(addr_r)
                 : "memory");
    asm_pin();
  }

  // 由调用方等待此 RX 片段。
  // 保留该 LDS 读取所需的 early-clobber 输出约束和 memory clobber。
  __device__ __forceinline__ void issue_rx_b64(unsigned addr, u32x2 &dst)
  {
    asm_pin();
    asm volatile("ds_read_b64 %0, %1\n" : "=&v"(dst) : "v"(addr) : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void gld_mix_head_f4(fp32x4 &post, fp32x4 &comb0,
                                                  const float *post_src, const float *comb_src)
  {
    asm_pin();
    asm volatile("global_load_dwordx4 %0, %2, off\n\t"
                 "global_load_dwordx4 %1, %3, off\n"
                 : "=&v"(post), "=&v"(comb0)
                 : "v"(post_src), "v"(comb_src)
                 : "memory");
    asm_pin();
  }

  // 发射一条 FP32x4 系数加载，由调用方等待 VM。
  template <int kOffset = 0>
  __device__ __forceinline__ void issue_coefficient_f32x4(fp32x4 &dst, const float *src)
  {
    asm_pin();
    asm volatile("global_load_dwordx4 %0, %1, off offset:%2\n"
                 : "=&v"(dst)
                 : "v"(src), "n"(kOffset));
    asm_pin();
  }

  template <int kOff>
  __device__ __forceinline__ void gld_comb_into(float (&dst)[kNumRoutes], const float *comb_src)
  {
    fp32x4 c;
    issue_coefficient_f32x4<kOff>(c, comb_src);
#pragma unroll
    for (int i = 0; i < kNumRoutes; ++i) dst[i] = c[i];
  }

  template <int N>
  __device__ __forceinline__ void vm_gate_keep(fp32x4 &a, fp32x4 &b)
  {
    asm_pin();
    asm volatile("s_waitcnt vmcnt(%2)" : "+v"(a), "+v"(b) : "n"(N) : "memory");
    asm_pin();
  }

  template <int N>
  __device__ __forceinline__ unsigned vm_gate_bank_pinned(unsigned bank, fp32x4 &z0, fp32x4 &z1,
                                                          fp32x4 &z2, fp32x4 &z3)
  {
    unsigned out;
    asm_pin();
    asm volatile("s_waitcnt vmcnt(%5)\n\t"
                 "s_mov_b32 %0, %6\n"
                 : "=&s"(out), "+v"(z0), "+v"(z1), "+v"(z2), "+v"(z3)
                 : "n"(N), "s"(__builtin_amdgcn_readfirstlane(bank))
                 : "memory");
    asm_pin();
    return out;
  }

  template <int N>
  __device__ __forceinline__ unsigned vm_gate_bank_pinned_pre(unsigned bank, fp32x4 &z0,
                                                              fp32x4 &z1, fp32x4 &z2, fp32x4 &z3,
                                                              fp32x4 &pre4)
  {
    unsigned out;
    asm_pin();
    asm volatile("s_waitcnt vmcnt(%6)\n\t"
                 "s_mov_b32 %0, %7\n"
                 : "=&s"(out), "+v"(z0), "+v"(z1), "+v"(z2), "+v"(z3), "+v"(pre4)
                 : "n"(N), "s"(__builtin_amdgcn_readfirstlane(bank))
                 : "memory");
    asm_pin();
    return out;
  }

  __device__ __forceinline__ void accumulate_residual(fp32x4 (&v)[kNumRoutes],
                                            const float (&comb)[kNumRoutes], u32x2 rbits)
  {
    const bf16x4 rv = __builtin_bit_cast(bf16x4, rbits);
#pragma unroll
    for (int j = 0; j < kNumRoutes; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i)
      {
        float acc = v[j][i];
        acc += comb[j] * bf16_bits_to_f32(rv[i]);
        v[j][i] = acc;
      }
  }

  // ---------------------------------------------------------------------------
  // mix 门控（post / pre / comb）：这三组值只在 chunk 循环第 1 轮的 post-mix 被消费，
  // 请求放在序言最前段（早于 RX 与 Fn），加载延迟与它们重叠。六个地址在块外算完，
  // 块内连发六条 dwordx4（post 16 B、pre 16 B、comb 4×16 B 同基址 + 立即数偏移）。
  // 等待复用第 1 轮的 RX 就绪门：那 6 条比 RX/Fn 都老，同域完成序 = 发射序。
  // 约束：本块在 RX/Fn 之前发射。
  // ---------------------------------------------------------------------------
  __device__ __forceinline__ void gld_mix(fp32x4 &post, fp32x4 &pre, fp32x4 (&comb)[kNumRoutes],
                                          const float *post_src, const float *pre_src,
                                          const float *comb_src)
  {
    asm_pin();
    asm volatile(
        "global_load_dwordx4 %0, %6, off\n\t"
        "global_load_dwordx4 %1, %7, off\n\t"
        "global_load_dwordx4 %2, %8, off\n\t"
        "global_load_dwordx4 %3, %8, off offset:16\n\t"
        "global_load_dwordx4 %4, %8, off offset:32\n\t"
        "global_load_dwordx4 %5, %8, off offset:48\n"
        : "=&v"(post), "=&v"(pre), "=&v"(comb[0]), "=&v"(comb[1]), "=&v"(comb[2]),
          "=&v"(comb[3])
        : "v"(post_src), "v"(pre_src), "v"(comb_src)
        : "memory");
    asm_pin();
  }
}  // namespace deepgemm::mega_mhc
