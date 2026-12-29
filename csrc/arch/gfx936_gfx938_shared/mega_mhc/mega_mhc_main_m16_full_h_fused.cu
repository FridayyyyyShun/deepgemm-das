// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Shifted BF16 及双输出。每个 CTA 独占 16 个完整 token，按 H128 累加投影与平方和。
// 在 CTA 内完成门控和归一化，无需全局 partial。仅中间未保留的 U 借用 Y 暂存。

#include <type_traits>

#include "mega_mhc_common.cuh"
#include "mega_mhc_intrinsics.cuh"
#include "mega_mhc_m16_intrinsics.cuh"
#include "mega_mhc_math.cuh"
#include "mega_mhc_fp8.cuh"
#include "mega_mhc_pack_fn.cuh"

namespace deepgemm::mega_mhc
{
  __device__ __forceinline__ void wait_vm1_xr0(u32x4 x_raw, u32x4 r0_raw, unsigned a1, unsigned a2,
                                               unsigned a3, u32x4 &oX, u32x4 &oR0, u32x4 &o1, u32x4 &o2,
                                               u32x4 &o3)
  {
    const u32x2 xlo = __builtin_shufflevector(x_raw, x_raw, 0, 1);
    const u32x2 xhi = __builtin_shufflevector(x_raw, x_raw, 2, 3);
    const u32x2 rlo = __builtin_shufflevector(r0_raw, r0_raw, 0, 1);
    const u32x2 rhi = __builtin_shufflevector(r0_raw, r0_raw, 2, 3);
    u32x2 oxl, oxh, orl, orh;
    asm_pin();
    asm volatile("s_waitcnt vmcnt(1)\n\t"
                 "ds_read_b128 %0, %7\n\t"
                 "ds_read_b128 %1, %8\n\t"
                 "ds_read_b128 %2, %9\n\t"
                 "v_mov_b64 %3, %10\n\t"
                 "v_mov_b64 %4, %11\n\t"
                 "v_mov_b64 %5, %12\n\t"
                 "v_mov_b64 %6, %13\n"
                 : "=&v"(o1), "=&v"(o2), "=&v"(o3), "=&v"(oxl), "=&v"(oxh), "=&v"(orl), "=&v"(orh)
                 : "v"(a1), "v"(a2), "v"(a3), "v"(xlo), "v"(xhi), "v"(rlo), "v"(rhi)
                 : "memory");
    asm_pin();
    oX = u32x4{oxl[0], oxl[1], oxh[0], oxh[1]};
    oR0 = u32x4{orl[0], orl[1], orh[0], orh[1]};
  }

  template <int kN>
  __device__ __forceinline__ void ready_lgkm2_of_five(u32x4 i0, u32x4 i1, u32x2 &o0a, u32x2 &o0b,
                                                      u32x2 &o1a, u32x2 &o1b)
  {
    const u32x2 a0 = __builtin_shufflevector(i0, i0, 0, 1);
    const u32x2 a1 = __builtin_shufflevector(i0, i0, 2, 3);
    const u32x2 b0 = __builtin_shufflevector(i1, i1, 0, 1);
    const u32x2 b1 = __builtin_shufflevector(i1, i1, 2, 3);
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(%4)\n\t"
                 "v_mov_b64 %0, %5\n\t"
                 "v_mov_b64 %1, %6\n\t"
                 "v_mov_b64 %2, %7\n\t"
                 "v_mov_b64 %3, %8\n"
                 : "=&v"(o0a), "=&v"(o0b), "=&v"(o1a), "=&v"(o1b)
                 : "n"(kN), "v"(a0), "v"(a1), "v"(b0), "v"(b1)
                 : "memory");
    asm_pin();
  }

  __device__ __forceinline__ float dpp_row_add4(float v)
  {
    float r;
    asm_pin();
    asm volatile("s_nop 1\n\t"
                 "v_add_f32 %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
                 "s_nop 1\n"
                 : "=&v"(r)
                 : "v"(v)
                 : "memory");
    asm_pin();
    return r;
  }

  __device__ __forceinline__ float dpp_row_add8(float v)
  {
    float r;
    asm_pin();
    asm volatile("s_nop 1\n\t"
                 "v_add_f32 %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
                 "s_nop 1\n"
                 : "=&v"(r)
                 : "v"(v)
                 : "memory");
    asm_pin();
    return r;
  }

  __device__ __forceinline__ void issue_acc8_reduce_flat_imm(unsigned base, uint32_t (&r)[8])
  {
    asm_pin();
    asm volatile("ds_read_b32 %0, %8 offset:0x0000\n\t"
                 "ds_read_b32 %1, %8 offset:0x0400\n\t"
                 "ds_read_b32 %2, %8 offset:0x0800\n\t"
                 "ds_read_b32 %3, %8 offset:0x0c00\n\t"
                 "ds_read_b32 %4, %8 offset:0x1000\n\t"
                 "ds_read_b32 %5, %8 offset:0x1400\n\t"
                 "ds_read_b32 %6, %8 offset:0x1800\n\t"
                 "ds_read_b32 %7, %8 offset:0x1c00\n"
                 : "=&v"(r[0]), "=&v"(r[1]), "=&v"(r[2]), "=&v"(r[3]), "=&v"(r[4]), "=&v"(r[5]),
                   "=&v"(r[6]), "=&v"(r[7])
                 : "v"(base)
                 : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void ds_write_u4_plain(unsigned addr, u32x4 g0, u32x4 g1, u32x4 g2,
                                                    u32x4 g3)
  {
    asm_pin();
    asm volatile("ds_write_b128 %0, %1\n\t"
                 "ds_write_b128 %0, %2 offset:256\n\t"
                 "ds_write_b128 %0, %3 offset:512\n\t"
                 "ds_write_b128 %0, %4 offset:768\n" ::"v"(addr),
                 "v"(g0), "v"(g1), "v"(g2), "v"(g3)
                 : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void ds_write_u4_after_l0(unsigned addr, u32x4 g0, u32x4 g1, u32x4 g2,
                                                       u32x4 g3, u32x4 d_old, u32x2 &o_lo, u32x2 &o_hi)
  {
    const u32x2 dlo = __builtin_shufflevector(d_old, d_old, 0, 1);
    const u32x2 dhi = __builtin_shufflevector(d_old, d_old, 2, 3);
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(0)\n\t"
                 "ds_write_b128 %2, %3\n\t"
                 "ds_write_b128 %2, %4 offset:256\n\t"
                 "ds_write_b128 %2, %5 offset:512\n\t"
                 "ds_write_b128 %2, %6 offset:768\n\t"
                 "v_mov_b64 %0, %7\n\t"
                 "v_mov_b64 %1, %8\n"
                 : "=&v"(o_lo), "=&v"(o_hi)
                 : "v"(addr), "v"(g0), "v"(g1), "v"(g2), "v"(g3), "v"(dlo), "v"(dhi)
                 : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void ds_wait0_read_b128(unsigned addr, u32x4 dep, u32x4 &out)
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(0)\n\t"
                 "ds_read_b128 %0, %1\n"
                 : "=&v"(out)
                 : "v"(addr), "v"(dep)
                 : "memory");
    asm_pin();
  }
  __device__ __forceinline__ uint16_t tail_bf16_rne(float x)
  {
    const uint32_t bits = __builtin_bit_cast(uint32_t, x);
    const uint32_t rne = bits + 0x7fffu + ((bits >> 16) & 1u);
    // 低 16 位非零时加 0xffff 必然向第 16 位进位。特殊值只合入该粘滞位。
    const uint32_t special = bits | (((bits & 0xffffu) + 0xffffu) & 0x10000u);
    return static_cast<uint16_t>(((bits & 0x7fffffffu) < 0x7f800000u ? rne : special) >> 16);
  }

  // 全 H 融合核的 device 参数：只放本路径实际使用的字段，没有 partial 与 split 数。
  // H7168 的中间 3072 列先写入 y_io，读取对应 U 后才用最终 Y 覆盖。
  struct FullHFusedParams
  {
    uint8_t *y_fp8;
    int *gemm_sf, *routed_sf, *shared_sf;
    int gemm_stride, shared_stride, block_m;
    const bf16 *__restrict__ x;         // [T, H]
    const bf16 *__restrict__ residual;  // [T, 4, H]
    const float *__restrict__ post_mix; // [T, 4]
    const float *__restrict__ comb_mix; // [T, 4, 4]
    const float *__restrict__ prev_mix;
    const bf16 *__restrict__ fn_packed;
    bf16 *__restrict__ new_residual; // [T, 4, H]
    bf16 *__restrict__ y_io;
    const float *__restrict__ mix_scales;    // [3]
    const float *__restrict__ mix_bases;     // [24]
    const bf16 *__restrict__ rmsnorm_weight; // [H]
    float *__restrict__ new_prev_mix;
    float *__restrict__ new_post_mix; // [T, 4]
    float *__restrict__ new_comb_mix; // [T, 4, 4]
    int num_sinkhorn_iters;
    float hc_norm_eps;
    float hc_pre_eps;
    float hc_post_scale;
    float sinkhorn_eps;
    float rmsnorm_eps;
    float rmsnorm_scale;
  };

  // 30 KiB LDS。低 16 KiB 从 residual/Z 平面切换为投影累加和，再作为每个 wave 的
  // 4 KiB 重排区。接下来的 2 KiB 存放系数与门控表，最后 12 KiB 保存末段前三帧 U。
  constexpr int kFullHArenaBytes = 30 * 1024;
  constexpr int kFullHWaveBytes = 4096;   // [producer wave][route][1024 B]
  constexpr int kFullHStreamBytes = 1024; // 一个平面 = 4 token × 256 B
  constexpr int kFullHTokenBytes = 256;   // 一个 token 一行 128 hidden 的 BF16
  constexpr int kFullHMixBase = 0x4000;   // 系数（comb/post/pre），收尾为门控表
  constexpr int kFullHAcc0Base = 0x0000;  // 生产块 0 的 route 平面：ACC tile0
  constexpr int kFullHAcc1Base = 0x1000;  // 生产块 1 的 route 平面：ACC tile1
  constexpr int kFullHGateBase = 0x4000;  // 门控表复用系数区

  // 门控表寻址：逻辑 (row, col) → 物理 dword 偏移。每行 32 项置换，使 proj 写与
  // comb 读在每 32 个连续 lane 的静态银行映射中覆盖 32 个不同 bank。
  __device__ __forceinline__ unsigned full_h_gate_word(int row, int col)
  {
    const unsigned r = static_cast<unsigned>(row);
    const unsigned c = static_cast<unsigned>(col);
    return 32u * r + (c ^ r ^ ((r & 1u) << 4));
  }

  __device__ __forceinline__ unsigned full_h_gate_addr(unsigned gate_lds, int row, int col)
  {
    return gate_lds + 4u * full_h_gate_word(row, col);
  }
  __device__ __forceinline__ void ds_write_b32_pinned(unsigned lds_addr, uint32_t v)
  {
    asm_pin();
    asm volatile("ds_write_b32 %0, %1\n" ::"v"(lds_addr), "v"(v) : "memory");
    asm_pin();
  }

  // 一条 b32 的 LDS 读（门控表消费）。
  __device__ __forceinline__ void ds_read_b32_pinned(unsigned lds_addr, uint32_t &out)
  {
    asm_pin();
    asm volatile("ds_read_b32 %0, %1\n" : "=&v"(out) : "v"(lds_addr) : "memory");
    asm_pin();
  }

  // 门控表读之后的 L0 收口：交出全部实际读取的值。
  __device__ __forceinline__ void gate_lgkm0_pinned(uint32_t &a, uint32_t &b)
  {
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(a), "+v"(b) : : "memory");
    asm_pin();
  }

  // 一条 dword 的 global 读（门控参数：mix_scales / mix_bases）。
  __device__ __forceinline__ void gld_dword_pinned(const float *addr, float &out)
  {
    asm_pin();
    asm volatile("global_load_dword %0, %1, off\n" : "=&v"(out) : "v"(addr) : "memory");
    asm_pin();
  }

  // 两条 16 B 的 global 读（尾部 shifted 的 P[j] = U 与 norm weight）。
  __device__ __forceinline__ void buf_load_pair2(u32x4 &v0, u32x4 &v1, const BufRsrc &rsrc0, unsigned s0,
                                                 const BufRsrc &rsrc1, unsigned s1, int voff)
  {
    asm_pin();
    asm volatile("buffer_load_dwordx4 %0, %2, %3, %5, offen offset:0\n\t"
                 "buffer_load_dwordx4 %1, %2, %4, %6, offen offset:0\n"
                 : "=&v"(v0), "=&v"(v1)
                 : "v"(voff), "s"(rsrc0), "s"(rsrc1), "s"(__builtin_amdgcn_readfirstlane(s0)), "s"(__builtin_amdgcn_readfirstlane(s1))
                 : "memory");
    asm_pin();
  }

  // 单条 16 B 的 global 读。
  __device__ __forceinline__ void buf_load_x4_pinned(u32x4 &v0, const BufRsrc &rsrc, unsigned soff,
                                                     int voff)
  {
    asm_pin();
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3, offen offset:0\n"
                 : "=&v"(v0)
                 : "v"(voff), "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  // 尾部 VM 门的「保留」形式：门后继续使用给定寄存器。
  template <int N> __device__ __forceinline__ void vm_wait_keep1(u32x4 &a)
  {
    asm_pin();
    asm volatile("s_waitcnt vmcnt(%1)" : "+v"(a) : "n"(N) : "memory");
    asm_pin();
  }

  template <int N> __device__ __forceinline__ void vm_wait_keep2(u32x4 &a, u32x4 &b)
  {
    asm_pin();
    asm volatile("s_waitcnt vmcnt(%2)" : "+v"(a), "+v"(b) : "n"(N) : "memory");
    asm_pin();
  }

  // 尾部收口：交出全部 global 读与写。
  __device__ __forceinline__ void vm_drain0_pinned()
  {
    asm_pin();
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    asm_pin();
  }

  // 门控参数（4 个标量）的 VM 门：门后继续使用这四个值。
  template <int N> __device__ __forceinline__ void vm_wait_keep4f(float &a, float &b, float &c, float &d)
  {
    asm_pin();
    asm volatile("s_waitcnt vmcnt(%4)" : "+v"(a), "+v"(b), "+v"(c), "+v"(d) : "n"(N) : "memory");
    asm_pin();
  }

  // R1 窗口读取 prev，用 lgkmcnt(1) 只把 prev 留在飞，
  // 随后 R2 的 lgkmcnt(0) 一次交出 R2 与 prev 两个真实 raw VGPR 向量。

  template <int kN>
  __device__ __forceinline__ void ready_lgkm4_m16_g(u32x4 a, u32x4 b, u32x4 c, u32x4 d, u32x2 &o0,
                                                    u32x2 &o1, u32x2 &o2, u32x2 &o3, u32x2 &o4,
                                                    u32x2 &o5, u32x2 &o6, u32x2 &o7)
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
    asm volatile("s_waitcnt lgkmcnt(%8)\n\t"
                 "v_mov_b64 %0, %9\n\t"
                 "v_mov_b64 %1, %10\n\t"
                 "v_mov_b64 %2, %11\n\t"
                 "v_mov_b64 %3, %12\n\t"
                 "v_mov_b64 %4, %13\n\t"
                 "v_mov_b64 %5, %14\n\t"
                 "v_mov_b64 %6, %15\n\t"
                 "v_mov_b64 %7, %16\n"
                 : "=&v"(o0), "=&v"(o1), "=&v"(o2), "=&v"(o3), "=&v"(o4), "=&v"(o5), "=&v"(o6), "=&v"(o7)
                 : "n"(kN), "v"(a0), "v"(a1), "v"(b0), "v"(b1), "v"(c0), "v"(c1), "v"(d0), "v"(d1)
                 : "memory");
    asm_pin();
  }

  // 两个真实 b128 读的 lgkmcnt(0) 交接（shifted 的 R2 与 prev）。
  __device__ __forceinline__ void ready_lgkm_pair_m16(u32x4 a, u32x4 b, u32x2 &o0, u32x2 &o1, u32x2 &o2,
                                                      u32x2 &o3)
  {
    const u32x2 a0 = __builtin_shufflevector(a, a, 0, 1);
    const u32x2 a1 = __builtin_shufflevector(a, a, 2, 3);
    const u32x2 b0 = __builtin_shufflevector(b, b, 0, 1);
    const u32x2 b1 = __builtin_shufflevector(b, b, 2, 3);
    asm_pin();
    asm volatile("s_waitcnt lgkmcnt(0)\n\t"
                 "v_mov_b64 %0, %4\n\t"
                 "v_mov_b64 %1, %5\n\t"
                 "v_mov_b64 %2, %6\n\t"
                 "v_mov_b64 %3, %7\n"
                 : "=&v"(o0), "=&v"(o1), "=&v"(o2), "=&v"(o3)
                 : "v"(a0), "v"(a1), "v"(b0), "v"(b1)
                 : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void buf_store_x4_slc(u32x4 src, const BufRsrc &rsrc, unsigned soff,
                                                   int voff)
  {
    asm_pin();
    asm volatile("buffer_store_dwordx4 %0, %1, %2, %3, offen offset:0 slc" ::"v"(src), "v"(voff),
                 "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void buf_load_x4_pinned_slc(u32x4 &v0, const BufRsrc &rsrc, unsigned soff,
                                                         int voff)
  {
    asm_pin();
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3, offen offset:0 slc\n"
                 : "=&v"(v0)
                 : "v"(voff), "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void buf_load_lds_x4_slc(const BufRsrc &rsrc, unsigned soff, int voff,
                                                      unsigned lds_dst)
  {
    asm_pin();
    asm volatile("s_mov_b32 m0, %1\n\t"
                 "buffer_load_dwordx4 %0, %2, %3, offen offset:0 slc lds\n" ::"v"(voff),
                 "s"(__builtin_amdgcn_readfirstlane(lds_dst)), "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void store_fp8_pair(uint8_t *dst, uint2 v)
  {
    asm_pin();
    asm volatile("global_store_dwordx2 %0, %1, off" :: "v"(dst), "v"(v) : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void store_full_sf(int *dst, uint32_t v)
  {
    asm_pin();
    asm volatile("global_store_dword %0, %1, off" :: "v"(dst), "v"(v) : "memory");
    asm_pin();
  }

  template <int kHidden, bool kFp8>
  __global__ void __launch_bounds__(kNumThreads)
      mega_mhc_main_m16_full_h_fused_kernel(const FullHFusedParams p)
  {
    static_assert(kHidden == 4096 || kHidden == 7168);
    static_assert(kNumThreads == 256 && kBlockM16 == 16);
    constexpr int kFrames = kHidden / 128;
    constexpr int kSeg = kHidden / 512;
    constexpr int kKeepUFrames = 28;
    constexpr int kPrefixSegs = kKeepUFrames / 4;
    constexpr int kKeepSegs = kPrefixSegs + 1;
    constexpr int kGlobalSegs = kSeg - kKeepSegs; // 仍需 global U 的物理段数 G
    static_assert(kKeepUFrames >= 0 && kKeepUFrames <= 28 && kKeepUFrames % 4 == 0,
                  "VGPR 前缀须按四帧分组");
    static_assert(kKeepSegs <= kSeg, "片上段不能超过 H");
    constexpr int kCombStart = 2 * kNumRoutes; // 门控表的 comb 起始列 = 8
    static_assert(kHidden % 512 == 0 && kFrames >= 2, "全 H 融合核要求 H 是 512 的倍数");
    static_assert(kSeg >= 3, "尾部管线按至少三段展开");

    // 首个、唯一的 LDS 分配；直写与手排 ds_* 的地址由 arena 基址截断得到。
    __shared__ __align__(16) uint8_t arena[kFullHArenaBytes];

    const int tid = threadIdx.x & 255;
    // wave64 内的线程共享同一编号，H7168 的 FP8 路径将其标量化以降低 VGPR 压力。
    const int wave = kFp8 && kHidden == 7168 ? __builtin_amdgcn_readfirstlane(tid >> 6) : tid >> 6;
    const int lane = tid & 63;
    const int row_mma = lane & 15;  // 投影 / ACC 的行（token 序号）
    const int col = lane >> 4;      // 生产 token 组内序号，同时是投影 K16 片起点组
    const int h0 = 8 * (lane & 15); // 生产 lane 的 hidden 起点
    const int prod_row = 4 * wave + col;
    const int e = lane & 15; // 门控表内的 16-lane 组内序号
    const int hidden = kHidden;
    const int m_base = static_cast<int>(blockIdx.x) * kBlockM16;
    constexpr unsigned long long kAllLanes = 0xffffffffffffffffull;
    const unsigned lane16 = static_cast<unsigned>(lane) * 16u;

    // 资源描述符：m_base 的 64 位元素偏移并入基址
    const BufRsrc x_rsrc = make_buffer_rsrc(p.x + static_cast<int64_t>(m_base) * hidden);
    const BufRsrc res_rsrc =
        make_buffer_rsrc(p.residual + static_cast<int64_t>(m_base) * kNumRoutes * hidden);
    const BufRsrc nres_rsrc =
        make_buffer_rsrc(p.new_residual + static_cast<int64_t>(m_base) * kNumRoutes * hidden);
    const BufRsrc y_rsrc = make_buffer_rsrc(p.y_io + static_cast<int64_t>(m_base) * hidden);
    const BufRsrc rms_rsrc = make_buffer_rsrc(p.rmsnorm_weight);
    const BufRsrc fn_rsrc = make_buffer_rsrc(p.fn_packed);
    const BufRsrc comb_rsrc =
        make_buffer_rsrc(p.comb_mix + static_cast<int64_t>(m_base) * kNumRoutes * kNumRoutes);
    const BufRsrc post_rsrc = make_buffer_rsrc(p.post_mix + static_cast<int64_t>(m_base) * kNumRoutes);
    const BufRsrc pre_rsrc = make_buffer_rsrc(p.prev_mix + static_cast<int64_t>(m_base) * kNumRoutes);

    // 地址：soffset 只放 wave 均匀项，voffset 只放 per-lane 项
    const unsigned route_bytes = 2u * static_cast<unsigned>(hidden);
    const unsigned res_soff_wave =
        2u * static_cast<unsigned>(4 * wave) * static_cast<unsigned>(kNumRoutes * hidden);
    const int res_voff = 2 * (col * kNumRoutes * hidden + h0);
    const unsigned x_soff_wave = 2u * static_cast<unsigned>(4 * wave * hidden);
    const int x_voff = 2 * (col * hidden + h0);
    const unsigned kFnQ = static_cast<unsigned>(kNumRoutes * 3 * 1024);
    const int fn_voff = wave * 3072 + lane * 16;
    // 统一的 Fn 取数口径：off_b 是第 q 个 H32 的字节偏移（q * 12288，含帧号）。
    auto fn_load_p2 = [&](u32x4 &p2v, unsigned off_b) { buf_load_fn_p2(p2v, fn_rsrc, off_b, fn_voff); };
    auto fn_load_burst = [&](u32x4 &p0v, u32x4 &p1v, u32x4 &p2v, unsigned off_b)
    { buf_load_fn_p16_burst(p0v, p1v, p2v, fn_rsrc, off_b, fn_voff); };

    // LDS 地址
    const unsigned arena_lds = static_cast<unsigned>(reinterpret_cast<uint64_t>(&arena[0]));
    const unsigned wave_lds = arena_lds + static_cast<unsigned>(wave) * kFullHWaveBytes;
    const unsigned mix_shared = arena_lds + kFullHMixBase;
    const unsigned gate_lds = arena_lds + kFullHGateBase;
    const unsigned cbase_s = mix_shared + static_cast<unsigned>(64 * prod_row);
    const unsigned post_s = mix_shared + 1024u + static_cast<unsigned>(16 * prod_row);
    const unsigned pre_s = mix_shared + 1280u + static_cast<unsigned>(16 * prod_row);
    // ACC 按 route 所有权复用：consumer wave w 的 A 读只碰各块的 route w，
    // 因此本 wave 读完自己的 route 后，可以把自己的两片 ACC 落在块 0 / 块 1 的 route w。
    const unsigned acc_wr0 =
        arena_lds + kFullHAcc0Base + static_cast<unsigned>(wave) * kFullHStreamBytes + lane16;
    const unsigned acc_wr1 =
        arena_lds + kFullHAcc1Base + static_cast<unsigned>(wave) * kFullHStreamBytes + lane16;
    const unsigned acc_rd_base = arena_lds + static_cast<unsigned>(lane * 4 + wave) * 4u;

    // Z 写侧：本 lane 那一行在 wave 块内的基址与 8 B 粒度的 bank 相位。
    const int z_phase = z_swz_row_phase(prod_row);
    const unsigned z_row_rel = static_cast<unsigned>(col) * kFullHTokenBytes;
    const int z_wr0 = 2 * (h0 ^ z_phase);
    const int z_wr1 = 2 * ((h0 + 4) ^ z_phase);

    // A 预取地址在循环里复用，只依赖 lane / wave。
    const unsigned za_row_base = arena_lds + static_cast<unsigned>(row_mma >> 2) * kFullHWaveBytes +
                                 static_cast<unsigned>(row_mma & 3) * kFullHTokenBytes +
                                 static_cast<unsigned>(wave) * kFullHStreamBytes;
    const int za_phase = z_swz_row_phase(row_mma);
    auto za_addr = [&](int q, int a)
    { return za_row_base + 2u * static_cast<unsigned>(((q * 32 + a * 16 + col * 4) ^ za_phase)); };

    // 跨轮状态
    // Fn 四个有效 raw 槽：0=F0、1=F1、2=F2、3=F3（F3 在 A0/A1 之后装载，活到 q3）。
    u32x4 fn_raw[4][3];
    u32x4 zval[kNumRoutes];  // 本帧 Z（供 LDS 的 A 读与末帧写回）
    u32x4 zprev[kNumRoutes]; // 上一帧 Z（跨帧延迟写回）
    // [0,18 KiB) 给 Z、投影与门控表。三个平面各 4 KiB。
    const unsigned extra_addr = arena_lds + 18432u + wave * 1024u + lane16;
    u32x4 uval;  // shifted：本帧 BF16 U
    u32x4 uprev; // shifted：上一帧 BF16 U
    // 保留帧的固定槽：kept[i] = 物理帧 i 的 BF16 U（本 lane 那 8 个 hidden）。运行期不索引，
    // 只用编译期常量 kKeepUFrames 展开。
    u32x4 kept[kKeepUFrames] = {};
    u32x4 r0_pre = u32x4{0, 0, 0, 0}; // R0 的预取载荷（直接落 VGPR，跨帧存活）
    u32x4 x_pre = u32x4{0, 0, 0, 0};  // X 的预取载荷（同上）
    fp32x4 acc0 = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
    fp32x4 acc1 = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
    float sqr = 0.0f; // 本 lane 跨全部 H128 的 Z 平方和
    float squ = 0.0f; // shifted：本 lane 跨全部 H128 的 U 平方和

    auto x_soff_of = [&](int c) { return x_soff_wave + 256u * static_cast<unsigned>(c); };
    auto res_soff_of = [&](int c) { return res_soff_wave + 256u * static_cast<unsigned>(c); };
    auto fn_soff_of = [&](int c, int q)
    { return (4u * static_cast<unsigned>(c) + static_cast<unsigned>(q)) * kFnQ; };

    // X、residual、Z 和最终 Y 使用 slc。中间 U 需要回读，沿用普通读写。
    auto store_z = [&](u32x4 v, unsigned soff)
    {
      buf_store_x4_slc(v, nres_rsrc, soff, res_voff);
    };

    auto read_xr = [&](u32x4 &v, const BufRsrc &r, unsigned so, int vo)
    {
      buf_load_x4_pinned_slc(v, r, so, vo);
    };
    auto read_r_lds = [&](const BufRsrc &r, unsigned so, int vo, unsigned dst)
    {
      buf_load_lds_x4_slc(r, so, vo, dst);
    };
    // 最终 Y 不再读取。中间 U 仍沿用原写回指令。
    auto store_final = [&](u32x4 v, const BufRsrc &r, unsigned so, int vo)
    {
      buf_store_x4_slc(v, r, so, vo);
    };

    float sq_total = 0.0f;
    float r_u = 0.0f;
    auto do_sq_reduce = [&]()
    {
      float sq_pair;
      {
        const bool odd = (lane & 1) != 0;
        const float send = odd ? sqr : squ;
        const float peer = dpp_xor1_raw(send);
        const float lhs = odd ? peer : sqr;
        const float rhs = odd ? squ : peer;
        sq_pair = dpp_sum_xor2(lhs + rhs);
      }
      sq_total = dpp_row_add8(dpp_row_add4(sq_pair));
      r_u = rsqrtf(sq_total / static_cast<float>(hidden) + p.rmsnorm_eps);
    };

    // 单帧：入口五读 → R1/R2/R3 分段消费 → 四路 Z → Z 发布 → 四段 MMAC

    auto run_frame = [&](auto first_tag, auto last_tag, int c)
    {
      constexpr bool kFirst = decltype(first_tag)::value;
      constexpr bool kLast = decltype(last_tag)::value;
      const unsigned res_soff = res_soff_of(c);
      const unsigned x_soff = x_soff_of(c);
      const unsigned res_soff_prev = res_soff - 256u; // 只在 !kFirst 使用

      // 入口：首帧发布共享系数，接收轮的 X/R0 已在上一帧 q0 预发
      if constexpr (kFirst)
      {
        // comb 由 wave 0 的 64 lane 搬 1024 B，post 由 wave 1 的前 16 lane 搬 256 B，
        // shifted 的 pre 同形状由 wave 2 搬。描述符已含 m_base，soffset 取 0。
        if (wave == 0) buf_load_lds_x4(comb_rsrc, 0u, lane * 16, mix_shared);
        if (wave == 1 && lane < 16) buf_load_lds_x4(post_rsrc, 0u, lane * 16, mix_shared + 1024u);
        {
          if (wave == 2 && lane < 16) buf_load_lds_x4(pre_rsrc, 0u, lane * 16, mix_shared + 1280u);
        }
        // 本 wave 的 X 与 R0 都直落 VGPR（不经 LDS），请求位置与数量不变。
        read_xr(x_pre, x_rsrc, x_soff, x_voff);
        read_xr(r0_pre, res_rsrc, res_soff, res_voff);
        // VM2 交出本 wave 的系数直写、留 X/R0 在飞（wave 3 只有两笔，门无操作）。
        wait_vmcnt_only<2>();
        // 系数跨 wave 可见性由这次会合承担。
        sync_only_pinned();
      }

      // 入口五读：先读 C0/post，再发 R1，VM1 交出 X/R0
      u32x4 rC0 = u32x4{0, 0, 0, 0};
      u32x4 rP = u32x4{0, 0, 0, 0};
      issue_ds_b128_2(cbase_s, post_s, rC0, rP);
      if constexpr (kFirst)
      {
        // 首帧：R1 在本轮发出，落在五读的 VM1 门之后。
        read_r_lds(res_rsrc, res_soff + route_bytes, res_voff, wave_lds + 1u * kFullHStreamBytes);
      }
      u32x4 rX = u32x4{0, 0, 0, 0};
      u32x4 rR0 = u32x4{0, 0, 0, 0};
      u32x4 rC1 = u32x4{0, 0, 0, 0};
      u32x4 rC2 = u32x4{0, 0, 0, 0};
      u32x4 rC3 = u32x4{0, 0, 0, 0};
      // VM1 交出 X/R0，只留 R1 在飞。
      // X/R0 已在上一帧 q0 预取进 VGPR：三条 DS 读与 X/R0 的 raw 半片在同一块内交出。
      wait_vm1_xr0(x_pre, r0_pre, cbase_s + 16u, cbase_s + 32u, cbase_s + 48u, rX, rR0, rC1, rC2, rC3);
      // 本核全部为满块：R2/R3 的直写落在五读之后、LGKM3 之前，只占 VM。
      read_r_lds(res_rsrc, res_soff + 2u * route_bytes, res_voff, wave_lds + 2u * kFullHStreamBytes);
      read_r_lds(res_rsrc, res_soff + 3u * route_bytes, res_voff, wave_lds + 3u * kFullHStreamBytes);

      // 入口五条 DS 读的 LGKM3 交前两条（C0、post），三条 comb 余项留在飞。
      u32x4 dC0, dPost, dX, dR0;
      {
        u32x2 h0a, h0b, h1a, h1b;
        ready_lgkm2_of_five<3>(rC0, rP, h0a, h0b, h1a, h1b);
        dC0 = u32x4{h0a[0], h0a[1], h0b[0], h0b[1]};
        dPost = u32x4{h1a[0], h1a[1], h1b[0], h1b[1]};
        dX = rX;   // 已由 VM1 的 raw 半片交出
        dR0 = rR0; // 同上
      }
      u32x4 dC1 = rC1;
      u32x4 dC2 = rC2;
      u32x4 dC3 = rC3;

      // 首段：a0 = fma(post, X, comb0*R0)，四路按相邻 hidden 对打包
      f32x2 a0p[kNumRoutes][4];
      {
        const F32x4Parts kp = {__builtin_bit_cast(fp32x4, dPost)};
        const F32x4Parts kc0 = {__builtin_bit_cast(fp32x4, dC0)};
        const bf16x8 xv = __builtin_bit_cast(bf16x8, dX);
        const bf16x8 r0v = __builtin_bit_cast(bf16x8, dR0);
#pragma unroll
        for (int j = 0; j < kNumRoutes; ++j)
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
          {
            const float v0 = __builtin_fmaf(kp.f[j], bf16_bits_to_f32(xv[2 * kk]),
                                            kc0.f[j] * bf16_bits_to_f32(r0v[2 * kk]));
            const float v1 = __builtin_fmaf(kp.f[j], bf16_bits_to_f32(xv[2 * kk + 1]),
                                            kc0.f[j] * bf16_bits_to_f32(r0v[2 * kk + 1]));
            a0p[j][kk] = f32x2{v0, v1};
          }
      }

      // 分段消费：V2 交 R1 留 R2/R3 → V3 交 R2 留 R3(F0/W) → V2 交 R3
      u32x4 dR1 = u32x4{0, 0, 0, 0};
      u32x4 dR2 = u32x4{0, 0, 0, 0};
      u32x4 dR3 = u32x4{0, 0, 0, 0};
      u32x4 dPre = u32x4{0, 0, 0, 0}; // shifted：输入 prev_mix 的四路
      {
        // 第一门：V2 交出 R1，只留 R2/R3。首帧在 DS R1 之后发 F0.p0/p1，接收轮同位置
        // 发上一帧 Z 的 W0/W1（都是两笔，门值相同）。
        const unsigned r1_head = wait_vm_ready_bank<2>(arena_lds);
        const unsigned wb1 = r1_head + static_cast<unsigned>(wave) * kFullHWaveBytes;
        u32x4 sR1;
        issue_ds_b128_1(wb1 + 1u * kFullHStreamBytes + lane16, sR1);
        if constexpr (kFirst)
        {
          buf_load_fn_half01(fn_raw[0][0], fn_raw[0][1], fn_rsrc, fn_soff_of(c, 0), fn_voff);
        }
        else
        {
          store_z(zprev[0], res_soff_prev + 0u * route_bytes);
          store_z(zprev[1], res_soff_prev + 1u * route_bytes);
        }
        // shifted：R1 的 F0.p0/p1 或 W0/W1 之后加一条 DS prev。
        u32x4 sPre;
        {
          // pre_s 已含 16*prod_row（本 lane 那个 token 的四个 prev），不能再叠加 lane*16。
          issue_ds_b128_1(pre_s, sPre);
        }
        // 早 LGKM 交接：结清 C1/C2/C3 余项与 DS R1，交出 R1 与三路系数。
        u32x2 r1lo, r1hi, c1lo, c1hi, c2lo, c2hi, c3lo, c3hi;
        ready_lgkm4_m16_g<1>(sR1, dC1, dC2, dC3, r1lo, r1hi, c1lo, c1hi, c2lo, c2hi, c3lo, c3hi);
        dR1 = u32x4{r1lo[0], r1lo[1], r1hi[0], r1hi[1]};
        dC1 = u32x4{c1lo[0], c1lo[1], c1hi[0], c1hi[1]};
        dC2 = u32x4{c2lo[0], c2lo[1], c2hi[0], c2hi[1]};
        dC3 = u32x4{c3lo[0], c3lo[1], c3hi[0], c3hi[1]};
        // a1 = C1*R1 + a0（route 0/1）
        {
          const F32x4Parts kc1 = {__builtin_bit_cast(fp32x4, dC1)};
          const bf16x8 r1v = __builtin_bit_cast(bf16x8, dR1);
          f32x2 r1p[4];
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            r1p[kk] = f32x2{bf16_bits_to_f32(r1v[2 * kk]), bf16_bits_to_f32(r1v[2 * kk + 1])};
#pragma unroll
          for (int j = 0; j < 2; ++j)
          {
            const f32x2 cj{kc1.f[j], kc1.f[j]};
            mix_r1_route_m16(cj, r1p[0], r1p[1], r1p[2], r1p[3], a0p[j][0], a0p[j][1], a0p[j][2],
                             a0p[j][3], a0p[j][0], a0p[j][1], a0p[j][2], a0p[j][3]);
          }
        }

        // 第二门：V3 交出 R2，留 R3 与 F0/W0W1。
        const unsigned r2_head = wait_vm_ready_bank<3>(arena_lds);
        const unsigned wb2 = r2_head + static_cast<unsigned>(wave) * kFullHWaveBytes;
        u32x4 sR2;
        issue_ds_b128_1(wb2 + 2u * kFullHStreamBytes + lane16, sR2);
        {
          const F32x4Parts kc1 = {__builtin_bit_cast(fp32x4, dC1)};
          const bf16x8 r1v = __builtin_bit_cast(bf16x8, dR1);
          f32x2 r1p[4];
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            r1p[kk] = f32x2{bf16_bits_to_f32(r1v[2 * kk]), bf16_bits_to_f32(r1v[2 * kk + 1])};
#pragma unroll
          for (int j = 2; j < kNumRoutes; ++j)
          {
            const f32x2 cj{kc1.f[j], kc1.f[j]};
            mix_r1_route_m16(cj, r1p[0], r1p[1], r1p[2], r1p[3], a0p[j][0], a0p[j][1], a0p[j][2],
                             a0p[j][3], a0p[j][0], a0p[j][1], a0p[j][2], a0p[j][3]);
          }
        }
        {
          u32x2 r2lo, r2hi, plo, phi;
          ready_lgkm_pair_m16(sR2, sPre, r2lo, r2hi, plo, phi);
          dR2 = u32x4{r2lo[0], r2lo[1], r2hi[0], r2hi[1]};
          dPre = u32x4{plo[0], plo[1], phi[0], phi[1]};
        }
        // a2 = C2*R2 + a1（route 0/1）
        {
          const F32x4Parts kc2 = {__builtin_bit_cast(fp32x4, dC2)};
          const bf16x8 r2v = __builtin_bit_cast(bf16x8, dR2);
          f32x2 r2p[4];
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            r2p[kk] = f32x2{bf16_bits_to_f32(r2v[2 * kk]), bf16_bits_to_f32(r2v[2 * kk + 1])};
#pragma unroll
          for (int j = 0; j < 2; ++j)
          {
            const f32x2 cj{kc2.f[j], kc2.f[j]};
            mix_r1_route_m16(cj, r2p[0], r2p[1], r2p[2], r2p[3], a0p[j][0], a0p[j][1], a0p[j][2],
                             a0p[j][3], a0p[j][0], a0p[j][1], a0p[j][2], a0p[j][3]);
          }
        }

        // 第三门：V2 交出 R3，只留 F0（首帧）或 W0/W1（接收轮）。
        const unsigned r3_head = wait_vm_ready_bank<2>(arena_lds);
        const unsigned wb3 = r3_head + static_cast<unsigned>(wave) * kFullHWaveBytes;
        u32x4 sR3;
        issue_ds_b128_1(wb3 + 3u * kFullHStreamBytes + lane16, sR3);
        {
          const F32x4Parts kc2 = {__builtin_bit_cast(fp32x4, dC2)};
          const bf16x8 r2v = __builtin_bit_cast(bf16x8, dR2);
          f32x2 r2p[4];
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            r2p[kk] = f32x2{bf16_bits_to_f32(r2v[2 * kk]), bf16_bits_to_f32(r2v[2 * kk + 1])};
#pragma unroll
          for (int j = 2; j < kNumRoutes; ++j)
          {
            const f32x2 cj{kc2.f[j], kc2.f[j]};
            mix_r1_route_m16(cj, r2p[0], r2p[1], r2p[2], r2p[3], a0p[j][0], a0p[j][1], a0p[j][2],
                             a0p[j][3], a0p[j][0], a0p[j][1], a0p[j][2], a0p[j][3]);
          }
        }
        u32x2 r3lo, r3hi;
        ready_lgkm_b128_m16(sR3, r3lo, r3hi);
        dR3 = u32x4{r3lo[0], r3lo[1], r3hi[0], r3hi[1]};
      }

      // 四路 Z：逐 route 累加 R3 → BF16 Z 与平方和，中间夹 W/F0/F1
      {
        const F32x4Parts kc3 = {__builtin_bit_cast(fp32x4, dC3)};
        const F32x4Parts kprev = {__builtin_bit_cast(fp32x4, dPre)};
        const bf16x8 r3v = __builtin_bit_cast(bf16x8, dR3);
        float uacc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) uacc[i] = 0.0f;
        Bf16x8Bits zb[kNumRoutes];
        auto do_route = [&](auto j_tag)
        {
          constexpr int j = decltype(j_tag)::value;
          convert_bf16_rne<8, f32_to_bf16_rne_fast>(
              [&](int i) {
                const float v = __builtin_fmaf(kc3.f[j], bf16_bits_to_f32(r3v[i]), a0p[j][i >> 1][i & 1]);
                return v;
              },
              [&](int i, uint16_t bits) {
                zb[j].s[i] = bits;
                const float zr = bf16_bits_to_f32(bits);
                sqr += zr * zr;
                // shifted 的 U 与交付版同一表达式（kprev 只在 shifted 有真实输入）。
                uacc[i] += kprev.f[j] * zr;
              });
          zval[j] = __builtin_bit_cast(u32x4, zb[j].v);
        };
        do_route(std::integral_constant<int, 0>{});
        if constexpr (kFirst)
        {
          // 首帧：route 0 之后只发 F0.p2（p0/p1 已在 R1 窗口发出）。
          fn_load_p2(fn_raw[0][2], fn_soff_of(c, 0));
        }
        else
        {
          // 上一帧的 Z 写回后，仅未保留的 U 需要暂存。
          store_z(zprev[2], res_soff_prev + 2u * route_bytes);
          store_z(zprev[3], res_soff_prev + 3u * route_bytes);
          // 上一帧 U 的写回地址与 X 同口径，减 256。
          // U 暂存写早于后续 Fn 读，跳过这笔写不改变 Fn 的等待计数。
          {
            if (c > kKeepUFrames && c < kFrames - 3) buf_store_x4(uprev, y_rsrc, x_soff - 256u, x_voff);
          }
        }
        do_route(std::integral_constant<int, 1>{});
        if constexpr (!kFirst)
        {
          // 接收轮：route 1 之后发 F0 的三笔（首帧分在 R1 窗口与 route 0）。
          fn_load_burst(fn_raw[0][0], fn_raw[0][1], fn_raw[0][2], fn_soff_of(c, 0));
        }
        do_route(std::integral_constant<int, 2>{});
        fn_load_burst(fn_raw[1][0], fn_raw[1][1], fn_raw[1][2], fn_soff_of(c, 1));
        do_route(std::integral_constant<int, 3>{});
        {
          Bf16x8Bits ub;
          convert_bf16_rne<8, f32_to_bf16_rne_fast>(
              [&](int i) {
                return uacc[i];
              },
              [&](int i, uint16_t bits) {
                ub.s[i] = bits;
                const float ur = bf16_bits_to_f32(bits);
                squ += ur * ur;
              });
          uval = __builtin_bit_cast(u32x4, ub.v);
        }
      }

      // ---- Z 的 LDS 发布：每 lane 八条 b64（四 route × 两半）---------------------
#pragma unroll
      for (int r = 0; r < kNumRoutes; ++r)
      {
        const unsigned plane =
            wave_lds + z_row_rel + static_cast<unsigned>(r) * static_cast<unsigned>(kFullHStreamBytes);
        ds_write_b64_asm(plane + static_cast<unsigned>(z_wr0), u32x2{zval[r][0], zval[r][1]});
        ds_write_b64_asm(plane + static_cast<unsigned>(z_wr1), u32x2{zval[r][2], zval[r][3]});
      }

      // Z 的跨 wave 发布：LGKM0 + 会合，紧接着发 F2 的三笔
      publish_z_and_load_fn(fn_raw[2][0], fn_raw[2][1], fn_raw[2][2], fn_rsrc, fn_soff_of(c, 2),
                            fn_voff);

      // A 预取（bank0 = q0、bank1 = q1）与 F3 的三笔
      u32x2 a_raw[2][2]; // [bank][lo/hi]
      ds_read_b64_asm(za_addr(0, 0), a_raw[0][0]);
      ds_read_b64_asm(za_addr(0, 1), a_raw[0][1]);
      ds_read_b64_asm(za_addr(1, 0), a_raw[1][0]);
      ds_read_b64_asm(za_addr(1, 1), a_raw[1][1]);
      // F3 在 A0/A1 四条读之后装载，占用独立槽位，活到 q3 第六条 MMAC。
      fn_load_burst(fn_raw[3][0], fn_raw[3][1], fn_raw[3][2], fn_soff_of(c, 3));
      // 末帧 Fn 三笔之后、q0 第一道等待之前，先把平方和 DPP 与 U 的 rsqrt 算完：只插寄存器
      // 算术、不发 DS/VM，结果留到尾部使用。
      if constexpr (kLast) do_sq_reduce();

      // 四段 MMA：q0..q3 编译期展开
      auto do_q = [&](auto q_tag)
      {
        constexpr int Q = decltype(q_tag)::value;
        constexpr int kBank = Q & 1;
        // 满块的 Fn 槽：q0→F0、q1→F1、q2→F2、q3→F3。
        constexpr int kFnSlot = Q;
        // 年轻请求数：p0/p1 门 = 本组 p2 + 其余在飞（F1/F2/F3 各三笔、非末轮的
        // 下一帧 X/R0 两笔、末轮 q3 前的四笔最终 Z（末帧 U 留在寄存器中））；p2 门 = 门值 - 1。
        constexpr int kP01Wait = (Q == 0)   ? 10
                                 : (Q == 1) ? (kLast ? 7 : 9)
                                 : (Q == 2) ? (kLast ? 4 : 6)
                                            : (kLast ? 5 : 3);
        constexpr int kP2Wait = kP01Wait - 1;
        // 1) A：q0..q2 前面还有两个年轻请求（下一段的两条）⇒ LGKM2；q3 是末段 ⇒ LGKM0。
        u32x2 a_lo;
        u32x2 a_hi;
        if constexpr (Q == 0)
        {
          // q0 的 4 条 MMAC 直接吃 raw 半片：两个等待门与 MMAC 同一 asm。
          mmac_q0_p01_direct<2, kP01Wait>(a_raw[kBank][0], a_raw[kBank][1], fn_raw[kFnSlot][0],
                                          fn_raw[kFnSlot][1], acc0);
          a_lo = a_raw[kBank][0];
          a_hi = a_raw[kBank][1];
        }
        else
        {
          if constexpr (Q == 3)
            ready_lgkm_a<0>(a_raw[kBank][0], a_raw[kBank][1], a_lo, a_hi);
          else
            ready_lgkm_a<2>(a_raw[kBank][0], a_raw[kBank][1], a_lo, a_hi);
          // 2) Fn p0/p1 的 VM 门。
          u32x2 p0_lo, p0_hi, p1_lo, p1_hi;
          ready_vm_fn2<kP01Wait>(fn_raw[kFnSlot][0], fn_raw[kFnSlot][1], p0_lo, p0_hi, p1_lo, p1_hi);
          const BF16P16Pair p0 = {__builtin_bit_cast(bf16x4, p0_lo), __builtin_bit_cast(bf16x4, p0_hi)};
          const BF16P16Pair p1 = {__builtin_bit_cast(bf16x4, p1_lo), __builtin_bit_cast(bf16x4, p1_hi)};
          const bf16x4 pa_lo4 = __builtin_bit_cast(bf16x4, a_lo);
          const bf16x4 pa_hi4 = __builtin_bit_cast(bf16x4, a_hi);
          acc0 = mmac_bf16_16x16x16(pa_lo4, p0.half0, acc0);
          acc0 = mmac_bf16_16x16x16(pa_lo4, p1.half0, acc0);
          acc0 = mmac_bf16_16x16x16(pa_hi4, p0.half1, acc0);
          acc0 = mmac_bf16_16x16x16(pa_hi4, p1.half1, acc0);
        }
        const bf16x4 a_lo4 = __builtin_bit_cast(bf16x4, a_lo);
        const bf16x4 a_hi4 = __builtin_bit_cast(bf16x4, a_hi);
        // 3) Fn p2 的 VM 门。
        u32x2 p2_lo, p2_hi;
        ready_vm_fn1<kP2Wait>(fn_raw[kFnSlot][2], p2_lo, p2_hi);
        const BF16P16Pair p2 = {__builtin_bit_cast(bf16x4, p2_lo), __builtin_bit_cast(bf16x4, p2_hi)};
        // 末帧在 q2 写出四路 Z，q3 等待 Fn 时允许这四笔写和 p2 在飞。
        if constexpr (Q == 2 && kLast)
        {
          store_z(zval[0], res_soff + 0u * route_bytes);
          store_z(zval[1], res_soff + 1u * route_bytes);
          store_z(zval[2], res_soff + 2u * route_bytes);
          store_z(zval[3], res_soff + 3u * route_bytes);
        }
        acc1 = mmac_bf16_16x16x16(a_lo4, p2.half0, acc1);
        acc1 = mmac_bf16_16x16x16(a_hi4, p2.half1, acc1);
        // 5) 回填：q0 末尾发下一帧的 X/R0 两笔，q1 末尾只补 A3。
        if constexpr (Q == 0 && !kLast)
        {
          // 下一帧的 X 与 R0 都直接预取进 VGPR，位置与请求数不变。
          read_xr(x_pre, x_rsrc, x_soff + 256u, x_voff);
          read_xr(r0_pre, res_rsrc, res_soff + 256u, res_voff);
        }
        if constexpr (Q < 2)
        {
          ds_read_b64_asm(za_addr(Q + 2, 0), a_raw[kBank][0]);
          ds_read_b64_asm(za_addr(Q + 2, 1), a_raw[kBank][1]);
        }
      };
      do_q(std::integral_constant<int, 0>{});
      do_q(std::integral_constant<int, 1>{});
      do_q(std::integral_constant<int, 2>{});
      do_q(std::integral_constant<int, 3>{});

      // 本轮结束：回收 Z 平面，发下一帧的 R1
      if constexpr (!kLast)
      {
        // q3 的 LGKM0 已结清本 wave A 的八读；回收 barrier 之间保持无新 DS，
        // 在 VM 侧保留预取的 X/R0。
        drain_lgkm_pinned();
        sync_only_pinned();
        read_r_lds(res_rsrc, res_soff + 256u + route_bytes, res_voff, wave_lds + 1u * kFullHStreamBytes);
      }
    };

    // H 循环：首帧、接收稳态、末帧各用编译期标记，回边只决定轮数。
    // 每轮结束后把本帧 Z（shifted 还有 U）落成下一帧的延迟写回片；帧 0 的片必须
    // 在帧 1 之前落好，否则帧 1 会把未初始化的寄存器写进 global。

    auto latch_prev = [&]()
    {
#pragma unroll
      for (int r = 0; r < kNumRoutes; ++r) zprev[r] = zval[r];
      uprev = uval;
    };

    run_frame(std::true_type{}, std::false_type{}, 0);
    latch_prev();
    // 接收轮 1..kFrames-2：前 K 轮把上一帧的 U 收进固定槽（第 K 轮之后 kept[i] = 物理帧 i）。
    // 所有稳态轮共用一个 H128 帧体 —— 槽位轮换与「跳过旧 U 写回」都是波内统一、按帧号的
    // 运行期条件，不复制帧体（main 体复制次数是资源与 I-cache 的主要代价）。
#pragma unroll 1
    for (int c = 1; c < kFrames - 1; ++c)
    {
      // 前 28 帧拆成四段，只轮换当前 7 帧。满段后槽位顺序与原来一致。
      auto save7 = [&](auto tag)
      {
        constexpr int first = decltype(tag)::value;
#pragma unroll
        for (int i = 0; i < 6; ++i) kept[first + i] = kept[first + i + 1];
        kept[first + 6] = uprev;
      };
      if (c <= 7)
        save7(std::integral_constant<int, 0>{});
      else if (c <= 14)
        save7(std::integral_constant<int, 7>{});
      else if (c <= 21)
        save7(std::integral_constant<int, 14>{});
      else if (c <= 28)
        save7(std::integral_constant<int, 21>{});
      if (c >= kFrames - 3) ds_write_b128_asm(extra_addr + (c - (kFrames - 3)) * 4096u, uprev);
      run_frame(std::false_type{}, std::false_type{}, c);
      latch_prev();
    }
    ds_write_b128_asm(extra_addr + 8192u, uprev);
    run_frame(std::false_type{}, std::true_type{}, kFrames - 1);

    // tile1 的 hi/lo 折叠
    {
      const F32x4Parts t = {acc1};
      acc1 = fp32x4{t.f[0] + t.f[2], t.f[1] + t.f[3], 0.0f, 0.0f};
    }

    // ACC 发布：两块 ACC，L0 → 会合
    // 本 wave 的两片 ACC 落在块 0 / 块 1 的 route w：consumer wave w 的 A 读只碰各块的
    // route w（q3 的 L0 已交出自己的最后一次 A 读），其他 wave 读的是别的 route。
    ds_write_b128_asm(acc_wr0, __builtin_bit_cast(u32x4, acc0));
    ds_write_b128_asm(acc_wr1, __builtin_bit_cast(u32x4, acc1));
    // shifted 的 sq_z / sq_u 都留在 wave 内（末帧已算好），不再写入门控表。
    drain_lgkm_pinned();
    sync_only_pinned();

    // ACC 八读（L4 交 tile0、L0 交 tile1）；四条 gate 参数排在八读之后、L4 之前
    // 参数地址与描述符在八读前备好，ACC 等门期间只发这四笔 VM。
    // 立即数与紧凑布局的读写配对由这里的静态断言守住。
    static_assert(kFullHAcc0Base + 0 * kFullHStreamBytes == 0x0000 &&
                      kFullHAcc0Base + 1 * kFullHStreamBytes == 0x0400 &&
                      kFullHAcc0Base + 2 * kFullHStreamBytes == 0x0800 &&
                      kFullHAcc0Base + 3 * kFullHStreamBytes == 0x0c00 &&
                      kFullHAcc1Base + 0 * kFullHStreamBytes == 0x1000 &&
                      kFullHAcc1Base + 1 * kFullHStreamBytes == 0x1400 &&
                      kFullHAcc1Base + 2 * kFullHStreamBytes == 0x1800 &&
                      kFullHAcc1Base + 3 * kFullHStreamBytes == 0x1c00,
                  "ACC 八读立即数与紧凑布局不一致");
    const float *const param_scale_comb = p.mix_scales + 2;
    const float *const param_base_comb = p.mix_bases + kCombStart + e;
    const float *const param_scale_pp = p.mix_scales + (e >> 2);
    const float *const param_base_pp = p.mix_bases + e;
    uint32_t acc_r[8];
    issue_acc8_reduce_flat_imm(acc_rd_base, acc_r);
    float mix_scale2;
    float mix_base_comb;
    float mix_scale_pp = 0.0f;
    float mix_base_pp = 0.0f;
    // 两条全 wave dword 读 + 两条（e<8）dword 读；无需为三个 scale 读第四个 float。
    gld_dword_pinned(param_scale_comb, mix_scale2);
    gld_dword_pinned(param_base_comb, mix_base_comb);
    if (e < 2 * kNumRoutes)
    {
      gld_dword_pinned(param_scale_pp, mix_scale_pp);
      gld_dword_pinned(param_base_pp, mix_base_pp);
    }
    float proj0;
    float proj1;
    // tile0 的 L4 → 四路 FP32 加法（原 helper 的括号顺序）→ 写表；tile1 的 L0 随后交出。
    finish_acc8_reduce_imm<4>(acc_r, proj0, proj1);

    // 投影表发布：row = l&15，proj0 写 4*w+(l>>4)，proj1 只由 w<2 写 16+4*w+(l>>4)

    // 结束（最后一次系数读取全部交出），覆盖安全。
    ds_write_b32_pinned(full_h_gate_addr(gate_lds, row_mma, 4 * wave + col),
                        __builtin_bit_cast(uint32_t, proj0));
    if (wave < 2)
      ds_write_b32_pinned(full_h_gate_addr(gate_lds, row_mma, 16 + 4 * wave + col),
                          __builtin_bit_cast(uint32_t, proj1));
    drain_lgkm_pinned();
    sync_only_pinned();

    // 尾部按 token 访问连续的 512 列，每个 lane 负责 16 字节。
    const int tail_voff = 16 * lane;
    // 逻辑段 0..6 留在 VGPR，7 对应末段，8..13 对应 H7168 的实际段 7..12。
    auto physical = [&](int j)
    {
      if constexpr (kSeg > 8) return j == 7 ? kSeg - 1 : (j > 7 ? j - 1 : j);
      return j;
    };
    auto y_soff_k = [&](int k, int j)
    {
      j = physical(j);
      return 2u * static_cast<unsigned>((4 * wave + k) * hidden + 512 * j);
    };
    auto n_soff_j = [&](int j) { return static_cast<unsigned>(1024 * physical(j)); };

    u32x4 late[3];
#pragma unroll
    for (int f = 0; f < 3; ++f) issue_ds_b128_1(extra_addr + 4096u * f, late[f]);
    // 门控表中 comb 由全部 lane 读取，pre/post 仅由 e < 8 的 lane 读取。

    u32x4 first_u;
    u32x4 nbuf[2];
    u32x4 ybuf[2];
    constexpr int kSfCols = kHidden / 128;
    constexpr int kPitch = kSfCols + 1;
    static_assert(4 * kPitch * sizeof(int) <= 1024);
    // late[] 读取完成后复用本 wave 的第一片 1 KiB。行尾多一字以错开 bank。
    auto sf_addr = [&](int tok, int c) {
      return arena_lds + 18432u + (tok >> 2) * 1024u + ((tok & 3) * kPitch + c) * 4u;
    };
    auto fp8_dst = [&](int k, int j) {
      return p.y_fp8 + static_cast<int64_t>(m_base + 4 * wave + k) * hidden +
             512 * physical(j) + 8 * lane;
    };
    auto encode = [&](u32x4 y, int k, int j) {
      const Bf16x8Bits bits = {__builtin_bit_cast(bf16x8, y)};
      uint2 packed;
      const uint32_t sf = encode_fp8_word<true>(packed, bits.s, lane);
      if (e == 0)
      {
        const int c = physical(j) * 4 + col;
        ds_write_b32_pinned(sf_addr(4 * wave + k, c), sf);
      }
      return packed;
    };
    auto emit_local = [&](u32x4 y, int k, int j) {
      store_final(y, y_rsrc, y_soff_k(k, j), tail_voff);
      if constexpr (kFp8) store_fp8_pair(fp8_dst(k, j), encode(y, k, j));
    };
    u32x4 draw_u[2];               // LDS 段的 U 读回（token 级乒乓）
    const int gate_row = prod_row; // 4*w + (l>>4)
    uint32_t r_comb = 0;
    uint32_t r_pp = 0;
    ds_read_b32_pinned(full_h_gate_addr(gate_lds, gate_row, kCombStart + e), r_comb);
    if (e < 2 * kNumRoutes) ds_read_b32_pinned(full_h_gate_addr(gate_lds, gate_row, e), r_pp);
    // 只允许最后四笔门控参数读取在飞，确保本 wave 暂存在 Y 的 U 已写完。

    vm_wait_keep4f<4>(mix_scale2, mix_base_comb, mix_scale_pp, mix_base_pp);

    if constexpr (kGlobalSegs == 0)
      buf_load_x4_pinned(nbuf[0], rms_rsrc, n_soff_j(7), tail_voff);
    else
      // 从最后一个暂存段开始读 U 与权重。
      buf_load_pair2(first_u, nbuf[0], y_rsrc, y_soff_k(0, kSeg - 1), rms_rsrc, n_soff_j(kSeg - 1),
                     tail_voff);
    // 同时等门控表和末段三帧 U 的 LDS 读取完成。
    gate_lgkm0_pinned(r_comb, r_pp);
    vm_wait_keep4f<(kGlobalSegs == 0 ? 1 : 2)>(mix_scale2, mix_base_comb, mix_scale_pp, mix_base_pp);

    constexpr bool kRoll = kGlobalSegs == 6;
    u32x4 ahead[3];
    if constexpr (kRoll)
    {
#pragma unroll
      for (int k = 1; k < 4; ++k)
        buf_load_x4_pinned(ahead[k - 1], y_rsrc, y_soff_k(k, kSeg - 1), tail_voff);
    }
    // 偶数归约槽给 Z，奇数归约槽给 U。每个 16-lane 子组对应一个 token。
    const float sq_z = __shfl_sync(kAllLanes, sq_total, (lane & ~15) + 14, 64);

    // 门控算术：rstd 用 sq_z；pre/post 的 sigmoid、comb 的 Sinkhorn 沿用 reduce
    const float rstd = rsqrtf(sq_z / static_cast<float>(kNumRoutes * hidden) + p.hc_norm_eps);
    const float comb_logit = __uint_as_float(r_comb) * rstd * mix_scale2 + mix_base_comb;
    const float comb_val =
        sinkhorn_wave_value<0, true>(comb_logit, p.num_sinkhorn_iters, p.sinkhorn_eps);
    float pre_val = 0.0f;
    float post_val = 0.0f;
    if (e < 2 * kNumRoutes)
    {
      const float logit = __uint_as_float(r_pp) * rstd * mix_scale_pp + mix_base_pp;
      if (e < kNumRoutes)
        pre_val = sigmoidf_exact(logit) + p.hc_pre_eps;
      else
        post_val = sigmoidf_exact(logit) * p.hc_post_scale;
    }

    // 四个 token 共享同一段权重，各自使用独立的归一化系数。
    float ns_tok[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
#pragma unroll
      for (int k_ = 0; k_ < 4; ++k_) ns_tok[k_] = __shfl_sync(kAllLanes, r_u, 16 * k_ + 15, 64);
    }

    auto do_norm_shifted = [&](auto kk_tag, const u32x4 &uv, auto bank_tag)
    {
      constexpr int kk = decltype(kk_tag)::value;
      constexpr int kBank = decltype(bank_tag)::value;
      const Bf16x8Bits uu = {__builtin_bit_cast(bf16x8, uv)};
      const Bf16x8Bits ww = {__builtin_bit_cast(bf16x8, nbuf[kBank])};
      const float ns = ns_tok[kk];
      Bf16x8Bits out;
      convert_bf16_rne<8, tail_bf16_rne>(
          [&](int i) {
            const float uf = bf16_bits_to_f32(uu.s[i]);
            const float wf = bf16_bits_to_f32(ww.s[i]);
            return (uf * ns) * (wf * p.rmsnorm_scale);
          },
          [&](int i, uint16_t bits) { out.s[i] = bits; });
      ybuf[kk & 1] = __builtin_bit_cast(u32x4, out.v);
    };

    // 每个 wave 使用独立的 4 KiB 交换区，不需要跨 wave 同步。
    // 生产侧：lane 16k+e 的第 f 帧 16 B 落在 token 行 k、帧片 f、hidden 8e；
    // 消费侧：token k 的 lane l 读 token 行 k、hidden 8l（帧片 l>>4、e = l&15）。
    // 读写两端都是 16 B 对齐，单份 4 KiB 周转、无跨 wave 交叉。
    const unsigned u_wr = wave_lds + static_cast<unsigned>(col) * kFullHStreamBytes + 16u * e;
    const unsigned u_rd = wave_lds + lane16;

    auto stage_last_segment = [&]()
    {
      asm volatile("" : "+v"(late[0]), "+v"(late[1]), "+v"(late[2])::"memory");
      ds_write_u4_plain(u_wr, late[0], late[1], late[2], uval);
    };

    // 组间周转：L0 交出上一组最后一条 D 读 → 四片发布 → 交出旧 D 的两个 half（同一块，
    // 使最后 token 的算术不会被提到四写之前）。
    auto stage_group_after_l0 = [&](auto jj_tag, const u32x4 &d_old, u32x2 &o_lo, u32x2 &o_hi)
    {
      constexpr int jj = decltype(jj_tag)::value;
      ds_write_u4_after_l0(u_wr, kept[4 * jj + 0], kept[4 * jj + 1], kept[4 * jj + 2], kept[4 * jj + 3],
                           d_old, o_lo, o_hi);
    };

    // 先读下一个 token，再等当前 token。覆盖交换区前必须等旧段最后一次读完成。
    auto run_lds_seg = [&](auto j_tag, int index = -1)
    {
      // 8、9 表示循环内的偶数段和奇数段，0 到 7 供纯 BF16 静态展开。
      constexpr int tag = decltype(j_tag)::value;
      const int j = tag < 8 ? tag : index;
      constexpr int kBank = 1 - (tag & 1);
      const int jn = j - 1;
      auto rel = [&](auto kk_tag, auto g_tag)
      {
        constexpr int kk = decltype(kk_tag)::value;
        constexpr int kg = decltype(g_tag)::value;
        const u32x4 raw = draw_u[kk & 1];
        const u32x2 rlo = __builtin_shufflevector(raw, raw, 0, 1);
        const u32x2 rhi = __builtin_shufflevector(raw, raw, 2, 3);
        u32x2 ulo, uhi;
        ready_lgkm_a<kg>(rlo, rhi, ulo, uhi);
        do_norm_shifted(kk_tag, u32x4{ulo[0], ulo[1], uhi[0], uhi[1]},
                        std::integral_constant<int, kBank>{});
      };
      auto step = [&](auto kk_tag)
      {
        constexpr int kk = decltype(kk_tag)::value;
        // 1) 先发下一条 D（k<3）或下一段的权重（k==3）
        if constexpr (kk < 3)
          issue_ds_b128_1(u_rd + 1024u * static_cast<unsigned>(kk + 1), draw_u[(kk + 1) & 1]);
        else if (j != 0)
          buf_load_x4_pinned(nbuf[1 - kBank], rms_rsrc, n_soff_j(jn), tail_voff);
        // 2) 再发上一步的 Y store（跨段时是上一段的 k=3）
        if constexpr (kk > 0)
          emit_local(ybuf[(kk - 1) & 1], kk - 1, j);
        else if (j != 7)
          emit_local(ybuf[1], 3, j + 1);
        // 3) 门与计算
        if constexpr (kk < 3)
        {
          if constexpr (kk == 0 && tag != 9)
          {
            vm_wait_keep1<(tag == 7 ? (kRoll ? 4 : 0) : (kFp8 ? 4 : 2))>(nbuf[kBank]);
          }
          rel(kk_tag, std::integral_constant<int, 1>{});
        }
        else if (j == 0)
        {
          // 末段：没有后继组；L0 交出最后一条 D 读后直接算 Y(0,3)。
          rel(kk_tag, std::integral_constant<int, 0>{});
        }
        else
        {
          // 旧组最后一条读完成后才能覆写交换区；四写与旧 D3 的 relay 在同一块里。
          u32x2 ulo, uhi;
          auto publish = [&](auto group) { stage_group_after_l0(group, draw_u[1], ulo, uhi); };
          if constexpr (tag == 0)
            return;
          else if constexpr (tag < 8)
            publish(std::integral_constant<int, tag - 1>{});
          else
          {
            constexpr int odd = 1 - (tag & 1);
            if (j == 7) publish(std::integral_constant<int, 6>{});
            else if (j >= 5) publish(std::integral_constant<int, 4 + odd>{});
            else if (j >= 3) publish(std::integral_constant<int, 2 + odd>{});
            else publish(std::integral_constant<int, odd>{});
          }
          do_norm_shifted(kk_tag, u32x4{ulo[0], ulo[1], uhi[0], uhi[1]},
                          std::integral_constant<int, kBank>{});
          // 新组发布门 + 下一段首条 DS 读（同块）；ybuf[1] 作为显式依赖钉住 Y3 算术。
          ds_wait0_read_b128(u_rd, ybuf[1], draw_u[0]);
          // 偶数段返回循环头之前，只有一对输出在权重读之后发射。
          // 先交付权重与下一段首片 U，防止循环边上的寄存器复制早于异步读完成。
          if constexpr (tag == 8)
          {
            u32x4 next;
            asm volatile("s_waitcnt vmcnt(2) lgkmcnt(0)\n\t"
                         "v_mov_b32 %0, %4\n\t"
                         "v_mov_b32 %1, %5\n\t"
                         "v_mov_b32 %2, %6\n\t"
                         "v_mov_b32 %3, %7"
                         : "=&v"(next[0]), "=&v"(next[1]), "=&v"(next[2]), "=&v"(next[3])
                         : "v"(nbuf[0][0]), "v"(nbuf[0][1]), "v"(nbuf[0][2]), "v"(nbuf[0][3])
                         : "memory");
            nbuf[0] = next;
          }
        }
      };
      step(std::integral_constant<int, 0>{});
      step(std::integral_constant<int, 1>{});
      step(std::integral_constant<int, 2>{});
      step(std::integral_constant<int, 3>{});
    };

    {
      if constexpr (kRoll)
      {
        // H7168 的 6 个暂存段按逆序处理。每个 token 算完才复用其寄存器，先补取下一段的 U，再写当前 Y。
        if constexpr (kFp8)
        {
          // 首段 U 和 N 已在门控前发出。进入循环前交出所有输入，避免回边搬运未完成的读。
          asm volatile("s_waitcnt vmcnt(0)" : "+v"(first_u), "+v"(ahead[0]), "+v"(ahead[1]),
                       "+v"(ahead[2]), "+v"(nbuf[0]) : : "memory");
#pragma unroll 1
          for (int g = 13; g >= 8; --g)
          {
            u32x4 next_n;
            auto one = [&](auto kt)
            {
              constexpr int k = decltype(kt)::value;
              auto &v = [&]() -> u32x4 & {
                if constexpr (k == 0) return first_u;
                else return ahead[k - 1];
              }();
              do_norm_shifted(kt, v, std::integral_constant<int, 0>{});
              if (g > 8) buf_load_x4_pinned(v, y_rsrc, y_soff_k(k, g - 1), tail_voff);
              if constexpr (k == 0)
                buf_load_x4_pinned(next_n, rms_rsrc, n_soff_j(g - 1), tail_voff);
              emit_local(ybuf[k & 1], k, g);
            };
            one(std::integral_constant<int, 0>{});
            one(std::integral_constant<int, 1>{});
            one(std::integral_constant<int, 2>{});
            one(std::integral_constant<int, 3>{});
            // 常规段最后读 U3，末段只读 N7。最后两笔写均为 token 3 的 BF16 和 FP8。
            asm volatile("s_waitcnt vmcnt(2)" : "+v"(first_u), "+v"(ahead[0]), "+v"(ahead[1]),
                         "+v"(ahead[2]), "+v"(next_n) : : "memory");
            nbuf[0] = next_n;
          }
          nbuf[1] = nbuf[0];
        }
        else
        {
          auto issue = [&](int g, auto first_tag, auto last_tag)
          {
            constexpr bool first = decltype(first_tag)::value;
            constexpr bool last = decltype(last_tag)::value;
            u32x4 next_n;
            auto token = [&](auto kt)
            {
              constexpr int k = decltype(kt)::value;
              auto &v = [&]() -> u32x4 &
              {
                if constexpr (k == 0)
                  return first_u;
                else
                  return ahead[k - 1];
              }();
              // 首轮后缀 3/5/6/7；中段取保守门；末段仅追加 N7 及前 k 笔 Y，后缀为 7/7/6/5。
              constexpr int keep = first ? (k == 0 ? 3 : 4 + k) : (k == 0 ? 7 : (last ? 8 - k : 8));
              if constexpr (k == 0)
                vm_wait_keep2<keep>(v, nbuf[0]);
              else
                vm_wait_keep1<keep>(v);
              do_norm_shifted(kt, v, std::integral_constant<int, 0>{});
              if constexpr (!last) buf_load_x4_pinned(v, y_rsrc, y_soff_k(k, g - 1), tail_voff);
              if constexpr (k == 0)
              {
                if constexpr (last)
                  buf_load_x4_pinned(nbuf[1], rms_rsrc, n_soff_j(7), tail_voff);
                else
                  buf_load_x4_pinned(next_n, rms_rsrc, n_soff_j(g - 1), tail_voff);
              }
              store_final(ybuf[k & 1], y_rsrc, y_soff_k(k, g), tail_voff);
            };
            token(std::integral_constant<int, 0>{});
            token(std::integral_constant<int, 1>{});
            token(std::integral_constant<int, 2>{});
            token(std::integral_constant<int, 3>{});
            if constexpr (!last)
            {
              vm_wait_keep1<7>(next_n);
              nbuf[0] = next_n;
            }
          };
          issue(13, std::true_type{}, std::false_type{});
#pragma unroll 1
          for (int g = 12; g > 8; --g) issue(g, std::false_type{}, std::false_type{});
          issue(8, std::false_type{}, std::true_type{});
        }
        stage_last_segment();
        drain_lgkm_pinned();
        issue_ds_b128_1(u_rd, draw_u[0]);
        vm_wait_keep1<4>(nbuf[1]);
        nbuf[0] = nbuf[1];
      }
      else
      {
        stage_last_segment();
        drain_lgkm_pinned();
        issue_ds_b128_1(u_rd, draw_u[0]);
      }
      // 双输出按奇偶两段复用四轮，kept 仍按编译期常量访问。
      if constexpr (kFp8)
      {
        if constexpr (!kRoll) vm_wait_keep1<0>(nbuf[0]);
        asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(draw_u[0]) : : "memory");
#pragma unroll 1
        for (int j = 7; j >= 1; j -= 2)
        {
          run_lds_seg(std::integral_constant<int, 9>{}, j);
          run_lds_seg(std::integral_constant<int, 8>{}, j - 1);
        }
      }
      else
      {
        run_lds_seg(std::integral_constant<int, 7>{});
        run_lds_seg(std::integral_constant<int, 6>{});
        run_lds_seg(std::integral_constant<int, 5>{});
        run_lds_seg(std::integral_constant<int, 4>{});
        run_lds_seg(std::integral_constant<int, 3>{});
        run_lds_seg(std::integral_constant<int, 2>{});
        run_lds_seg(std::integral_constant<int, 1>{});
        run_lds_seg(std::integral_constant<int, 0>{});
      }
      // 整个尾段的最后一个 Y 单独发（s_last = 4*(kSeg-1)+3，bank = 1）。
      emit_local(ybuf[1], 3, 0);
    }

    if constexpr (kFp8)
    {
      // 全 CTA 发布 SF。col 按列连续写 16 个 token，routed 按行写，shared 使用物理行号。
      drain_lgkm_pinned();
      sync_only_pinned();
      for (int i = tid; i < 16 * kSfCols; i += kNumThreads)
      {
        const bool column = p.gemm_sf != nullptr;
        const int t = column ? i % 16 : i / kSfCols;
        const int c = column ? i / 16 : i % kSfCols;
        uint32_t word;
        ds_read_b32_pinned(sf_addr(t, c), word);
        const int row = m_base + t;
        drain_lgkm_pinned();
        if (column)
          store_full_sf(p.gemm_sf + int64_t(c) * p.gemm_stride + row, word);
        else
        {
          store_full_sf(p.routed_sf + int64_t(row) * kSfCols + c, word);
          store_full_sf(p.shared_sf + int64_t(c) * p.shared_stride + extra_sf_row(row, p.block_m), word);
        }
      }
    }

    // 四个 token 的 Y 全部发出后，写回门控结果。
    {
      const int64_t t_lane = static_cast<int64_t>(m_base + prod_row);
      if (e < kNumRoutes) gst_partial1(p.new_prev_mix + t_lane * kNumRoutes + e, pre_val);

      if (e >= kNumRoutes && e < 2 * kNumRoutes)
        gst_partial1(p.new_post_mix + t_lane * kNumRoutes + (e - kNumRoutes), post_val);
      gst_partial1(p.new_comb_mix + t_lane * (kNumRoutes * kNumRoutes) + e, comb_val);
    }

    // 收口：最终输出与门控 store 一并交出（V0），再返回
    vm_drain0_pinned();
  }

  void mega_mhc_launch_full_h(const MegaMhcLaunchArgs &a)
  {
    if (a.pack_fn) pack_fn_only(a);
    FullHFusedParams fp{};
    fp.y_fp8 = static_cast<uint8_t *>(a.y_fp8);
    fp.gemm_sf = static_cast<int *>(a.y_gemm_sf);
    fp.shared_sf = static_cast<int *>(a.y_shared_sf);
    fp.routed_sf = static_cast<int *>(a.y_routed_sf);
    fp.gemm_stride = a.gemm_sf_stride1;
    fp.shared_stride = a.shared_sf_stride1;
    fp.block_m = a.shared_sf_block_m;
    fp.x = reinterpret_cast<const bf16 *>(a.x);
    fp.residual = reinterpret_cast<const bf16 *>(a.residual);
    fp.post_mix = reinterpret_cast<const float *>(a.post_mix);
    fp.comb_mix = reinterpret_cast<const float *>(a.comb_mix);
    fp.prev_mix = reinterpret_cast<const float *>(a.prev_mix);
    fp.fn_packed = reinterpret_cast<const bf16 *>(a.fn_packed);
    fp.new_residual = reinterpret_cast<bf16 *>(a.new_residual);
    fp.y_io = reinterpret_cast<bf16 *>(a.u_io);
    fp.mix_scales = reinterpret_cast<const float *>(a.mix_scales);
    fp.mix_bases = reinterpret_cast<const float *>(a.mix_bases);
    fp.rmsnorm_weight = reinterpret_cast<const bf16 *>(a.rmsnorm_weight);
    fp.new_prev_mix = reinterpret_cast<float *>(a.new_prev_mix);
    fp.new_post_mix = reinterpret_cast<float *>(a.new_post_mix);
    fp.new_comb_mix = reinterpret_cast<float *>(a.new_comb_mix);
    fp.num_sinkhorn_iters = a.num_sinkhorn_iters;
    fp.hc_norm_eps = a.hc_norm_eps;
    fp.hc_pre_eps = a.hc_pre_eps;
    fp.hc_post_scale = a.hc_post_scale;
    fp.sinkhorn_eps = a.sinkhorn_eps;
    fp.rmsnorm_eps = a.rmsnorm_eps;
    fp.rmsnorm_scale = a.rmsnorm_scale;
    const dim3 grid(a.num_tokens / kBlockM16);
    const auto stream = reinterpret_cast<hipStream_t>(a.stream);
    if (a.y_fp8 && a.hidden == 4096)
      mega_mhc_main_m16_full_h_fused_kernel<4096, true><<<grid, kNumThreads, 0, stream>>>(fp);
    else if (a.y_fp8)
      mega_mhc_main_m16_full_h_fused_kernel<7168, true><<<grid, kNumThreads, 0, stream>>>(fp);
    else if (a.hidden == 4096)
      mega_mhc_main_m16_full_h_fused_kernel<4096, false><<<grid, kNumThreads, 0, stream>>>(fp);
    else
      mega_mhc_main_m16_full_h_fused_kernel<7168, false><<<grid, kNumThreads, 0, stream>>>(fp);
  }
}  // namespace deepgemm::mega_mhc
