// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// mega_mhc 的默认 main kernel：post-mix、投影与 partial 发布。
#pragma once

#include <type_traits>

#include "mega_mhc_common.cuh"
#include "mega_mhc_intrinsics.cuh"
#include "mega_mhc_math.cuh"

namespace deepgemm::mega_mhc
{
  // 完整 M32 块的特化实例省略 token 尾块检查。
  template <int kShifted, bool kFullTokens>
  static __global__ void __launch_bounds__(kNumThreads)
      mega_mhc_main_kernel(const MainParams p)
  {
    static_assert(kShifted == 0 || kShifted == 1);
    constexpr bool is_shifted = (kShifted != 0);
    const int hidden = p.hidden;
    // arena 必须位于 LDS 首地址，下方 RX 和 Z 的字节偏移以零为基址。
    __shared__ __align__(16) uint8_t arena[kArenaBytes];
    // Z 的阶段视图：保留 XOR swizzle（z_swz_row_phase）。
    // ACC 的阶段视图：partial 收尾时 RX 已退出生命周期，ACC 接管 RX0 的前 8 KiB；
    // 地址含义 [生产 wave][N tile][lane*4+element]，两组 M16 逐组复用。

    // 完整 CTA 与尾块 CTA 共用 LDS 分配。只有尾块 CTA 需要屏蔽越界 token。
    auto run_main = [&](auto full_tag) {
      constexpr bool kFullBlock = decltype(full_tag)::value;
      const int m_block = blockIdx.x;
      const int split = blockIdx.y;
      const int tid = threadIdx.x;
      const int wave = tid >> 6;
      const int lane = tid & 63;
      const int row = lane & 15;
      const int col = lane >> 4;

      const int m_base = m_block * kBlockM;
      const int tokens = kFullBlock ? kBlockM : min(kBlockM, p.num_tokens - m_base);
      const int h_per_split = p.hidden / p.num_splits;
      const int h_begin = split * h_per_split;
      const int chunks = h_per_split / kChunkH;

      // post-mix 的所有权：每个线程负责一个 token 和 4 个连续 hidden 列
      const int own_token = tid / kThreadsPerToken;
      const int own_col = (tid % kThreadsPerToken) * 4;
      const bool own_active = kFullBlock || own_token < tokens;

      // ---- wave 均匀项：soffset 侧显式声明均匀性 --------------------------------
      const int wave_u = __builtin_amdgcn_readfirstlane(wave);
      // 本 wave 是否有有效生产 lane。own_token = wave*8 + lane/8 ⇒ 「本 wave 至少有一个
      // 活跃 lane」等价于 wave*kThreadsPerToken < tokens，与 lane 无关（wave 均匀）。
      const bool prod_wave = kFullBlock || (wave_u * kThreadsPerToken < tokens);

      // ---- buffer 资源描述符：整块只建一次，常驻 SGPR（每个 4 个 SGPR）------------
      // m_block 的元素偏移并进 64 位基址，32 位 soffset 只承担 wave / chunk 部分。
      const BufRsrc res_rsrc =
          make_buffer_rsrc(p.residual + static_cast<int64_t>(m_base) * kNumRoutes * hidden);
      BufRsrc nres_rsrc;
      const BufRsrc x_rsrc = make_buffer_rsrc(p.x + static_cast<int64_t>(m_base) * hidden);
      BufRsrc u_rsrc;
      BufRsrc fn_rsrc;

      // ---- lane 项（voffset）与 wave 项 -----------------------------------------
      // 本 lane 负责的 token 在 wave 内的序号 u = lane/8；四个连续 bf16 = 8 B。
      const int u_lane = lane >> 3;
      const int v_lane = (lane & 7) * 8;
      const int voff_res = 2 * u_lane * kNumRoutes * hidden + v_lane;
      const int voff_x = 2 * u_lane * hidden + v_lane;
      // 打包写回的 per-lane 量：g = token、o = lane 奇偶（决定 route）、s = 8 列片。
      const int pk_g = lane >> 3;
      const int pk_s = (lane & 7) >> 1;
      const int voff_z0 = 2 * (4 * pk_g + (lane & 1)) * hidden + 16 * pk_s;
      const int voff_z1 = voff_z0 + 4 * hidden;
      // Fn 的 packed 布局：一个 wave 只负责 route = wave；每个 operand 每 lane 16 B。
      constexpr int kP16RouteBytes = kNumRoutes == 1 ? 0 : kPackedFnRouteBytes;
      int voff_fn;
      const unsigned soff_res_wave =
          2u * static_cast<unsigned>(wave_u * 8) * static_cast<unsigned>(kNumRoutes * hidden);
      const unsigned soff_x_wave =
          2u * static_cast<unsigned>(wave_u * 8) * static_cast<unsigned>(hidden);

      // ---- Z / ACC / RX 的 LDS 字节地址（arena 阶段视图）----------------
      const unsigned arena_lds = static_cast<unsigned>(reinterpret_cast<uint64_t>(&arena[0]));
      unsigned z_lds;
      float (*acc_smem)[2][256] = reinterpret_cast<float (*)[2][256]>(&arena[0]);
      const unsigned rx_wave_off = static_cast<unsigned>(wave_u) * kRxWaveBytes;
      const unsigned rx_lane_off = static_cast<unsigned>(lane) * 8u;
      int z_swz_own;
      int z_own_row;
      unsigned za_m0_lo, za_m0_hi, za_m1_lo, za_m1_hi;

      float post[kNumRoutes];
      float comb[kNumRoutes][kNumRoutes];
      float pre[kNumRoutes];
      // 完整块实例里 mix 的下标就是本 lane 的 token，不需要再钳位。
      const int mix_token = kFullBlock
                                ? m_base + own_token
                                : min(m_base + own_token, p.num_tokens - 1);
      const int64_t token = mix_token;
      const float *post_src = p.post_mix + token * kNumRoutes;
      const float *pre_src =
          (p.prev_mix != nullptr ? p.prev_mix : p.post_mix) + token * kNumRoutes;
      const float *comb_src = p.comb_mix + token * (kNumRoutes * kNumRoutes);

      float sqr_acc = 0.0f;
      float squ_acc = 0.0f;
      // 每个 (M 组, N tile) 一个累加器：同一份 B fragment 喂两个 M 组。
      static_assert(kMGroups == 2, "手排流水按两个 M16 组展开（M0/M1 各两个 K16 片）");
      fp32x4 acc[kMGroups][2];
      const unsigned rx_bank[2] = {arena_lds, arena_lds + static_cast<unsigned>(kRxBankBytes)};
      u32x4 p0r, p1r, p2r;
      fp32x4 zpart[kNumRoutes];
      fp32x4 post4, comb04, pre4;
      const unsigned rx_base = rx_bank[0] + rx_wave_off;
      const unsigned res_h = soff_res_wave + 2u * static_cast<unsigned>(h_begin);
      const unsigned route_bytes = 2u * static_cast<unsigned>(hidden);

      // X、R0、post、comb0 先发出；Z/A 地址计算覆盖首批输入的等待窗口。
      if (own_active)
      {
        buf_load_lds_x2(x_rsrc, soff_x_wave + 2u * static_cast<unsigned>(h_begin), voff_x,
                        rx_base + kNumRoutes * kRxStreamBytes);
        buf_load_lds_x2(res_rsrc, res_h, voff_res, rx_base);
      }
      gld_mix_head_f4(post4, comb04, post_src, comb_src);
      voff_fn = lane * kPackedFnLaneBytes + wave_u * kP16RouteBytes;
      z_lds = arena_lds + static_cast<unsigned>(kZOffset);
      z_swz_own = z_swz_row_phase(own_token);
      z_own_row = own_token * kChunkK;
      const unsigned z_swz_a = static_cast<unsigned>(z_swz_row_phase(row));
      const int kt0 = 2 * wave_u;
      const int kt1 = kt0 + 1;
      za_m0_lo = z_lds + 2u * static_cast<unsigned>(
          row * kChunkK + ((kt0 * kMmacK + col * 4) ^ z_swz_a));
      za_m0_hi = z_lds + 2u * static_cast<unsigned>(
          row * kChunkK + ((kt1 * kMmacK + col * 4) ^ z_swz_a));
      za_m1_lo = za_m0_lo + 2u * static_cast<unsigned>(16 * kChunkK);
      za_m1_hi = za_m0_hi + 2u * static_cast<unsigned>(16 * kChunkK);
      pin_input_addresses(z_lds, za_m0_lo, za_m0_hi, za_m1_lo, za_m1_hi, voff_fn);

      u32x2 xraw, r0raw, rxx, rx[kNumRoutes];
      const unsigned head_bank = wait_vm_ready_bank<2>(rx_bank[0]);
      const unsigned head_addr = head_bank + rx_wave_off + rx_lane_off;
      ds_read_rx2_only(head_addr + kNumRoutes * kRxStreamBytes, head_addr, xraw, r0raw);

      if (own_active)
        buf_load_lds_x2(res_rsrc, res_h + route_bytes, voff_res, rx_base + kRxStreamBytes);
      gld_comb_into<16>(comb[1], comb_src);
      if (own_active)
        buf_load_lds_x2(res_rsrc, res_h + 2u * route_bytes, voff_res,
                        rx_base + 2u * kRxStreamBytes);
      gld_comb_into<32>(comb[2], comb_src);
      if (own_active)
        buf_load_lds_x2(res_rsrc, res_h + 3u * route_bytes, voff_res,
                        rx_base + 3u * kRxStreamBytes);
      gld_comb_into<48>(comb[3], comb_src);
      issue_coefficient_f32x4(pre4, pre_src);

      // 写回描述符及累加器初始化覆盖第二批输入的等待窗口。
      nres_rsrc = make_buffer_rsrc(p.new_residual + static_cast<int64_t>(m_base) * kNumRoutes * hidden);
      u_rsrc = make_buffer_rsrc(
          p.u_out != nullptr ? p.u_out + static_cast<int64_t>(m_base) * hidden : nullptr);
      fn_rsrc = make_buffer_rsrc(p.fn_packed);
  #pragma unroll
      for (int m = 0; m < kMGroups; ++m)
      {
        acc[m][0] = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
        acc[m][1] = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
      }
      ready_lgkm_a<0>(xraw, r0raw, rxx, rx[0]);
      vm_gate_keep<7>(post4, comb04);
  #pragma unroll
      for (int j = 0; j < kNumRoutes; ++j)
      {
        post[j] = post4[j];
        comb[0][j] = comb04[j];
      }
      const bf16x4 xv = __builtin_bit_cast(bf16x4, rxx);
      const bf16x4 rv0 = __builtin_bit_cast(bf16x4, rx[0]);
  #pragma unroll
      for (int j = 0; j < kNumRoutes; ++j)
  #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
          float v = post4[j] * bf16_bits_to_f32(xv[i]);
          v += comb04[j] * bf16_bits_to_f32(rv0[i]);
          zpart[j][i] = v;
        }

      // 第二批与 post/comb0 共九条请求，VM7/4/2/0 逐段交出输入。
      // R2、R3 的 LDS 读取分别与前一条 residual 的累加重叠。
      u32x2 r1raw, r2raw, r3raw;
      unsigned bank = vm_gate_bank_pinned<4>(rx_bank[0], zpart[0], zpart[1], zpart[2], zpart[3]);
      unsigned addr = bank + rx_wave_off + rx_lane_off;
      ds_read_rx2_only(addr + kRxStreamBytes, addr + 2u * kRxStreamBytes, r1raw, r2raw);
      ready_lgkm_one<1>(r1raw, rx[1]);
      accumulate_residual(zpart, comb[1], rx[1]);
      bank = vm_gate_bank_pinned<2>(rx_bank[0], zpart[0], zpart[1], zpart[2], zpart[3]);
      addr = bank + rx_wave_off + rx_lane_off;
      issue_rx_b64(addr + 3u * kRxStreamBytes, r3raw);
      ready_lgkm_one<1>(r2raw, rx[2]);
      accumulate_residual(zpart, comb[2], rx[2]);
      (void)vm_gate_bank_pinned_pre<0>(rx_bank[0], zpart[0], zpart[1], zpart[2], zpart[3], pre4);
      ready_lgkm_one<0>(r3raw, rx[3]);
      accumulate_residual(zpart, comb[3], rx[3]);
  #pragma unroll
      for (int j = 0; j < kNumRoutes; ++j) pre[j] = pre4[j];
      const unsigned soff_fn0 =
          static_cast<unsigned>(h_begin >> 5) * static_cast<unsigned>(kPackedFnChunkBytes);
      buf_load_fn_p16_burst(p0r, p1r, p2r, fn_rsrc, soff_fn0, voff_fn);

      // 跨轮 RX 寄存器交接：由上一轮尾部的 LGKM0 交出，本轮入口直接消费。
      u32x2 rx_carry[kNumRoutes];
      u32x2 rxx_carry;

      // 首轮消费分批累加的结果，其余 chunk 消费上一轮 tail 交接的 RX 寄存器。
      auto process_chunk = [&](int c, auto first_tag) {
        constexpr bool kFirst = decltype(first_tag)::value;
        const int h_c = h_begin + c * kChunkH;
        const bool has_next = (c + 1 < chunks);
        const unsigned soff_hc = 2u * static_cast<unsigned>(h_c);

        // ---- 1) 消费已就绪的 RX(c)：五条 DS read，lgkmcnt(0) 交出输入寄存器 ------
        // 本轮入口不再发 RX/VW 门：ready bank 地址由上一轮末尾（或序言）的头部门交出。
        u32x2 rx[kNumRoutes];
        u32x2 rxx;
        if constexpr (!kFirst)
        {
          // 输入寄存器由上一轮尾部的 LGKM0 交出；入口不再重读 LDS。
  #pragma unroll
          for (int r = 0; r < kNumRoutes; ++r) rx[r] = rx_carry[r];
          rxx = rxx_carry;
          // p2 在本轮开头装载：与本轮消费门同轮，不再跨回边携带，
          // 回边也就不会在 p2 就绪门之前复制调用点寄存器。
          const unsigned soff_fn_p2 =
              static_cast<unsigned>((h_begin >> 5) + c) *
              static_cast<unsigned>(kPackedFnChunkBytes);
          buf_load_fn_p2(p2r, fn_rsrc, soff_fn_p2, voff_fn);
        }

        // ---- 2) post-mix：Z 的 BF16 RNE、平方和与 U（加法顺序固定）----
        u32x2 zbuf[kNumRoutes];
        u32x2 uval = u32x2{0, 0};
        if (own_active)
        {
          bf16x4 xv;
          bf16x4 rv[kNumRoutes];
          if constexpr (!kFirst)
          {
            xv = __builtin_bit_cast(bf16x4, rxx);
  #pragma unroll
            for (int r = 0; r < kNumRoutes; ++r) rv[r] = __builtin_bit_cast(bf16x4, rx[r]);
          }
          Bf16x4Bits zb[kNumRoutes];
  #pragma unroll
          for (int j = 0; j < kNumRoutes; ++j)
          {
            convert_bf16_rne<4, f32_to_bf16_rne_fast>(
                [&](int i) {
                  float v;
                  if constexpr (kFirst)
                    v = zpart[j][i];
                  else
                  {
                    // 固定 FMA 累加顺序，保证 Z 的 BF16 舍入一致：先算 comb0*r0，
                    // 再把它融进 fma(post, x)，后续 route 依次累加。
                    v = __builtin_fmaf(post[j], bf16_bits_to_f32(xv[i]),
                                       comb[0][j] * bf16_bits_to_f32(rv[0][i]));
  #pragma unroll
                    for (int r = 1; r < kNumRoutes; ++r)
                      v = __builtin_fmaf(comb[r][j], bf16_bits_to_f32(rv[r][i]), v);
                  }
                  return v;
                },
                [&](int i, uint16_t bits) {
                  zb[j].s[i] = bits;
                  const float zr = bf16_bits_to_f32(bits);
                  sqr_acc += zr * zr;
                });
            zbuf[j] = __builtin_bit_cast(u32x2, zb[j].v);
            if constexpr (kFirst)
            {
              if (j == 1 && has_next)
                rx_lds_write(res_rsrc, x_rsrc, rx_bank[1] + rx_wave_off, soff_res_wave,
                             soff_x_wave, hidden, h_begin + kChunkH, voff_res, voff_x);
            }
          }
          if (is_shifted)
          {
            Bf16x4Bits u;
            convert_bf16_rne<4, f32_to_bf16_rne_fast>(
                [&](int i) {
                  float v = 0.0f;
  #pragma unroll
                  for (int j = 0; j < kNumRoutes; ++j)
                    v += pre[j] * bf16_bits_to_f32(zb[j].s[i]);
                  return v;
                },
                [&](int i, uint16_t bits) {
                  u.s[i] = bits;
                  const float ur = bf16_bits_to_f32(bits);
                  squ_acc += ur * ur;
                });
            uval = __builtin_bit_cast(u32x2, u.v);
          }
        }
        else
        {
          // 保持 A tile 里补齐的行是零，以免 MMAC 出非有限值（与逐元素写零逐位等价）。
  #pragma unroll
          for (int j = 0; j < kNumRoutes; ++j) zbuf[j] = u32x2{0, 0};
        }

        // ---- 4) Z 写 LDS：每 route 一条 ds_write_b64（8 B = 四个 bf16）-----------
        // z_swz_row_phase 只动列下标的 bit2..5，own_col 是 4 的倍数 ⇒ 四个连续 bf16 在 LDS 里仍连续。
  #pragma unroll
        for (int j = 0; j < kNumRoutes; ++j)
        {
          const unsigned z_addr = z_lds + 2u * static_cast<unsigned>(
                                               z_own_row + ((j * kChunkH + own_col) ^ z_swz_own));
          ds_write_b64_asm(z_addr, zbuf[j]);
        }

        // ---- 4) Z 的跨 wave 发布：必要 LGKM 收口 --------------------------------
        // 四条 Z ds_write_b64 之后没有更年轻的真实 LGKM 请求，用 lgkmcnt(0) 收口；
        // 跨 wave 可见性由该等待与 barrier 共同承担。
        sync_lgkm0_pinned();

        // ---- 5) A fragment 四条 ds_read_b64：M0 两片 → M1 两片 -------------------
        // Fn 的 k 分配：wave 负责 route=wave 的两个 K16 片（2*wave、2*wave+1）。
        u32x2 a_m0[2];
        u32x2 a_m1[2];
        ds_read_b64_asm(za_m0_lo, a_m0[0]);
        ds_read_b64_asm(za_m0_hi, a_m0[1]);
        ds_read_b64_asm(za_m1_lo, a_m1[0]);
        ds_read_b64_asm(za_m1_hi, a_m1[1]);
        // M0 的两条先就绪，M1 的两条更年轻，因此这里可以使用非零 lgkmcnt 等待。
        ready_lgkm_a<2>(a_m0[0], a_m0[1], a_m0[0], a_m0[1]);

        // ---- 6) 就绪 M0 的 A 与 p0，发 A0*p0.half0 ---------------
        // 保守计数：R = 本轮 Fn 之后已真实发出的 RX(c+1) 条数
        // （bulk/penultimate 的生产 wave 为 5，非生产 wave 与 last 为 0）。
        // p0 的年轻 load = p1、p2，加 R ⇒ 2+R。
        // p0/p1 一起声明、过同一次 VM 门：首轮八条请求序里 p0/p1 是最老的两条，
        // VM6（生产 wave）与 VM1（其余 wave、单 chunk）都已结清它们，因此两个 fragment
        // 可以在同一条等待之后物化，p1 的第二次等待与重复选择随之消失。
        u32x2 p0_lo;
        u32x2 p0_hi;
        u32x2 p1_lo;
        u32x2 p1_hi;
        if constexpr (kFirst)
        {
          // 首轮：p0/p1 来自序言的 Fn 突发。
          if (has_next && prod_wave)
            ready_vm_fn2<6>(p0r, p1r, p0_lo, p0_hi, p1_lo, p1_hi);
          else
            ready_vm_fn2<1>(p0r, p1r, p0_lo, p0_hi, p1_lo, p1_hi);
        }
        else
        {
          // 非首轮 p0/p1 是上一轮尾门交出的 ready 值：这里只拆分，不再发 VM 门。
          p0_lo = u32x2{p0r[0], p0r[1]};
          p0_hi = u32x2{p0r[2], p0r[3]};
          p1_lo = u32x2{p1r[0], p1r[1]};
          p1_hi = u32x2{p1r[2], p1r[3]};
        }
        const BF16P16Pair p0 = {__builtin_bit_cast(bf16x4, p0_lo),
                                __builtin_bit_cast(bf16x4, p0_hi)};
        const bf16x4 a0m0 = __builtin_bit_cast(bf16x4, a_m0[0]);
        const bf16x4 a1m0 = __builtin_bit_cast(bf16x4, a_m0[1]);
        acc[0][0] = mmac_bf16_16x16x16(a0m0, p0.half0, acc[0][0]);

        // ---- 7) p1 已在上面同一次 VM 门里物化，这里只组装并补完 M0 tile0 的其余 MMAC ----
        const BF16P16Pair p1 = {__builtin_bit_cast(bf16x4, p1_lo),
                                __builtin_bit_cast(bf16x4, p1_hi)};
        // Z 的 LDS 读与写回放在尾门之后（见下方步骤 9 与尾部）。
        acc[0][0] = mmac_bf16_16x16x16(a0m0, p1.half0, acc[0][0]);
        acc[0][0] = mmac_bf16_16x16x16(a1m0, p0.half1, acc[0][0]);
        acc[0][0] = mmac_bf16_16x16x16(a1m0, p1.half1, acc[0][0]);

        // ---- 8) 就绪 M1 的 A ⇒ 读后复用会合 ⇒ M1 tile0 四次 MMAC ----
        // 本轮 Z 读取完成后先做读后复用会合，再进入 M1 的 MMA；下一轮 Fn/RX
        // 发射都位于该会合之后。
        ready_lgkm_a<0>(a_m1[0], a_m1[1], a_m1[0], a_m1[1]);
        sync_only_pinned();
        const bf16x4 a0m1 = __builtin_bit_cast(bf16x4, a_m1[0]);
        const bf16x4 a1m1 = __builtin_bit_cast(bf16x4, a_m1[1]);
        acc[1][0] = mmac_bf16_16x16x16(a0m1, p0.half0, acc[1][0]);
        acc[1][0] = mmac_bf16_16x16x16(a0m1, p1.half0, acc[1][0]);
        acc[1][0] = mmac_bf16_16x16x16(a1m1, p0.half1, acc[1][0]);
        acc[1][0] = mmac_bf16_16x16x16(a1m1, p1.half1, acc[1][0]);

        // ---- 9) p0/p1 已结束本轮全部使用 ⇒ 装入下一轮 p0/p1 ---------
        if (has_next)
        {
          const unsigned soff_fn_next =
              static_cast<unsigned>((h_begin >> 5) + c + 1) *
              static_cast<unsigned>(kPackedFnChunkBytes);
          buf_load_fn_half01(p0r, p1r, fn_rsrc, soff_fn_next, voff_fn);
        }


        // ---- 末轮打包载荷由 LDS 直读，在 p2 门之前发，让 VM0 与 MMA 隐藏它 ----
        u32x2 lz0;
        u32x2 lz0h;
        u32x2 lz1;
        u32x2 lz1h;
        if (!has_next)
        {
          const int pk_o = lane & 1;
          const int pk_s = (lane & 7) >> 1;
          const int c0 = (2 * 0 + pk_o) * kChunkH + 8 * pk_s;
          const int c1 = (2 * 1 + pk_o) * kChunkH + 8 * pk_s;
          const unsigned zbase = z_lds + 2u * static_cast<unsigned>(z_own_row);
          issue_pack_lds(zbase + 2u * static_cast<unsigned>(c0 ^ z_swz_own),
                         zbase + 2u * static_cast<unsigned>((c0 + 4) ^ z_swz_own),
                         zbase + 2u * static_cast<unsigned>(c1 ^ z_swz_own),
                         zbase + 2u * static_cast<unsigned>((c1 + 4) ^ z_swz_own), lz0, lz0h, lz1,
                         lz1h);
        }

        // ---- 10) 就绪 p2（2+R），完成两组 tile1，再装入下一轮 p2 ---
        u32x2 p2_lo;
        u32x2 p2_hi;
        if (has_next)
        {
          // p2(c) 是本轮最老的 VM 请求，年轻请求只有 p0/p1(c+1)×2，因此 VM2 结清 p2。
          ready_vm_fn1<2>(p2r, p2_lo, p2_hi);
        }
        else
        {
          ready_vm_fn1<0>(p2r, p2_lo, p2_hi); // last：后面没有更年轻的 load
        }
        const BF16P16Pair p2 = {__builtin_bit_cast(bf16x4, p2_lo),
                                __builtin_bit_cast(bf16x4, p2_hi)};
        // 末轮的打包 LDS 读已在 p2 门之前发出；组装与写回移到四条 tile1 MMA 之后。
        // 投影 16..23：p2 的 N 列里 n<8 是 o=16+n 的 hi、n>=8 是 o=16+n-8 的 lo，
        // 两半落在同一次 MMAC 的不同 N 列上，折叠见发布前的 fold 段。
        acc[0][1] = mmac_bf16_16x16x16(a0m0, p2.half0, acc[0][1]);
        acc[0][1] = mmac_bf16_16x16x16(a1m0, p2.half1, acc[0][1]);
        acc[1][1] = mmac_bf16_16x16x16(a0m1, p2.half0, acc[1][1]);
        acc[1][1] = mmac_bf16_16x16x16(a1m1, p2.half1, acc[1][1]);

        // ---- 四条 tile1 MMA 之后由 LGKM2/0 交出打包结果、组装并写回 -----------------
        // 交换 → 消费之间只有 p2 的 VM0 与这四条 MMA，LGKM 请求与等待归属明确：
        //   Q0a Q0b Q1a Q1b 四请求 → LGKM2 交包0 → LGKM0 交包1 → 两条 Z x4（+U x2）。
        if (!has_next)
        {
          u32x2 q0lo;
          u32x2 q0hi;
          ready_lgkm_pair<2>(lz0, lz0h, q0lo, q0hi);
          const u32x4 q0 = {q0lo[0], q0lo[1], q0hi[0], q0hi[1]};
          u32x2 q1lo;
          u32x2 q1hi;
          ready_lgkm_pair<0>(lz1, lz1h, q1lo, q1hi);
          const u32x4 q1 = {q1lo[0], q1lo[1], q1hi[0], q1hi[1]};
          if (own_active)
          {
            buf_store_x4(q0, nres_rsrc, soff_res_wave + soff_hc, voff_z0);
            buf_store_x4(q1, nres_rsrc, soff_res_wave + soff_hc, voff_z1);
            if (is_shifted) buf_store_x2(uval, u_rsrc, soff_x_wave + soff_hc, voff_x);
          }
        }

        // ---- 11) 装入下一轮 p2，再发 RX(c+2)，最后做尾部门 ---------
        if (has_next)
        {
          // 下一轮 p2 不在本轮预取，改由下一轮开头装载。
          // 四条打包读放在尾门之前。Z 已在本轮 step 4 发布（ds_write + lgkmcnt(0) + barrier），
          // 下一轮覆写 Z 在下一轮的同一阶段，晚于本轮 store；四条读在 store 前已被 LGKM7/5 消费完。
          {
            const int pk_o = lane & 1;
            const int pk_s = (lane & 7) >> 1;
            const int c0 = (2 * 0 + pk_o) * kChunkH + 8 * pk_s;
            const int c1 = (2 * 1 + pk_o) * kChunkH + 8 * pk_s;
            const unsigned zbase = z_lds + 2u * static_cast<unsigned>(z_own_row);
            issue_pack_lds(zbase + 2u * static_cast<unsigned>(c0 ^ z_swz_own),
                           zbase + 2u * static_cast<unsigned>((c0 + 4) ^ z_swz_own),
                           zbase + 2u * static_cast<unsigned>(c1 ^ z_swz_own),
                           zbase + 2u * static_cast<unsigned>((c1 + 4) ^ z_swz_own), lz0, lz0h, lz1,
                           lz1h);
          }
          if (c + 2 < chunks)
          {
            if (own_active)
            {
              rx_lds_write(res_rsrc, x_rsrc, rx_bank[c & 1] + rx_wave_off, soff_res_wave,
                           soff_x_wave, hidden, h_begin + (c + 2) * kChunkH, voff_res, voff_x);
            }
            // 这里只发 RX(c+2) 预取；Fn 的就绪门在 store 之后（见回边前那段）。
          }
        }

        // ---- 尾门之后读 RX(c+1)、LGKM7/5 交出打包载荷、写回、LGKM0 交接 ----
        // 窗口内 LGKM 请求序：Q0a Q0b Q1a Q1b R0 R1 R2 R3 X（4 交换 + 5 读）：
        //   LGKM7 结清 Q0a/Q0b（包0），LGKM5 结清 Q1a/Q1b（包1），LGKM0 交出五份 RX 值。
        if (has_next)
        {
          const unsigned nb = rx_bank[(c + 1) & 1] + rx_wave_off + rx_lane_off;
          // 四条打包读已在尾门之前发出（同一组 lz 变量）；这里只发五条 RX 读。
          u32x2 p0raw;
          u32x2 p1raw;
          u32x2 p2raw;
          u32x2 p3raw;
          u32x2 pxraw;
          issue_rx_reads(nb, nb + static_cast<unsigned>(kRxStreamBytes),
                         nb + static_cast<unsigned>(2 * kRxStreamBytes),
                         nb + static_cast<unsigned>(3 * kRxStreamBytes),
                         nb + static_cast<unsigned>(4 * kRxStreamBytes), p0raw, p1raw, p2raw, p3raw,
                         pxraw);
          u32x2 q0lo;
          u32x2 q0hi;
          ready_lgkm_pair<7>(lz0, lz0h, q0lo, q0hi);
          const u32x4 q0 = {q0lo[0], q0lo[1], q0hi[0], q0hi[1]};
          u32x2 q1lo;
          u32x2 q1hi;
          ready_lgkm_pair<5>(lz1, lz1h, q1lo, q1hi);
          const u32x4 q1 = {q1lo[0], q1lo[1], q1hi[0], q1hi[1]};
          if (own_active)
          {
            buf_store_x4(q0, nres_rsrc, soff_res_wave + soff_hc, voff_z0);
            buf_store_x4(q1, nres_rsrc, soff_res_wave + soff_hc, voff_z1);
            if (is_shifted) buf_store_x2(uval, u_rsrc, soff_x_wave + soff_hc, voff_x);
          }
          ready_lgkm_rx5<0>(p0raw, p1raw, p2raw, p3raw, pxraw, rx_carry[0], rx_carry[1],
                            rx_carry[2], rx_carry[3], rxx_carry);
        }

        // 尾部已把 Fn(c+1) 结清，回边不再需要 relay；循环载体复制的是已就绪值。

        // p2 在本轮开头装载，回边只携带 p0/p1（其就绪由尾部门保证），
        // 不需要额外三组 Fn VM0 relay。

        // ---- 尾门位于 store 之后、回边之前：只为下一轮的 Fn 交接服务 ------------------
        // RX(c+1) 在 p2 门处已就绪，所以 RX 读与 store 不再被这道门挡住。
        if (has_next)
        {
          // 同块 ready relay：交出 p0/p1 的 ready 值并写回循环载体，
          // 请求序：Fn(c+1) p0/p1 → RX(c+2)×5 → store(c)×S；交出 p0/p1 后可留 5+S 条在飞。
          constexpr int kStores = (kShifted != 0) ? 3 : 2;
          constexpr int kBulk = 5 + kStores;      // Normal 为 7，Shifted 为 8。
          constexpr int kPenult = kStores;        // Normal 为 2，Shifted 为 3。
          u32x2 n0lo;
          u32x2 n0hi;
          u32x2 n1lo;
          u32x2 n1hi;
          if (c + 2 < chunks)
          {
            if (prod_wave)
              ready_vm_fn2<kBulk>(p0r, p1r, n0lo, n0hi, n1lo, n1hi);
            else
              ready_vm_fn2<0>(p0r, p1r, n0lo, n0hi, n1lo, n1hi);
          }
          else
          {
            if (prod_wave)
              ready_vm_fn2<kPenult>(p0r, p1r, n0lo, n0hi, n1lo, n1hi);
            else
              ready_vm_fn2<0>(p0r, p1r, n0lo, n0hi, n1lo, n1hi);
          }
          p0r[0] = n0lo[0];
          p0r[1] = n0lo[1];
          p0r[2] = n0hi[0];
          p0r[3] = n0hi[1];
          p1r[0] = n1lo[0];
          p1r[1] = n1lo[1];
          p1r[2] = n1hi[0];
          p1r[3] = n1hi[1];
        }

        // 注：Z 的读后复用会合已在步骤 8 完成，因此循环末尾不再有 WAR barrier；
        // 下一轮的 Z 写由那次会合保证在所有 A 读之后。
      };
      process_chunk(0, std::true_type{});
  #pragma unroll
      for (int c = 1; c < chunks; ++c) process_chunk(c, std::false_type{});

      // ---- tile 1（投影 16..23）的 hi/lo 折叠 -------------------------------------
    // p2 把 o=16+n 的 hi 放在 N 列 n<8、lo 放在 n>=8；lane 持有的 4 个 C 分量是
    // {col, 4+col, 8+col, 12+col}，所以 hi 与 lo 恰好同 lane 相差 2 个分量，
    // 折叠是两次寄存器加法，不需要 shuffle / LDS。折叠放在写 acc_smem 之前，
    // 因此「4 个 wave 先各自求和、再按 ((w0+w1)+w2)+w3 合并」的顺序保持不变。
  #pragma unroll
    for (int m = 0; m < kMGroups; ++m)
    {
      F32x4Parts t;
      t.v = acc[m][1];
      // 列 8..15 在发布时按 o >= kNumHCOutputs 丢弃，显式写 0 以免被误读成有效值。
      acc[m][1] = fp32x4{t.f[0] + t.f[2], t.f[1] + t.f[3], 0.0f, 0.0f};
    }

    // ---- 发布 partial ----------------------------------------------------------
      // 一个 token 的 kThreadsPerToken(=8) 个 lane 恒在同一个 wave 内
      // （own_token = tid/8、wave = tid/64 ⇒ token 组 t 属于 wave t/8），
      // xor=1/2/4 的 shuffle 不跨组。归约完成后 tid % 8 == 0 的组首 lane 直接写 gmem，
      // 平方和由组首 lane 直接写 global，不经过共享数组中转。
      {
        float sr = sqr_acc;
        float su = squ_acc;
  #pragma unroll
        for (int off = 1; off < kThreadsPerToken; off <<= 1)
        {
          sr += __shfl_xor(sr, off, 64);
          su += __shfl_xor(su, off, 64);
        }
        if ((tid % kThreadsPerToken) == 0 && own_active)
        {
          // kSqRSlot/kSqUSlot = 24/25 相邻且 8 B 对齐 ⇒ 一条 dwordx2。
          float *slot = p.partial +
                        (static_cast<int64_t>(m_base + own_token) * p.num_slots + split) *
                            kSlotsPerToken;
          gst_sq_x2(slot + kSqRSlot, sr, su);
        }
      }
      // chunk 循环结束后按 M 组发布累加器：四个 wave 各写自己那一槽 → 一条 barrier →
      // 各 wave 读四槽归约。求和顺序严格固定为 ((w0+w1)+w2)+w3。
      //
      // 这一段全部 DS 访存手排，并把两组投影的 global 写回 **集中到最后**：
      // M0 的归约结果留在寄存器 → 同一块 8 KiB 被 M1 覆盖 → 两组一起写。
      // 槽布局 [wave][tile][256]（wave 步长 2048 B、tile 步长 1024 B、
      // 每 lane 16 B），一槽一条 ds_write_b128；读侧 wave e 负责元素组 e，4 个 source wave
      // 各读一条 ds_read_b32（同一 tile、idx = lane*4 + e）。
      static_assert(kNumHCOutputs == 24 && kNumWaves == 4,
                    "四槽发布按 24 个投影槽、4 个 wave 手排：每 wave 2 组，tile1 只有 e<2 合法");
      {
        const unsigned acc_base = arena_lds; // ACC 接管 RX0 的前 8 KiB
        const unsigned acc_wave = static_cast<unsigned>(wave_u) * 2048u;
        const unsigned acc_lane16 = static_cast<unsigned>(lane) * 16u;
        const int e_grp = wave_u;
        const unsigned acc_idx4 = static_cast<unsigned>(lane * 4 + e_grp) * 4u;
        float proj[2][2]; // [m][tile]
  #pragma unroll
        for (int m = 0; m < kMGroups; ++m)
        {
          F32x4Parts a0;
          F32x4Parts a1;
          a0.v = acc[m][0];
          a1.v = acc[m][1];
          // 各 wave 写自己的两个 fp32x4 槽（各 16 B/lane），写完结账再发布。
          ds_write_b128_asm(acc_base + acc_wave + 0u * 1024u + acc_lane16,
                            __builtin_bit_cast(u32x4, a0.v));
          ds_write_b128_asm(acc_base + acc_wave + 1u * 1024u + acc_lane16,
                            __builtin_bit_cast(u32x4, a1.v));
          drain_lgkm_pinned();
          sync_only_pinned();
          // 归约：8 个 (tile, e) 组，wave e 负责 (tile0, e) 与 (tile1, e)，正好 1/4。
          float v[2][4];
          read_acc8(acc_base + 0u * 2048u + acc_idx4, acc_base + 1u * 2048u + acc_idx4,
                    acc_base + 2u * 2048u + acc_idx4, acc_base + 3u * 2048u + acc_idx4,
                    acc_base + 0u * 2048u + 1024u + acc_idx4,
                    acc_base + 1u * 2048u + 1024u + acc_idx4,
                    acc_base + 2u * 2048u + 1024u + acc_idx4,
                    acc_base + 3u * 2048u + 1024u + acc_idx4, v);
          proj[m][0] = ((v[0][0] + v[0][1]) + v[0][2]) + v[0][3];
          proj[m][1] = ((v[1][0] + v[1][1]) + v[1][2]) + v[1][3];
          // 四槽单缓冲：下一组的写会覆盖刚读过的槽，读完必须先结账再会合。
          drain_lgkm_pinned();
          sync_only_pinned();
        }
        // 最后集中写两组投影 partial，按各自 token / tile 掩码（tile1 只有 wave<2 合法）。
        // 完整块：两个 M 组的 token 全部有效，先发两个 tile0，再用**一次**角色选择发
        // 两个 tile1（tile1 只有 wave<2 合法）。两种写法的地址集合与 FP32 值相同，
        // 只改变独立写回的顺序。
        if constexpr (kFullBlock)
        {
  #pragma unroll
          for (int m = 0; m < kMGroups; ++m)
          {
            const int token = m_base + m * 16 + row;
            float *dst = p.partial +
                         (static_cast<int64_t>(token) * p.num_slots + split) * kSlotsPerToken + col;
            gst_partial1(dst + e_grp * 4, proj[m][0]);
          }
          if (wave_u < 2)
          {
  #pragma unroll
            for (int m = 0; m < kMGroups; ++m)
            {
              const int token = m_base + m * 16 + row;
              float *dst = p.partial +
                           (static_cast<int64_t>(token) * p.num_slots + split) * kSlotsPerToken + col;
              gst_partial1(dst + 16 + e_grp * 4, proj[m][1]);
            }
          }
        }
        else
        {
          // 尾块：两个 M 组各按真实 token 范围写入，tile1 仍逐个判 wave。
  #pragma unroll
          for (int m = 0; m < kMGroups; ++m)
          {
            const int token = m_base + m * 16 + row;
            if (token >= p.num_tokens)
              continue;
            float *dst = p.partial +
                         (static_cast<int64_t>(token) * p.num_slots + split) * kSlotsPerToken + col;
            gst_partial1(dst + e_grp * 4, proj[m][0]);
            if (wave_u < 2)
              gst_partial1(dst + 16 + e_grp * 4, proj[m][1]);
          }
        }
      }
    };
    if constexpr (kFullTokens)
    {
      run_main(std::true_type{});
    }
    else
    {
      const int full_blocks = p.num_tokens / kBlockM;
      if (static_cast<int>(blockIdx.x) < full_blocks)
        run_main(std::true_type{});
      else
        run_main(std::false_type{});
    }

  }
}  // namespace deepgemm::mega_mhc
