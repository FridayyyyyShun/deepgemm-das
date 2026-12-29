// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "mega_mhc_main_m16.cuh"

namespace deepgemm::mega_mhc
{
  __device__ __forceinline__ void multi_buf_store_x4_slc(u32x4 src, const BufRsrc &rsrc,
                                                         unsigned soff, int voff)
  {
    asm_pin();
    asm volatile("buffer_store_dwordx4 %0, %1, %2, %3, offen offset:0 slc" ::"v"(src), "v"(voff),
                 "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void multi_buf_load_lds_x4_slc(const BufRsrc &rsrc, unsigned soff,
                                                            int voff, unsigned lds_dst)
  {
    asm_pin();
    asm volatile("s_mov_b32 m0, %1\n\t"
                 "buffer_load_dwordx4 %0, %2, %3, offen offset:0 slc lds\n" ::"v"(voff),
                 "s"(__builtin_amdgcn_readfirstlane(lds_dst)), "s"(rsrc),
                 "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  // 16 B 的 global→VGPR 读（紧凑 LDS 布局下 X 直接进寄存器，不再经过 LDS）。
  __device__ __forceinline__ void multi_buf_load_x4(u32x4 &dst, const BufRsrc &rsrc,
                                                    unsigned soff, int voff)
  {
    asm_pin();
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3, offen offset:0\n"
                 : "=&v"(dst)
                 : "v"(voff), "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  __device__ __forceinline__ void multi_buf_load_x4_slc(u32x4 &dst, const BufRsrc &rsrc,
                                                        unsigned soff, int voff)
  {
    asm_pin();
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3, offen offset:0 slc\n"
                 : "=&v"(dst)
                 : "v"(voff), "s"(rsrc), "s"(__builtin_amdgcn_readfirstlane(soff))
                 : "memory");
    asm_pin();
  }

  // 单帧和多帧调度按同一布局发布投影。
  template <bool kGrouped, bool kCompact = false>
  __device__ __forceinline__ void publish_m16_partial_overlap(
      const MainParams &p, unsigned arena_lds, unsigned acc_wr0, unsigned acc_wr1,
      unsigned acc_rd_off, fp32x4 acc0, fp32x4 acc1, int m_base, int row_mma,
      int valid_rows, int split, int wave, int col, int min_write_row)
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
    if (row_mma < valid_rows && m_base + row_mma >= min_write_row)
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
  // 每帧发布 Z 和 Shifted 模式的 U，投影和平方和保留到最后一帧。
  // LDS 复用和 VM 等待均以帧为单位。
  template <int kShifted, bool kFullBlock, bool kGrouped, bool kOverlapTail>
  __device__ __forceinline__ void run_m16_multi_frame(
      const MainParams &p, uint8_t *arena, int cta_m_block, int cta_split)
  {
    constexpr int kGateFnP01 = 4;
    constexpr int kGateFnP2 = 3;
    constexpr int kGateA = 2;
    constexpr int kGateEntry7 = 3;
    constexpr int kGateEntryVM2 = 2;
    constexpr bool kShiftedMode = (kShifted != 0);
    // 满块（normal/shifted、G8 与线性）共用一份整块 comb/post/pre；真尾块仍逐 wave 私有。
    constexpr bool kSharedEntry = kFullBlock;
    // normal 满块八分组另把 R1/R2/R3 的消费拆成分段：F0.p0/p1 移到 R1 的 DS 等待窗口内。
    constexpr bool kStagedRx = kSharedEntry && !kShiftedMode && kGrouped;
    // 平方和归约的 DPP 版本只覆盖满块 + 八分组（normal 与 shifted）；尾块与线性 grid 走原路径。
    constexpr bool kSqDpp = kFullBlock && kGrouped;
    constexpr bool kCompactLds = kShiftedMode && kFullBlock && kGrouped;
    constexpr int kWaveBytes = kCompactLds ? kM16CompactWaveBytes : kM16WaveBytes;
    const int split = cta_split;
    const int hidden = p.hidden;
    M16TokenTile tile = m16_token_tile<kFullBlock>(p, cta_m_block);
    const int write_floor = cta_m_block * kBlockM16;
    if constexpr (kOverlapTail)
    {
      if (cta_m_block == (p.num_tokens - 1) / kBlockM16)
        tile.m_base = p.num_tokens - kBlockM16;
    }
    auto row_write_ok = [&](int row) {
      return !kOverlapTail || (tile.m_base + row >= write_floor);
    };
    const M16InputBuffers inputs = m16_input_buffers<kShiftedMode>(p, tile.m_base);
    const unsigned arena_lds = static_cast<unsigned>(reinterpret_cast<uint64_t>(&arena[0]));
    const unsigned wave_lds = arena_lds + static_cast<unsigned>(tile.wave) * kWaveBytes;
    const unsigned mix_wave_lds = arena_lds + kM16MixBase +
                                  static_cast<unsigned>(tile.wave) * kM16MixWaveBytes;
    const unsigned acc_wr0 =
        kCompactLds ? arena_lds + static_cast<unsigned>(tile.wave) * kM16CompactAccStride +
                          static_cast<unsigned>(tile.lane) * 16u
                    : wave_lds + kM16AccOffset + static_cast<unsigned>(tile.lane) * 16u;
    const unsigned acc_wr1 =
        kCompactLds ? arena_lds + kM16CompactAcc1Base +
                          static_cast<unsigned>(tile.wave) * kM16CompactAccStride +
                          static_cast<unsigned>(tile.lane) * 16u
                    : mix_wave_lds + static_cast<unsigned>(tile.lane) * 16u;
    const unsigned acc_rd_off = static_cast<unsigned>(tile.lane * 4 + tile.wave) * 4u;
    const int frames = kGrouped ? 1 : (kFullBlock ? hidden / (kFrameM16 * p.num_splits) : p.frames_per_split);
    float sqr = 0.0f;
    float squ = 0.0f;
    fp32x4 acc0 = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
    fp32x4 acc1 = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
    for (int frame = 0; frame < frames; ++frame)
    {
      const bool first_frame = kGrouped || frame == 0;
      const bool last_frame = kGrouped || frame + 1 == frames;
      const int h_begin = (split * frames + frame) * kFrameM16;

    // ---- 地址：soffset 只放 wave 均匀项，voffset 只放 per-lane 项 ---------------
    const unsigned route_bytes = 2u * static_cast<unsigned>(hidden);
    // residual：res_soff(r) = 2*((4w)*4H + rH + h_begin)，res_voff = 2*(u*4H + h0)
    const unsigned res_soff = 2u * static_cast<unsigned>(4 * tile.wave) *
                                  static_cast<unsigned>(kNumRoutes * hidden) +
                              2u * static_cast<unsigned>(h_begin);
    const unsigned x_soff = 2u * static_cast<unsigned>(4 * tile.wave * hidden + h_begin);
    const int res_voff = 2 * (tile.column * kNumRoutes * hidden + tile.h0);
    const int x_voff = 2 * (tile.column * hidden + tile.h0);
    // 每个 wave 读取各 H32 块中属于自己的那一路。
    const unsigned fn_soff_b = static_cast<unsigned>(h_begin >> 5) *
                               static_cast<unsigned>(kPackedFnChunkBytes);
    const int fn_voff = tile.wave * kPackedFnRouteBytes + tile.lane * kPackedFnLaneBytes;
    // off_b 是相对当前分片首个 H32 块的字节偏移。
    auto fn_load_half01 = [&](u32x4 &p0v, u32x4 &p1v, unsigned off_b) {
      buf_load_fn_half01(p0v, p1v, inputs.fn, fn_soff_b + off_b, fn_voff);
    };
    auto fn_load_p2 = [&](u32x4 &p2v, unsigned off_b) {
      buf_load_fn_p2(p2v, inputs.fn, fn_soff_b + off_b, fn_voff);
    };
    auto fn_load_burst = [&](u32x4 &p0v, u32x4 &p1v, u32x4 &p2v, unsigned off_b) {
      buf_load_fn_p16_burst(p0v, p1v, p2v, inputs.fn, fn_soff_b + off_b, fn_voff);
    };

    // ---- LDS 地址（先只算 wave 均匀部分，per-lane 部分在下面拼）-----------------
    const int z_prod_phase = z_swz_row_phase(tile.producer_row);
    // Z 写侧：本 lane 那一行在 wave 块内的基址
    const unsigned z_row_rel = static_cast<unsigned>(tile.column) * kM16TokenBytes;
    const int z_wr0 = 2 * (tile.h0 ^ z_prod_phase);
    const int z_wr1 = 2 * ((tile.h0 + 4) ^ z_prod_phase);

    // SQ gather 的地址（byte）已由 row-shift DPP 取代，不再需要。

    // ---- 入口：生产 wave 发五条 RX 直写 + 两/三条 mix 直写 ---------------------
    // comb：lane0..15，每 lane 一个 token 的 float4 片（token = 4w + l/4、片 = l%4）
    const bool comb_lane =
        (tile.lane < 16) && (kFullBlock || (4 * tile.wave + (tile.lane >> 2)) < tile.valid_rows);
    // post/pre：lane0..3，每 lane 一个 token 的整组
    const bool pp_lane = (tile.lane < 4) && (kFullBlock || (4 * tile.wave + tile.lane) < tile.valid_rows);

    // Fn 槽位：完整块 0=F0（q0 第 6 条 MMAC 之后改存 F3）、1=F1、2=Z 放行后装载的 F2；
    // 尾块只有 0/1 两槽，沿用既有布局的 Fn 回填序。
    u32x4 fn_raw[kFullBlock ? 3 : 2][3];
    u32x4 zval[kNumRoutes];
    u32x4 uval;
    // 入口 relay 交出的 arena 基址，以及由它派生的两块基址
    unsigned head = arena_lds;
    unsigned wave_block = wave_lds;
    unsigned mix_base = mix_wave_lds;

    // ===== 入口：共享系数 → 私有 X/R0 → 五读 → R2/R3 → 分段消费 =================
    // 满块请求序（shared）：[comb] [post] [pre] → X → R0 → VM2 → CTA 会合 → C0、post →
    //         R1 → VM1+五读（X、R0、C1..C3）→ R2 → R3 → LGKM3。
    // 真尾块请求序（私有）：X → R0 → comb → post → R1 → VM1 → 七读 → R2 → R3 → LGKM3。
    constexpr unsigned kFnQ1 = static_cast<unsigned>(kPackedFnChunkBytes);
    // 共享系数的落点：arena 的 mix scratch 前 1536 B（comb 1024 B、post 256 B、pre 256 B）。
    const unsigned shared_mix = arena_lds + static_cast<unsigned>(
        kCompactLds ? kM16CompactMixBase : kM16MixBase);
    const int lane16i = tile.lane * 16;
    const unsigned cbase_s = shared_mix + static_cast<unsigned>(64 * tile.producer_row);
    const unsigned post_s = shared_mix + 1024u + static_cast<unsigned>(16 * tile.producer_row);
    const unsigned pre_s = shared_mix + 1280u + static_cast<unsigned>(16 * tile.producer_row);
    const unsigned lane16 = static_cast<unsigned>(tile.lane) * 16u;
    // 五条入口读的地址在 R1 直写返回窗口内按已知基址算出（head == arena_lds）。
    const unsigned pre5_x = wave_lds + 4u * kM16StreamBytes + lane16;
    const unsigned pre5_r0 = wave_lds + 0u * kM16StreamBytes + lane16;
    auto load_residual_x4 = [&](unsigned soff, int voff, unsigned dst) {
      if constexpr (kShiftedMode)
        multi_buf_load_lds_x4_slc(inputs.residual, soff, voff, dst);
      else
        buf_load_lds_x4(inputs.residual, soff, voff, dst);
    };
    // X 流式 slc 只在 overlap-tail（2 CTA/CU grouped）实例里启用；全局启用
    // 在 T65/T1025 有小幅回退，这里把收益限定在该路径。
    auto load_x_x4 = [&](unsigned soff, int voff, unsigned dst) {
      if constexpr (kShiftedMode && kOverlapTail)
        multi_buf_load_lds_x4_slc(inputs.x, soff, voff, dst);
      else
        buf_load_lds_x4(inputs.x, soff, voff, dst);
    };

    u32x4 rX = u32x4{0, 0, 0, 0};

    // ---- 首批：共享整块系数、本 wave 的 X/R0、（shared）VM2 + 会合、（私有）X/R0/comb/post/R1
    if (tile.wave_produces)
    {
      if constexpr (kSharedEntry)
      {
        // 整块系数：comb 由 wave 0 的 64 lane 搬 1024 B，post 由 wave 1 的 16 lane 搬 256 B，
        // shifted 的 pre 同形状由 wave 2 搬。描述符已含 m_base，soffset 取 0。
        if (first_frame && tile.wave == 0)
          buf_load_lds_x4(inputs.comb, 0u, lane16i, shared_mix);
        if (first_frame && tile.wave == 1 && tile.lane < 16)
          buf_load_lds_x4(inputs.post, 0u, lane16i, shared_mix + 1024u);
        if constexpr (kShiftedMode)
        {
          if (first_frame && tile.wave == 2 && tile.lane < 16)
            buf_load_lds_x4(inputs.pre, 0u, lane16i, shared_mix + 1280u);
        }
        if (tile.producer_valid)
        {
          if constexpr (kCompactLds)
          {
            if constexpr (kShiftedMode && kOverlapTail)
              multi_buf_load_x4_slc(rX, inputs.x, x_soff, x_voff);
            else
              multi_buf_load_x4(rX, inputs.x, x_soff, x_voff);
          }
          else
          {
            load_x_x4(x_soff, x_voff, wave_lds + 4u * kM16StreamBytes);
          }
          load_residual_x4(res_soff, res_voff, wave_lds);
        }
      }
      else
      {
        if (tile.producer_valid)
        {
          load_x_x4(x_soff, x_voff, wave_lds + 4u * kM16StreamBytes);
          load_residual_x4(res_soff, res_voff, wave_lds);
        }
        if (first_frame && comb_lane)
          buf_load_lds_x4(inputs.comb, static_cast<unsigned>(tile.wave) * 256u,
                          (tile.lane >> 2) * 64 + (tile.lane & 3) * 16, mix_wave_lds);
        if (first_frame && pp_lane)
          buf_load_lds_x4(inputs.post, static_cast<unsigned>(tile.wave) * 64u, tile.lane * 16,
                          mix_wave_lds + 256u);
        if (tile.producer_valid)
          load_residual_x4(res_soff + route_bytes, res_voff,
                          wave_lds + 1u * kM16StreamBytes);
      }
    }

    // 系数与 X/R0 的 raw 输出：shared 路径由五读块与共享两读交出，私有路径由七读块交出。
    u32x4 rR0 = u32x4{0, 0, 0, 0};
    u32x4 rC0 = u32x4{0, 0, 0, 0};
    u32x4 rP = u32x4{0, 0, 0, 0};
    u32x4 rC1 = u32x4{0, 0, 0, 0};
    u32x4 rC2 = u32x4{0, 0, 0, 0};
    u32x4 rC3 = u32x4{0, 0, 0, 0};

    // ---- 入口门：shared 先 VM2 交出本 wave 的整块直写、再全 CTA 会合；私有仍 VM1 -------
    head = tile.wave_produces ? wait_vm_ready_bank<kSharedEntry ? 2 : 1>(arena_lds) : arena_lds;
    wave_block = head + static_cast<unsigned>(tile.wave) * kWaveBytes;
    mix_base = kCompactLds
        ? head + static_cast<unsigned>(kM16CompactMixBase)
        : head + kM16MixBase + static_cast<unsigned>(tile.wave) * kM16MixWaveBytes;
    if constexpr (kSharedEntry)
    {
      if (first_frame)
        sync_only_pinned();
      // 会合后先读共享系数，再发本 wave 的 R1；五读块内的 VM1 保护私有 X/R0、允许 R1 在飞。
      if (tile.wave_produces)
        issue_ds_b128_2(cbase_s, post_s, rC0, rP);
      if (tile.producer_valid)
        load_residual_x4(res_soff + route_bytes, res_voff,
                        wave_lds + 1u * kM16StreamBytes);
    }

    // ---- 首批七条 b128：X、R0、comb0、post、comb1..3；lgkmcnt(3) 交前四条 -----
    u32x4 dX = u32x4{0, 0, 0, 0};
    u32x4 dR0 = u32x4{0, 0, 0, 0};
    u32x4 dc0 = u32x4{0, 0, 0, 0};
    u32x4 dpost = u32x4{0, 0, 0, 0};
    u32x4 dc1 = u32x4{0, 0, 0, 0};
    u32x4 dc2 = u32x4{0, 0, 0, 0};
    u32x4 dc3 = u32x4{0, 0, 0, 0};
    const unsigned cbase = mix_base + static_cast<unsigned>(tile.column) * 64u;
    const unsigned post_lds = mix_base + 256u + static_cast<unsigned>(tile.column) * 16u;
    // 满块的 shifted pre 读共享槽；真尾块仍读本 wave 私有槽。
    const unsigned pre_lds =
        kSharedEntry ? pre_s : (mix_base + 320u + static_cast<unsigned>(tile.column) * 16u);
    const unsigned rx_x = wave_block + 4u * kM16StreamBytes + lane16;
    const unsigned rx_r0 = wave_block + 0u * kM16StreamBytes + lane16;
    const unsigned rx_r1 = wave_block + 1u * kM16StreamBytes + lane16;
    const unsigned rx_r2 = wave_block + 2u * kM16StreamBytes + lane16;
    const unsigned rx_r3 = wave_block + 3u * kM16StreamBytes + lane16;
    if (tile.wave_produces)
    {
      if constexpr (kSharedEntry)
      {
        // 共享满块：vmcnt(1) 门与 R0/C1..C3 四条 b128 读同块；C0/post 已在会合后发出。
        // 紧凑布局下 X 已是 VGPR（入口直接 buffer_load），不再占一条 ds_read_b128。
        if constexpr (kCompactLds)
        {
          u32x2 xlo_o, xhi_o;
          wait_vm1_four_b128_x(rX, pre5_r0, cbase_s + 16u, cbase_s + 32u, cbase_s + 48u,
                               xlo_o, xhi_o, rR0, rC1, rC2, rC3);
          rX = u32x4{xlo_o[0], xlo_o[1], xhi_o[0], xhi_o[1]};
        }
        else
        {
          wait_vm1_five_b128(pre5_x, pre5_r0, cbase_s + 16u, cbase_s + 32u, cbase_s + 48u,
                             rX, rR0, rC1, rC2, rC3);
        }
        // 满块：R2/R3 的直写落在五读之后、LGKM3 之前，只占 VM。
        if constexpr (kFullBlock)
        {
          load_residual_x4(res_soff + 2u * route_bytes, res_voff,
                          wave_lds + 2u * kM16StreamBytes);
          load_residual_x4(res_soff + 3u * route_bytes, res_voff,
                          wave_lds + 3u * kM16StreamBytes);
        }
        u32x2 h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b;
        ready_lgkm_four_of_seven<kGateEntry7>(rC0, rP, rX, rR0, h0a, h0b, h1a, h1b, h2a, h2b,
                                             h3a, h3b);
        dc0 = u32x4{h0a[0], h0a[1], h0b[0], h0b[1]};
        dpost = u32x4{h1a[0], h1a[1], h1b[0], h1b[1]};
        dX = u32x4{h2a[0], h2a[1], h2b[0], h2b[1]};
        dR0 = u32x4{h3a[0], h3a[1], h3b[0], h3b[1]};
      }
      else
      {
        issue_ds_b128_7(rx_x, rx_r0, cbase, post_lds, cbase + 16u, cbase + 32u, cbase + 48u,
                        rX, rR0, rC0, rP, rC1, rC2, rC3);
        // 满块：R2/R3 的直写挪到首批七读之后，落在 LGKM3 的等待窗口里（VM 域，不占 LGKM）。
        if constexpr (kFullBlock)
        {
          load_residual_x4(res_soff + 2u * route_bytes, res_voff,
                          wave_lds + 2u * kM16StreamBytes);
          load_residual_x4(res_soff + 3u * route_bytes, res_voff,
                          wave_lds + 3u * kM16StreamBytes);
        }
        u32x2 h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b;
        ready_lgkm_four_of_seven<kGateEntry7>(rX, rR0, rC0, rP, h0a, h0b, h1a, h1b, h2a, h2b,
                                             h3a, h3b);
        dX = u32x4{h0a[0], h0a[1], h0b[0], h0b[1]};
        dR0 = u32x4{h1a[0], h1a[1], h1b[0], h1b[1]};
        dc0 = u32x4{h2a[0], h2a[1], h2b[0], h2b[1]};
        dpost = u32x4{h3a[0], h3a[1], h3b[0], h3b[1]};
      }
      dc1 = rC1;  // 三条 comb 保持 raw，由后段的 lgkmcnt(0) 标记就绪
      dc2 = rC2;
      dc3 = rC3;
    }

    // ---- 首段：route 0..3 依次算；中间夹 R2/R3/[pre] 直写与 F0.p0/p1 ----------
    // 首段（post*X + comb0*R0）的 route 累加初值；后段在此基础上继续累加 R1..R3。
    float mix0[kNumRoutes][8];
    if (tile.producer_valid)
    {
      F32x4Parts kp;
      kp.v = __builtin_bit_cast(fp32x4, dpost);
      F32x4Parts kc0;
      kc0.v = __builtin_bit_cast(fp32x4, dc0);
      const bf16x8 xv = __builtin_bit_cast(bf16x8, dX);
      const bf16x8 r0v = __builtin_bit_cast(bf16x8, dR0);
#pragma unroll
      for (int i = 0; i < 8; ++i) mix0[0][i] = __builtin_fmaf(kp.f[0], bf16_bits_to_f32(xv[i]),
                                                             kc0.f[0] * bf16_bits_to_f32(r0v[i]));
    }
    if (!kFullBlock && tile.producer_valid)
      load_residual_x4(res_soff + 2u * route_bytes, res_voff,
                      wave_lds + 2u * kM16StreamBytes);
    if (tile.producer_valid)
    {
      F32x4Parts kp;
      kp.v = __builtin_bit_cast(fp32x4, dpost);
      F32x4Parts kc0;
      kc0.v = __builtin_bit_cast(fp32x4, dc0);
      const bf16x8 xv = __builtin_bit_cast(bf16x8, dX);
      const bf16x8 r0v = __builtin_bit_cast(bf16x8, dR0);
#pragma unroll
      for (int i = 0; i < 8; ++i) mix0[1][i] = __builtin_fmaf(kp.f[1], bf16_bits_to_f32(xv[i]),
                                                             kc0.f[1] * bf16_bits_to_f32(r0v[i]));
    }
    if (!kFullBlock && tile.producer_valid)
      load_residual_x4(res_soff + 3u * route_bytes, res_voff,
                      wave_lds + 3u * kM16StreamBytes);
    if (tile.producer_valid)
    {
      F32x4Parts kp;
      kp.v = __builtin_bit_cast(fp32x4, dpost);
      F32x4Parts kc0;
      kc0.v = __builtin_bit_cast(fp32x4, dc0);
      const bf16x8 xv = __builtin_bit_cast(bf16x8, dX);
      const bf16x8 r0v = __builtin_bit_cast(bf16x8, dR0);
#pragma unroll
      for (int i = 0; i < 8; ++i) mix0[2][i] = __builtin_fmaf(kp.f[2], bf16_bits_to_f32(xv[i]),
                                                             kc0.f[2] * bf16_bits_to_f32(r0v[i]));
    }
    if constexpr (kShiftedMode && !kSharedEntry)
    {
      if (first_frame && pp_lane)
        buf_load_lds_x4(inputs.pre, static_cast<unsigned>(tile.wave) * 64u, tile.lane * 16,
                        mix_wave_lds + 320u);
    }
    // kStagedRx 把 F0.p0/p1 挪到 R1 的 DS 等待窗口内（见下面的衔接门）；其余路径留在原位。
    // 多帧满块旧调度在衔接门内发射 F0.p0/p1，这里不能提前重复。
    if constexpr (!kFullBlock)
      fn_load_half01(fn_raw[0][0], fn_raw[0][1], 0u);
    if (tile.producer_valid)
    {
      F32x4Parts kp;
      kp.v = __builtin_bit_cast(fp32x4, dpost);
      F32x4Parts kc0;
      kc0.v = __builtin_bit_cast(fp32x4, dc0);
      const bf16x8 xv = __builtin_bit_cast(bf16x8, dX);
      const bf16x8 r0v = __builtin_bit_cast(bf16x8, dR0);
#pragma unroll
      for (int i = 0; i < 8; ++i) mix0[3][i] = __builtin_fmaf(kp.f[3], bf16_bits_to_f32(xv[i]),
                                                             kc0.f[3] * bf16_bits_to_f32(r0v[i]));
    }

    // ---- 衔接门：共享满块一条 vmcnt(2) 只留 F0.p0/p1；kStagedRx 把它拆成
    //      vmcnt(2)→DS R1 →（F0-late）→ vmcnt(3)→DS R2 → vmcnt(2)→DS R3 -------------
    if constexpr (kFullBlock)
    {
      u32x4 dR1 = u32x4{0, 0, 0, 0};
      u32x4 dR2 = u32x4{0, 0, 0, 0};
      u32x4 dR3 = u32x4{0, 0, 0, 0};
      u32x4 dPre = u32x4{0, 0, 0, 0};
      f32x2 mix_pairs[kNumRoutes][4];
      if constexpr (kFullBlock)
      {
        auto read_rx = [&](auto route_tag, auto wait_tag, u32x4 &raw) {
          constexpr unsigned route = decltype(route_tag)::value;
          constexpr int wait = decltype(wait_tag)::value;
          const unsigned ready = wait_vm_ready_bank<wait>(arena_lds);
          issue_ds_b128_1(ready + static_cast<unsigned>(tile.wave) * kWaveBytes +
                              route * kM16StreamBytes + lane16, raw);
        };
        auto accumulate_rx = [&](auto first_tag, u32x4 raw, u32x4 coeff) {
          constexpr int first = decltype(first_tag)::value;
          const auto rx = __builtin_bit_cast(bf16x8, raw);
          const auto c = __builtin_bit_cast(fp32x4, coeff);
          f32x2 pairs[4];
#pragma unroll
          for (int i = 0; i < 4; ++i)
            pairs[i] = f32x2{bf16_bits_to_f32(rx[2 * i]), bf16_bits_to_f32(rx[2 * i + 1])};
#pragma unroll
          for (int j = first; j < first + 2; ++j)
            mix_r1_route_m16(f32x2{c[j], c[j]}, pairs[0], pairs[1], pairs[2], pairs[3],
                             mix_pairs[j][0], mix_pairs[j][1], mix_pairs[j][2], mix_pairs[j][3],
                             mix_pairs[j][0], mix_pairs[j][1], mix_pairs[j][2], mix_pairs[j][3]);
        };
        using FirstRoutes = std::integral_constant<int, 0>;
        using LastRoutes = std::integral_constant<int, 2>;
        using Wait2 = std::integral_constant<int, 2>;
        using Wait3 = std::integral_constant<int, 3>;
        u32x4 r1_raw, r2_raw, r3_raw;
        // VM2 允许 R2/R3 尚未完成。等待 R1 的 LDS 读取期间发射 F0。
        read_rx(std::integral_constant<int, 1>{}, Wait2{}, r1_raw);
        fn_load_half01(fn_raw[0][0], fn_raw[0][1], 0u);
#pragma unroll
        for (int j = 0; j < kNumRoutes; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i)
            mix_pairs[j][i] = f32x2{mix0[j][2 * i], mix0[j][2 * i + 1]};
        u32x2 r1lo, r1hi, c1lo, c1hi, c2lo, c2hi, c3lo, c3hi;
        ready_lgkm4_m16(r1_raw, dc1, dc2, dc3, r1lo, r1hi, c1lo, c1hi, c2lo, c2hi, c3lo, c3hi);
        dR1 = u32x4{r1lo[0], r1lo[1], r1hi[0], r1hi[1]};
        dc1 = u32x4{c1lo[0], c1lo[1], c1hi[0], c1hi[1]};
        dc2 = u32x4{c2lo[0], c2lo[1], c2hi[0], c2hi[1]};
        dc3 = u32x4{c3lo[0], c3lo[1], c3hi[0], c3hi[1]};
        accumulate_rx(FirstRoutes{}, dR1, dc1);
        // VM3 留下 R3 和 F0.p0/p1，随后 VM2 只留下 F0 的两条读取。
        read_rx(std::integral_constant<int, 2>{}, Wait3{}, r2_raw);
        accumulate_rx(LastRoutes{}, dR1, dc1);
        u32x2 lo, hi;
        ready_lgkm_b128_m16(r2_raw, lo, hi);
        dR2 = u32x4{lo[0], lo[1], hi[0], hi[1]};
        accumulate_rx(FirstRoutes{}, dR2, dc2);
        read_rx(std::integral_constant<int, 3>{}, Wait2{}, r3_raw);
        u32x4 pre_raw;
        if constexpr (kShiftedMode) issue_ds_b128_1(pre_lds, pre_raw);
        accumulate_rx(LastRoutes{}, dR2, dc2);
        ready_lgkm_b128_m16(r3_raw, lo, hi);
        dR3 = u32x4{lo[0], lo[1], hi[0], hi[1]};
        if constexpr (kShiftedMode)
        {
          ready_lgkm_b128_m16(pre_raw, lo, hi);
          dPre = u32x4{lo[0], lo[1], hi[0], hi[1]};
        }
      }
      else if (tile.wave_produces)
      {
        const unsigned head2 = wait_vm_ready_bank<kGateEntryVM2>(arena_lds);
        const unsigned wave_block2 = head2 + static_cast<unsigned>(tile.wave) * kWaveBytes;
        const unsigned l1 = wave_block2 + 1u * kM16StreamBytes + lane16;
        const unsigned l2 = wave_block2 + 2u * kM16StreamBytes + lane16;
        const unsigned l3 = wave_block2 + 3u * kM16StreamBytes + lane16;
        u32x4 sR1;
        u32x4 sR2;
        u32x4 sR3;
        u32x4 sP;
        issue_ds_b128_4(l1, l2, l3, pre_lds, sR1, sR2, sR3, sP);
        u32x2 q1a, q1b, q2a, q2b, q3a, q3b, qpa, qpb;
        ready_lgkm0_late_rx<0>(sR1, sR2, sR3, sP, dc1, dc2, dc3, q1a, q1b, q2a, q2b, q3a, q3b,
                               qpa, qpb);
        dR1 = u32x4{q1a[0], q1a[1], q1b[0], q1b[1]};
        dR2 = u32x4{q2a[0], q2a[1], q2b[0], q2b[1]};
        dR3 = u32x4{q3a[0], q3a[1], q3b[0], q3b[1]};
        dPre = u32x4{qpa[0], qpa[1], qpb[0], qpb[1]};
      }

      // ---- 后段：逐 route 累加 R1..R3 → BF16 Z → 平方和；夹 F0.p2 / F1 三点 ------
      // 后段顺序：route 0 的 Z 与平方和之后发 F0.p2，route 1 之后发
      // F1.p0/p1，route 2 之后发 F1.p2；四个 Fn 发射点都在 wave 均匀作用域。
      float uacc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) uacc[i] = 0.0f;
      {
        F32x4Parts kc1;
        kc1.v = __builtin_bit_cast(fp32x4, dc1);
        F32x4Parts kc2;
        kc2.v = __builtin_bit_cast(fp32x4, dc2);
        F32x4Parts kc3;
        kc3.v = __builtin_bit_cast(fp32x4, dc3);
        F32x4Parts kpf;
        kpf.v = __builtin_bit_cast(fp32x4, dPre);
        const bf16x8 r1v = __builtin_bit_cast(bf16x8, dR1);
        const bf16x8 r2v = __builtin_bit_cast(bf16x8, dR2);
        const bf16x8 r3v = __builtin_bit_cast(bf16x8, dR3);
        f32x2 r3_pairs[4];
        if constexpr (kFullBlock)
        {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            r3_pairs[i] = f32x2{bf16_bits_to_f32(r3v[2 * i]), bf16_bits_to_f32(r3v[2 * i + 1])};
        }
        Bf16x8Bits zb[kNumRoutes];
        auto do_route = [&](auto j_tag) {
          constexpr int j = decltype(j_tag)::value;
          if constexpr (kFullBlock)
          {
            auto &mix = mix_pairs[j];
            mix_r1_route_m16(f32x2{kc3.f[j], kc3.f[j]}, r3_pairs[0], r3_pairs[1],
                             r3_pairs[2], r3_pairs[3], mix[0], mix[1], mix[2], mix[3],
                             mix[0], mix[1], mix[2], mix[3]);
          }
          convert_bf16_rne<8, f32_to_bf16_rne_fast>(
              [&](int i) {
                float v;
                if constexpr (kFullBlock)
                  v = mix_pairs[j][i >> 1][i & 1];
                else
                {
                  v = __builtin_fmaf(kc1.f[j], bf16_bits_to_f32(r1v[i]), mix0[j][i]);
                  v = __builtin_fmaf(kc2.f[j], bf16_bits_to_f32(r2v[i]), v);
                  v = __builtin_fmaf(kc3.f[j], bf16_bits_to_f32(r3v[i]), v);
                }
                return v;
              },
              [&](int i, uint16_t bits) {
                zb[j].s[i] = bits;
                const float zr = bf16_bits_to_f32(bits);
                sqr += zr * zr;
                if constexpr (kShiftedMode) uacc[i] += kpf.f[j] * zr;
              });
          zval[j] = __builtin_bit_cast(u32x4, zb[j].v);
        };
        if (tile.producer_valid) do_route(std::integral_constant<int, 0>{});
        fn_load_p2(fn_raw[0][2], 0u);                                      // F0.p2
        if (tile.producer_valid) do_route(std::integral_constant<int, 1>{});
        fn_load_half01(fn_raw[1][0], fn_raw[1][1], kFnQ1);                 // F1.p0/p1
        if (tile.producer_valid) do_route(std::integral_constant<int, 2>{});
        fn_load_p2(fn_raw[1][2], kFnQ1);                                   // F1.p2
        if (tile.producer_valid) do_route(std::integral_constant<int, 3>{});
        if (tile.producer_valid)
        {
          if constexpr (kShiftedMode)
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
          else
          {
            uval = u32x4{0, 0, 0, 0};
          }
        }
      }
      if (!tile.producer_valid)
      {
#pragma unroll
        for (int j = 0; j < kNumRoutes; ++j) zval[j] = u32x4{0, 0, 0, 0};
        uval = u32x4{0, 0, 0, 0};
      }
    }
    else
    {
      u32x4 dR1 = u32x4{0, 0, 0, 0};
      u32x4 dR2 = u32x4{0, 0, 0, 0};
      u32x4 dR3 = u32x4{0, 0, 0, 0};
      u32x4 dPre = u32x4{0, 0, 0, 0};
      if (tile.wave_produces)
      {
        u32x4 sR1;
        u32x4 sR2;
        u32x4 sR3;
        u32x4 sP;
          const unsigned head2 =              tile.wave_produces ? wait_vm_ready_bank<kGateEntryVM2>(arena_lds) : arena_lds;
          const unsigned wave_block2 = head2 + static_cast<unsigned>(tile.wave) * kWaveBytes;
          issue_ds_b128_4(wave_block2 + 1u * kM16StreamBytes + lane16,
                          wave_block2 + 2u * kM16StreamBytes + lane16,
                          wave_block2 + 3u * kM16StreamBytes + lane16, pre_lds, sR1, sR2, sR3, sP);
          u32x2 q1a, q1b, q2a, q2b, q3a, q3b, qpa, qpb;
          ready_lgkm0_late_rx<0>(sR1, sR2, sR3, sP, dc1, dc2, dc3, q1a, q1b, q2a, q2b, q3a,
                                 q3b, qpa, qpb);
          dR1 = u32x4{q1a[0], q1a[1], q1b[0], q1b[1]};
          dR2 = u32x4{q2a[0], q2a[1], q2b[0], q2b[1]};
          dR3 = u32x4{q3a[0], q3a[1], q3b[0], q3b[1]};
          dPre = u32x4{qpa[0], qpa[1], qpb[0], qpb[1]};
      }

      // ---- 后段：逐 route 累加 R1..R3 → BF16 Z → 平方和；夹 F0.p2 / F1 三点 ------
      // 后段顺序：route 0 的 Z 与平方和之后发 F0.p2，route 1 之后发
      // F1.p0/p1，route 2 之后发 F1.p2；四个 Fn 发射点都在 wave 均匀作用域。
      float uacc[8];
  #pragma unroll
      for (int i = 0; i < 8; ++i) uacc[i] = 0.0f;
      {
        F32x4Parts kc1;
        kc1.v = __builtin_bit_cast(fp32x4, dc1);
        F32x4Parts kc2;
        kc2.v = __builtin_bit_cast(fp32x4, dc2);
        F32x4Parts kc3;
        kc3.v = __builtin_bit_cast(fp32x4, dc3);
        F32x4Parts kpf;
        kpf.v = __builtin_bit_cast(fp32x4, dPre);
        const bf16x8 r1v = __builtin_bit_cast(bf16x8, dR1);
        const bf16x8 r2v = __builtin_bit_cast(bf16x8, dR2);
        const bf16x8 r3v = __builtin_bit_cast(bf16x8, dR3);
        Bf16x8Bits zb[kNumRoutes];
        auto do_route = [&](auto j_tag) {
          constexpr int j = decltype(j_tag)::value;
          convert_bf16_rne<8, f32_to_bf16_rne_fast>(
              [&](int i) {
                float v = mix0[j][i];
                v = __builtin_fmaf(kc1.f[j], bf16_bits_to_f32(r1v[i]), v);
                v = __builtin_fmaf(kc2.f[j], bf16_bits_to_f32(r2v[i]), v);
                v = __builtin_fmaf(kc3.f[j], bf16_bits_to_f32(r3v[i]), v);
                return v;
              },
              [&](int i, uint16_t bits) {
                zb[j].s[i] = bits;
                const float zr = bf16_bits_to_f32(bits);
                sqr += zr * zr;
                if constexpr (kShiftedMode) uacc[i] += kpf.f[j] * zr;
              });
          zval[j] = __builtin_bit_cast(u32x4, zb[j].v);
        };
        if (tile.producer_valid) do_route(std::integral_constant<int, 0>{});
        fn_load_p2(fn_raw[0][2], 0u);                                      // F0.p2
        if (tile.producer_valid) do_route(std::integral_constant<int, 1>{});
        fn_load_half01(fn_raw[1][0], fn_raw[1][1], kFnQ1);                 // F1.p0/p1
        if (tile.producer_valid) do_route(std::integral_constant<int, 2>{});
        fn_load_p2(fn_raw[1][2], kFnQ1);                                   // F1.p2
        if (tile.producer_valid) do_route(std::integral_constant<int, 3>{});
        if (tile.producer_valid)
        {
          if constexpr (kShiftedMode)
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
          else
          {
            uval = u32x4{0, 0, 0, 0};
          }
        }
      }
      if (!tile.producer_valid)
      {
  #pragma unroll
        for (int j = 0; j < kNumRoutes; ++j) zval[j] = u32x4{0, 0, 0, 0};
        uval = u32x4{0, 0, 0, 0};
      }
    }

    // ---- 平方和归约：满块八分组用 DPP（XOR1/XOR2 + 一次 gather），其余走原路径 ----
    // DPP 版：两级 DPP 出每个 quad 的小计，一次 ds_bpermute 把四个 quad 代表收进新 quad，
    // 末两级 DPP 在 Z 放行、A0/A1 四读之后消费；gather 只发射不等待，由 Z 发布的
    // lgkmcnt(0) 一并交出，因此这条路径没有独立的 SQ 等待。
    // 原路径：每级一条 shuffle（shifted 每条 lane 两条：先 SQ.R 再 SQ.U），首级使用前
    // LGKM0，shifted 一级的两条之后 LGKM1 交 R、LGKM0 交 U。
    float sq_sub = 0.0f;
    if (last_frame && tile.wave_produces)
    {
      if (tile.producer_valid)
      {
        if constexpr (kSqDpp)
        {
          // 第一级：相邻 lane。shifted 偶 lane 发 U、奇 lane 发 R，DPP 之后偶 lane 得到
          // R 的 pair 和、奇 lane 得到 U 的 pair 和；normal 直接对 R 做 XOR1。
          float pair;
          if constexpr (kShiftedMode)
          {
            const bool odd = (tile.lane & 1) != 0;
            const float send = odd ? sqr : squ;
            const float peer = dpp_xor1_raw(send);
            const float lhs = odd ? peer : sqr;
            const float rhs = odd ? squ : peer;
            pair = lhs + rhs;
          }
          else
          {
            pair = dpp_sum_xor1(sqr);
          }
          // 第二级：quad 内合两个 pair ⇒ 每个 quad 的规范代表持有小计；小计先以 FP32 保活，
          // 跨 quad 的最后两级由 Z 发布之后的 row-shift DPP 完成。
          sq_sub = dpp_sum_xor2(pair);
        }
        else if constexpr (kShiftedMode)
        {
          float sr = sqr;
          float su = squ;
          float ar;
          float au;
          shfl_xor2_lgkm<1>(sr, su, ar, au);
          sr += ar;
          su += au;
          shfl_xor2_lgkm<2>(sr, su, ar, au);
          sr += ar;
          su += au;
          shfl_xor2_lgkm<4>(sr, su, ar, au);
          sr += ar;
          su += au;
          shfl_xor2_lgkm<8>(sr, su, ar, au);
          sr += ar;
          su += au;
          sqr = sr;
          squ = su;
        }
        else
        {
          float sr = sqr;
          sr += shfl_xor_lgkm0<1>(sr);
          sr += shfl_xor_lgkm0<2>(sr);
          sr += shfl_xor_lgkm0<4>(sr);
          sr += shfl_xor_lgkm0<8>(sr);
          sqr = sr;
        }
      }
    }

    // ---- Z 的 LDS 发布：每 lane 八条 b64（四 route × 两半）---------------------
    // 全 16 行都必须显式定义：补齐行在这里写零。
#pragma unroll
    for (int r = 0; r < kNumRoutes; ++r)
    {
      const unsigned plane = wave_block + z_row_rel +
                             static_cast<unsigned>(r) * static_cast<unsigned>(kM16StreamBytes);
      ds_write_b64_asm(plane + static_cast<unsigned>(z_wr0),
                       u32x2{zval[r][0], zval[r][1]});
      ds_write_b64_asm(plane + static_cast<unsigned>(z_wr1),
                       u32x2{zval[r][2], zval[r][3]});
    }

    // ---- Z 的跨 wave 发布：LGKM0 + barrier（完整块把 F2 三笔并进同一 asm 块）-----
    // 八条 Z 写之后没有更年轻的 LGKM 请求；跨 wave 可见性由该等待与 barrier 承担。
    // 完整块的 F2 在 barrier 放行后立刻发射，三项请求的先后由同一个块钉死。
    if constexpr (kFullBlock)
      publish_z_and_load_fn(fn_raw[2][0], fn_raw[2][1], fn_raw[2][2], inputs.fn,
                            fn_soff_b + 2u * kFnQ1, fn_voff);
    else
      sync_lgkm0_pinned();

    // ---- A 预取（bank0 = q0、bank1 = q1）与 ACC 阶段资源 -----------------------
    const unsigned za_row_base = head + static_cast<unsigned>(tile.mma_row >> 2) * kWaveBytes +
                                 static_cast<unsigned>(tile.mma_row & 3) * kM16TokenBytes +
                                 static_cast<unsigned>(tile.wave) * kM16StreamBytes;
    const int za_phase = z_swz_row_phase(tile.mma_row);
    auto za_addr = [&](int q, int a) {
      return za_row_base +
             2u * static_cast<unsigned>(((q * 32 + a * 16 + tile.column * 4) ^ za_phase));
    };
    u32x2 a_raw[2][2];  // [bank][lo/hi]
    ds_read_b64_asm(za_addr(0, 0), a_raw[0][0]);
    ds_read_b64_asm(za_addr(0, 1), a_raw[0][1]);
    ds_read_b64_asm(za_addr(1, 0), a_raw[1][0]);
    ds_read_b64_asm(za_addr(1, 1), a_raw[1][1]);

    // 满块八分组：Z 发布门与 A0/A1 四读发出后，用两级 row-shift DPP 完成跨 quad 归约，
    // 先覆盖住 A 读的延迟，再进入 q0 的 LDS/Fn 消费门。没有新增 LGKM 访存或独立 SQ 等待。
    if constexpr (kSqDpp)
    {
      if (tile.wave_produces)
      {
        if (tile.producer_valid)
        {
          const float t4 = dpp_row_add<4>(sq_sub);
          sqr = dpp_row_add<8>(t4);
          squ = 0.0f;
        }
      }
    }

    // 写回描述符与 ACC 地址；它们只在本阶段之后使用，放在这里让创建与 A 的等待重叠。
    const BufRsrc nres_rsrc =
        make_buffer_rsrc(p.new_residual + static_cast<int64_t>(tile.m_base) * kNumRoutes * hidden);
    const BufRsrc u_rsrc = make_buffer_rsrc(
        p.u_out != nullptr ? p.u_out + static_cast<int64_t>(tile.m_base) * hidden : nullptr);
    auto store_nres_x4 = [&](u32x4 v, unsigned soff) {
      if (!row_write_ok(tile.producer_row)) return;
      if constexpr (kShiftedMode)
        multi_buf_store_x4_slc(v, nres_rsrc, soff, res_voff);
      else
        buf_store_x4(v, nres_rsrc, soff, res_voff);
    };

    // ---- 四段 MMA：q0..q3 编译期展开 -------------------------------------------

    auto do_q = [&](auto q_tag) {
      constexpr int Q = decltype(q_tag)::value;
      constexpr int kBank = Q & 1;
      // Fn 槽与门值：完整块 q2 读槽 2（F2）、q3 读槽 0（F3，由 q0 回填写入），其余读 bank；
      // q0/q1 各有三条更年轻的 Fn 请求（F2 在 Z 放行后、F3 在 q0 第 6 条 MMAC 之后）。
      constexpr int kFnBank = (kFullBlock && Q >= 2) ? (Q == 2 ? 2 : 0) : kBank;
      constexpr int kExtraFn = (kFullBlock && Q < 2) ? 3 : 0;
      constexpr bool kSplitRefill = !kFullBlock && kGrouped && Q < 2;
      constexpr int kP01Wait = Q == 3 ? 1 : kGateFnP01 + kExtraFn;
      constexpr int kP2Wait = Q == 3 ? 0 : kGateFnP2 + kExtraFn + (kSplitRefill ? 2 : 0);
      // 1) A：q0..q2 前面还有两个年轻请求（下一段的两条）⇒ LGKM2；q3 是末段 ⇒ LGKM0。
      u32x2 a_lo;
      u32x2 a_hi;
      if constexpr (Q == 0 && (kStagedRx || (kFullBlock && !kGrouped)))
      {
        // q0 的 4 条 MMAC 直接吃 raw 半片：两个等待门与 MMAC 同一 asm，不生成 relay 搬运。
        mmac_q0_p01_direct<kGateA, kP01Wait>(a_raw[kBank][0], a_raw[kBank][1],
                                            fn_raw[kFnBank][0], fn_raw[kFnBank][1], acc0);
        // 第 5/6 条 MMAC 与 tile1 还要用这两片 A：MMAC 之后再取 raw，不落在等待窗口内。
        a_lo = a_raw[kBank][0];
        a_hi = a_raw[kBank][1];
      }
      else
      {
        if constexpr (Q == 3)
          ready_lgkm_a<0>(a_raw[kBank][0], a_raw[kBank][1], a_lo, a_hi);
        else
          ready_lgkm_a<kGateA>(a_raw[kBank][0], a_raw[kBank][1], a_lo, a_hi);
        // 2) Fn p0/p1：门上立即数是 kP01Wait（满块 q0/q1 各 7、q2 4、q3 1）。
        u32x2 p0_lo;
        u32x2 p0_hi;
        u32x2 p1_lo;
        u32x2 p1_hi;
        ready_vm_fn2<kP01Wait>(fn_raw[kFnBank][0], fn_raw[kFnBank][1], p0_lo, p0_hi, p1_lo,
                               p1_hi);
        const BF16P16Pair p0 = {__builtin_bit_cast(bf16x4, p0_lo),
                                __builtin_bit_cast(bf16x4, p0_hi)};
        const BF16P16Pair p1 = {__builtin_bit_cast(bf16x4, p1_lo),
                                __builtin_bit_cast(bf16x4, p1_hi)};
        const bf16x4 pa_lo4 = __builtin_bit_cast(bf16x4, a_lo);
        const bf16x4 pa_hi4 = __builtin_bit_cast(bf16x4, a_hi);
        acc0 = mmac_bf16_16x16x16(pa_lo4, p0.half0, acc0);
        acc0 = mmac_bf16_16x16x16(pa_lo4, p1.half0, acc0);
        acc0 = mmac_bf16_16x16x16(pa_hi4, p0.half1, acc0);
        acc0 = mmac_bf16_16x16x16(pa_hi4, p1.half1, acc0);
      }
      const bf16x4 a_lo4 = __builtin_bit_cast(bf16x4, a_lo);
      const bf16x4 a_hi4 = __builtin_bit_cast(bf16x4, a_hi);
      // 提前回填（只在八分组尾块）：第四条 MMAC 已消费完本段 p0/p1，当前 bank 的两个
      // p0/p1 槽可以立刻承接下一段的 p0/p1；p2 槽仍持有本段 p2（第五、六条 MMAC 要用）。
      // 满块不再预发 p0/p1：Fn 的槽位寿命改为 F2/F3 两个整组，见下面的回填块。
      if constexpr (kSplitRefill)
      {
        fn_load_half01(fn_raw[kBank][0], fn_raw[kBank][1],
                       static_cast<unsigned>((Q + 2) * kPackedFnChunkBytes));
      }
      // 3) Fn p2：门上立即数是 kP2Wait（满块 q0/q1 各 6、q2 3、q3 0；
      //    八分组尾块的提前 p0/p1 回填再多两条年轻请求 ⇒ 5）。
      u32x2 p2_lo;
      u32x2 p2_hi;
      ready_vm_fn1<kP2Wait>(fn_raw[kFnBank][2], p2_lo, p2_hi);
      const BF16P16Pair p2 = {__builtin_bit_cast(bf16x4, p2_lo),
                              __builtin_bit_cast(bf16x4, p2_hi)};
      // 4) 末段：p2 的 VM0 之后先发晚写回，再补完 tile1 的两次 MMA。
      if constexpr (Q == 3)
      {
        if (tile.producer_valid)
        {
          store_nres_x4(zval[0], res_soff + 0u * route_bytes);
          store_nres_x4(zval[1], res_soff + 1u * route_bytes);
          if constexpr (!kGrouped)
          {
            store_nres_x4(zval[2], res_soff + 2u * route_bytes);
            store_nres_x4(zval[3], res_soff + 3u * route_bytes);
            if constexpr (kShiftedMode)
              if (row_write_ok(tile.producer_row))
                buf_store_x4(uval, u_rsrc, x_soff, x_voff);
          }
        }
        // 平方和：全 DPP 版由 16-lane 组的 lane 15（normal）与 lane 14/15（shifted 的 R/U）发布；
        // 其余路径仍由组首 lane 用一条 dwordx2 发布 R 与 U。
        if constexpr (kSqDpp)
        {
          const bool sq_prod = kShiftedMode ? ((tile.lane & 15) >= 14) : ((tile.lane & 15) == 15);
          if (last_frame && sq_prod && tile.producer_valid && row_write_ok(tile.producer_row))
          {
            float *slot = p.partial +
                          (static_cast<int64_t>(tile.m_base + tile.producer_row) * p.num_slots + split) *
                              kSlotsPerToken;
            if constexpr (kShiftedMode)
              // lane&1 选择槽：lane 14 写 R 槽，lane 15 写紧随其后的 U 槽
              gst_sq_dword_masked(slot + kSqRSlot + (tile.lane & 1), sqr,
                                  0xC000C000C000C000ull);
            else
              gst_sq_x2(slot + kSqRSlot, sqr, 0.0f);
          }
        }
        else if (last_frame && (tile.lane & 15) == 0 && tile.producer_valid &&
                 row_write_ok(tile.producer_row))
        {
          float *slot = p.partial +
                        (static_cast<int64_t>(tile.m_base + tile.producer_row) * p.num_slots + split) *
                            kSlotsPerToken;
          gst_sq_x2(slot + kSqRSlot, sqr, squ);
        }
      }
      acc1 = mmac_bf16_16x16x16(a_lo4, p2.half0, acc1);
      // 写回分批（grouped）：第一条 MMAC 之后再放 Z2/Z3，第六条之后再放 shifted 的 U。
      if constexpr (Q == 3 && kGrouped)
      {
        if (tile.producer_valid)
        {
          store_nres_x4(zval[2], res_soff + 2u * route_bytes);
          store_nres_x4(zval[3], res_soff + 3u * route_bytes);
        }
      }
      acc1 = mmac_bf16_16x16x16(a_hi4, p2.half1, acc1);
      if constexpr (Q == 3 && kGrouped)
      {
        if constexpr (kShiftedMode)
        {
          if (tile.producer_valid && row_write_ok(tile.producer_row))
            buf_store_x4(uval, u_rsrc, x_soff, x_voff);
        }
      }
      // 5) 回填：满块在 q0 第 6 条 MMAC 之后发 F3（复用已消费完的槽 0）与 A2；
      //    q1 末尾只补 A3。尾块沿用既有布局的 F2/F3 回填序。
      if constexpr (Q < 2)
      {
        constexpr unsigned kRefill = static_cast<unsigned>(Q + 2) * kFnQ1;
        if constexpr (kFullBlock)
        {
          if constexpr (Q == 0)
            fn_load_burst(fn_raw[0][0], fn_raw[0][1], fn_raw[0][2], 3u * kFnQ1);
        }
        else if constexpr (kGrouped)
        {
          // p0/p1 已在第四条 MMAC 之后发出，这里只补 p2。
          fn_load_p2(fn_raw[kBank][2], kRefill);
        }
        else
        {
          fn_load_burst(fn_raw[kBank][0], fn_raw[kBank][1], fn_raw[kBank][2], kRefill);
        }
        ds_read_b64_asm(za_addr(Q + 2, 0), a_raw[kBank][0]);
        ds_read_b64_asm(za_addr(Q + 2, 1), a_raw[kBank][1]);
      }
    };
    do_q(std::integral_constant<int, 0>{});
    do_q(std::integral_constant<int, 1>{});
    do_q(std::integral_constant<int, 2>{});
    do_q(std::integral_constant<int, 3>{});

      if (!last_frame)
        sync_lgkm0_pinned();
    }

    if constexpr (kOverlapTail)
      publish_m16_partial_overlap<kGrouped, kCompactLds>(p, arena_lds, acc_wr0, acc_wr1, acc_rd_off,
                                            acc0, acc1, tile.m_base, tile.mma_row, tile.valid_rows,
                                            split, tile.wave, tile.column, write_floor);
    else
      publish_m16_partial<kFullBlock, kGrouped, kCompactLds>(p, arena_lds, acc_wr0, acc_wr1, acc_rd_off,
                                                acc0, acc1, tile.m_base, tile.mma_row, tile.valid_rows,
                                                split, tile.wave, tile.column);
  }

  void launch_m16_multi_frame(const MainParams &main, dim3 grid, hipStream_t stream,
                                 bool shifted, bool full_tokens, bool grouped)
  {
    if (shifted)
    {
      // Overlap-Tail only pays off for the grouped 2-CTA/CU instance and a
      // reasonably full tail block; measured T65(tail1)/T1025(non-grouped)
      // regress because the overlapped 16-row body redoes too many rows.
      const int tail_rows = main.num_tokens % kBlockM16;
      const bool overlap_tail = grouped && main.num_tokens >= kBlockM16 && tail_rows != 0 &&
                                tail_rows >= (kBlockM16 / 2);
      if (grouped)
      {
        if (full_tokens)
          mega_mhc_main_m16_kernel<1, true, true><<<grid, kNumThreads, 0, stream>>>(main);
        else if (overlap_tail)
          mega_mhc_main_m16_overlap_tail_kernel<1, true><<<grid, kNumThreads, 0, stream>>>(main);
        else
          mega_mhc_main_m16_kernel<1, false, true><<<grid, kNumThreads, 0, stream>>>(main);
      }
      else if (full_tokens)
        mega_mhc_main_m16_kernel<1, true, false><<<grid, kNumThreads, 0, stream>>>(main);
      else
        mega_mhc_main_m16_kernel<1, false, false><<<grid, kNumThreads, 0, stream>>>(main);
    }
    else if (grouped)
    {
      if (full_tokens)
        mega_mhc_main_m16_kernel<0, true, true><<<grid, kNumThreads, 0, stream>>>(main);
      else
        mega_mhc_main_m16_kernel<0, false, true><<<grid, kNumThreads, 0, stream>>>(main);
    }
    else if (full_tokens)
      mega_mhc_main_m16_kernel<0, true, false><<<grid, kNumThreads, 0, stream>>>(main);
    else
      mega_mhc_main_m16_kernel<0, false, false><<<grid, kNumThreads, 0, stream>>>(main);
  }
}  // namespace deepgemm::mega_mhc
