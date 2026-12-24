// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Decode (small-token) phased MegaMoE kernel for HCU gfx938.
//
// Execution model (structurally different from mega_moe_fp8_kernel_unified):
//   * one persistent grid, sized to keep all CTAs resident;
//   * whole-grid phase barriers instead of per-pool-block arrival counters;
//   * source-driven dispatch: receive or pull a row once per peer and
//     fan it out to matching local experts using relaxed ordinals;
//   * L1 writes BF16. Overlapped grids quantize on the last column;
//   * G2 scatters straight to the peer combine rows with packed 16-byte
//     stores (32 lanes/row, two rows per wave);
//   * completion is a single fused barrier (last CTA zeroes the local
//     ordinal counters and performs the cross-rank handshake).
//
// Preconditions enforced by the host launcher:
//   * FP8 or INT8 weights as selected by kIsInt8, with the instantiated shape;
//   * exact <experts_per_rank, ranks> use specialized decode instances; other
//     compatible topologies use the generic <0,0> instance and read topology
//     from launch arguments;
//   * the L1 ring buffer is OFF (pool_row addressing assumes a full pool);
//   * the symmetric buffer was created with decode = true and the L1
//     weights/scales use the 7D pair32 layout with SEPARATED gate/up halves.

#include "params.h"
#include "buffer_layout.cuh"
#include "comm.cuh"
#include "decode_tile.cuh"
#include "decode_quant.cuh"

namespace deep_gemm::mega::hcu {

__device__ __forceinline__ uint32_t phase_inclusive_sum(uint32_t value) {
    const uint32_t lane = threadIdx.x % kWarpSize;
    #pragma unroll
    for (uint32_t offset = 1; offset < kWarpSize; offset *= 2) {
        const uint32_t prior = __shfl_up(value, offset, kWarpSize);
        if (lane >= offset) value += prior;
    }
    return value;
}

// All ranks of a decode launch share a capacity and an IPC layout. For
// direct dispatch one sender owns each start slot. The payload is the actual
// length plus one, including for empty ranks. Reading and clearing the slot
// precedes the rank barrier at completion (slot 3), so the next launch cannot
// reuse it early. Token counts, BM and weight format may vary across ranks.
__device__ __forceinline__ void phase_publish_count(
    int** signals, uint32_t rank, uint32_t ranks, int count) {
    if (threadIdx.x < ranks)
        __hip_atomic_store(signals[threadIdx.x] + ranks + rank, count + 1,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint32_t phase_wait_count(int* slot) {
    int value;
    while (!(value = __hip_atomic_load(slot, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)))
        __builtin_amdgcn_s_sleep(1);
    return static_cast<uint32_t>(value - 1);
}

__device__ __forceinline__ void phase_exchange_counts(
    uint8_t* sym_buffer, int** signals, uint32_t rank, uint32_t ranks,
    bool send_counts, int count, uint32_t* counts, int64_t* deltas) {
    auto** peers = get_peer_buffer_ptrs(sym_buffer);
    if (send_counts) {
        phase_publish_count(signals, rank, ranks, count);
        if (threadIdx.x < ranks) {
            auto* slot = signals[rank] + ranks + threadIdx.x;
            counts[threadIdx.x] = phase_wait_count(slot);
            __hip_atomic_store(slot, 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    } else {
        if (threadIdx.x == 0)
            *get_runtime_num_tokens_ptr(sym_buffer, ranks) = count;
        __syncthreads();
        rank_barrier(signals, rank, ranks, 1);
        if (threadIdx.x < ranks)
            counts[threadIdx.x] = *get_runtime_num_tokens_ptr(peers[threadIdx.x], ranks);
    }
    if (threadIdx.x < ranks)
        deltas[threadIdx.x] = reinterpret_cast<intptr_t>(peers[threadIdx.x]) -
                             reinterpret_cast<intptr_t>(peers[rank]);
}

// A block sends to rank + block and receives from rank - block. Its
// mailbox has one writer and one reader per launch. Negative lengths
// indicate a staged packet, positive lengths request a pull. Offset by
// one so an empty rank still publishes. The final rank barrier prevents
// the next launch from overwriting a slot or packet still in use.
__device__ __forceinline__ int exchange_packet_slot(
    decode_pair32::DispatchPackets packets, uint32_t block, int64_t delta, int value) {
    auto* local = packets.slots + block * decode_pair32::DispatchPackets::slot_stride;
    auto* remote = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(local) + delta);
    __hip_atomic_store(remote, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    int received;
    while (!(received = __hip_atomic_load(local, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)))
        __builtin_amdgcn_s_sleep(1);
    __hip_atomic_store(local, 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    return received;
}

// A pull grid may have a different number of blocks, or no local tokens.
// Use one wave per peer to service every slot owned by a push grid. It
// can always read the original input, even if that peer staged a copy.
template <uint32_t TopK, bool IsInt8, uint32_t Hidden, uint32_t Intermediate>
__device__ __forceinline__ void phase_pull_counts(
    uint8_t* sym_buffer, int** signals, uint32_t rank, uint32_t ranks,
    uint32_t experts, int capacity, int count, void* end, uint32_t* counts, int64_t* deltas) {
    const uint32_t block = blockIdx.x;
    if (Hidden == 5120 && Intermediate == 2304 &&
        decode_pair32::packet_dispatch(TopK, experts, ranks, capacity)) {
        constexpr auto peers = decode_pair32::DispatchPackets::ranks;
        constexpr auto slots = decode_pair32::kDispatchBlocks / peers;
        static_assert(slots <= kWarpSize);
        if (block < peers && threadIdx.x < slots) {
            auto** ptrs = get_peer_buffer_ptrs(sym_buffer);
            auto delta = [&](uint32_t p) {
                return reinterpret_cast<intptr_t>(ptrs[p]) - reinterpret_cast<intptr_t>(sym_buffer);
            };
            const uint32_t dst = (rank + block) % peers;
            const uint32_t src = (rank + peers - block) % peers;
            const int received = exchange_packet_slot({end, uint32_t(capacity)}, threadIdx.x * peers + block,
                                                       delta(dst), count + 1);
            if (threadIdx.x == 0) {
                counts[src] = (received < 0 ? -received : received) - 1;
                deltas[src] = delta(src);
            }
        }
    } else if (block == 0) {
        const bool direct = !IsInt8 && decode_pair32::direct_topology(TopK, experts, ranks) &&
                            decode_pair32::direct_capacity(capacity);
        phase_exchange_counts(sym_buffer, signals, rank, ranks, direct, count, counts, deltas);
    }
}

// Each wave owns one (destination, token) at a time. Send a header to
// every peer, and the input only once if one or more routes hit it.
__device__ __forceinline__ void phase_push_rows(
    const BufferSlices& slices, decode_pair32::DispatchPackets packets, uint32_t rank,
    uint32_t capacity, uint32_t count, uint32_t dst, uint32_t experts, int64_t delta) {
    using Layout = decode_pair32::DispatchPackets;
    using Vector = int32_t __attribute__((vector_size(16)));
    constexpr uint32_t waves = 4, topk = 6;
    constexpr uint32_t stride = decode_pair32::kDispatchBlocks * waves / Layout::ranks;
    constexpr uint32_t vectors = Layout::hidden / (sizeof(Vector) * kWarpSize);
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint32_t first = blockIdx.x / Layout::ranks * waves + threadIdx.x / kWarpSize;
    const int64_t base = dst * experts;
    for (uint32_t token = first; token < count; token += stride) {
        const uint32_t index = rank * capacity + token;
        const int64_t id = lane < topk ? slices.input_topk_idx_buffer.get_data_buffer<int64_t>(token)[lane] : -1;
        const bool hit = id >= base && id < base + experts;
        auto* headers = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(packets.headers) + delta);
        if (lane <= topk)
            headers[index * Layout::header_words + lane] = lane == topk
                ? *slices.input_sf_buffer.get_data_buffer<uint32_t>(token)
                : (hit ? uint32_t(id - base) : UINT32_MAX);
        if (__ballot(hit)) {
            const auto* input = slices.input_token_buffer.get_data_buffer<Vector>(token);
            auto* output = reinterpret_cast<Vector*>(packets.rows + delta + index * Layout::hidden);
            Vector data[vectors];
            #pragma unroll
            for (int i = 0; i < vectors; ++i) data[i] = input[lane + i * kWarpSize];
            #pragma unroll
            for (int i = 0; i < vectors; ++i) output[lane + i * kWarpSize] = data[i];
        }
    }
    __threadfence_system();
    __syncthreads();
}

struct PhaseSourceToken {
    uint32_t rank;
    uint32_t token;
};

__device__ __forceinline__ PhaseSourceToken phase_source_token(
    uint32_t index, uint32_t rank_start, uint32_t rank_count, uint32_t num_ranks) {
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint64_t selected = __ballot(lane < num_ranks && rank_count != 0 &&
                                      index >= rank_start && index < rank_start + rank_count);
    const uint32_t rank = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
    const uint32_t token = __builtin_amdgcn_readfirstlane(index - __shfl(rank_start, rank, kWarpSize));
    return {rank, token};
}

enum class DecodeG1Schedule { Narrow, Wide, WideWithNarrowTail };

template <uint32_t kBlocks>
__device__ __forceinline__ void phase_grid_barrier(uint32_t* counter) {
    __syncthreads();
    __threadfence();
    grid_sync(counter, kBlocks);
    __syncthreads();
}

__device__ __forceinline__ void phase_profile_stamp(uint64_t* profile, uint32_t slot) {
#ifdef DG_MEGA_PROF
    if (profile != nullptr && threadIdx.x == 0)
        profile[blockIdx.x * 32 + slot] = clock64();
#endif
}

__device__ __forceinline__ uint64_t phase_profile_clock(uint64_t* profile) {
#ifdef DG_MEGA_PROF
    if (profile != nullptr && threadIdx.x == 0) return clock64();
#endif
    return 0;
}

__device__ __forceinline__ void phase_profile_value(
    uint64_t* profile, uint32_t slot, uint64_t value) {
#ifdef DG_MEGA_PROF
    if (profile != nullptr && threadIdx.x == 0) profile[blockIdx.x * 32 + slot] = value;
#endif
}

// Every scatter writer executes its system fence before joining this barrier.
// The last CTA observes all arrivals, completes the rank handshake, and
// releases the local epoch once combine is safe.  Safe here (unlike the
// unified path's send_count) because expert_recv_count_sum lives in the
// rank-local workspace: no peer ever reads it.
template <uint32_t kBlocks, typename Workspace>
__device__ __forceinline__ void phase_complete_ranks(
    uint32_t* counter, Workspace& workspace, int** signal_buffers,
    uint32_t rank, uint32_t experts_per_rank, uint32_t num_ranks,
    uint64_t* profile) {
    __shared__ uint32_t arrival;
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0)
        arrival = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    phase_profile_stamp(profile, 16);
    if ((arrival & 0xffffu) == kBlocks - 1u) {
        phase_profile_value(profile, 18, 1);
        if (threadIdx.x < experts_per_rank)
            *workspace.get_expert_recv_count_sum_ptr(threadIdx.x) = 0;
        __syncthreads();
        phase_profile_stamp(profile, 14);
        rank_barrier(signal_buffers, rank, num_ranks, 3);
        phase_profile_stamp(profile, 15);
        // Only the first wave polls the rank signals. Join all waves before the
        // leader publishes completion to the remaining local CTAs.
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(counter, 0x10000u - kBlocks,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else if (threadIdx.x == 0) {
        const uint32_t epoch = arrival & ~0xffffu;
        while ((__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & ~0xffffu) == epoch)
            __builtin_amdgcn_s_sleep(1);
    }
    phase_profile_stamp(profile, 17);
    __syncthreads();
}

struct PhaseGemmTile {
    uint32_t expert;
    uint32_t pool_row;
    uint32_t valid_rows;
    uint32_t column;
};

// Per-expert bookkeeping is a single-wavefront model: lane L (of 64) holds
// expert L's data.  experts_per_rank > 64 needs each lane to fold up to
// kExpertsPerLane = ceil(experts_per_rank/64) experts into slots, where slot
// s of lane L represents expert s*64+L (mirrors scheduler.cuh's
// MegaMoEScheduler::kExpertsPerLane).  At kExpertsPerLane == 1 (every
// specialized <=64-expert instance today) every loop below has exactly one
// iteration with s=0, e=lane, so this folds back to the original single-lane
// arithmetic bit-for-bit.
//
// ExpertRowFold scans a per-expert row COUNT (fan-out's padded pool offset,
// quant's raw token offset); ExpertTileFold scans a per-expert GEMM TILE
// count (G1/G2's dispatch).  Both compute a GLOBAL (across every expert, in
// increasing id order) exclusive prefix sum via a running `carry` that is
// folded in before moving to the next slot, so the per-slot ranges partition
// [0, total) with no gaps or overlaps.

template <uint32_t kExpertsPerLane>
struct ExpertRowFold {
    uint32_t count[kExpertsPerLane];        // this lane's raw count in slot s
    uint32_t token_start[kExpertsPerLane];  // global exclusive prefix of count
    uint32_t pool_start[kExpertsPerLane];   // global exclusive prefix of rows-padded count
    uint32_t total_tokens;                  // grand total of count across all experts
};

template <uint32_t kExpertsPerLane, typename CountFn>
__device__ __forceinline__ ExpertRowFold<kExpertsPerLane> decode_expert_row_fold(
    uint32_t experts_per_rank, uint32_t rows, uint32_t lane, CountFn count_of) {
    ExpertRowFold<kExpertsPerLane> f{};
    uint32_t token_carry = 0, pool_carry = 0;
    #pragma unroll
    for (uint32_t s = 0; s < kExpertsPerLane; ++s) {
        const uint32_t e = s * kWarpSize + lane;
        const uint32_t count = (e < experts_per_rank) ? count_of(e) : 0;
        const uint32_t incl = phase_inclusive_sum(count);
        const uint32_t padded = ceil_div_u32(count, rows) * rows;
        const uint32_t p_incl = phase_inclusive_sum(padded);
        f.count[s] = count;
        f.token_start[s] = token_carry + (incl - count);
        f.pool_start[s] = pool_carry + (p_incl - padded);
        token_carry += __shfl(incl, kWarpSize - 1, kWarpSize);
        pool_carry += __shfl(p_incl, kWarpSize - 1, kWarpSize);
    }
    f.total_tokens = token_carry;
    return f;
}

// Lookup by an ALREADY-KNOWN global expert id (fan-out's output_row).
template <uint32_t kExpertsPerLane>
__device__ __forceinline__ uint32_t expert_fold_lookup(
    const uint32_t (&excl)[kExpertsPerLane], uint32_t expert) {
    uint32_t result = 0;
    #pragma unroll
    for (uint32_t s = 0; s < kExpertsPerLane; ++s)
        if (expert / kWarpSize == s)
            result = __shfl(excl[s], expert % kWarpSize, kWarpSize);
    return result;
}

// Search by a flat global row index to find which expert owns it (quant's
// resolve_row); only the resolved pool row is needed, not the expert id.
template <uint32_t kExpertsPerLane>
__device__ __forceinline__ uint32_t decode_resolve_pool_row(
    const ExpertRowFold<kExpertsPerLane>& f, uint32_t experts_per_rank,
    uint32_t lane, uint32_t index) {
    uint32_t result = 0;
    #pragma unroll
    for (uint32_t s = 0; s < kExpertsPerLane; ++s) {
        const uint32_t e = s * kWarpSize + lane;
        const uint64_t selected = __ballot(e < experts_per_rank && f.count[s] != 0 &&
            index >= f.token_start[s] && index < f.token_start[s] + f.count[s]);
        if (selected != 0) {
            const uint32_t owner = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
            result = __shfl(f.pool_start[s], owner, kWarpSize) + index -
                     __shfl(f.token_start[s], owner, kWarpSize);
        }
    }
    return result;
}

template <uint32_t kExpertsPerLane>
struct ExpertTileFold {
    uint32_t count[kExpertsPerLane];
    uint32_t group_start[kExpertsPerLane];  // global exclusive prefix of groups=ceil(count,rows)
    uint32_t tiles[kExpertsPerLane];        // groups * tile_columns for this slot
    uint32_t tile_start[kExpertsPerLane];   // global exclusive prefix of tiles
    uint32_t total_tiles;                   // grand total of tiles across all experts
};

template <uint32_t kExpertsPerLane, typename CountFn>
__device__ __forceinline__ ExpertTileFold<kExpertsPerLane> decode_expert_tile_fold(
    uint32_t experts_per_rank, uint32_t rows, uint32_t tile_columns, uint32_t lane,
    CountFn count_of) {
    ExpertTileFold<kExpertsPerLane> f{};
    uint32_t group_carry = 0, tile_carry = 0;
    #pragma unroll
    for (uint32_t s = 0; s < kExpertsPerLane; ++s) {
        const uint32_t e = s * kWarpSize + lane;
        const uint32_t count = (e < experts_per_rank) ? count_of(e) : 0;
        const uint32_t groups = ceil_div_u32(count, rows);
        const uint32_t g_incl = phase_inclusive_sum(groups);
        const uint32_t tiles = groups * tile_columns;
        const uint32_t t_incl = phase_inclusive_sum(tiles);
        f.count[s] = count;
        f.group_start[s] = group_carry + (g_incl - groups);
        f.tiles[s] = tiles;
        f.tile_start[s] = tile_carry + (t_incl - tiles);
        group_carry += __shfl(g_incl, kWarpSize - 1, kWarpSize);
        tile_carry += __shfl(t_incl, kWarpSize - 1, kWarpSize);
    }
    f.total_tiles = tile_carry;
    return f;
}

template <uint32_t kExpertsPerLane, uint32_t ColumnsPerGroup = 0, bool Scalar = false>
__device__ __forceinline__ PhaseGemmTile phase_gemm_tile(
    uint32_t index, const ExpertTileFold<kExpertsPerLane>& f,
    uint32_t experts_per_rank, uint32_t Columns, uint32_t Rows) {
    const uint32_t lane = threadIdx.x % kWarpSize;
    uint32_t expert = 0, column = 0, pool_row = 0, valid_rows = 0;
    #pragma unroll
    for (uint32_t s = 0; s < kExpertsPerLane; ++s) {
        const uint32_t e = s * kWarpSize + lane;
        const uint64_t selected = __ballot(e < experts_per_rank &&
            index >= f.tile_start[s] && index < f.tile_start[s] + f.tiles[s]);
        if (selected != 0) {
            const uint32_t owner = __builtin_amdgcn_readfirstlane(__builtin_ctzll(selected));
            expert = s * kWarpSize + owner;   // global expert id, not the local lane
            auto fetch = [&](uint32_t value) -> uint32_t {
                if constexpr (Scalar) return __builtin_amdgcn_readlane(value, owner);
                return __shfl(value, owner, kWarpSize);
            };
            const uint32_t expert_count = fetch(f.count[s]);
            const uint32_t local = index - fetch(f.tile_start[s]);
            uint32_t m;
            if constexpr (ColumnsPerGroup) {
                // Each streaming quantization job waits on a consecutive
                // range of tiles, even when the expert spans many M tiles.
                m = local / ColumnsPerGroup;
                column = local % ColumnsPerGroup;
            } else {
                const uint32_t groups = ceil_div_u32(expert_count, Rows);
                column = local / groups;
                m = local - column * groups;
            }
            pool_row = (fetch(f.group_start[s]) + m) * Rows;
            valid_rows = constexpr_min(Rows, expert_count - m * Rows);
        }
    }
    return {expert, pool_row, valid_rows, column * Columns};
}

// One persistent kernel with whole-grid phase boundaries.  Every CTA runs
// dispatch, G1+SwiGLU, activation quantization, G2+scatter, and the combine.
template <uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          uint32_t kNumExpertsPerRank, uint32_t kNumRanks, uint32_t kBlocks,
          uint32_t kBlockM,
          DecodeG1Schedule kSchedule = DecodeG1Schedule::Narrow,
          bool kPackScatterRows = true, bool kFuseCompletion = true,
          bool kIsInt8 = false, bool Compact = false, bool ClampAfterSiLU = false>
__global__ __attribute__((aligned(4096)))
__launch_bounds__((kBlockM == 48 ? 8u : 4u) * kWarpSize,
                              kBlockM == 48 ? kDecodeBM48CTAsPerCU : 3u)
void mega_moe_fp8_kernel_decode_phased(
    hip_bfloat16* y, const char* l1_weights, const char* l2_weights,
    const float* l1_scales, const float* l2_scales,
    uint8_t* sym_buffer, uint8_t* local_buffer, int** signal_buffers,
    int rank_idx, int num_experts_per_rank, int num_ranks,
    int num_tokens, int num_max_tokens_per_rank,
    float activation_clamp, bool fast_math, uint64_t* profile) {
#if defined(__gfx938__)
    constexpr uint32_t hidden = kHidden;
    constexpr uint32_t intermediate = kIntermediateHidden;
    // Topology: 0 = runtime fallback, mirroring the unified kernel.  The
    // generic <0,0> decode instance reads experts-per-rank/rank count from
    // the launch arguments; specialized instances keep constant folding.
    const uint32_t experts_per_rank = (kNumExpertsPerRank != 0)
        ? kNumExpertsPerRank : static_cast<uint32_t>(num_experts_per_rank);
    const uint32_t ranks = (kNumRanks != 0)
        ? kNumRanks : static_cast<uint32_t>(num_ranks);
    constexpr uint32_t topk = kNumTopk;
    constexpr uint32_t rows = kBlockM;
    // BM48's A-stage LDS layout needs 48/8=6 waves of 8-row groups minimum,
    // and the G1/G2 tile width (128/256) must divide evenly by
    // waves_per_partition*32 (decode_tile.cuh's `band_columns`) or columns get
    // silently dropped -- 8 waves is the only value satisfying both (6 would
    // make band_columns=192, which truncates g2's 256-wide tile to 1 band of
    // 192 cols, losing the last 64).
    constexpr uint32_t Waves = (rows == 48) ? 8u : 4u;
    static_assert(rows == 16 || rows == 32 || rows == 48);
    // Per-lane expert fold (mirrors scheduler.cuh's MegaMoEScheduler): slot s
    // of lane L represents expert s*64+L.  Specialized instances fold to the
    // exact count (1 for every <=64-expert topology shipped today); the
    // generic <0,0> fallback caps at kMaxExpertsPerLane, i.e. up to
    // kMaxExpertsPerRank experts/rank.
    constexpr uint32_t kExpertsPerLane =
        (kNumExpertsPerRank != 0)
            ? (kNumExpertsPerRank + kWarpSize - 1) / kWarpSize
            : static_cast<uint32_t>(kMaxExpertsPerLane);
    static_assert(kNumExpertsPerRank == 0 || kNumExpertsPerRank <= kMaxExpertsPerRank,
                  "decode specialized instance exceeds kMaxExpertsPerRank");
    // BM48's dynamic scratch (BM*256*sizeof(bf16) = 24 KB) would need 72 KB
    // across 3 resident CTAs/CU -- over the 64 KB/CU LDS budget that BM16/32
    // fit inside at 3 CTAs/CU.  See kDecodeBM48CTAsPerCU (params.h) for why
    // BM48 runs fewer CTAs/CU; this must track the host launch macro's grid
    // size and occupancy check exactly, or the persistent-grid phase barriers
    // (phase_grid_barrier) deadlock against CTAs that never get scheduled.
    constexpr uint32_t CTAsPerCU = (rows == 48) ? kDecodeBM48CTAsPerCU : 3u;
    // The decode path owns a dedicated single-scale L2 activation buffer, so
    // the group-wise l2_sf_layout used by the unified kernels is untouched.
    constexpr uint32_t kSfStride = 1;
    // Step5 ih=1536 is a multiple of kWarpSize*8; V4.1 ih=2304 is only a
    // multiple of 32*8.  Use the narrower 32-lane half for the latter.
    constexpr uint32_t kQuantLanes =
        (intermediate % (kWarpSize * 8u) == 0) ? kWarpSize : 32u;
    static_assert(intermediate % (kQuantLanes * 8u) == 0);
    static_assert(kBlocks % CTAsPerCU == 0 && kBlocks <= 65535);
    constexpr uint32_t g1_columns = Compact && rows == 48 &&
        (2 * intermediate) % 256 == 0 ? 256
        : (kSchedule == DecodeG1Schedule::Narrow ? 128 : 256);
    constexpr uint32_t g2_columns = 256;
    // The combine loop handles 8 BF16 values per lane per int4 chunk.  Step5
    // hidden=4096 gave 8 chunks; V4.1 hidden=5120 needs 10.
    constexpr uint32_t combine_chunks = hidden / (8 * kWarpSize);
    static_assert(hidden % (8 * kWarpSize) == 0);
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint32_t wave = threadIdx.x / kWarpSize;
    const uint32_t block = blockIdx.x;
    using Workspace = HCUMegaMoeWorkspace<kNumExpertsPerRank, kNumRanks>;
    auto* ipc_workspace = get_workspace_base(sym_buffer, ranks);
    __shared__ __align__(16) uint8_t workspace_storage[sizeof(Workspace)];
    __shared__ __align__(16) uint8_t slices_storage[sizeof(BufferSlices)];
    __shared__ uint32_t source_counts[kWarpSize];
    __shared__ int64_t peer_delta[kWarpSize];
    // Same declaration form as the unified kernel's dynamic shared buffer
    // (function-local extern: resolves to this kernel's dynamic smem base).
    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto* scratch = reinterpret_cast<hip_bfloat16*>(smem_buffer);
    auto& workspace = *reinterpret_cast<Workspace*>(workspace_storage);
    auto& slices = *reinterpret_cast<BufferSlices*>(slices_storage);
    if (threadIdx.x == 0) {
        new (&workspace) Workspace(ipc_workspace, local_buffer, ranks, ranks * experts_per_rank,
                                   num_max_tokens_per_rank, topk, kBlocks / CTAsPerCU, false);
        slices = slice_sym_buffers(ipc_workspace, local_buffer, ranks, ranks * experts_per_rank,
                                   num_max_tokens_per_rank, topk, hidden, intermediate,
                                   kBlocks / CTAsPerCU, false, true);
    }
    __syncthreads();
    auto map_peer = [&](void* pointer, uint32_t rank) {
        return static_cast<uint8_t*>(pointer) + peer_delta[rank];
    };
    // Dedicated decode-only scratch.  For <=8 ranks the offsets are the
    // historical [0,64) counts / [64,128) deltas / [128,..) routes; generic
    // rank counts size the count/delta regions from the runtime rank count.
    const uint64_t route_count_bytes = ranks <= 8
        ? 64u : align_u64(static_cast<uint64_t>(ranks) * sizeof(uint32_t), 16);
    auto* source_count_cache = slices.decode_route_buffer.get_data_buffer<uint32_t>(0);
    auto* peer_delta_cache = reinterpret_cast<int64_t*>(
        reinterpret_cast<uint8_t*>(source_count_cache) + route_count_bytes);
    auto* routes = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(peer_delta_cache) +
                                              align_u64(static_cast<uint64_t>(ranks) * sizeof(int64_t), 16));
    phase_profile_stamp(profile, 0);
    if (block == 0 && threadIdx.x < experts_per_rank)
        *workspace.get_expert_recv_count_sum_ptr(threadIdx.x) = 0;
    phase_pull_counts<topk, kIsInt8, hidden, intermediate>(sym_buffer, signal_buffers, rank_idx, ranks, experts_per_rank,
        num_max_tokens_per_rank, num_tokens, slices.combine_token_buffer.get_end_ptr(),
        source_count_cache, peer_delta_cache);
    phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    if (threadIdx.x < ranks) {
        source_counts[threadIdx.x] = source_count_cache[threadIdx.x];
        peer_delta[threadIdx.x] = peer_delta_cache[threadIdx.x];
    }
    __syncthreads();
    const uint32_t source_count = lane < ranks ? source_counts[lane] : 0;
    const uint32_t source_inclusive = phase_inclusive_sum(source_count);
    const uint32_t source_start = source_inclusive - source_count;
    const uint32_t total_source_tokens = __shfl(source_inclusive, kWarpSize - 1, kWarpSize);

    // Reserve compact expert rows. The route table only holds each source
    // token's local expert and ordinal, so no per-source expert histograms,
    // arrival counters or ready queues are produced.
    for (uint32_t index = block + wave * kBlocks; index < total_source_tokens; index += kBlocks * Waves) {
        const auto source = phase_source_token(index, source_start, source_count, ranks);
        const uint64_t route_base =
            (static_cast<uint64_t>(source.rank) * num_max_tokens_per_rank + source.token) * topk;
        if (lane < topk) {
            auto* source_ids = reinterpret_cast<const int64_t*>(map_peer(
                slices.input_topk_idx_buffer.get_data_buffer(source.token), source.rank));
            const int64_t expert = source_ids[lane] - static_cast<int64_t>(rank_idx) * experts_per_rank;
            uint64_t descriptor = UINT64_MAX;
            if (expert >= 0 && expert < experts_per_rank) {
                auto* count = reinterpret_cast<uint32_t*>(workspace.get_expert_recv_count_sum_ptr(expert));
                const uint32_t ordinal = __hip_atomic_fetch_add(count, 1u,
                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                descriptor = (static_cast<uint64_t>(expert) << 32) | ordinal;
            }
            routes[route_base + lane] = descriptor;
        }
    }
    phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    phase_profile_stamp(profile, 1);

    // Read a token once for this destination rank, then fan it out to all
    // matching local experts. Source metadata follows the compact row.
    {
        const auto fan_out_fold = decode_expert_row_fold<kExpertsPerLane>(
            experts_per_rank, rows, lane,
            [&](uint32_t e) {
                return static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(e));
            });
        using Vector = int32_t __attribute__((vector_size(16)));
        for (uint32_t index = block + wave * kBlocks; index < total_source_tokens; index += kBlocks * Waves) {
            const auto source = phase_source_token(index, source_start, source_count, ranks);
            const uint64_t route_base =
                (static_cast<uint64_t>(source.rank) * num_max_tokens_per_rank + source.token) * topk;
            const uint64_t destination_route = lane < topk ? routes[route_base + lane] : UINT64_MAX;
            const bool has_local_expert = __ballot(lane < topk && destination_route != UINT64_MAX) != 0;
            if (!has_local_expert) continue;
            const auto* input = reinterpret_cast<const Vector*>(map_peer(
                slices.input_token_buffer.get_data_buffer(source.token), source.rank));
            const auto* input_scale = reinterpret_cast<const float*>(map_peer(
                slices.input_sf_buffer.get_data_buffer(source.token), source.rank));
            Vector values[hidden / (16 * kWarpSize)];
            float scale = 0.0f;
            if (lane == 0) scale = __builtin_nontemporal_load(input_scale);
            #pragma unroll
            for (uint32_t i = 0; i < hidden / (16 * kWarpSize); ++i)
                values[i] = __builtin_nontemporal_load(input + lane + i * kWarpSize);
            #pragma unroll
            for (uint32_t k = 0; k < topk; ++k) {
                const uint32_t lower = __shfl(static_cast<uint32_t>(destination_route), k, kWarpSize);
                const uint32_t upper = __shfl(static_cast<uint32_t>(destination_route >> 32), k, kWarpSize);
                const uint64_t destination = (static_cast<uint64_t>(upper) << 32) | lower;
                if (destination == UINT64_MAX) continue;
                const uint32_t expert = destination >> 32;
                const uint32_t ordinal = static_cast<uint32_t>(destination);
                const uint32_t output_row =
                    expert_fold_lookup<kExpertsPerLane>(fan_out_fold.pool_start, expert) + ordinal;
                auto* output = reinterpret_cast<Vector*>(slices.l1_token_buffer.get_data_buffer(output_row));
                #pragma unroll
                for (uint32_t i = 0; i < hidden / (16 * kWarpSize); ++i)
                    __builtin_nontemporal_store(values[i], output + lane + i * kWarpSize);
                if (lane == 0) {
                    *slices.l1_sf_buffer.get_data_buffer<float>(output_row) = scale;
                    auto* metadata = workspace.get_token_src_metadata_ptr(output_row);
                    metadata->rank_idx = source.rank;
                    metadata->token_idx = source.token;
                    metadata->topk_idx = k;
                }
            }
        }
    }
    phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    phase_profile_stamp(profile, 2);

    const uint64_t g1_begin = phase_profile_clock(profile);
    {
        const auto g1_fold = decode_expert_tile_fold<kExpertsPerLane>(
            experts_per_rank, rows, 2 * intermediate / g1_columns, lane,
            [&](uint32_t e) {
                return static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(e));
            });
        const uint32_t total = g1_fold.total_tiles;
        auto run_tile = [&](auto columns_tag, const PhaseGemmTile& tile, uint32_t column) {
            constexpr uint32_t columns = decltype(columns_tag)::value;
            decode_pair32::tile<2 * intermediate, hidden, columns, true, false, Waves,
                                false, false, ClampAfterSiLU, kSfStride, rows, kIsInt8, Compact>(
                    reinterpret_cast<const char*>(slices.l1_token_buffer.get_data_buffer(tile.pool_row)),
                    slices.l1_sf_buffer.get_data_buffer<float>(tile.pool_row),
                    l1_weights + static_cast<uint64_t>(tile.expert) * (2 * intermediate * hidden / 4 * (Compact ? 3 : 4)),
                    l1_scales + tile.expert * 2 * intermediate,
                    column, tile.valid_rows, scratch,
                    slices.decode_l1_activation_buffer.get_data_buffer<uint16_t>(tile.pool_row),
                    nullptr, activation_clamp, fast_math);
            // Narrow tiles exchange gate/up through LDS. Wide tiles pair
            // gate and up inside each wave's registers.
            if constexpr (columns < 2 * Waves * 32) __syncthreads();
        };
        const uint32_t remaining = total % kBlocks;
        const uint32_t wide_tasks = kSchedule == DecodeG1Schedule::WideWithNarrowTail && remaining <= kBlocks / 2
            ? total - remaining : total;
        for (uint32_t index = block; index < wide_tasks; index += kBlocks) {
            const auto gemm_tile = phase_gemm_tile<kExpertsPerLane>(
                index, g1_fold, experts_per_rank, g1_columns, rows);
            run_tile(std::integral_constant<uint32_t, g1_columns>{}, gemm_tile, gemm_tile.column);
        }
        if constexpr (kSchedule == DecodeG1Schedule::WideWithNarrowTail) {
            if (block < 2 * (total - wide_tasks)) {
                const auto gemm_tile = phase_gemm_tile<kExpertsPerLane>(
                    wide_tasks + block / 2, g1_fold, experts_per_rank, g1_columns, rows);
                constexpr uint32_t tail_columns = g1_columns / 2;
                run_tile(std::integral_constant<uint32_t, tail_columns>{}, gemm_tile,
                         gemm_tile.column + block % 2 * tail_columns);
            }
        }
    }
    const uint64_t g1_finish = phase_profile_clock(profile);
    phase_profile_value(profile, 8, g1_finish - g1_begin);
    phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    phase_profile_value(profile, 9, phase_profile_clock(profile) - g1_finish);
    phase_profile_stamp(profile, 3);

    {
        const auto quant_fold = decode_expert_row_fold<kExpertsPerLane>(
            experts_per_rank, rows, lane,
            [&](uint32_t e) {
                return static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(e));
            });
        const uint32_t total = quant_fold.total_tokens;
        // One quant unit is kQuantLanes lanes.  A 64-lane wave carries one unit
        // for Step5 (ih % 512 == 0) and two for V4.1 (ih % 512 != 0), so the
        // loop must stride by units, not waves.  Gating on `wave` here would
        // drop the pool rows assigned to waves 1/2/3 once total > kBlocks.
        constexpr uint32_t kQuantRowsPerWave = kWarpSize / kQuantLanes;
        const uint32_t quant_half = lane / kQuantLanes;
        auto resolve_row = [&](uint32_t index) {
            return decode_resolve_pool_row<kExpertsPerLane>(quant_fold, experts_per_rank, lane, index);
        };
        for (uint32_t base = (block + wave * kBlocks) * kQuantRowsPerWave;
             base < total; base += kBlocks * Waves * kQuantRowsPerWave) {
            uint32_t my_row = 0;
            bool active = false;
            #pragma unroll
            for (uint32_t h = 0; h < kQuantRowsPerWave; ++h) {
                const uint32_t index = base + h;
                if (index >= total) break;             // wave-uniform
                const uint32_t resolved = resolve_row(index);   // wave-wide ballot
                if (h == quant_half) { my_row = resolved; active = true; }
            }
            if (!active) continue;                     // 32-lane half granularity
            decode_pair32::quantize_decode_l1_rows<intermediate, 1, 3, kSfStride, kQuantLanes, kIsInt8>(
                slices.decode_l1_activation_buffer.get_data_buffer<uint16_t>(my_row),
                slices.l2_token_buffer.get_data_buffer<uint8_t>(my_row),
                slices.decode_l2_sf_buffer.get_data_buffer<float>(my_row), 1, 0);
        }
    }
    phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    phase_profile_stamp(profile, 4);

    {
        const auto g2_fold = decode_expert_tile_fold<kExpertsPerLane>(
            experts_per_rank, rows, hidden / g2_columns, lane,
            [&](uint32_t e) {
                return static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(e));
            });
        const uint32_t total = g2_fold.total_tiles;
        uint64_t compute_ticks = 0, scatter_ticks = 0;
        for (uint32_t index = block; index < total; index += kBlocks) {
            const auto gemm_tile = phase_gemm_tile<kExpertsPerLane>(
                index, g2_fold, experts_per_rank, g2_columns, rows);
            const uint64_t compute_begin = phase_profile_clock(profile);
            constexpr uint32_t math_waves = g2_columns / 32 < Waves ? g2_columns / 32 : Waves;
            decode_pair32::tile<hidden, intermediate, g2_columns, false, false, math_waves,
                                false, false, false, kSfStride, rows, kIsInt8, Compact>(
                reinterpret_cast<const char*>(slices.l2_token_buffer.get_data_buffer(gemm_tile.pool_row)),
                slices.decode_l2_sf_buffer.get_data_buffer<float>(gemm_tile.pool_row),
                l2_weights + static_cast<uint64_t>(gemm_tile.expert) * (hidden * intermediate / 4 * (Compact ? 3 : 4)),
                l2_scales + gemm_tile.expert * hidden, gemm_tile.column, gemm_tile.valid_rows,
                scratch, nullptr, nullptr, activation_clamp, fast_math);
            __syncthreads();
            const uint64_t scatter_begin = phase_profile_clock(profile);
            compute_ticks += scatter_begin - compute_begin;
            constexpr uint32_t row_lanes = g2_columns / 8;
            constexpr uint32_t rows_per_wave = kPackScatterRows ? kWarpSize / row_lanes : 1;
            const uint32_t writer_lane = kPackScatterRows ? lane % row_lanes : lane;
            const uint32_t first_row = wave * rows_per_wave + (kPackScatterRows ? lane / row_lanes : 0);
            for (uint32_t row = first_row; row < gemm_tile.valid_rows; row += Waves * rows_per_wave) {
                const auto metadata = *workspace.get_token_src_metadata_ptr(gemm_tile.pool_row + row);
                const auto* input = reinterpret_cast<const int4*>(scratch + row * g2_columns);
                auto* output = reinterpret_cast<int4*>(map_peer(
                    slices.combine_token_buffer.get_data_buffer(metadata.token_idx, metadata.topk_idx),
                    metadata.rank_idx));
                if (writer_lane < row_lanes)
                    output[gemm_tile.column / 8 + writer_lane] = input[writer_lane];
            }
            __syncthreads();
            scatter_ticks += phase_profile_clock(profile) - scatter_begin;
        }
        phase_profile_value(profile, 10, compute_ticks);
        phase_profile_value(profile, 11, scatter_ticks);
    }
    // Each scatter writer drains its own peer stores before joining the
    // agent-scope completion barrier. The selected CTA publishes rank completion.
    phase_profile_stamp(profile, 12);
    __threadfence_system();
    phase_profile_stamp(profile, 13);
    if constexpr (kFuseCompletion) {
        phase_complete_ranks<kBlocks>(
            workspace.template get_grid_sync_count_ptr<0>(), workspace, signal_buffers,
            rank_idx, experts_per_rank, ranks, profile);
        phase_profile_stamp(profile, 5);
    } else {
        phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
        phase_profile_stamp(profile, 5);
        if (block == 0) {
            if (threadIdx.x < experts_per_rank)
                *workspace.get_expert_recv_count_sum_ptr(threadIdx.x) = 0;
            __syncthreads();
            phase_profile_stamp(profile, 14);
            rank_barrier(signal_buffers, rank_idx, ranks, 3);
            phase_profile_stamp(profile, 15);
        }
        phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    }
    phase_profile_stamp(profile, 6);

    // Weighted BF16 combine; the chunk count follows the instantiated hidden.
    for (uint32_t job = block * Waves + wave;
         job < static_cast<uint32_t>(num_tokens) * combine_chunks;
         job += kBlocks * Waves) {
        const uint32_t token = job / combine_chunks;
        const uint32_t chunk = job % combine_chunks;
        const uint32_t elem = chunk * kWarpSize + lane;
        // A negative top-k id means the token was never dispatched to that slot,
        // so combine_token_buffer[token][k] still holds bytes from an earlier
        // launch (or is uninitialized): the slot must contribute nothing, and
        // its bytes must not even reach an FMA because a stale NaN would
        // survive the zero weight. One warp-uniform pass builds the validity
        // mask that both the early-out and the selects below reuse.
        const int64_t* topk_idx =
            slices.input_topk_idx_buffer.get_data_buffer<int64_t>(token);
        uint32_t valid_mask = 0u;
        #pragma unroll
        for (uint32_t k = 0; k < topk; ++k)
            valid_mask |= static_cast<uint32_t>(topk_idx[k] >= 0) << k;
        float values[8]{};
        // Fully unrouted token (the common case for graph-padded batches): the
        // weighted sum is exactly zero, so store zeros without issuing a load.
        if (valid_mask != 0u) {
            // Unrouted slots take weight 0 and borrow the lowest routed slot's
            // row, which is guaranteed to hold real finite data. Keeping the
            // slot count fixed lets all topk loads issue back-to-back instead of
            // serializing behind per-slot branches. ctz is a single scalar op,
            // replacing the serial first-valid search.
            const float* weights =
                slices.input_topk_weights_buffer.get_data_buffer<float>(token);
            const auto* fallback_row = reinterpret_cast<const int4*>(
                slices.combine_token_buffer.get_data_buffer(
                    token, __builtin_ctz(valid_mask)));
            #pragma unroll
            for (uint32_t k = 0; k < topk; ++k) {
                const bool is_valid = ((valid_mask >> k) & 1u) != 0u;
                const float weight = is_valid ? weights[k] : 0.0f;
                const auto* row = is_valid
                    ? reinterpret_cast<const int4*>(
                          slices.combine_token_buffer.get_data_buffer(token, k))
                    : fallback_row;
                const int4 packed = row[elem];
                const auto* elements = reinterpret_cast<const hip_bfloat16*>(&packed);
                #pragma unroll
                for (uint32_t c = 0; c < 8; ++c)
                    values[c] += weight * static_cast<float>(elements[c]);
            }
        }
        int4 result;
        auto* elements = reinterpret_cast<hip_bfloat16*>(&result);
        #pragma unroll
        for (uint32_t c = 0; c < 8; ++c) elements[c] = hip_bfloat16(values[c]);
        reinterpret_cast<int4*>(y + token * hidden)[elem] = result;
    }
    phase_profile_stamp(profile, 7);
#endif
}

} // namespace deep_gemm::mega::hcu

namespace deep_gemm::mega::hcu::tail32 {

// One persistent kernel with whole-grid phase boundaries.  Every CTA runs
// dispatch, G1+SwiGLU, activation quantization, G2+scatter, and the combine.
template <uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          uint32_t kNumExpertsPerRank, uint32_t kNumRanks, uint32_t kBlocks,
          uint32_t kBlockM,
          DecodeG1Schedule kSchedule = DecodeG1Schedule::Narrow,
          bool kPackScatterRows = true, bool kFuseCompletion = true,
          bool kIsInt8 = false, bool Compact = false, bool Interleaved = false,
          uint32_t StaticCapacity = 0, bool PrivateA = false,
          uint32_t WorkspaceCUs = 0, bool WideGrid = false, bool Grouped = false,
          bool Striped = false, bool ClampAfterSiLU = false>
__global__ __attribute__((aligned(4096)))
__launch_bounds__((kBlockM == 48 || WideGrid ? 8u : 4u) * kWarpSize,
                  kBlockM == decode_pair32::kPacketRows ? kBlocks / 64 :
                  kBlockM == 48 ? kDecodeBM48CTAsPerCU : (WideGrid ? (Grouped ? 2u : 1u) : 3u))
void mega_moe_fp8_kernel_decode_tail32(
    hip_bfloat16* y, const char* l1_weights, const char* l2_weights,
    const float* l1_scales, const float* l2_scales,
    uint8_t* sym_buffer, uint8_t* local_buffer, int** signal_buffers,
    int rank_idx, int num_experts_per_rank, int num_ranks,
    int num_tokens, int num_max_tokens_per_rank,
    float activation_clamp, bool fast_math, uint64_t* profile) {
#if defined(__gfx938__)
    constexpr bool LargeGrid = kBlockM == decode_pair32::kPacketRows;
    constexpr bool Direct = StaticCapacity != 0 && !LargeGrid;
    constexpr bool PushRows = LargeGrid && StaticCapacity == 0;
    constexpr bool PullCounts = StaticCapacity != 0;
    constexpr bool RawEPLB = !Grouped && !Compact && !kIsInt8 && kNumTopk == 6 &&
        decode_pair32::eplb_topology(kNumTopk, kNumExpertsPerRank, kNumRanks) &&
        kHidden == 5120 && kIntermediateHidden == 2304;
    constexpr bool RawDirect = RawEPLB && Direct && WideGrid &&
        kBlocks == decode_pair32::raw_eplb_grid(Interleaved, false, false).blocks;
    static_assert(!Direct || ((Interleaved || RawDirect) && kBlockM == 16 &&
                              kNumRanks == 8 && kPackScatterRows));
    static_assert(!WideGrid || (Direct && !Compact));
    if constexpr (PullCounts) num_max_tokens_per_rank = StaticCapacity;
    constexpr uint32_t hidden = kHidden;
    constexpr uint32_t intermediate = kIntermediateHidden;
    // Topology: 0 = runtime fallback, mirroring the unified kernel.  The
    // generic <0,0> decode instance reads experts-per-rank/rank count from
    // the launch arguments; specialized instances keep constant folding.
    const uint32_t experts_per_rank = (kNumExpertsPerRank != 0)
        ? kNumExpertsPerRank : static_cast<uint32_t>(num_experts_per_rank);
    const uint32_t ranks = (kNumRanks != 0)
        ? kNumRanks : static_cast<uint32_t>(num_ranks);
    constexpr uint32_t topk = kNumTopk;
    constexpr uint32_t rows = kBlockM;
    constexpr uint32_t Waves = (rows == 48 || WideGrid) ? 8u : 4u;
    static_assert(!LargeGrid || ((RawEPLB || (Grouped && Striped && Interleaved)) &&
                  kPackScatterRows && kFuseCompletion && kNumRanks == 8 &&
                  kNumExpertsPerRank <= kWarpSize && topk == 6 && Waves == 4 &&
                  kBlocks == (Grouped || PushRows ? decode_pair32::kDispatchBlocks : decode_pair32::kRawPullBlocks)));
    static_assert(decode_pair32::kPacketMaxExpertsPerRank == kWarpSize);
    static_assert(rows == 16 || rows == 32 || rows == 48 || LargeGrid);
    // Per-lane expert fold (mirrors scheduler.cuh's MegaMoEScheduler): slot s
    // of lane L represents expert s*64+L.  Specialized instances fold to the
    // exact count (1 for every <=64-expert topology shipped today); the
    // generic <0,0> fallback caps at kMaxExpertsPerLane, i.e. up to
    // kMaxExpertsPerRank experts/rank.
    constexpr uint32_t kExpertsPerLane = (Direct || LargeGrid) ? 1u :
        (kNumExpertsPerRank != 0)
            ? (kNumExpertsPerRank + kWarpSize - 1) / kWarpSize
            : static_cast<uint32_t>(kMaxExpertsPerLane);
    static_assert(kNumExpertsPerRank == 0 || kNumExpertsPerRank <= kMaxExpertsPerRank,
                  "decode specialized instance exceeds kMaxExpertsPerRank");
    // The four-wave packet grid fits each CTA in 12 KiB of dynamic LDS.
    // All CTAs must be resident together for the grid barriers below.
    constexpr uint32_t CTAsPerCU = LargeGrid ? kBlocks / 64 :
                                      (rows == 48 ? kDecodeBM48CTAsPerCU : 3u);
    // The decode path owns a dedicated single-scale L2 activation buffer, so
    // the group-wise l2_sf_layout used by the unified kernels is untouched.
    constexpr uint32_t kSfStride = 1;
    // Step5 ih=1536 is a multiple of kWarpSize*8; V4.1 ih=2304 is only a
    // multiple of 32*8.  Use the narrower 32-lane half for the latter.
    constexpr uint32_t kQuantLanes =
        (intermediate % (kWarpSize * 8u) == 0) ? kWarpSize : 32u;
    static_assert(intermediate % (kQuantLanes * 8u) == 0);
    // The grid can use fewer CTAs than the workspace was sized for.
    constexpr uint32_t workspace_cus = WorkspaceCUs ? WorkspaceCUs : kBlocks / CTAsPerCU;
    constexpr bool stream = Grouped && Direct && kNumExpertsPerRank != 0 && workspace_cus == 64;
    // The raw grids also have fixed placement and precomputed scatter
    // addresses, independently of how their weight planes are ordered.
    constexpr bool fixed_pool = Interleaved || RawDirect || LargeGrid;
    static_assert(!stream || (kSchedule == DecodeG1Schedule::Narrow && WideGrid && !Compact));
    // Streaming G1 needs one 32-bit progress word per CTA. The non-ring
    // pool has at least this many rows before rounding to whole blocks.
    static_assert(!stream || kBlocks * kMinCandidateBlockM <=
        kNumRanks * StaticCapacity * kNumTopk + kNumExpertsPerRank * (kMaxCandidateBlockM - 1));
    static_assert(kBlocks <= 65535 && kBlocks <= workspace_cus * CTAsPerCU);
    static_assert(!PrivateA || (Interleaved && Compact && rows == 16));
    constexpr bool wide_g1 = fixed_pool && ((Compact && !PrivateA) || Waves == 8 || (LargeGrid && Grouped));
    constexpr uint32_t g1_columns = wide_g1 ? 256 :
        (kSchedule == DecodeG1Schedule::Narrow ? 128 : 256);
    constexpr uint32_t g2_columns = (fixed_pool && Waves == 4) ? 128 : 256;
    constexpr bool overlap = (fixed_pool || rows == 16) && !kIsInt8 && kSchedule == DecodeG1Schedule::Narrow;
    constexpr uint32_t g1_tiles_per_group = 2 * intermediate / g1_columns;
    constexpr uint32_t g2_tiles_per_group = hidden / g2_columns;
    __shared__ uint64_t ready_group;
    __shared__ uint32_t overlap_ticket;
    __shared__ uint32_t next_g1;
    constexpr bool queue_g1 = !stream && (Interleaved || (overlap && kNumTopk == 6 &&
        kNumExpertsPerRank == 52 && kNumRanks == 8));
    // Let the remaining CTAs start G2 as soon as the first group is ready.
    constexpr uint32_t g1_blocks = LargeGrid && kBlocks > 4 * workspace_cus ? 4 * workspace_cus : kBlocks;
    // The combine loop handles 8 BF16 values per lane per int4 chunk.  Step5
    // hidden=4096 gave 8 chunks; V4.1 hidden=5120 needs 10.
    constexpr uint32_t combine_chunks = hidden / (8 * kWarpSize);
    static_assert(hidden % (8 * kWarpSize) == 0);
    uint32_t lane = threadIdx.x % kWarpSize;
    uint32_t wave = threadIdx.x / kWarpSize;
    const uint32_t block = blockIdx.x;
    using Workspace = HCUMegaMoeWorkspace<kNumExpertsPerRank, kNumRanks>;
    auto* ipc_workspace = get_workspace_base(sym_buffer, ranks);
    __shared__ __align__(16) uint8_t workspace_storage[sizeof(Workspace)];
    __shared__ __align__(16) uint8_t slices_storage[sizeof(BufferSlices)];
    constexpr uint32_t peer_slots = LargeGrid ? kNumRanks : kWarpSize;
    __shared__ uint32_t source_counts[peer_slots];
    __shared__ int64_t peer_delta[peer_slots];
    hip_bfloat16* scratch;
    if constexpr (LargeGrid) {
        // A K128 row is 128 bytes. Keep static LDS below 1 KiB so five
        // 12 KiB tiles fit in 64 KiB after rounding the allocation.
        extern __shared__ __align__(128) uint8_t packet_smem[];
        scratch = reinterpret_cast<hip_bfloat16*>(packet_smem);
    } else {
        extern __shared__ __align__(1024) uint8_t smem_buffer[];
        scratch = reinterpret_cast<hip_bfloat16*>(smem_buffer);
    }
    constexpr bool local_layout = Direct || LargeGrid;
    alignas(16) uint8_t fixed_workspace[sizeof(Workspace)];
    alignas(16) uint8_t fixed_slices[sizeof(BufferSlices)];
    auto& workspace = *reinterpret_cast<Workspace*>(local_layout ? fixed_workspace : workspace_storage);
    auto& slices = *reinterpret_cast<BufferSlices*>(local_layout ? fixed_slices : slices_storage);
    if (local_layout || threadIdx.x == 0) {
        new (&workspace) Workspace(ipc_workspace, local_buffer, ranks, ranks * experts_per_rank,
                                   num_max_tokens_per_rank, topk, workspace_cus, false);
        slices = slice_sym_buffers(ipc_workspace, local_buffer, ranks, ranks * experts_per_rank,
                                   num_max_tokens_per_rank, topk, hidden, intermediate,
                                   workspace_cus, false, true);
    }
    if constexpr (!local_layout) __syncthreads();
    auto map_peer = [&](void* pointer, uint32_t rank) {
        return static_cast<uint8_t*>(pointer) + peer_delta[rank];
    };
    // Dedicated decode-only scratch.  For <=8 ranks the offsets are the
    // historical [0,64) counts / [64,128) deltas / [128,..) routes; generic
    // rank counts size the count/delta regions from the runtime rank count.
    const uint64_t route_count_bytes = ranks <= 8
        ? 64u : align_u64(static_cast<uint64_t>(ranks) * sizeof(uint32_t), 16);
    auto* source_count_cache = slices.decode_route_buffer.get_data_buffer<uint32_t>(0);
    auto* peer_delta_cache = reinterpret_cast<int64_t*>(
        reinterpret_cast<uint8_t*>(source_count_cache) + route_count_bytes);
    auto* routes = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(peer_delta_cache) +
                                              align_u64(static_cast<uint64_t>(ranks) * sizeof(int64_t), 16));
    // Keep phase-local pointers out of scalar registers through G1.
    struct CombinePointers {
        const int64_t* ids;
        const float* weights;
        const hip_bfloat16* rows;
        const char* l2_weights;
        const float* l2_scales;
    };
    __shared__ CombinePointers combine;
    if constexpr (LargeGrid) {
        if constexpr (Grouped) {
            if (threadIdx.x < 16)
                decode_pair32::grouped_tables()[threadIdx.x] = decode_pair32::GroupedFP8<4608>::table(threadIdx.x);
        }
        if (threadIdx.x == 0) {
            combine.ids = slices.input_topk_idx_buffer.get_data_buffer<int64_t>(0);
            combine.weights = slices.input_topk_weights_buffer.get_data_buffer<float>(0);
            combine.rows = slices.combine_token_buffer.get_data_buffer<hip_bfloat16>(0);
            combine.l2_weights = l2_weights;
            combine.l2_scales = l2_scales;
        }
    }
    if constexpr (stream && Striped) decode_pair32::init_grouped_table_pairs();
    phase_profile_stamp(profile, 0);
    if constexpr (PullCounts) {
        if constexpr (stream || LargeGrid) {
            if (block < ranks && threadIdx.x == 0) {
                const uint32_t peer = (block + rank_idx) % ranks;
                __hip_atomic_store(signal_buffers[peer] + ranks + rank_idx, num_tokens + 1,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        } else if (block == 0) {
            phase_publish_count(signal_buffers, rank_idx, ranks, num_tokens);
        }
        if (threadIdx.x < ranks) {
            const auto* peer = get_peer_buffer_ptrs(sym_buffer)[threadIdx.x];
            peer_delta[threadIdx.x] = reinterpret_cast<intptr_t>(peer) -
                                       reinterpret_cast<intptr_t>(sym_buffer);
        }
    }
    using Packets = decode_pair32::DispatchPackets;
    Packets packets{};
    __shared__ bool staged;
    if constexpr (PushRows) {
        packets = Packets(slices.combine_token_buffer.get_end_ptr(), num_max_tokens_per_rank);
        const uint32_t dst = (rank_idx + block) % ranks;
        const uint32_t src = (rank_idx + ranks - block % ranks) % ranks;
        auto delta = [&](uint32_t p) {
            return reinterpret_cast<intptr_t>(get_peer_buffer_ptrs(sym_buffer)[p]) -
                   reinterpret_cast<intptr_t>(sym_buffer);
        };
        const int64_t offset = delta(dst);
        phase_push_rows(slices, packets, rank_idx, num_max_tokens_per_rank, num_tokens, dst, experts_per_rank, offset);
        if (threadIdx.x == 0) {
            const int received = exchange_packet_slot(packets, block, offset, -num_tokens - 1);
            staged = received < 0;
            source_counts[src] = (received < 0 ? -received : received) - 1;
        }
        if (threadIdx.x < ranks) peer_delta[threadIdx.x] = delta(threadIdx.x);
        __syncthreads();
    } else if constexpr (PullCounts) {
        // Local allocation and rank completion both zero the ordinal counters.
        // All other initialization is consumed after the routing grid barrier.
        __syncthreads();
    } else {
        if (block == 0 && threadIdx.x < experts_per_rank)
            *workspace.get_expert_recv_count_sum_ptr(threadIdx.x) = 0;
        phase_pull_counts<topk, kIsInt8, hidden, intermediate>(sym_buffer, signal_buffers, rank_idx, ranks, experts_per_rank,
            num_max_tokens_per_rank, num_tokens, slices.combine_token_buffer.get_end_ptr(),
            source_count_cache, peer_delta_cache);
        phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    }
    uint32_t source_count = 0, source_start = 0;
    // Fixed layout does not imply fixed lengths. A wave owns one peer
    // and one residue class of token indices. Stride within that peer until
    // its actual count, even if it has many more tokens than this rank.
    constexpr bool fixed_peer = Direct || LargeGrid;
    static_assert(!fixed_peer || (kNumRanks == 8 && (kBlocks * Waves) % 8 == 0));
    constexpr uint32_t tokens_per_pass = kBlocks * Waves / 8;
    constexpr bool single_pass = !fixed_peer || (StaticCapacity != 0 && StaticCapacity <= tokens_per_pass);
    uint32_t total_source_tokens = StaticCapacity == 32 ? 32 * ranks : kBlocks * Waves;
    if constexpr (!fixed_peer) {
        if (threadIdx.x < ranks) {
            source_counts[threadIdx.x] = source_count_cache[threadIdx.x];
            peer_delta[threadIdx.x] = peer_delta_cache[threadIdx.x];
        }
        __syncthreads();
        source_count = lane < ranks ? source_counts[lane] : 0;
        const uint32_t source_inclusive = phase_inclusive_sum(source_count);
        source_start = source_inclusive - source_count;
        total_source_tokens = __shfl(source_inclusive, kWarpSize - 1, kWarpSize);
    }
    // Each source also publishes its actual length. A rank with a short
    // batch (including zero tokens) contributes no work past that length.
    auto lookup_source = [&](uint32_t index) -> PhaseSourceToken {
        if constexpr (LargeGrid)
            return {(rank_idx + ranks - block % ranks) % ranks, block / ranks * Waves + wave};
        if constexpr (fixed_peer) {
            const uint32_t peer = (rank_idx + index % ranks) % ranks;
            return {peer, index / ranks};
        }
        return phase_source_token(index, source_start, source_count, ranks);
    };
    const uint32_t initial_index = fixed_peer ? block * Waves + wave : block + wave * kBlocks;

    // The pool includes kMaxCandidateBlockM - 1 padding rows per
    // expert. Reserve whole blocks for each expert from that allowance.
    // With fixed placement we can fetch the token in the routing pass.
    constexpr uint32_t fixed_rows = LargeGrid ? rows : (rows == 16 ? 32 : 96);
    static_assert(!fixed_pool || (fixed_rows < kMaxCandidateBlockM && fixed_rows % rows == 0 && overlap));
    // Decode owns the local metadata area. Its base follows whole 384-row
    // pool blocks. Cache one aligned destination per row for the fixed grid.
    static_assert(sizeof(TokenSrcMetadata) >= sizeof(uintptr_t));
    static_assert((kLCMCandidateBlockM / kMinCandidateBlockM) % 2 == 0);
    auto* scatter_rows = reinterpret_cast<uintptr_t*>(workspace.get_token_src_metadata_ptr());
    using Vector = int32_t __attribute__((vector_size(16)));
    struct InputRow {
        Vector values[hidden / (16 * kWarpSize)];
        float scale;
    };
    const bool pushed = PushRows && staged;
    auto packet_index = [&](PhaseSourceToken source) {
        return source.rank * num_max_tokens_per_rank + source.token;
    };
    auto load_row = [&](PhaseSourceToken source, InputRow& input, uint32_t begin, uint32_t end) {
        const uint32_t index = packet_index(source);
        const auto* data = reinterpret_cast<const Vector*>(pushed ? packets.rows + index * hidden :
            map_peer(slices.input_token_buffer.get_data_buffer(source.token), source.rank));
        if (begin == 0 && lane == 0) {
            const auto* scale = reinterpret_cast<const float*>(map_peer(
                slices.input_sf_buffer.get_data_buffer(source.token), source.rank));
            input.scale = pushed ? __uint_as_float(packets.headers[index * Packets::header_words + topk])
                                 : __builtin_nontemporal_load(scale);
        }
        #pragma unroll
        for (uint32_t i = begin; i < end; ++i)
            input.values[i] = PushRows ? data[lane + i * kWarpSize]
                                         : __builtin_nontemporal_load(data + lane + i * kWarpSize);
    };
    auto fan_out = [&](PhaseSourceToken source, uint64_t destination_route, auto resolve, InputRow& input, uint32_t first) {
        uint64_t mask = __ballot(lane < topk && destination_route != UINT64_MAX);
        if (!mask) return;
        load_row(source, input, first, hidden / (16 * kWarpSize));
        while (mask) {
            const uint32_t k = __builtin_amdgcn_readfirstlane(__builtin_ctzll(mask));
            mask &= mask - 1;
            const uint32_t lower = __shfl(static_cast<uint32_t>(destination_route), k, kWarpSize);
            const uint32_t upper = __shfl(static_cast<uint32_t>(destination_route >> 32), k, kWarpSize);
            const uint64_t destination = (static_cast<uint64_t>(upper) << 32) | lower;
            if (destination == UINT64_MAX) continue;
            const uint32_t expert = destination >> 32;
            const uint32_t ordinal = static_cast<uint32_t>(destination);
            const uint32_t output_row = resolve(expert, ordinal);
            if (output_row == UINT32_MAX) continue;
            auto* output = reinterpret_cast<Vector*>(slices.l1_token_buffer.get_data_buffer(output_row));
            #pragma unroll
            for (uint32_t i = 0; i < hidden / (16 * kWarpSize); ++i)
                __builtin_nontemporal_store(input.values[i], output + lane + i * kWarpSize);
            if (lane == 0) {
                *slices.l1_sf_buffer.get_data_buffer<float>(output_row) = input.scale;
                if constexpr (fixed_peer) {
                    scatter_rows[output_row] = reinterpret_cast<uintptr_t>(map_peer(
                        slices.combine_token_buffer.get_data_buffer(source.token, k), source.rank));
                } else {
                    auto* metadata = workspace.get_token_src_metadata_ptr(output_row);
                    metadata->rank_idx = source.rank;
                    metadata->token_idx = source.token;
                    metadata->topk_idx = k;
                }
            }
        }
    };
    for (uint32_t index = initial_index; index < total_source_tokens; index += kBlocks * Waves) {
        auto source = lookup_source(index);
        uint32_t limit = PushRows ? source_counts[source.rank] : source.token + 1;
        if constexpr (PullCounts) {
            uint32_t actual = 0;
            if (lane == 0) {
                actual = phase_wait_count(signal_buffers[rank_idx] + ranks + source.rank);
                if (source.token == 0) source_count_cache[source.rank] = actual;
            }
            limit = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(actual));
        }
        for (; source.token < limit; source.token += tokens_per_pass) {
            const uint64_t route_base =
                (static_cast<uint64_t>(source.rank) * num_max_tokens_per_rank + source.token) * topk;
            InputRow input;
            if constexpr (Direct) load_row(source, input, 0, 1);
            uint64_t route = UINT64_MAX;
            if (lane < topk) {
                auto* source_ids = reinterpret_cast<const int64_t*>(map_peer(
                    slices.input_topk_idx_buffer.get_data_buffer(source.token), source.rank));
                const int64_t expert = pushed ? int64_t(packets.headers[packet_index(source) * Packets::header_words + lane])
                                              : source_ids[lane] - static_cast<int64_t>(rank_idx) * experts_per_rank;
                uint64_t descriptor = UINT64_MAX;
                if (expert >= 0 && expert < experts_per_rank) {
                    auto* count = reinterpret_cast<uint32_t*>(workspace.get_expert_recv_count_sum_ptr(expert));
                    const uint32_t ordinal = __hip_atomic_fetch_add(count, 1u,
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    descriptor = (static_cast<uint64_t>(expert) << 32) | ordinal;
                }
                routes[route_base + lane] = descriptor;
                route = descriptor;
            }
            if constexpr (fixed_pool) {
                fan_out(source, route, [](uint32_t expert, uint32_t ordinal) {
                    return ordinal < fixed_rows ? expert * fixed_rows + ordinal : UINT32_MAX;
                }, input, Direct ? 1u : 0u);
            }
            if constexpr (single_pass) break;
        }
    }
    phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    phase_profile_stamp(profile, 1);
    if constexpr (PullCounts) {
        // Every CTA has consumed the count before the slot is cleared.
        if (block == 0 && threadIdx.x < ranks)
            __hip_atomic_store(signal_buffers[rank_idx] + ranks + threadIdx.x, 0,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    // Counts are immutable until rank completion. All waves therefore
    // agree about entering this fallback and its grid barrier.
    bool dense_pool = true;
    if constexpr (fixed_pool) {
        const uint32_t count = lane < experts_per_rank
            ? static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(lane)) : 0;
        bool overflow = count > fixed_rows;
        #pragma unroll
        for (uint32_t s = 1; s < kExpertsPerLane; ++s) {
            const uint32_t e = s * kWarpSize + lane;
            if (e < experts_per_rank)
                overflow |= *workspace.get_expert_recv_count_sum_ptr(e) > fixed_rows;
        }
        dense_pool = __ballot(overflow) != 0;
    }
    if (dense_pool) {
        // Replay the saved routes for arbitrary counts, including experts
        // larger than fixed_rows. All original ordinals remain valid.
        const auto fan_out_fold = decode_expert_row_fold<kExpertsPerLane>(
            experts_per_rank, rows, lane,
            [&](uint32_t e) {
                return static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(e));
            });
        for (uint32_t index = initial_index; index < total_source_tokens; index += kBlocks * Waves) {
            auto source = lookup_source(index);
            const uint32_t limit = PushRows ? source_counts[source.rank] :
                                   PullCounts ? source_count_cache[source.rank] : source.token + 1;
            for (; source.token < limit; source.token += tokens_per_pass) {
                const uint64_t route_base =
                    (static_cast<uint64_t>(source.rank) * num_max_tokens_per_rank + source.token) * topk;
                const uint64_t destination_route = lane < topk ? routes[route_base + lane] : UINT64_MAX;
                InputRow input;
                fan_out(source, destination_route, [&](uint32_t expert, uint32_t ordinal) {
                    return expert_fold_lookup<kExpertsPerLane>(fan_out_fold.pool_start, expert) + ordinal;
                }, input, 0u);
                if constexpr (single_pass) break;
            }
        }
        phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    }
    phase_profile_stamp(profile, 2);

    const uint64_t g1_begin = phase_profile_clock(profile);
    uint32_t group_count = 0;
    {
        auto g1_fold = decode_expert_tile_fold<kExpertsPerLane>(
            experts_per_rank, rows, 2 * intermediate / g1_columns, lane,
            [&](uint32_t e) {
                return static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(e));
            });
        if constexpr (fixed_pool) {
            if (!dense_pool) {
                #pragma unroll
                for (uint32_t s = 0; s < kExpertsPerLane; ++s)
                    g1_fold.group_start[s] = (s * kWarpSize + lane) * (fixed_rows / rows);
            }
        }
        const uint32_t total = g1_fold.total_tiles;
        if constexpr (LargeGrid) {
            // Put experts with at least three row fragments at the head of the
            // queue. Only the task order changes, never the pool layout.
            static_assert(kExpertsPerLane == 1);
            const uint32_t tall = g1_fold.count[0] > 32 ? g1_fold.tiles[0] : 0;
            const uint32_t end = phase_inclusive_sum(tall);
            const uint32_t all_tall = __builtin_amdgcn_readlane(end, kWarpSize - 1);
            g1_fold.tile_start[0] = tall ? end - tall : all_tall + g1_fold.tile_start[0] - end;
        }
        group_count = total / g1_tiles_per_group;
        auto quantize = [&](const PhaseGemmTile& tile, uint32_t slot) {
            decode_pair32::quantize_decode_l1_rows<
                intermediate, Waves * kWarpSize / kQuantLanes, 3, kSfStride, kQuantLanes, kIsInt8,
                false, false, LargeGrid || stream>(
                slices.decode_l1_activation_buffer.get_data_buffer<uint16_t>(tile.pool_row),
                slices.l2_token_buffer.get_data_buffer<uint8_t>(tile.pool_row),
                slices.decode_l2_sf_buffer.get_data_buffer<float>(tile.pool_row), tile.valid_rows);
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) {
                if constexpr (!stream)
                    slot = __hip_atomic_fetch_add(workspace.get_l1_tile_cursor_ptr(), 1u,
                                                 __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                // Valid rows are nonzero, so zero remains the empty marker.
                const uint64_t descriptor = (static_cast<uint64_t>(tile.expert) << 40) |
                    (static_cast<uint64_t>(tile.valid_rows) << 32) | tile.pool_row;
                __hip_atomic_store(workspace.get_l2_arrival_mask_ptr(slot), descriptor,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        };
        auto run_tile = [&](auto columns_tag, const PhaseGemmTile& tile, uint32_t column, uint32_t index) {
            constexpr uint32_t columns = decltype(columns_tag)::value;
            const auto* a = slices.l1_token_buffer.get_data_buffer<char>(tile.pool_row);
            const auto* scale = slices.l1_sf_buffer.get_data_buffer<float>(tile.pool_row);
            const auto* weight_scale = l1_scales + tile.expert * 2 * intermediate;
            auto* output = slices.decode_l1_activation_buffer.get_data_buffer<uint16_t>(tile.pool_row);
            if constexpr (LargeGrid && Grouped) {
                static_assert(columns == 256 && Waves == 4 && rows == 64 && kSfStride == 1);
                const int live = __builtin_amdgcn_readfirstlane(tile.valid_rows);
                auto pair = [&](auto height) {
                    decode_pair32::grouped_g1_pair<decltype(height)::value>(
                        a, scale, l1_weights, weight_scale, column, live, scratch, output,
                        activation_clamp, fast_math, tile.expert, experts_per_rank);
                };
                if (live <= 16) pair(std::integral_constant<int, 16>{});
                else if (live <= 32) pair(std::integral_constant<int, 32>{});
                else if (live <= 48) pair(std::integral_constant<int, 48>{});
                else pair(std::integral_constant<int, 64>{});
            } else {
                constexpr uint32_t bytes = 2 * intermediate * hidden / 4 * (Compact ? 3 : 4);
                const auto* b = Interleaved ? l1_weights : l1_weights + uint64_t(tile.expert) * bytes;
                decode_pair32::tile<2 * intermediate, hidden, columns, true, false, Waves,
                                    false, false, ClampAfterSiLU, kSfStride, rows, kIsInt8, Compact, Interleaved,
                                    PrivateA, kNumExpertsPerRank, Grouped, stream, Striped, RawDirect>(
                    a, scale, b, weight_scale, column, tile.valid_rows, scratch, output, nullptr,
                    activation_clamp, fast_math, tile.expert, experts_per_rank);
            }
            // Narrow tiles exchange gate/up through LDS. Wide tiles pair
            // gate and up inside each wave's registers.
            if constexpr (stream) {
                // Static tiles have a single producer per residue class.
                // A release covers all its earlier columns. Always notify
                // on its final iteration, including an incomplete grid.
                const bool notify = (index / kBlocks + 1) % 2 == 0 || index + kBlocks >= total;
                if (notify) __threadfence();
                decode_pair32::wait_activation();
                decode_pair32::tile_barrier();
                if (notify && threadIdx.x == 0)
                    __hip_atomic_store(workspace.get_l1_arrival_count_ptr(block), index + 1,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else if constexpr (overlap) {
                // Publish every wave's BF16 writes before counting this tile.
                __threadfence();
                __syncthreads();
                auto* arrivals = workspace.get_l1_arrival_count_ptr(tile.pool_row / rows);
                if (threadIdx.x == 0) {
                    const uint32_t prior = __hip_atomic_fetch_add(
                        arrivals, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    if constexpr (queue_g1) {
                        // The cursor counts dynamic tickets, after the static first pass.
                        next_g1 = g1_blocks + __hip_atomic_fetch_add(workspace.get_dispatch_chunk_cursor_ptr(), 1u,
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                    overlap_ticket = prior + 1;
                }
                __syncthreads();
                if (overlap_ticket == g1_tiles_per_group) quantize(tile, 0);
                __syncthreads();
            } else if constexpr (columns < 2 * Waves * 32) {
                __syncthreads();
            }
        };
        const uint32_t remaining = total % kBlocks;
        const uint32_t wide_tasks = kSchedule == DecodeG1Schedule::WideWithNarrowTail && remaining <= kBlocks / 2
            ? total - remaining : total;
        uint32_t index = block < g1_blocks ? block : UINT32_MAX;
        for (; index < wide_tasks; index = queue_g1 ? next_g1 : index + kBlocks) {
            const auto gemm_tile = phase_gemm_tile<kExpertsPerLane, (stream || LargeGrid) ? g1_tiles_per_group : 0, LargeGrid>(
                index, g1_fold, experts_per_rank, g1_columns, rows);
            run_tile(std::integral_constant<uint32_t, g1_columns>{}, gemm_tile, gemm_tile.column, index);
        }
        if constexpr (stream) {
            // CTAs without a final G1 tile can start quantizing the first
            // groups immediately. One lane waits for each of their columns.
            for (uint32_t i = 0; i < group_count; i += kBlocks) {
                const uint32_t slot = i + index - total;
                if (slot >= group_count) break;
                const uint32_t first = slot * g1_tiles_per_group;
                const auto tile = phase_gemm_tile<kExpertsPerLane, g1_tiles_per_group>(
                    first, g1_fold, experts_per_rank, g1_columns, rows);
                if (threadIdx.x < g1_tiles_per_group) {
                    const uint32_t id = first + threadIdx.x;
                    const auto* progress = workspace.get_l1_arrival_count_ptr(id % kBlocks);
                    while (__hip_atomic_load(progress, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) <= id)
                        __builtin_amdgcn_s_sleep(1);
                }
                __syncthreads();
                quantize(tile, slot);
            }
        }
        if constexpr (kSchedule == DecodeG1Schedule::WideWithNarrowTail) {
            if (block < 2 * (total - wide_tasks)) {
                const auto gemm_tile = phase_gemm_tile<kExpertsPerLane>(
                    wide_tasks + block / 2, g1_fold, experts_per_rank, g1_columns, rows);
                constexpr uint32_t tail_columns = g1_columns / 2;
                run_tile(std::integral_constant<uint32_t, tail_columns>{}, gemm_tile,
                         gemm_tile.column + block % 2 * tail_columns, index);
            }
        }
    }
    if constexpr (LargeGrid) {
        // Recover uniform scalar addresses only when the G2 grid needs them.
        auto uniform = [](auto* ptr) {
            const auto addr = reinterpret_cast<uintptr_t>(ptr);
            const uint32_t lo = __builtin_amdgcn_readfirstlane(uint32_t(addr));
            const uint32_t hi = __builtin_amdgcn_readfirstlane(uint32_t(addr >> 32));
            return reinterpret_cast<decltype(ptr)>((uintptr_t(hi) << 32) | lo);
        };
        l2_weights = uniform(combine.l2_weights);
        l2_scales = uniform(combine.l2_scales);
        // Recompute the thread coordinates for G2 instead of keeping
        // the dispatch coordinates live through G1.
        uint32_t tid = threadIdx.x;
        asm volatile("" : "+v"(tid));
        lane = tid % kWarpSize;
        wave = tid / kWarpSize;
    }
    const uint64_t g1_finish = phase_profile_clock(profile);
    phase_profile_value(profile, 8, g1_finish - g1_begin);
    if constexpr (!overlap) phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    phase_profile_value(profile, 9, phase_profile_clock(profile) - g1_finish);
    phase_profile_stamp(profile, 3);

    if constexpr (!overlap) {
        const auto quant_fold = decode_expert_row_fold<kExpertsPerLane>(
            experts_per_rank, rows, lane,
            [&](uint32_t e) {
                return static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(e));
            });
        const uint32_t total = quant_fold.total_tokens;
        // One quant unit is kQuantLanes lanes.  A 64-lane wave carries one unit
        // for Step5 (ih % 512 == 0) and two for V4.1 (ih % 512 != 0), so the
        // loop must stride by units, not waves.  Gating on `wave` here would
        // drop the pool rows assigned to waves 1/2/3 once total > kBlocks.
        constexpr uint32_t kQuantRowsPerWave = kWarpSize / kQuantLanes;
        const uint32_t quant_half = lane / kQuantLanes;
        auto resolve_row = [&](uint32_t index) {
            return decode_resolve_pool_row<kExpertsPerLane>(quant_fold, experts_per_rank, lane, index);
        };
        for (uint32_t base = (block + wave * kBlocks) * kQuantRowsPerWave;
             base < total; base += kBlocks * Waves * kQuantRowsPerWave) {
            uint32_t my_row = 0;
            bool active = false;
            #pragma unroll
            for (uint32_t h = 0; h < kQuantRowsPerWave; ++h) {
                const uint32_t index = base + h;
                if (index >= total) break;             // wave-uniform
                const uint32_t resolved = resolve_row(index);   // wave-wide ballot
                if (h == quant_half) { my_row = resolved; active = true; }
            }
            if (!active) continue;                     // 32-lane half granularity
            decode_pair32::quantize_decode_l1_rows<intermediate, 1, 3, kSfStride, kQuantLanes, kIsInt8>(
                slices.decode_l1_activation_buffer.get_data_buffer<uint16_t>(my_row),
                slices.l2_token_buffer.get_data_buffer<uint8_t>(my_row),
                slices.decode_l2_sf_buffer.get_data_buffer<float>(my_row), 1, 0);
        }
    }
    if constexpr (!overlap) phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    phase_profile_stamp(profile, 4);

    {
        const auto g2_fold = decode_expert_tile_fold<kExpertsPerLane>(
            experts_per_rank, rows, hidden / g2_columns, lane,
            [&](uint32_t e) {
                return static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(e));
            });
        // The packet grid uses a dynamic G1 queue. Ready descriptors have the
        // same format as streaming G1, so prefetch the next G2 job as well.
        constexpr bool pipeline_g2 = stream || LargeGrid;
        const uint32_t total = pipeline_g2 ? group_count * g2_tiles_per_group : g2_fold.total_tiles;
        const uint32_t remainder = total % kBlocks;
        const uint32_t split_tiles = !fixed_pool && overlap && remainder <= kBlocks / 2 ? remainder : 0u;
        const uint32_t split_start = total - split_tiles;
        const uint32_t ticket_count = total + split_tiles;
        uint64_t compute_ticks = 0, scatter_ticks = 0;
        // The first wave caches up to 64 ready descriptors. A zero or a
        // group beyond that wave always takes the acquire-and-wait path.
        __shared__ uint32_t job[2];
        __shared__ uint64_t next_group[2];
        uint64_t cached_group = 0;
        auto request = [&](uint32_t slot) {
            if (wave != 0) return;
            uint32_t ticket = 0;
            if (lane == 0) {
                ticket = __hip_atomic_fetch_add(workspace.get_l2_tile_cursor_ptr(), 1u,
                                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                job[slot] = ticket;
            }
            ticket = __builtin_amdgcn_readfirstlane(ticket);
            if (ticket < ticket_count) {
                const uint32_t group = ticket / g2_tiles_per_group;
                uint64_t desc;
                if constexpr (LargeGrid) {
                    const uint32_t owner = group % kWarpSize;
                    const uint32_t lo = __builtin_amdgcn_readlane(uint32_t(cached_group), owner);
                    const uint32_t hi = __builtin_amdgcn_readlane(uint32_t(cached_group >> 32), owner);
                    desc = (uint64_t(hi) << 32) | lo;
                } else {
                    desc = __shfl(cached_group, group % kWarpSize);
                }
                if (lane == 0) {
                    if (group >= kWarpSize || !desc) {
                        const auto* ptr = workspace.get_l2_arrival_mask_ptr(group);
                        do {
                            desc = __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                            if (!desc) __builtin_amdgcn_s_sleep(LargeGrid ? 64 : 1);
                        } while (!desc);
                    }
                    next_group[slot] = desc;
                }
            }
        };
        if constexpr (pipeline_g2) {
            if (wave == 0 && lane < group_count)
                cached_group = __hip_atomic_load(workspace.get_l2_arrival_mask_ptr(lane),
                                                 __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            request(0);
        }
        uint32_t slot = 0;
        for (uint32_t index = block; ; index += kBlocks, slot ^= 1) {
            PhaseGemmTile gemm_tile;
            if constexpr (pipeline_g2) {
                // Wait only for LDS. Peer writes drain at the system
                // fence before rank completion, not on each tile.
                decode_pair32::wait_activation();
                decode_pair32::tile_barrier();
                index = job[slot];
                if (index >= ticket_count) break;
                const uint64_t descriptor = next_group[slot];
                gemm_tile = {
                    static_cast<uint32_t>(descriptor >> 40),
                    static_cast<uint32_t>(descriptor),
                    static_cast<uint32_t>((descriptor >> 32) & 0xffu),
                    index % g2_tiles_per_group * g2_columns,
                };
            } else if constexpr (overlap) {
                if (threadIdx.x == 0) {
                    overlap_ticket = __hip_atomic_fetch_add(workspace.get_l2_tile_cursor_ptr(), 1u,
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (overlap_ticket < ticket_count) {
                        const uint32_t logical = overlap_ticket >= split_start
                            ? split_start + (overlap_ticket - split_start) / 2 : overlap_ticket;
                        const auto* slot = workspace.get_l2_arrival_mask_ptr(logical / g2_tiles_per_group);
                        uint64_t descriptor;
                        do {
                            descriptor = __hip_atomic_load(slot, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                            if (descriptor == 0) __builtin_amdgcn_s_sleep(1);
                        } while (descriptor == 0);
                        ready_group = descriptor;
                    }
                }
                __syncthreads();
                index = overlap_ticket;
                if (index >= ticket_count) break;
                const uint32_t logical = index >= split_start ? split_start + (index - split_start) / 2 : index;
                const uint32_t extra_column = index >= split_start ? (index - split_start) % 2 * (g2_columns / 2) : 0u;
                const uint64_t descriptor = ready_group;
                gemm_tile = {
                    static_cast<uint32_t>(descriptor >> 40),
                    static_cast<uint32_t>(descriptor),
                    static_cast<uint32_t>((descriptor >> 32) & 0xffu),
                    logical % g2_tiles_per_group * g2_columns + extra_column,
                };
            } else {
                if (index >= total) break;
                gemm_tile = phase_gemm_tile<kExpertsPerLane>(
                    index, g2_fold, experts_per_rank, g2_columns, rows);
            }
            auto run_g2 = [&](auto cols_tag) {
                constexpr uint32_t columns = decltype(cols_tag)::value;
                const uint64_t compute_begin = phase_profile_clock(profile);
                constexpr uint32_t math_waves = columns / 32 < Waves ? columns / 32 : Waves;
                constexpr uint32_t row_lanes = columns / 8;
                constexpr uint32_t rows_per_wave = kPackScatterRows ? kWarpSize / row_lanes : 1;
                const uint32_t writer_lane = kPackScatterRows ? lane % row_lanes : lane;
                const uint32_t first_row = wave * rows_per_wave + (kPackScatterRows ? lane / row_lanes : 0);
                // The packet grid stages three rows per writer, 16 apart.
                // The fourth row fragment bypasses LDS in the epilogue.
                constexpr uint32_t row_step = Waves * rows_per_wave;
                constexpr uint32_t staged_rows = LargeGrid ? decode_pair32::kPacketScatterRows : rows;
                constexpr uint32_t parts = (staged_rows + row_step - 1) / row_step;
                int4* targets[parts]{};
                if constexpr (local_layout) {
                    static_assert(staged_rows == row_step * parts);
                    #pragma unroll
                    for (uint32_t part = 0; part < parts; ++part) {
                        const uint32_t row = first_row + part * row_step;
                        if (row < gemm_tile.valid_rows)
                            targets[part] = reinterpret_cast<int4*>(scatter_rows[gemm_tile.pool_row + row]);
                    }
                }
                decode_pair32::tile<hidden, intermediate, columns, false, false, math_waves,
                                    false, false, false, kSfStride, rows, kIsInt8, Compact, Interleaved,
                                    PrivateA, kNumExpertsPerRank, Grouped, stream, Striped, RawDirect>(
                    reinterpret_cast<const char*>(slices.l2_token_buffer.get_data_buffer(gemm_tile.pool_row)),
                    slices.decode_l2_sf_buffer.get_data_buffer<float>(gemm_tile.pool_row),
                    l2_weights + static_cast<uint64_t>(Interleaved ? 0u : gemm_tile.expert) * (hidden * intermediate / 4 * (Compact ? 3 : 4)),
                    l2_scales + gemm_tile.expert * hidden, gemm_tile.column, gemm_tile.valid_rows,
                    scratch, nullptr, LargeGrid ? scatter_rows + gemm_tile.pool_row : nullptr,
                    activation_clamp, fast_math, gemm_tile.expert, experts_per_rank);
                if constexpr (pipeline_g2) request(slot ^ 1);
                __syncthreads();
                const uint64_t scatter_begin = phase_profile_clock(profile);
                compute_ticks += scatter_begin - compute_begin;
                auto write_row = [&](uint32_t row, uint32_t part) {
                    int4* scatter;
                    if constexpr (local_layout) {
                        scatter = targets[part];
                    } else {
                        const auto metadata = *workspace.get_token_src_metadata_ptr(gemm_tile.pool_row + row);
                        scatter = reinterpret_cast<int4*>(map_peer(
                            slices.combine_token_buffer.get_data_buffer(metadata.token_idx, metadata.topk_idx),
                            metadata.rank_idx));
                    }
                    constexpr int scatter_base = stream ? decode_pair32::kGroupedActivationBytes / 2 : 0;
                    const auto* input = reinterpret_cast<const int4*>(scratch + scatter_base + row * columns);
                    if (writer_lane < row_lanes) {
                        const uint32_t src = LargeGrid ? decode_pair32::scatter_slot(writer_lane, row) : writer_lane;
                        scatter[gemm_tile.column / 8 + writer_lane] = input[src];
                    }
                };
                if constexpr (local_layout) {
                    #pragma unroll
                    for (uint32_t part = 0; part < parts; ++part) {
                        const uint32_t row = first_row + part * row_step;
                        if (row < gemm_tile.valid_rows) write_row(row, part);
                    }
                } else {
                    for (uint32_t row = first_row; row < gemm_tile.valid_rows; row += row_step)
                        write_row(row, 0);
                }
                if constexpr (!pipeline_g2) __syncthreads();
                scatter_ticks += phase_profile_clock(profile) - scatter_begin;
            };
            if constexpr (overlap && !fixed_pool) {
                if (index >= split_start)
                    run_g2(std::integral_constant<uint32_t, g2_columns / 2>{});
                else
                    run_g2(std::integral_constant<uint32_t, g2_columns>{});
            } else {
                run_g2(std::integral_constant<uint32_t, g2_columns>{});
            }
        }
        phase_profile_value(profile, 10, compute_ticks);
        phase_profile_value(profile, 11, scatter_ticks);
    }
    // Each scatter writer drains its own peer stores before joining the
    // agent-scope completion barrier. The selected CTA publishes rank completion.
    // There is at most one combine chunk per wave in the fixed grid.
    // Read local route validity before the rank barrier. Only payload reads
    // depend on remote completion, and invalid slots must never reach an FMA.
    uint32_t route_mask = 0;
    float score = 0;
    if constexpr (Direct && !Compact) {
        static_assert(kBlocks * Waves >= 32 * combine_chunks);
        const uint32_t job = block * Waves + wave;
        if (job < static_cast<uint32_t>(num_tokens) * combine_chunks) {
            const auto* ids = slices.input_topk_idx_buffer.get_data_buffer<int64_t>(job / combine_chunks);
            if constexpr (stream) {
                if (lane < topk)
                    score = __builtin_nontemporal_load(
                        slices.input_topk_weights_buffer.get_data_buffer<float>(job / combine_chunks) + lane);
            }
            route_mask = __ballot(lane < topk && ids[lane] >= 0);
        }
    }
    phase_profile_stamp(profile, 12);
    __threadfence_system();
    phase_profile_stamp(profile, 13);
    if constexpr (kFuseCompletion) {
        phase_complete_ranks<kBlocks>(
            workspace.template get_grid_sync_count_ptr<0>(), workspace, signal_buffers,
            rank_idx, experts_per_rank, ranks, profile);
        phase_profile_stamp(profile, 5);
    } else {
        phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
        phase_profile_stamp(profile, 5);
        if (block == 0) {
            if (threadIdx.x < experts_per_rank)
                *workspace.get_expert_recv_count_sum_ptr(threadIdx.x) = 0;
            __syncthreads();
            phase_profile_stamp(profile, 14);
            rank_barrier(signal_buffers, rank_idx, ranks, 3);
            phase_profile_stamp(profile, 15);
        }
        phase_grid_barrier<kBlocks>(workspace.template get_grid_sync_count_ptr<0>());
    }
    phase_profile_stamp(profile, 6);

    // Weighted BF16 combine; the chunk count follows the instantiated hidden.
    for (uint32_t job = block * Waves + wave;
         job < static_cast<uint32_t>(num_tokens) * combine_chunks;
         job += kBlocks * Waves) {
        const uint32_t token = job / combine_chunks;
        const uint32_t chunk = job % combine_chunks;
        const uint32_t elem = chunk * kWarpSize + lane;
        // A negative top-k id means the token was never dispatched to that slot,
        // so combine_token_buffer[token][k] still holds bytes from an earlier
        // launch (or is uninitialized): the slot must contribute nothing, and
        // its bytes must not even reach an FMA because a stale NaN would
        // survive the zero weight. One warp-uniform pass builds the validity
        // mask that both the early-out and the selects below reuse.
        uint32_t valid_mask = route_mask;
        if constexpr (!Direct || Compact) {
            const int64_t* topk_idx = LargeGrid ? combine.ids + token * topk :
                slices.input_topk_idx_buffer.get_data_buffer<int64_t>(token);
            #pragma unroll
            for (uint32_t k = 0; k < topk; ++k)
                valid_mask |= static_cast<uint32_t>(topk_idx[k] >= 0) << k;
        }
        float values[8]{};
        // Fully unrouted token (the common case for graph-padded batches): the
        // weighted sum is exactly zero, so store zeros without issuing a load.
        if (valid_mask != 0u) {
            // Unrouted slots take weight 0 and borrow the lowest routed slot's
            // row, which is guaranteed to hold real finite data. Keeping the
            // slot count fixed lets all topk loads issue back-to-back instead of
            // serializing behind per-slot branches. ctz is a single scalar op,
            // replacing the serial first-valid search.
            const float* weights = LargeGrid ? combine.weights + token * topk :
                slices.input_topk_weights_buffer.get_data_buffer<float>(token);
            auto combine_row = [&](uint32_t k) {
                if constexpr (LargeGrid) {
                    const uint64_t index = static_cast<uint64_t>(k) * num_max_tokens_per_rank + token;
                    return reinterpret_cast<const int4*>(combine.rows + index * hidden);
                }
                return reinterpret_cast<const int4*>(slices.combine_token_buffer.get_data_buffer(token, k));
            };
            const auto* fallback_row = combine_row(__builtin_ctz(valid_mask));
            #pragma unroll
            for (uint32_t k = 0; k < topk; ++k) {
                const bool is_valid = ((valid_mask >> k) & 1u) != 0u;
                const float weight = is_valid ? (stream ? __shfl(score, k) : weights[k]) : 0.0f;
                const auto* row = is_valid ? combine_row(k) : fallback_row;
                const int4 packed = row[elem];
                const auto* elements = reinterpret_cast<const hip_bfloat16*>(&packed);
                #pragma unroll
                for (uint32_t c = 0; c < 8; ++c)
                    values[c] += weight * static_cast<float>(elements[c]);
            }
        }
        int4 result;
        auto* elements = reinterpret_cast<hip_bfloat16*>(&result);
        #pragma unroll
        for (uint32_t c = 0; c < 8; ++c) elements[c] = hip_bfloat16(values[c]);
        reinterpret_cast<int4*>(y + token * hidden)[elem] = result;
    }
    // The existing completion barrier has retired all G1 and G2 users.
    // Combine does not consult the local work queues, even on empty ranks.
    if constexpr (overlap) {
        // Give cleanup to the CTAs with the fewest combine jobs first.
        const uint32_t tid = (kBlocks - 1 - block) * blockDim.x + threadIdx.x;
        if (tid == 0) {
            *workspace.get_dispatch_chunk_cursor_ptr() = 0;
            *workspace.get_l1_tile_cursor_ptr() = 0;
            *workspace.get_l2_tile_cursor_ptr() = 0;
        }
        // Fixed placement may have holes. Dense fallback packs groups
        // contiguously. Streaming publishes one progress word per CTA.
        const uint32_t fixed_span = fixed_pool ? experts_per_rank * (fixed_rows / rows) : 0u;
        const uint32_t span = stream ? kBlocks : (group_count > fixed_span ? group_count : fixed_span);
        for (uint32_t i = tid; i < span; i += kBlocks * blockDim.x)
            *workspace.get_l1_arrival_count_ptr(i) = 0;
        for (uint32_t i = tid; i < group_count; i += kBlocks * blockDim.x)
            *workspace.get_l2_arrival_mask_ptr(i) = 0;
    }

    phase_profile_stamp(profile, 7);
#endif
}

template <bool Interleaved, bool Large, uint32_t Capacity>
inline auto raw_eplb_kernel() {
    constexpr auto grid = decode_pair32::raw_eplb_grid(Interleaved, Large, Capacity == 0);
    return &mega_moe_fp8_kernel_decode_tail32<
        6, 5120, 2304, 52, 8, grid.blocks, Large ? decode_pair32::kPacketRows : 16,
        DecodeG1Schedule::Narrow, true, true, false, false, Interleaved, Capacity, false, 64, grid.waves == 8>;
}

template <bool Interleaved>
inline auto select_raw_eplb(int capacity, bool large) {
    if (large)
        return capacity == 4096 ? raw_eplb_kernel<Interleaved, true, 4096>()
                                : raw_eplb_kernel<Interleaved, true, 0>();
    return capacity == 32 ? raw_eplb_kernel<Interleaved, false, 32>()
                          : raw_eplb_kernel<Interleaved, false, 4096>();
}

template <uint32_t TopK, uint32_t Experts, uint32_t CUs, uint32_t Capacity>
inline auto select_small_decode(bool compact, bool private_a)
    -> decltype(&mega_moe_fp8_kernel_decode_tail32<TopK, 5120, 2304, Experts, 8, 3 * CUs, 16>) {
    static_assert(Experts == 0 || decode_pair32::direct_topology(TopK, Experts, 8));
    static_assert(decode_pair32::direct_capacity(Capacity));
    constexpr auto grid = decode_pair32::small_raw_grid(TopK, CUs);
    constexpr uint32_t blocks = 3u * CUs;
    constexpr auto schedule = DecodeG1Schedule::Narrow;
    if (!compact)
        return mega_moe_fp8_kernel_decode_tail32<
            TopK, 5120, 2304, Experts, 8, grid.blocks, 16, schedule,
            true, true, false, false, true, Capacity, false, CUs, grid.waves == 8>;
    if (private_a)
        return mega_moe_fp8_kernel_decode_tail32<
            TopK, 5120, 2304, Experts, 8, blocks, 16, schedule,
            true, true, false, true, true, Capacity, true>;
    return mega_moe_fp8_kernel_decode_tail32<
        TopK, 5120, 2304, Experts, 8, blocks, 16, schedule,
        true, true, false, true, true, Capacity>;
}


// The storage transformation is independent of the source bit width.
// Both contracts use this kernel after the load-time checks pass.
template <uint32_t TopK, uint32_t Experts, uint32_t CUs, uint32_t BM,
          DecodeG1Schedule Schedule, bool Packed, bool Fused, bool Striped>
inline auto grouped_decode_grid(bool direct, int capacity)
    -> decltype(&mega_moe_fp8_kernel_decode_tail32<TopK, 5120, 2304, Experts, 8, 3 * CUs, 16>) {
    if constexpr (BM == 16 && Packed) {
        if (direct) {
            constexpr auto grid = decode_pair32::grouped_grid(CUs);
            return capacity == 32
                ? mega_moe_fp8_kernel_decode_tail32<
                    TopK, 5120, 2304, Experts, 8, grid.blocks, BM, Schedule, Packed, Fused,
                    false, false, true, 32, false, CUs, true, true, Striped>
                : mega_moe_fp8_kernel_decode_tail32<
                    TopK, 5120, 2304, Experts, 8, grid.blocks, BM, Schedule, Packed, Fused,
                    false, false, true, 4096, false, CUs, true, true, Striped>;
        }
    }
    constexpr uint32_t blocks = (BM == 48 ? kDecodeBM48CTAsPerCU : 3u) * CUs;
    constexpr uint32_t ranks = Experts == 0 ? 0 : 8;
    return mega_moe_fp8_kernel_decode_tail32<
        TopK, 5120, 2304, Experts, ranks, blocks, BM, Schedule, Packed, Fused,
        false, false, true, 0, false, CUs, false, true, Striped>;
}

template <uint32_t TopK, uint32_t Experts, uint32_t CUs, uint32_t BM,
          DecodeG1Schedule Schedule, bool Packed, bool Fused>
inline auto select_grouped_decode(bool direct, int capacity, bool striped, bool large_grid) {
    if constexpr (decode_pair32::packet_grid_eligible(TopK, CUs, BM, Packed && Fused)) {
        if (large_grid && capacity == 4096)
            return &mega_moe_fp8_kernel_decode_tail32<
                TopK, 5120, 2304, Experts, 8, decode_pair32::kDispatchBlocks, decode_pair32::kPacketRows,
                Schedule, Packed, Fused, false, false, true, 4096, false, CUs, false, true, true>;
        if (large_grid)
            return &mega_moe_fp8_kernel_decode_tail32<
                TopK, 5120, 2304, Experts, 8, decode_pair32::kDispatchBlocks, decode_pair32::kPacketRows,
                Schedule, Packed, Fused, false, false, true, 0, false, CUs, false, true, true>;
    }
    if (striped)
        return grouped_decode_grid<TopK, Experts, CUs, BM, Schedule, Packed, Fused, true>(direct, capacity);
    return grouped_decode_grid<TopK, Experts, CUs, BM, Schedule, Packed, Fused, false>(direct, capacity);
}

} // namespace deep_gemm::mega::hcu::tail32
