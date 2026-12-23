// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include "decode_phased/decode_interleaved.cuh"

namespace deep_gemm::mega::hcu {

enum class UnifiedPack { W6, Pair32, Interleaved };

// The scheduler always addresses G1 in logical [gate16, up16] fragments.
// Only the B reader and its scale coordinates depend on the stored format.
template <UnifiedPack Pack, int StaticExperts = 0>
struct UnifiedWeight {
    const char* data;
    int expert;
    int experts;

    static constexpr bool paired = Pack != UnifiedPack::W6;
    static constexpr bool interleaved = Pack == UnifiedPack::Interleaved;

    // Stripe the local LL token pool in K16 vectors. Each lane then
    // reads its own MMAC operand, without a four-word lane shuffle.
    static constexpr int ll_l1_rows = interleaved ? 4 : 1;
    static constexpr int ll_l2_rows = interleaved ? 16 : 1;

    template <int N, int K>
    __device__ static UnifiedWeight make(const char* base, int expert, int experts) {
        if constexpr (interleaved) {
            constexpr int window = decode_pair32::InterleavedLayout<N, false>::window;
            if constexpr (StaticExperts > 0 && StaticExperts <= window)
                return {base, expert, StaticExperts};
            const int start = expert / window * window;
            // The packer selects the plane width for the whole tensor.
            // Removing whole windows preserves it. Clamping to 64 would
            // select the wrong width in the first window of e.g. E=65.
            return {base + static_cast<int64_t>(start) * N * K, expert - start, experts - start};
        }
        return {base + static_cast<int64_t>(expert) * N * K, expert, experts};
    }

    // The panel and the size of the final slab are wave-uniform.
    // Hoist these out of both the unrolled and the rolling K pipelines.
    template <int N>
    struct Cursor {
        int base, stride, width;

        // A whole number of slabs fits in one plane. When the tail slab
        // also divides the plane width its origin is independent of K.
        static constexpr bool regular() {
            if constexpr (interleaved && StaticExperts > 0) {
                using L = decode_pair32::InterleavedLayout<N, false, StaticExperts>;
                constexpr int rest = StaticExperts * L::panels % L::slab;
                constexpr int w = L::plane_width(StaticExperts);
                return StaticExperts <= L::window && w % L::slab == 0 &&
                       (rest == 0 || w % rest == 0);
            }
            return false;
        }

        __device__ __forceinline__ int origin() const {
            return regular() ? base : 0;
        }

        __device__ __forceinline__ int operator()(int kt) const {
            if constexpr (regular()) {
                using L = decode_pair32::InterleavedLayout<N, false, StaticExperts>;
                constexpr int w = L::plane_width(StaticExperts);
                const unsigned packet = (static_cast<unsigned>(kt) >> 1) * stride;
                return packet + 3 * (packet & -(w * 1024)) + (kt & 1) * (2 * w * 1024);
            } else if constexpr (interleaved) {
                const int packet = base + (kt / 2) * stride;
                return packet + 3 * (packet & -width) + (kt & 1) * (2 * width);
            }
            return kt * N * 64;
        }

        // K128 pipelines consume consecutive K64 halves, two tiles ahead.
        // For regular slabs the two plane bits sit above the intra-plane
        // offset. The odd half starts two planes later. Adding the remaining
        // plane and the stride carries into the next packet group only at
        // a plane boundary. Clear the plane bits for the next even half.
        template <bool Odd>
        __device__ __forceinline__ int prefetch(int kt, int& offset) const {
            if constexpr (regular()) {
                const int current = offset;
                if constexpr (Odd)
                    offset = (offset + (stride + width)) & ~(3 * width);
                else
                    offset += 2 * width;
                return current;
            }
            return (*this)(kt + 2);
        }
    };

    template <int N>
    __device__ __forceinline__ Cursor<N> cursor(int column) const {
        if constexpr (interleaved) {
            using L = decode_pair32::InterleavedLayout<N, false>;
            const int col = __builtin_amdgcn_readfirstlane(L::panel_index(expert, column / 32));
            const int start = col & -L::slab;
            const int rest = experts * L::panels - start;
            const int stride = rest < L::slab ? rest : L::slab;
            // The low four panel bits only affect the vector address. All
            // V4.1 slabs (including tails) have a multiple of 16 panels.
            const int planes = Cursor<N>::regular() ? 4 : 1;
            return {(start * L::stages * planes + (col & (L::slab - 16))) * 1024,
                    stride * 1024, L::plane_width(experts) * 1024};
        }
        return {};
    }

    template <int N>
    __device__ __forceinline__ int plane() const {
        if constexpr (interleaved) return decode_pair32::InterleavedLayout<N, false>::offset(1, experts) * 16;
        return 1024;
    }

    __device__ static constexpr int gate(int logical) {
        return paired ? (logical / 32) * 16 + (logical & 15) : logical;
    }

    template <int N>
    static constexpr int up = paired ? N / 2 : 16;
};

namespace unified_pair32 {

// A slice of channel scales may be contiguous without 16-byte alignment.
// Like the phased reader, only assume natural alignment of the FP32 source.
template <typename T>
__device__ __forceinline__ T load_scale4(const float* source) {
    static_assert(sizeof(T) == 4 * sizeof(float));
    T value;
    __builtin_memcpy(&value, source, sizeof(value));
    return value;
}

// Read a full 1 KiB plane in lane order. Interleaved packets separate
// the two halves of a wave so neighboring panels share cache lines.
template <int N, class Weight>
__device__ __forceinline__ int natural_lane(Weight weight, int column, int lane) {
    if constexpr (Weight::interleaved) {
        using L = decode_pair32::InterleavedLayout<N, false>;
        const int half = (L::panel_index(weight.expert, column / 32) & 15) * 512;
        return half + L::lane_offset(lane) * 16;
    }
    return (column / 32) * 2048 + lane * 16;
}

// Move the scale factors into MMAC order. Quantization then restores
// the original byte order with the epilogue's existing pack instructions.
template <typename T>
__device__ __forceinline__ void split_scales(T& a, T& b) {
    const float odd = a[1], high = a[3];
    a[1] = a[2];
    a[2] = b[0];
    a[3] = b[2];
    b[2] = b[1];
    b[0] = odd;
    b[1] = high;
}

template <bool GateUp, typename T, int Rows, int Frags>
__device__ __forceinline__ void restore_columns(T (&acc)[Rows][Frags]) {
    static_assert(Frags == 4 || (!GateUp && Frags == 2));
    #pragma unroll
    for (int m = 0; m < Rows; ++m) {
        #pragma unroll
        for (int j = 0; j < Frags / 2; ++j) {
            constexpr int step = GateUp ? 2 : 1;
            const int f = GateUp ? j : 2 * j;
            const T even = acc[m][f], odd = acc[m][f + step];
            acc[m][f] = T{even[0], odd[0], even[1], odd[1]};
            acc[m][f + step] = T{even[2], odd[2], even[3], odd[3]};
        }
    }
}

} // namespace unified_pair32
} // namespace deep_gemm::mega::hcu
