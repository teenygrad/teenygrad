// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// GigaChat4's expert projection for a decoded token, straight from the GGUF's
// i-quant blocks (teeny-llm models/gigachat4/quants.rs decodes the same bytes on the CPU):
//
//   y[s, n] = sum_k x[token(s), k] * w[expert(s), n, k]
//
// The experts are 15.7 GB in IQ3_XXS, IQ3_S and IQ4_XS. Any format teeny already runs
// (NVFP4, MXFP8, int8) is at least 4.5 bits a weight, about 20 GB, more than the two
// GPUs hold beside everything else, so the kernels read the codebook formats as they
// are.
//
// Weights: the stacked GGUF tensor, ne = [K, N, experts]: row n of expert e is K / 256
// blocks at (e * N + n) * row_bytes. A block of 128 threads takes ROWS rows, a warp
// ROWS / 4 of them; lane l decodes elements 8l .. 8l + 7 of every 256-element block
// (one sign byte's worth), and the lanes' sums meet with warp shuffles. Grid: x = N /
// ROWS, y = routed slots, the arguments of the inkling2 expert projections.

#pragma once
#include <cuda_fp16.h>
#include <cstdint>

#include "iq_tables.cuh"

namespace iq {
constexpr int THREADS = 128;
constexpr int ROWS = 8;
constexpr int QK = 256;

__device__ __forceinline__ float half_at(const uint8_t* p) {
    const uint32_t h = uint32_t(p[0]) | (uint32_t(p[1]) << 8);
    return __half2float(__ushort_as_half(uint16_t(h)));
}

__device__ __forceinline__ float grid_byte(uint32_t g, int j) { return float((g >> (8 * j)) & 0xFFu); }

__device__ __forceinline__ float signed_(float v, uint32_t bits, int j) { return (bits >> j) & 1u ? -v : v; }

// Each decoder writes elements 8 * lane .. 8 * lane + 7 of block `b` (lane < 32).
struct Iq3xxs {
    static constexpr int BYTES = 98;
    __device__ static void decode(const uint8_t* b, int lane, float* v) {
        const int ib32 = lane >> 2, l = lane & 3;
        const uint8_t* aux = b + 66 + 4 * ib32;
        const uint32_t a = uint32_t(aux[0]) | (uint32_t(aux[1]) << 8) | (uint32_t(aux[2]) << 16) |
                           (uint32_t(aux[3]) << 24);
        const float db = half_at(b) * (0.5f + float(a >> 28)) * 0.5f;
        const uint32_t signs = ksigns_iq2xs[(a >> (7 * l)) & 127u];
        const uint32_t g1 = iq3xxs_grid[b[2 + 8 * ib32 + 2 * l]];
        const uint32_t g2 = iq3xxs_grid[b[2 + 8 * ib32 + 2 * l + 1]];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = signed_(db * grid_byte(g1, j), signs, j);
            v[j + 4] = signed_(db * grid_byte(g2, j), signs, j + 4);
        }
    }
};

struct Iq3s {
    static constexpr int BYTES = 110;
    __device__ static void decode(const uint8_t* b, int lane, float* v) {
        const int ib32 = lane >> 2, l = lane & 3;
        const uint32_t s = (b[106 + ib32 / 2] >> (4 * (ib32 & 1))) & 0x0Fu;
        const float db = half_at(b) * float(1 + 2 * s);
        const uint32_t h = b[66 + ib32];
        const uint8_t* q = b + 2 + 8 * ib32 + 2 * l;
        const uint32_t g1 = iq3s_grid[q[0] | ((h << (8 - 2 * l)) & 256u)];
        const uint32_t g2 = iq3s_grid[q[1] | ((h << (7 - 2 * l)) & 256u)];
        const uint32_t bits = b[74 + 4 * ib32 + l];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = signed_(db * grid_byte(g1, j), bits, j);
            v[j + 4] = signed_(db * grid_byte(g2, j), bits, j + 4);
        }
    }
};

struct Iq4xs {
    static constexpr int BYTES = 136;
    __device__ static void decode(const uint8_t* b, int lane, float* v) {
        const int ib = lane >> 2, l = lane & 3;
        const uint32_t scales_h = uint32_t(b[2]) | (uint32_t(b[3]) << 8);
        const int ls = int((b[4 + ib / 2] >> (4 * (ib & 1))) & 0x0Fu) | int(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = half_at(b) * float(ls - 32);
        // Elements 0..15 of the 32 are the low nibbles of qs[0..15], 16..31 the high.
        const uint8_t* qs = b + 8 + 16 * ib + 8 * (l & 1);
        const int shift = (l >> 1) * 4;
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = dl * float(kvalues_iq4nl[(qs[j] >> shift) & 0x0F]);
    }
};

template <class Q>
__device__ __forceinline__ void expert_gemv(const float* __restrict__ x, const uint8_t* __restrict__ w,
                                            const float* __restrict__ ids, float* __restrict__ y, int N, int K,
                                            int TOP_K, int IDS_STRIDE, int IDS_OFFSET) {
    const int slot = blockIdx.y;
    const int token = slot / TOP_K;
    const int which = slot - token * TOP_K;
    const int expert = int(__ldg(ids + token * IDS_STRIDE + IDS_OFFSET + which));
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int blocks = K / QK;
    const size_t row_bytes = size_t(blocks) * Q::BYTES;
    const float* xr = x + size_t(token) * K + 8 * lane;
#pragma unroll
    for (int r = 0; r < ROWS / 4; ++r) {
        const int n = blockIdx.x * ROWS + warp * (ROWS / 4) + r;
        const uint8_t* row = w + (size_t(expert) * N + n) * row_bytes;
        float acc = 0.f;
        for (int b = 0; b < blocks; ++b) {
            float v[8];
            Q::decode(row + size_t(b) * Q::BYTES, lane, v);
            const float4 x0 = *reinterpret_cast<const float4*>(xr + b * QK);
            const float4 x1 = *reinterpret_cast<const float4*>(xr + b * QK + 4);
            acc += v[0] * x0.x + v[1] * x0.y + v[2] * x0.z + v[3] * x0.w + v[4] * x1.x + v[5] * x1.y +
                   v[6] * x1.z + v[7] * x1.w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        if (lane == 0) y[size_t(slot) * N + n] = acc;
    }
}
}  // namespace iq

// One entry point per format, the build's `<file stem>_native`.
#define IQ_EXPERT_GEMV(NAME, FORMAT)                                                                         \
    extern "C" __global__ void __launch_bounds__(iq::THREADS)                                                \
        NAME(const float* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ ids,       \
             float* __restrict__ y, int N, int K, int TOP_K, int IDS_STRIDE, int IDS_OFFSET,                 \
             void* global_scratch, void* profile_scratch) {                                                   \
        (void)global_scratch;                                                                                \
        (void)profile_scratch;                                                                               \
        iq::expert_gemv<FORMAT>(x, w, ids, y, N, K, TOP_K, IDS_STRIDE, IDS_OFFSET);                          \
    }
