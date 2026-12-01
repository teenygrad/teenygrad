// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// teeny-llm's MXFP8 expert projection for a decoded token
// (models/inkling2/kernels/expert_gemv_mxfp8.rs, expert_gemv_mxfp8_tiled_forward): the
// same arguments, grid (x = N / 32 row blocks, y = routed slots) and result to f32
// rounding order.
//
//   y[s, n] = sum_b scale[n, b] * sum_{k in block b} e4m3(w[n, k]) * x[token(s), k]
//
// The Triton kernel ran at about 40% of the 5060's bandwidth, the last four layers'
// share of a decoded token. Here thread (q, g) of a block takes rows 4q .. 4q + 3 --
// one word of the interleaved weights -- at elements 2g and 2g + 1 of every 32-element
// block, so a warp reads 256 contiguous bytes a step, and the sixteen element groups'
// sums meet in a fixed order in shared memory.
//
// Weights: row block rb of expert e is [K bytes][32 rows], at ((e * N / 32 + rb) * K + k)
// * 32 + r. Scales: [K / 32][32 rows] bytes at the same row-block offset over K / 32.

#include <cstdint>

namespace {
constexpr int THREADS = 128;
constexpr int ROWS = 32;
constexpr int GROUPS = THREADS / (ROWS / 4);  // 16 element groups of two

__device__ __forceinline__ float e4m3(uint32_t b) {
    const uint32_t rest = b & 0x7Fu;
    const float mag = rest < 8u ? float(rest) * 0.001953125f : __uint_as_float((rest + 960u) << 20);
    return (b & 0x80u) ? -mag : mag;
}

__device__ __forceinline__ float e8m0(uint32_t s) {
    return s == 0u ? 5.877471754111438e-39f : __uint_as_float(s << 23);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) expert_gemv_mxfp8_native(
    const float* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const float* __restrict__ ids, float* __restrict__ y, int N, int K, int TOP_K, int IDS_STRIDE,
    int IDS_OFFSET, const float* __restrict__ lists, void* global_scratch, void* profile_scratch) {
    (void)lists;
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ float s_red[GROUPS][ROWS + 1];
    const int rb = blockIdx.x;
    const int slot = blockIdx.y;
    const int token = slot / TOP_K;
    const int which = slot - token * TOP_K;
    const int expert = int(__ldg(ids + token * IDS_STRIDE + IDS_OFFSET + which));
    const int q = threadIdx.x % (ROWS / 4);   // rows 4q .. 4q + 3
    const int g = threadIdx.x / (ROWS / 4);   // elements 2g, 2g + 1 of each block

    const size_t row_block = size_t(expert) * (N / ROWS) + rb;
    const uint8_t* wb = w + row_block * size_t(K) * ROWS + q * 4;
    const uint8_t* sb = s + row_block * size_t(K / 32) * ROWS + q * 4;
    const float* xr = x + size_t(token) * K;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int b = 0; b < K / 32; ++b) {
        const int k = b * 32 + 2 * g;
        const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t*>(wb + size_t(k) * ROWS));
        const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t*>(wb + size_t(k + 1) * ROWS));
        const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(sb + size_t(b) * ROWS));
        const float2 xv = __ldg(reinterpret_cast<const float2*>(xr + k));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float part = e4m3((w0 >> (8 * i)) & 0xFFu) * xv.x + e4m3((w1 >> (8 * i)) & 0xFFu) * xv.y;
            acc[i] = fmaf(part, e8m0((sc >> (8 * i)) & 0xFFu), acc[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) s_red[g][q * 4 + i] = acc[i];
    __syncthreads();
    if (threadIdx.x < ROWS) {
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < GROUPS; ++j) sum += s_red[j][threadIdx.x];
        y[size_t(slot) * N + rb * ROWS + threadIdx.x] = sum;
    }
}
