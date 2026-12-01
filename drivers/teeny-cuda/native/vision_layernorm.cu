// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The vision tower's LayerNorm (teeny-llm, models/inkling2/vision.rs): a block a row,
//
//   y = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias
//
// with the variance taken about the mean, as torch's LayerNorm does. D, the row
// width, is at most THREADS * 8 and a multiple of 4.

#include <cstdint>

namespace {
constexpr int THREADS = 128;
constexpr int PER = 8;  // values a thread holds: D <= 1024

__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < THREADS / 32; ++i) s += red[i];
    return s;
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) vision_layernorm_native(
    const float* __restrict__ x, const float* __restrict__ weight, const float* __restrict__ bias, float* __restrict__ y,
    int D, float eps, void* global_scratch, void* profile_scratch) {
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ float red[THREADS / 32];
    const float* xr = x + size_t(blockIdx.x) * D;
    float v[PER];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int d = threadIdx.x + i * THREADS;
        v[i] = d < D ? xr[d] : 0.f;
        s += v[i];
    }
    const float mean = block_sum(s, red) / float(D);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int d = threadIdx.x + i * THREADS;
        const float c = d < D ? v[i] - mean : 0.f;
        q += c * c;
    }
    const float rstd = rsqrtf(block_sum(q, red) / float(D) + eps);
    float* yr = y + size_t(blockIdx.x) * D;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int d = threadIdx.x + i * THREADS;
        if (d < D) yr[d] = (v[i] - mean) * rstd * __ldg(weight + d) + __ldg(bias + d);
    }
}
