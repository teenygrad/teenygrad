// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The index of the largest of n logits (teeny-llm, models/inkling2/engine.rs), the
// first if several tie, as the host's `argmax` picks: a greedy decode needs only
// that, and copying the whole row back cost more than computing it, on a GPU behind
// a narrow PCIe link. out[0] is the index (an int) and out[1] its value, so the picks
// of a vocabulary split across two GPUs can be compared.
//
// Each block finds its share's best, leaves it in `g_best`, and the last block to
// finish (counted in `g_count`) reduces them, writes `out[0]`, and clears the count
// for the next launch. Launches on one stream run in order, so the buffers are never
// shared between two at once.

#include <cstdint>

namespace {
constexpr int THREADS = 128;
constexpr int MAX_BLOCKS = 256;

__device__ float g_val[MAX_BLOCKS];
__device__ int g_idx[MAX_BLOCKS];
__device__ unsigned int g_count;

// Whether (v, i) beats (bv, bi): larger, or equal and earlier. NaN never wins.
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

// The block's best of each thread's (v, i), in thread 0's.
__device__ void block_best(float& v, int& i) {
    __shared__ float s_v[THREADS / 32];
    __shared__ int s_i[THREADS / 32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (better(ov, oi, v, i)) {
            v = ov;
            i = oi;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
        s_v[warp] = v;
        s_i[warp] = i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < THREADS / 32; ++w)
            if (better(s_v[w], s_i[w], v, i)) {
                v = s_v[w];
                i = s_i[w];
            }
    }
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) logits_argmax_native(
    const float* __restrict__ x, int n, int* __restrict__ out, void* global_scratch, void* profile_scratch) {
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ bool s_last;
    float v = -INFINITY;
    int i = 0x7fffffff;
    for (int j = blockIdx.x * THREADS + threadIdx.x; j < n; j += gridDim.x * THREADS) {
        const float y = x[j];
        if (better(y, j, v, i)) {
            v = y;
            i = j;
        }
    }
    block_best(v, i);
    if (threadIdx.x == 0) {
        g_val[blockIdx.x] = v;
        g_idx[blockIdx.x] = i;
        __threadfence();
        s_last = atomicAdd(&g_count, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    v = -INFINITY;
    i = 0x7fffffff;
    for (int b = threadIdx.x; b < gridDim.x; b += THREADS) {
        const float bv = __ldcg(&g_val[b]);
        const int bi = __ldcg(&g_idx[b]);
        if (better(bv, bi, v, i)) {
            v = bv;
            i = bi;
        }
    }
    block_best(v, i);
    if (threadIdx.x == 0) {
        // All NaN or empty: index 0, as the host's argmax.
        out[0] = i == 0x7fffffff ? 0 : i;
        reinterpret_cast<float*>(out)[1] = v;
        g_count = 0;
    }
}
