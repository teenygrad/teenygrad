// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Up to five int8 linears over the same K in one launch (kernels/linear_group.rs,
// LinearI8GroupOp): linear_lanes_i8.cu's kernel, with the grid's lane blocks dealt out
// to the projections in order. Decode ran an attention layer's query, key, value,
// output-gate and relative-bias projections as five launches of a few microseconds'
// fixed cost each; here they are one. An unused projection has N = 0.
//
// Each projection keeps its own split of K (KS0..KS4, what linear_lanes_i8 alone would
// use) and the same loop and reduction, so every output is bit-for-bit what the single
// kernel computes. Programs with z past their projection's split return at once.
//
// Output: planar, projection p's [M][Np] rows starting at word M * (N0 + .. + Np-1).
// Grid: x = (N0 + .. + N4) / 32 lane blocks, y = rows M, z = max(KS0, .., KS4).

#include <cstdint>

namespace {
constexpr int LANES = 32;
constexpr int THREADS = 128;
constexpr int KLANES = THREADS / 2;
constexpr int KS_MAX = 8;
// Lane blocks times rows a launch may have, as linear_lanes_i8's 4096 programs allow.
constexpr int MAX_PAIRS = 4096;

__device__ float g_part[MAX_PAIRS * KS_MAX * LANES];
__device__ unsigned int g_count[MAX_PAIRS];

__device__ __forceinline__ void fma4(float* a, uint32_t q, float xv) {
    a[0] = fmaf(float(int(q & 0xFFu) - 128), xv, a[0]);
    a[1] = fmaf(float(int((q >> 8) & 0xFFu) - 128), xv, a[1]);
    a[2] = fmaf(float(int((q >> 16) & 0xFFu) - 128), xv, a[2]);
    a[3] = fmaf(float(int(q >> 24) - 128), xv, a[3]);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) linear_lanes_i8_group_native(
    const float* __restrict__ x0, const float* __restrict__ x1, const float* __restrict__ x2,
    const float* __restrict__ x3, const float* __restrict__ x4, const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w3,
    const uint8_t* __restrict__ w4, float* __restrict__ y, int M, int K, int N0, int N1, int N2,
    int N3, int N4, int KS0, int KS1, int KS2, int KS3, int KS4,
    void* global_scratch, void* profile_scratch) {
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ float red[KLANES][LANES + 1];
    const int gb = blockIdx.x;
    const int m = blockIdx.y;
    const int z = blockIdx.z;
    const int tid = threadIdx.x;

    // Which projection this lane block belongs to.
    const int b0 = N0 / LANES, b1 = N1 / LANES, b2 = N2 / LANES, b3 = N3 / LANES;
    const float* x;
    const uint8_t* w;
    int N, KS, nb;
    size_t base;
    if (gb < b0) {
        x = x0; w = w0; N = N0; KS = KS0; nb = gb; base = 0;
    } else if (gb < b0 + b1) {
        x = x1; w = w1; N = N1; KS = KS1; nb = gb - b0; base = size_t(M) * N0;
    } else if (gb < b0 + b1 + b2) {
        x = x2; w = w2; N = N2; KS = KS2; nb = gb - b0 - b1; base = size_t(M) * (N0 + N1);
    } else if (gb < b0 + b1 + b2 + b3) {
        x = x3; w = w3; N = N3; KS = KS3; nb = gb - b0 - b1 - b2;
        base = size_t(M) * (N0 + N1 + N2);
    } else {
        x = x4; w = w4; N = N4; KS = KS4; nb = gb - b0 - b1 - b2 - b3;
        base = size_t(M) * (N0 + N1 + N2 + N3);
    }
    if (z >= KS) return;

    const int g = tid & 1;
    const int kl = tid >> 1;
    const int per = (K + KS - 1) / KS;
    const int k0 = z * per;
    const int k1 = min(K, k0 + per);

    const uint4* wb = reinterpret_cast<const uint4*>(w + size_t(nb) * size_t(K) * LANES) + g;
    const float* xr = x + size_t(m) * K;
    float a[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) a[i] = 0.f;
#pragma unroll 2
    for (int k = k0 + kl; k < k1; k += KLANES) {
        const uint4 q = __ldg(wb + size_t(k) * 2);
        const float xv = __ldg(xr + k);
        fma4(a + 0, q.x, xv);
        fma4(a + 4, q.y, xv);
        fma4(a + 8, q.z, xv);
        fma4(a + 12, q.w, xv);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) red[kl][16 * g + i] = a[i];
    __syncthreads();
    __shared__ bool last;
    const int n = nb * LANES + tid;
    const int pair = m * gridDim.x + gb;
    float* yp = y + base;
    const float* s = reinterpret_cast<const float*>(w);
    float out = 0.f;
    if (tid < LANES) {
        float sum = 0.f;
        for (int l = 0; l < KLANES; ++l) sum += red[l][tid];
        out = sum * __ldg(s + size_t(N) * size_t(K) / 4 + n);
        if (KS == 1) {
            yp[size_t(m) * N + n] = out;
            return;
        }
        g_part[(pair * KS_MAX + z) * LANES + tid] = out;
    }
    if (KS == 1) return;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&g_count[pair], 1u) == unsigned(KS - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid < LANES) {
        float sum = 0.f;
        for (int j = 0; j < KS; ++j) sum += __ldcg(&g_part[(pair * KS_MAX + j) * LANES + tid]);
        yp[size_t(m) * N + n] = sum;
    }
    if (tid == 0) g_count[pair] = 0;
}
