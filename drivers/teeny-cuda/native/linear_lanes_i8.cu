// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// teeny-llm's int8 linear (kernels/linear.rs, linear_lanes_i8_tiled_forward) for a
// GPU: the same arguments, grid and result to f32 rounding order.
//
// Weights: [N / 32][K][32] bytes, each q + 128, then N f32 scales at word N * K / 4
// (w and s are the same buffer). Output y[m, n] = scale[n] * sum_k (q[n, k]) x[m, k].
// Grid: x = N / 32 lane blocks, y = rows M, z = KS programs sharing a lane block's K,
// which add into the zeroed output when KS > 1.
//
// A lane block's 32 bytes at one k are two 16-byte loads: two threads take a k, and
// the block's 128 threads 64 k at a time, so each warp reads 512 contiguous bytes a
// load and many are in flight. The 64 k-lanes' sums meet in a fixed order.

#include <cstdint>

namespace {
constexpr int LANES = 32;
constexpr int THREADS = 128;
constexpr int KLANES = THREADS / 2;

__device__ __forceinline__ void fma4(float* a, uint32_t q, float xv) {
    a[0] = fmaf(float(int(q & 0xFFu) - 128), xv, a[0]);
    a[1] = fmaf(float(int((q >> 8) & 0xFFu) - 128), xv, a[1]);
    a[2] = fmaf(float(int((q >> 16) & 0xFFu) - 128), xv, a[2]);
    a[3] = fmaf(float(int(q >> 24) - 128), xv, a[3]);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) linear_lanes_i8_native(
    const float* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ s,
    float* __restrict__ y, int M, int N, int K, int KS, void* global_scratch, void* profile_scratch) {
    (void)M;
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ float red[KLANES][LANES + 1];
    const int nb = blockIdx.x;
    const int m = blockIdx.y;
    const int z = blockIdx.z;
    const int tid = threadIdx.x;
    const int g = tid & 1;    // lanes 16g .. 16g + 15
    const int kl = tid >> 1;  // k = kl, kl + 64, ...
    const int per = (K + KS - 1) / KS;
    const int k0 = z * per;
    const int k1 = min(K, k0 + per);

    // A k row of the lane block is two 16-byte halves, one a thread.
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
    if (tid < LANES) {
        float sum = 0.f;
        for (int l = 0; l < KLANES; ++l) sum += red[l][tid];
        const int n = nb * LANES + tid;
        const float out = sum * __ldg(s + size_t(N) * size_t(K) / 4 + n);
        float* dst = y + size_t(m) * N + n;
        if (KS == 1) {
            *dst = out;
        } else {
            atomicAdd(dst, out);
        }
    }
}
