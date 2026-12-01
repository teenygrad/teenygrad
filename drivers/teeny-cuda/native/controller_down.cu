// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// teeny-llm's controller down projection (models/inkling2/kernels/controller.rs,
// controller_down_forward) for a decode step's few tokens: the same arguments and
// result, on a grid of x = RANK rows, y = T tokens.
//
//   g[t, r] = (w_h[r] . h[t]) / rms(h[t]) + (w_m[r] . m[t]) / rms(m[t])
//
// with rms(x) = sqrt(mean(x^2) + 1e-6) and word j of row r holding w_h[r, j] in its
// low half and w_m[r, j] in its high half, both bf16. The Triton kernel takes four
// rows a program, sixteen programs a token for a 64-rank controller; here a block
// takes one row, its threads striding the hidden width, so a token's rows spread
// over 64 blocks.

#include <cstdint>

namespace {
constexpr int THREADS = 128;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) controller_down_native(
    const float* __restrict__ h, const float* __restrict__ m, const uint32_t* __restrict__ w,
    float* __restrict__ g, int HID, int RANK, void* global_scratch, void* profile_scratch) {
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ float s_part[4][WARPS];
    const int r = blockIdx.x, t = blockIdx.y;
    const float* ht = h + size_t(t) * HID;
    const float* mt = m + size_t(t) * HID;
    const uint32_t* wr = w + size_t(r) * HID;
    float dh = 0.f, dm = 0.f, sh = 0.f, sm = 0.f;
    // Four words a load: one at a time, a 2304-wide row was eighteen trips a thread,
    // each waiting out its latency, with 64 blocks too few to hide it.
    auto add = [&](float hv, float mv, uint32_t p) {
        sh += hv * hv;
        sm += mv * mv;
        dh += hv * __uint_as_float(p << 16);
        dm += mv * __uint_as_float(p & 0xFFFF0000u);
    };
    if (HID % 4 == 0) {
#pragma unroll 2
        for (int j = threadIdx.x * 4; j < HID; j += THREADS * 4) {
            const float4 hv = __ldg(reinterpret_cast<const float4*>(ht + j));
            const float4 mv = __ldg(reinterpret_cast<const float4*>(mt + j));
            const uint4 p = __ldg(reinterpret_cast<const uint4*>(wr + j));
            add(hv.x, mv.x, p.x);
            add(hv.y, mv.y, p.y);
            add(hv.z, mv.z, p.z);
            add(hv.w, mv.w, p.w);
        }
    } else {
        for (int j = threadIdx.x; j < HID; j += THREADS) add(__ldg(ht + j), __ldg(mt + j), __ldg(wr + j));
    }
    dh = warp_sum(dh);
    dm = warp_sum(dm);
    sh = warp_sum(sh);
    sm = warp_sum(sm);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
        s_part[0][warp] = dh;
        s_part[1][warp] = dm;
        s_part[2][warp] = sh;
        s_part[3][warp] = sm;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < 4; ++k)
            for (int i = 0; i < WARPS; ++i) v[k] += s_part[k][i];
        const float n = float(HID);
        g[size_t(t) * RANK + r] = v[0] * rsqrtf(v[2] / n + 1e-6f) + v[1] * rsqrtf(v[3] / n + 1e-6f);
    }
}
