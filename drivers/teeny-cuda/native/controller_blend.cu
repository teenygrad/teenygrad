// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// teeny-llm's blended controller apply (models/inkling2/kernels/controller.rs,
// controller_apply_blend_forward): the same arguments and arithmetic. A chunk of
// prompt runs on a grid of x = HID / 128 channel blocks, y = T / 16 token blocks; a
// decode step of up to eight tokens on x = HID / 16, y = T (`blend_decode`).
//
//   f = sum_j forget[c, j] g[t, j]    a = sum_j gain[c, j] g[t, j]
//   y = (1 - s) h + s ((1 - tanh f) h + tanh(a) m)
//
// The Triton kernel takes a program per token, so a chunk of 64 tokens read both
// rank-wide weight matrices 64 times: 103 us a launch, 10% of reading a prompt.
// Here a thread owns one channel and sixteen tokens, reading each weight word once
// for all of them. tanh is the Triton kernel's: 2 / (1 + exp(-2x)) - 1, with exp by
// range reduction to 2^n and a degree-6 polynomial, the argument clamped to [-87, 88].
//
// Weights: [HID][RANK / 2] words, word j of channel c holding column j in its low
// half and column j + RANK / 2 in its high half, both bf16.

#include <cstdint>

namespace {
constexpr int THREADS = 128;
constexpr int TT = 16;          // tokens a block
constexpr int MAX_RANK = 256;

__device__ __forceinline__ float tanh_like(float x) {
    float a = -2.f * x;
    a = a < -87.f ? -87.f : (a > 88.f ? 88.f : a);
    const float y = a * 1.4426950408889634f;
    const float r = (y + 12582912.f) - 12582912.f;
    const float f = y - r;
    const float p = ((((((0.00015403530393381609f * f + 0.0013333558146428443f) * f +
                         0.009618129107628477f) * f + 0.05550410866482158f) * f +
                       0.2402265069591007f) * f + 0.6931471805599453f) * f) + 1.f;
    const int n = int(r);
    const float e = p * __int_as_float((n + 127) * 8388608);
    return 2.f / (1.f + e) - 1.f;
}
// A decode step's few tokens, on a grid of x = HID / DECODE_CHANNELS, y = T: a
// warp takes one channel at a time, its lanes reading consecutive words of the
// channel's weight rows (a 64-rank row is one 128-byte line) and the warp summing
// them. A thread a channel, as for a chunk, read a row a thread and spread a
// token's work over 18 blocks; this spreads it over 144.
constexpr int DECODE_MAX_TOKENS = 8;
constexpr int DECODE_CHANNELS = 16;  // channels a block: four a warp

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ void blend_decode(const float* __restrict__ h, const float* __restrict__ m,
                             const float* __restrict__ g, const float* __restrict__ s,
                             const uint32_t* __restrict__ wf, const uint32_t* __restrict__ wg,
                             float* __restrict__ y, int HID, int RANK) {
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int half = RANK / 2;
    const float* gt = g + size_t(t) * RANK;
    for (int i = 0; i < DECODE_CHANNELS / (THREADS / 32); ++i) {
        const int c = blockIdx.x * DECODE_CHANNELS + warp * (DECODE_CHANNELS / (THREADS / 32)) + i;
        if (c >= HID) return;
        float f = 0.f, a = 0.f;
        for (int j = lane; j < half; j += 32) {
            const uint32_t pf = __ldg(wf + size_t(c) * half + j);
            const uint32_t pg = __ldg(wg + size_t(c) * half + j);
            const float g0 = __ldg(gt + j), g1 = __ldg(gt + j + half);
            f += __uint_as_float(pf << 16) * g0 + __uint_as_float(pf & 0xFFFF0000u) * g1;
            a += __uint_as_float(pg << 16) * g0 + __uint_as_float(pg & 0xFFFF0000u) * g1;
        }
        f = warp_sum(f);
        a = warp_sum(a);
        if (lane == 0) {
            const size_t at = size_t(t) * HID + c;
            const float hv = __ldg(h + at), mv = __ldg(m + at), sv = __ldg(s + at);
            const float applied = (1.f - tanh_like(f)) * hv + tanh_like(a) * mv;
            y[at] = (1.f - sv) * hv + sv * applied;
        }
    }
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) controller_blend_native(
    const float* __restrict__ h, const float* __restrict__ m, const float* __restrict__ g,
    const float* __restrict__ s, const uint32_t* __restrict__ wf, const uint32_t* __restrict__ wg,
    float* __restrict__ y, int HID, int RANK, int T, void* global_scratch, void* profile_scratch) {
    (void)global_scratch;
    (void)profile_scratch;
    if (T <= DECODE_MAX_TOKENS) {
        blend_decode(h, m, g, s, wf, wg, y, HID, RANK);
        return;
    }
    __shared__ float s_g[TT][MAX_RANK];
    const int c = blockIdx.x * THREADS + threadIdx.x;
    const int t0 = blockIdx.y * TT;
    const int tokens = min(TT, T - t0);
    for (int e = threadIdx.x; e < TT * RANK; e += THREADS) {
        const int t = e / RANK;
        s_g[t][e % RANK] = t < tokens ? __ldg(g + size_t(t0 + t) * RANK + e % RANK) : 0.f;
    }
    __syncthreads();
    if (c >= HID) return;

    const int half = RANK / 2;
    float f[TT], a[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) f[t] = a[t] = 0.f;
    for (int j = 0; j < half; ++j) {
        const uint32_t pf = __ldg(wf + size_t(c) * half + j);
        const uint32_t pg = __ldg(wg + size_t(c) * half + j);
        const float f0 = __uint_as_float(pf << 16), f1 = __uint_as_float(pf & 0xFFFF0000u);
        const float a0 = __uint_as_float(pg << 16), a1 = __uint_as_float(pg & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float g0 = s_g[t][j], g1 = s_g[t][j + half];
            f[t] = f[t] + f0 * g0 + f1 * g1;
            a[t] = a[t] + a0 * g0 + a1 * g1;
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= tokens) break;
        const size_t at = size_t(t0 + t) * HID + c;
        const float hv = __ldg(h + at), mv = __ldg(m + at), sv = __ldg(s + at);
        const float applied = (1.f - tanh_like(f[t])) * hv + tanh_like(a[t]) * mv;
        y[at] = (1.f - sv) * hv + sv * applied;
    }
}
