// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Qwen4's vision tower (teeny-llm, models/qwen4/vision.rs), a Qwen3-VL encoder: the
// kernels vision_gemm.cu does not cover. Its rows are the image's patches, four at a
// time a 2 x 2 block of the merged grid (llama.cpp's order), heads of HD = 72.

#include <cstdint>

namespace {
constexpr int HD = 72;
constexpr int HALF = HD / 2;
constexpr int LN_THREADS = 256;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < LN_THREADS / 32; ++i) s += red[i];
    return s;
}
}  // namespace

// y = (x - mean) / sqrt(var + eps) * w + b over rows of D, a block a row; y may be x.
extern "C" __global__ void __launch_bounds__(LN_THREADS) qwen4v_layernorm(
    const float* x, const float* __restrict__ w, const float* __restrict__ b, float* y, int D, float eps) {
    __shared__ float red[LN_THREADS / 32];
    const float* xr = x + size_t(blockIdx.x) * D;
    float* yr = y + size_t(blockIdx.x) * D;
    float s = 0.f;
    for (int d = threadIdx.x; d < D; d += LN_THREADS) s += xr[d];
    const float mean = block_sum(s, red) / float(D);
    float v = 0.f;
    for (int d = threadIdx.x; d < D; d += LN_THREADS) {
        const float c = xr[d] - mean;
        v += c * c;
    }
    const float r = rsqrtf(block_sum(v, red) / float(D) + eps);
    for (int d = threadIdx.x; d < D; d += LN_THREADS) yr[d] = (xr[d] - mean) * r * w[d] + b[d];
}

// The vision rotary embedding (ggml's GGML_ROPE_TYPE_VISION, sections 18 and 18), in
// place on the queries and keys of qkv [T][3 heads HD]: pair (i, i + 36) of a head
// turns by its patch's row (i < 18) or column, at frequency base^(-2 (i % 18) / 36).
// pos [T][2] holds (row, column). Grid (T, heads), HALF threads.
extern "C" __global__ void __launch_bounds__(HALF) qwen4v_rope(float* qkv, const int* __restrict__ pos, float base) {
    const int t = blockIdx.x, h = blockIdx.y, heads = gridDim.y, i = threadIdx.x;
    const int p = i < HALF / 2 ? pos[2 * t] : pos[2 * t + 1];
    const float theta = float(p) * powf(powf(base, -2.f / float(HALF)), float(i % (HALF / 2)));
    float sn, cs;
    sincosf(theta, &sn, &cs);
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        float* x = qkv + size_t(t) * 3 * heads * HD + part * heads * HD + h * HD;
        const float x0 = x[i], x1 = x[i + HALF];
        x[i] = x0 * cs - x1 * sn;
        x[i + HALF] = x0 * sn + x1 * cs;
    }
}

// Bidirectional attention over the image's T rows, one head a grid column:
//   out[t, h] = sum_j softmax_j(q[t, h] . k[j, h] * scale) v[j, h]
// with q, k and v column blocks of qkv [T][3 heads HD]; out [T][heads HD]. A block
// takes 32 queries, eight a warp, and walks the keys 32 at a time through shared
// memory: lane j scores key j against the warp's queries, the softmax runs online,
// and each lane then adds its dimensions (lane, lane + 32, lane + 64 below HD) of
// every key's value, taking the key's weight from the lane that scored it.
// Grid (ceil(T / 32), heads), 128 threads.
extern "C" __global__ void __launch_bounds__(128) qwen4v_attn(
    const float* __restrict__ qkv, float* __restrict__ out, int T, float scale) {
    constexpr int QB = 32, KB = 32, QW = 8;
    __shared__ float sq[QB][HD];
    __shared__ float sk[KB][HD + 1];
    __shared__ float sv[KB][HD];
    const int h = blockIdx.y, heads = gridDim.y;
    const int ld = 3 * heads * HD;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int q0 = blockIdx.x * QB;
    for (int e = threadIdx.x; e < QB * HD; e += blockDim.x) {
        const int r = e / HD, d = e % HD;
        sq[r][d] = q0 + r < T ? qkv[size_t(q0 + r) * ld + h * HD + d] * scale : 0.f;
    }
    float m[QW], l[QW], acc[QW][3];
#pragma unroll
    for (int i = 0; i < QW; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.f;
        acc[i][0] = acc[i][1] = acc[i][2] = 0.f;
    }
    for (int k0 = 0; k0 < T; k0 += KB) {
        __syncthreads();
        for (int e = threadIdx.x; e < KB * HD; e += blockDim.x) {
            const int r = e / HD, d = e % HD;
            const bool in = k0 + r < T;
            const float* row = qkv + size_t(k0 + r) * ld + h * HD + d;
            sk[r][d] = in ? row[heads * HD] : 0.f;
            sv[r][d] = in ? row[2 * heads * HD] : 0.f;
        }
        __syncthreads();
        const bool key = k0 + lane < T;
#pragma unroll
        for (int i = 0; i < QW; ++i) {
            const float* q = sq[warp * QW + i];
            float s = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD; ++d) s += q[d] * sk[lane][d];
            s = key ? s : -INFINITY;
            const float mn = fmaxf(m[i], warp_max(s));
            const float p = key ? __expf(s - mn) : 0.f;
            const float c = __expf(m[i] - mn);
            l[i] = l[i] * c + warp_sum(p);
            m[i] = mn;
            float a0 = acc[i][0] * c, a1 = acc[i][1] * c, a2 = acc[i][2] * c;
            for (int j = 0; j < KB; ++j) {
                const float pj = __shfl_sync(0xffffffffu, p, j);
                a0 += pj * sv[j][lane];
                a1 += pj * sv[j][lane + 32];
                if (lane + 64 < HD) a2 += pj * sv[j][lane + 64];
            }
            acc[i][0] = a0;
            acc[i][1] = a1;
            acc[i][2] = a2;
        }
    }
#pragma unroll
    for (int i = 0; i < QW; ++i) {
        const int t = q0 + warp * QW + i;
        if (t >= T) continue;
        float* o = out + size_t(t) * heads * HD + h * HD;
        const float inv = 1.f / l[i];
        o[lane] = acc[i][0] * inv;
        o[lane + 32] = acc[i][1] * inv;
        if (lane + 64 < HD) o[lane + 64] = acc[i][2] * inv;
    }
}
