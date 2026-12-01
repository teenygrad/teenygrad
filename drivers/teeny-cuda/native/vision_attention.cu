// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The vision tower's attention (teeny-llm, models/inkling2/vision.rs): bidirectional
// over one image's T rows (its class token and patches), on a grid of
// x = ceil(T / 32) query tiles, y = heads.
//
//   out[t, h] = sum_j softmax_j(q[t, h] . k[j, h] * scale) v[j, h]
//
// q, k and v are column blocks 0, D and 2D of the fused [T, 3D] qkv buffer (ld = 3D),
// the rotary embedding already applied; the output is [T, D]. HD must be 64.
//
// A block takes 32 queries of one head, warp w queries 8w .. 8w + 7, and walks the
// keys 32 at a time through shared memory: lane j scores key j against the warp's
// eight queries, the softmax runs online across the warp, and each lane then adds two
// of the head's 64 dimensions for every query, taking each key's weight from the lane
// that scored it.

#include <cstdint>

namespace {
constexpr int THREADS = 128;
constexpr int HD = 64;
constexpr int QT = 32;   // queries a block
constexpr int QW = 8;    // queries a warp
constexpr int KT = 32;   // keys a trip
constexpr float NEG = -1.0e30f;
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) vision_attention_native(
    const float* __restrict__ qkv, float* __restrict__ out, int T, int D, int ld, float scale, void* global_scratch,
    void* profile_scratch) {
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ __align__(16) float s_q[QT][HD];
    __shared__ __align__(16) float s_k[KT][HD + 4];
    __shared__ __align__(16) float s_v[KT][HD];

    const int q0 = blockIdx.x * QT;
    const int head = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int hc = head * HD;

    for (int e = threadIdx.x; e < QT * HD; e += THREADS) {
        const int r = e / HD, d = e % HD;
        s_q[r][d] = q0 + r < T ? qkv[size_t(q0 + r) * ld + hc + d] * scale : 0.f;
    }
    float m[QW], l[QW], acc[QW][2];
#pragma unroll
    for (int i = 0; i < QW; ++i) {
        m[i] = NEG;
        l[i] = 0.f;
        acc[i][0] = acc[i][1] = 0.f;
    }

    for (int j0 = 0; j0 < T; j0 += KT) {
        __syncthreads();
        for (int e = threadIdx.x; e < KT * HD; e += THREADS) {
            const int r = e / HD, d = e % HD;
            const bool ok = j0 + r < T;
            s_k[r][d] = ok ? qkv[size_t(j0 + r) * ld + D + hc + d] : 0.f;
            s_v[r][d] = ok ? qkv[size_t(j0 + r) * ld + 2 * D + hc + d] : 0.f;
        }
        __syncthreads();

        const bool real = j0 + lane < T;
        float sc[QW];
#pragma unroll
        for (int i = 0; i < QW; ++i) sc[i] = 0.f;
#pragma unroll 4
        for (int d = 0; d < HD; d += 4) {
            const float4 kd = *reinterpret_cast<const float4*>(&s_k[lane][d]);
#pragma unroll
            for (int i = 0; i < QW; ++i) {
                const float4 qd = *reinterpret_cast<const float4*>(&s_q[warp * QW + i][d]);
                sc[i] = fmaf(qd.x, kd.x, fmaf(qd.y, kd.y, fmaf(qd.z, kd.z, fmaf(qd.w, kd.w, sc[i]))));
            }
        }
        float p[QW], alpha[QW];
#pragma unroll
        for (int i = 0; i < QW; ++i) {
            const float s = real ? sc[i] : NEG;
            float mx = s;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mn = fmaxf(m[i], mx);
            p[i] = real ? __expf(s - mn) : 0.f;
            float sum = p[i];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            alpha[i] = __expf(m[i] - mn);
            l[i] = l[i] * alpha[i] + sum;
            m[i] = mn;
            acc[i][0] *= alpha[i];
            acc[i][1] *= alpha[i];
        }
#pragma unroll 4
        for (int jj = 0; jj < KT; ++jj) {
            const float2 v = *reinterpret_cast<const float2*>(&s_v[jj][lane * 2]);
#pragma unroll
            for (int i = 0; i < QW; ++i) {
                const float pj = __shfl_sync(0xffffffffu, p[i], jj);
                acc[i][0] = fmaf(pj, v.x, acc[i][0]);
                acc[i][1] = fmaf(pj, v.y, acc[i][1]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < QW; ++i) {
        const int t = q0 + warp * QW + i;
        if (t < T) {
            const float inv = 1.f / l[i];
            *reinterpret_cast<float2*>(out + size_t(t) * D + hc + lane * 2) =
                make_float2(acc[i][0] * inv, acc[i][1] * inv);
        }
    }
}
