// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Qwen4's vision tower (teeny-llm, models/qwen4/vision.rs), a Qwen3-VL encoder: the
// kernels vision_gemm.cu does not cover. Its rows are the image's patches, four at a
// time a 2 x 2 block of the merged grid (llama.cpp's order), heads of HD = 72.

#include <cstdint>
#include <cuda_fp16.h>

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

namespace {
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
}  // namespace

// qwen4v_attn on tensor cores, flash-attention style, as llama.cpp's vision tower
// computes it: q, k and v rounded to f16, the scores and sums in f32. The head's 72
// dimensions are padded to 80 (five k-steps of 16). A block takes 64 queries, 16 a
// warp, and walks the keys 64 at a time: S = Q K^T into registers, the softmax runs
// online over each row (a thread holds two rows, shared by the four threads of a quad),
// and P V adds into the output tile, P reused from S's accumulators as the A operand.
// Grid (ceil(T / 64), heads), 128 threads.
extern "C" __global__ void __launch_bounds__(128) qwen4v_attn_tc(
    const float* __restrict__ qkv, float* __restrict__ out, int T, float scale) {
    constexpr int QB = 64, KB = 64, DP = 80, KS = DP / 16, NT = KB / 8, DT = DP / 8;
    constexpr int QLD = DP + 8, VLD = KB + 8;
    __shared__ __align__(16) __half sq[QB][QLD];
    __shared__ __align__(16) __half sk[KB][QLD];
    __shared__ __align__(16) __half svt[DP][VLD];
    const int h = blockIdx.y, heads = gridDim.y, ld = 3 * heads * HD;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int q0 = blockIdx.x * QB;
    // exp2 below: the scores go in base 2.
    const float qs = scale * 1.4426950408889634f;
    for (int e = threadIdx.x; e < QB * DP; e += blockDim.x) {
        const int r = e / DP, d = e % DP;
        const float v = q0 + r < T && d < HD ? qkv[size_t(q0 + r) * ld + h * HD + d] * qs : 0.f;
        sq[r][d] = __float2half_rn(v);
    }
    __syncthreads();
    uint32_t qa[KS][4];
    const int r0 = warp * 16;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        const int c = ks * 16 + t4 * 2;
        qa[ks][0] = *reinterpret_cast<const uint32_t*>(&sq[r0 + g][c]);
        qa[ks][1] = *reinterpret_cast<const uint32_t*>(&sq[r0 + g + 8][c]);
        qa[ks][2] = *reinterpret_cast<const uint32_t*>(&sq[r0 + g][c + 8]);
        qa[ks][3] = *reinterpret_cast<const uint32_t*>(&sq[r0 + g + 8][c + 8]);
    }
    float o[DT][4];
#pragma unroll
    for (int i = 0; i < DT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    for (int k0 = 0; k0 < T; k0 += KB) {
        __syncthreads();
        for (int e = threadIdx.x; e < KB * DP; e += blockDim.x) {
            const int r = e / DP, d = e % DP;
            const bool in = k0 + r < T && d < HD;
            const float* row = qkv + size_t(k0 + r) * ld + h * HD + d;
            sk[r][d] = __float2half_rn(in ? row[heads * HD] : 0.f);
            svt[d][r] = __float2half_rn(in ? row[2 * heads * HD] : 0.f);
        }
        __syncthreads();
        float s[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                const int c = ks * 16 + t4 * 2;
                mma_f16(s[j], qa[ks], *reinterpret_cast<const uint32_t*>(&sk[j * 8 + g][c]),
                        *reinterpret_cast<const uint32_t*>(&sk[j * 8 + g][c + 8]));
            }
        }
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int key = k0 + j * 8 + t4 * 2;
            if (key >= T) s[j][0] = s[j][2] = -INFINITY;
            if (key + 1 >= T) s[j][1] = s[j][3] = -INFINITY;
            mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
            mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
#pragma unroll
        for (int o2 = 1; o2 < 4; o2 <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
        }
        const float c0 = exp2f(m0 - mx0), c1 = exp2f(m1 - mx1);
        m0 = mx0;
        m1 = mx1;
        l0 *= c0;
        l1 *= c1;
#pragma unroll
        for (int i = 0; i < DT; ++i) {
            o[i][0] *= c0;
            o[i][1] *= c0;
            o[i][2] *= c1;
            o[i][3] *= c1;
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            s[j][0] = exp2f(s[j][0] - m0);
            s[j][1] = exp2f(s[j][1] - m0);
            s[j][2] = exp2f(s[j][2] - m1);
            s[j][3] = exp2f(s[j][3] - m1);
            l0 += s[j][0] + s[j][1];
            l1 += s[j][2] + s[j][3];
        }
#pragma unroll
        for (int kk = 0; kk < KB / 16; ++kk) {
            const uint32_t pa[4] = {pack_h2(s[2 * kk][0], s[2 * kk][1]), pack_h2(s[2 * kk][2], s[2 * kk][3]),
                                    pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                    pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
            const int c = kk * 16 + t4 * 2;
#pragma unroll
            for (int dn = 0; dn < DT; ++dn)
                mma_f16(o[dn], pa, *reinterpret_cast<const uint32_t*>(&svt[dn * 8 + g][c]),
                        *reinterpret_cast<const uint32_t*>(&svt[dn * 8 + g][c + 8]));
        }
    }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
    }
    const float i0 = 1.f / l0, i1 = 1.f / l1;
    const int ra = q0 + r0 + g, rb = ra + 8;
#pragma unroll
    for (int dn = 0; dn < DT; ++dn) {
        const int d = dn * 8 + t4 * 2;
        if (d >= HD) continue;
        if (ra < T) {
            float* p = out + size_t(ra) * heads * HD + h * HD + d;
            p[0] = o[dn][0] * i0;
            p[1] = o[dn][1] * i0;
        }
        if (rb < T) {
            float* p = out + size_t(rb) * heads * HD + h * HD + d;
            p[0] = o[dn][2] * i1;
            p[1] = o[dn][3] * i1;
        }
    }
}
