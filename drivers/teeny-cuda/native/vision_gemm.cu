// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The vision tower's linear layer (teeny-llm, models/inkling2/vision.rs), on bf16
// tensor cores, on a grid of x = N / 64 output tiles, y = ceil(M / 64) row tiles:
//
//   t = x[M, K] . w[N, K]^T + bias[N]      (bias optional)
//   t = gelu(t)                            (GELU = 1: the exact, erf form; 2: tanh's)
//   y = r + lambda[N] * t                  (r optional: a residual; lambda optional, 1)
//
// x and y are f32 with row strides ldx and ldy (so a layer can read a column block of
// a wider buffer, or skip a row); w is bf16 as the checkpoint stores it, exact. Each
// f32 activation is split into two bf16 halves, hi = bf16(x) and lo = bf16(x - hi),
// 16 of its 24 bits, and each product is taken for both into an f32 sum: the f32
// layer to about 2^-17 a product. r may alias y.

#include <cstdint>
#include <cuda_bf16.h>

namespace {
constexpr int THREADS = 128;
constexpr int MT = 64;
constexpr int NT = 64;
constexpr int KC = 32;
constexpr int KP = KC + 8;

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ld32(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.f + erff(x * 0.70710678118654752f));
}

// GELU's tanh approximation, as ggml computes GELU.
__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.f + tanhf(0.7978845608028654f * x * (1.f + 0.044715f * x * x)));
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) vision_gemm_native(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
    const float* r, const float* __restrict__ lambda, float* y, int M, int N, int K, int ldx, int ldr, int ldy,
    int GELU, void* global_scratch, void* profile_scratch) {
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ __align__(16) __nv_bfloat16 s_hi[MT][KP];
    __shared__ __align__(16) __nv_bfloat16 s_lo[MT][KP];
    __shared__ __align__(16) __nv_bfloat16 s_w[NT][KP];

    const int n0 = blockIdx.x * NT;
    const int m0 = blockIdx.y * MT;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t4 = lane & 3;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const int rows = min(MT, M - m0);

    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[a][b][i] = 0.f;

    // A trip's loads in registers, each thread's share: four activation float4s
    // (64 rows of 32) and two weight uint4s (64 rows of 32 bf16), prefetched for the
    // next trip while this one's products run.
    float4 xa[4];
    uint4 wb[2];
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = tid + i * THREADS;
            const int m = e / (KC / 4), q = (e % (KC / 4)) * 4;
            xa[i] = m < rows ? __ldg(reinterpret_cast<const float4*>(x + size_t(m0 + m) * ldx + k0 + q))
                             : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = tid + i * THREADS;
            const int n = e / (KC / 8), q = (e % (KC / 8)) * 8;
            wb[i] = __ldg(reinterpret_cast<const uint4*>(w + size_t(n0 + n) * K + k0 + q));
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = tid + i * THREADS;
            const int m = e / (KC / 4), q = (e % (KC / 4)) * 4;
            const float v[4] = {xa[i].x, xa[i].y, xa[i].z, xa[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __nv_bfloat16 hi = __float2bfloat16_rn(v[j]);
                s_hi[m][q + j] = hi;
                s_lo[m][q + j] = __float2bfloat16_rn(v[j] - __bfloat162float(hi));
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = tid + i * THREADS;
            const int n = e / (KC / 8), q = (e % (KC / 8)) * 8;
            *reinterpret_cast<uint4*>(&s_w[n][q]) = wb[i];
        }
    };

    load(0);
    for (int k0 = 0; k0 < K; k0 += KC) {
        store();
        __syncthreads();
        if (k0 + KC < K) load(k0 + KC);
#pragma unroll
        for (int kk = 0; kk < KC; kk += 16) {
            uint32_t b[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = wn + nt * 8 + g;
                b[nt][0] = ld32(&s_w[col][kk + t4 * 2]);
                b[nt][1] = ld32(&s_w[col][kk + t4 * 2 + 8]);
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int rr = wm + mt * 16 + g;
                const uint32_t ah[4] = {ld32(&s_hi[rr][kk + t4 * 2]), ld32(&s_hi[rr + 8][kk + t4 * 2]),
                                        ld32(&s_hi[rr][kk + t4 * 2 + 8]), ld32(&s_hi[rr + 8][kk + t4 * 2 + 8])};
                const uint32_t al[4] = {ld32(&s_lo[rr][kk + t4 * 2]), ld32(&s_lo[rr + 8][kk + t4 * 2]),
                                        ld32(&s_lo[rr][kk + t4 * 2 + 8]), ld32(&s_lo[rr + 8][kk + t4 * 2 + 8])};
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    mma_bf16(acc[mt][nt], al, b[nt][0], b[nt][1]);
                    mma_bf16(acc[mt][nt], ah, b[nt][0], b[nt][1]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int n = n0 + wn + nt * 8 + t4 * 2;
        const float b0 = bias ? __ldg(bias + n) : 0.f, b1 = bias ? __ldg(bias + n + 1) : 0.f;
        const float l0 = lambda ? __ldg(lambda + n) : 1.f, l1 = lambda ? __ldg(lambda + n + 1) : 1.f;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rr = wm + mt * 16 + g + h * 8;
                if (rr >= rows) continue;
                float v0 = acc[mt][nt][2 * h] + b0, v1 = acc[mt][nt][2 * h + 1] + b1;
                if (GELU == 1) {
                    v0 = gelu(v0);
                    v1 = gelu(v1);
                } else if (GELU == 2) {
                    v0 = gelu_tanh(v0);
                    v1 = gelu_tanh(v1);
                }
                if (r) {
                    const float2 rv = *reinterpret_cast<const float2*>(r + size_t(m0 + rr) * ldr + n);
                    v0 = rv.x + l0 * v0;
                    v1 = rv.y + l1 * v1;
                }
                *reinterpret_cast<float2*>(y + size_t(m0 + rr) * ldy + n) = make_float2(v0, v1);
            }
        }
    }
}
