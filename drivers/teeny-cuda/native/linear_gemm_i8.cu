// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// teeny-llm's int8 linear (kernels/linear.rs, LinearLanesI8Op) for a chunk of prompt,
// on f16 tensor cores: the arguments of native/linear_lanes_i8.cu, on a grid of
// x = N / 64 output tiles, y = ceil(M / 64) row tiles, z = KS splits of K.
//
// The decode kernel takes a program per row, which is right for one row but reads
// every weight once per row of a prompt chunk: 64 times over. Here a block reads a
// 64-output tile of weights once for 64 rows.
//
// Arithmetic: a weight q is an int8, exact in f16. An f32 activation is split into
// two f16 halves, hi = f16(x) and lo = f16(x - hi), whose sum carries 22 of x's 24
// bits, and each product is taken twice, accumulating in f32. So the result is the
// f32 one to about 2^-22 of each product, not the rounding of bf16 or TF32
// activations, which changed greedy text. The row's scale multiplies the sum at the
// end, as in decode.
//
// With KS > 1 the splits of K leave partial sums in `g_part`, and the last of an
// output tile's KS blocks to finish -- counted in `g_count` -- adds them in order, so
// the sum is the same every run. Launches on one stream run in order and never share
// the buffers.
//
// Weights: [N / 32][K][32] bytes, each q + 128, then N f32 scales at word N * K / 4 of
// the same buffer. Output y[m, n] = scale[n] * sum_k q[n, k] x[m, k], every element
// stored once.

#include <cstdint>
#include <cuda_fp16.h>

namespace {
constexpr int THREADS = 128;
constexpr int LANES = 32;            // the weights' lane blocks
constexpr int MT = 64;               // rows a block takes
constexpr int NT = 64;               // outputs a block takes: two lane blocks
constexpr int KC = 64;               // elements staged a trip
constexpr int KP = KC + 8;           // shared row pitch in halves, against bank conflicts
// A thread's share of a trip's loads is fixed by these sizes (see `load` below).
static_assert(MT * (KC / 4) == 8 * THREADS, "eight activation float4s a thread");
static_assert((NT / LANES) * (KC / 2) * (LANES / 4) == 4 * THREADS, "four weight words a thread");
// The split partials the buffers hold: kernels/linear.rs keeps a launch within.
constexpr int MAX_PARTS = 1 << 20;
constexpr int MAX_TILES = 4096;

__device__ float g_part[MAX_PARTS];
__device__ unsigned int g_count[MAX_TILES];

__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ld32(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// Two bytes q + 128 as the f16 pair (q0, q1): 0x6400 | b is the f16 1024 + b, exact,
// and subtracting 1152 leaves b - 128.
__device__ __forceinline__ uint32_t bytes_to_half2(uint32_t b0, uint32_t b1) {
    const uint32_t biased = 0x64006400u | b0 | (b1 << 16);
    const __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&biased), __float2half2_rn(1152.f));
    return *reinterpret_cast<const uint32_t*>(&r);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) linear_gemm_i8_native(
    const float* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ s,
    float* __restrict__ y, int M, int N, int K, int KS, void* global_scratch, void* profile_scratch) {
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ __align__(16) __half s_hi[MT][KP];
    __shared__ __align__(16) __half s_lo[MT][KP];
    __shared__ __align__(16) __half s_w[NT][KP];
    __shared__ bool s_last;

    const int n0 = blockIdx.x * NT;
    const int m0 = blockIdx.y * MT;
    const int z = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int wm = (warp >> 1) * 32;   // the warp's 32 rows
    const int wn = (warp & 1) * 32;    // and 32 outputs
    const int rows = min(MT, M - m0);
    const int per = K / KS;
    const int kbeg = z * per;

    // acc[mt][nt][i]: rows wm + mt * 16 + (g | g + 8), outputs wn + nt * 8 + 2 t4 (+1).
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[a][b][i] = 0.f;

    // A trip's global loads in registers, each thread's fixed share: eight
    // activation float4s and four pairs of weight words. The next trip's are loaded
    // before this trip's products, so their latency hides behind them.
    float4 xa[8];
    uint32_t wq0[4], wq1[4];
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = tid + i * THREADS;
            const int m = e / (KC / 4), q = (e % (KC / 4)) * 4;
            xa[i] = m < rows ? __ldg(reinterpret_cast<const float4*>(x + size_t(m0 + m) * K + k0 + q))
                             : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = tid + i * THREADS;
            const int lq = e % (LANES / 4), kp = (e / (LANES / 4)) % (KC / 2), lb = e / ((LANES / 4) * (KC / 2));
            const uint8_t* base = w + (size_t(n0 / LANES + lb) * K + k0 + 2 * kp) * LANES + lq * 4;
            wq0[i] = __ldg(reinterpret_cast<const uint32_t*>(base));
            wq1[i] = __ldg(reinterpret_cast<const uint32_t*>(base + LANES));
        }
    };
    // The loaded trip into shared memory: activations split into f16 halves, each
    // pair of k of a lane one f16 pair.
    auto store = [&]() {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = tid + i * THREADS;
            const int m = e / (KC / 4), q = (e % (KC / 4)) * 4;
            const float4 v = xa[i];
            const __half2 h01 = __floats2half2_rn(v.x, v.y);
            const __half2 h23 = __floats2half2_rn(v.z, v.w);
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            *reinterpret_cast<__half2*>(&s_hi[m][q]) = h01;
            *reinterpret_cast<__half2*>(&s_hi[m][q + 2]) = h23;
            *reinterpret_cast<__half2*>(&s_lo[m][q]) = __floats2half2_rn(v.x - f01.x, v.y - f01.y);
            *reinterpret_cast<__half2*>(&s_lo[m][q + 2]) = __floats2half2_rn(v.z - f23.x, v.w - f23.y);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = tid + i * THREADS;
            const int lq = e % (LANES / 4), kp = (e / (LANES / 4)) % (KC / 2), lb = e / ((LANES / 4) * (KC / 2));
#pragma unroll
            for (int b = 0; b < 4; ++b)
                *reinterpret_cast<uint32_t*>(&s_w[lb * LANES + lq * 4 + b][2 * kp]) =
                    bytes_to_half2((wq0[i] >> (8 * b)) & 0xFFu, (wq1[i] >> (8 * b)) & 0xFFu);
        }
    };

    load(kbeg);
    for (int k0 = kbeg; k0 < kbeg + per; k0 += KC) {
        store();
        __syncthreads();
        if (k0 + KC < kbeg + per) load(k0 + KC);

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
                const int r = wm + mt * 16 + g;
                if (wm + mt * 16 >= rows) break;
                const uint32_t ah[4] = {ld32(&s_hi[r][kk + t4 * 2]), ld32(&s_hi[r + 8][kk + t4 * 2]),
                                        ld32(&s_hi[r][kk + t4 * 2 + 8]), ld32(&s_hi[r + 8][kk + t4 * 2 + 8])};
                const uint32_t al[4] = {ld32(&s_lo[r][kk + t4 * 2]), ld32(&s_lo[r + 8][kk + t4 * 2]),
                                        ld32(&s_lo[r][kk + t4 * 2 + 8]), ld32(&s_lo[r + 8][kk + t4 * 2 + 8])};
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    // The small half first, so it is not lost against the sum.
                    mma_f16(acc[mt][nt], al, b[nt][0], b[nt][1]);
                    mma_f16(acc[mt][nt], ah, b[nt][0], b[nt][1]);
                }
            }
        }
        __syncthreads();
    }

    const float* scale = s + size_t(N) * size_t(K) / 4;
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    if (KS > 1) {
        // Leave this split's partials, tile-major, and let the last split add them.
        float* part = g_part + (size_t(tile) * KS + z) * (MT * NT);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int r = wm + mt * 16 + g;
                const int c = wn + nt * 8 + t4 * 2;
                *reinterpret_cast<float2*>(part + r * NT + c) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                *reinterpret_cast<float2*>(part + (r + 8) * NT + c) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
            }
        __threadfence();
        __syncthreads();
        if (tid == 0) s_last = atomicAdd(&g_count[tile], 1u) == unsigned(KS - 1);
        __syncthreads();
        if (!s_last) return;
        __threadfence();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int r = wm + mt * 16 + g;
                const int c = wn + nt * 8 + t4 * 2;
                float sum[4] = {0.f, 0.f, 0.f, 0.f};
                for (int j = 0; j < KS; ++j) {
                    const float* p = g_part + (size_t(tile) * KS + j) * (MT * NT);
                    sum[0] += __ldcg(p + r * NT + c);
                    sum[1] += __ldcg(p + r * NT + c + 1);
                    sum[2] += __ldcg(p + (r + 8) * NT + c);
                    sum[3] += __ldcg(p + (r + 8) * NT + c + 1);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][nt][i] = sum[i];
            }
        if (tid == 0) g_count[tile] = 0;
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int n = n0 + wn + nt * 8 + t4 * 2;
        const float s0 = __ldg(scale + n), s1 = __ldg(scale + n + 1);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r = wm + mt * 16 + g;
            if (r < rows)
                *reinterpret_cast<float2*>(y + size_t(m0 + r) * N + n) =
                    make_float2(acc[mt][nt][0] * s0, acc[mt][nt][1] * s1);
            if (r + 8 < rows)
                *reinterpret_cast<float2*>(y + size_t(m0 + r + 8) * N + n) =
                    make_float2(acc[mt][nt][2] * s0, acc[mt][nt][3] * s1);
        }
    }
}
