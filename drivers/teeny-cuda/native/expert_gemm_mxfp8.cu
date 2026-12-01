// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// teeny-llm's MXFP8 expert projection for a chunk of prompt
// (models/inkling2/kernels/expert_gemv_mxfp8.rs, expert_gemm_mxfp8_forward) on f16
// tensor cores: the same arguments, on a grid of x = N / 128 row tiles, y = experts,
// z = 4 tiles of 16 slots; a block past its expert's slot count returns at once, so
// a block holds accumulators for one tile and many fit an SM.
//
// A weight is an E4M3 byte times a power-of-two (E8M0) scale per 32 elements. Every
// E4M3 value is exact in f16: shifting its seven magnitude bits up by seven gives the
// f16 of the value times 2^-8, subnormals included, so a weight costs a shift and a
// mask. Activations are f32, split into two f16 halves (22 of their 24 bits), and
// each 16-element product is taken for both halves into an f32 sum that the block's
// scale, and 2^8, then multiply into the result: the f32 projection to about 2^-22
// a product, where the Triton kernel's IEEE dots ran on the CUDA cores.
//
// A block takes its expert's routed slots (route_list) against 128 rows of weights,
// four of the layout's 32-row blocks, staging 64 elements a trip; each warp takes 32
// rows, 16 slots at a time.
//
// Weights: row block rb of expert e is [K bytes][32 rows], at ((e * N / 32 + rb) * K + k)
// * 32 + r. Scales: [K / 32][32 rows] bytes at the same row-block offset over K / 32.
// Activations: [T, K] f32, slot s reading token s / TOP_K.

#include <cstdint>
#include <cuda_fp16.h>

namespace {
constexpr int THREADS = 128;
constexpr int ROWS = 32;
constexpr int TILE = 4 * ROWS;
constexpr int KC = 64;
constexpr int KP = KC + 8;
constexpr int MAX_SLOTS = 128;  // GEMM_LIST: one slot a token, a chunk of 128
constexpr int NT = 4;
// A thread's share of a trip's loads is fixed by these sizes (see `load` below).
static_assert(16 * (KC / 4) == 2 * THREADS, "two activation float4s a thread");
static_assert(4 * (KC / 2) * (ROWS / 4) == 8 * THREADS, "eight weight words a thread");
static_assert((KC / 32) * TILE == 2 * THREADS, "two scales a thread");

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

// Two E4M3 bytes as the f16 pair of their values times 2^-8.
__device__ __forceinline__ uint32_t e4m3_pair(uint32_t b0, uint32_t b1) {
    const uint32_t h0 = ((b0 & 0x80u) << 8) | ((b0 & 0x7Fu) << 7);
    const uint32_t h1 = ((b1 & 0x80u) << 8) | ((b1 & 0x7Fu) << 7);
    return h0 | (h1 << 16);
}

// An E8M0 scale: 2^(s - 127), with s == 0 as 2^-127, as the Triton kernel takes it.
__device__ __forceinline__ float e8m0(uint32_t s) {
    return s == 0u ? 5.877471754111438e-39f : __uint_as_float(s << 23);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) expert_gemm_mxfp8_native(
    const float* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const float* __restrict__ ids, float* __restrict__ y, int N, int K, int TOP_K, int IDS_STRIDE,
    int IDS_OFFSET, const float* __restrict__ lists, void* global_scratch, void* profile_scratch) {
    (void)ids;
    (void)IDS_STRIDE;
    (void)IDS_OFFSET;
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ int s_tok[16];
    __shared__ int s_slot[16];
    __shared__ __align__(16) __half s_hi[16][KP];
    __shared__ __align__(16) __half s_lo[16][KP];
    __shared__ __align__(16) __half s_w[TILE][KP];
    __shared__ float s_sc[TILE][KC / 32];

    const int tile = blockIdx.x;
    const int expert = blockIdx.y;
    const int mt0 = blockIdx.z * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;

    const int list_row = expert * (MAX_SLOTS + 1);
    const int c_all = int(__ldg(lists + list_row));
    if (mt0 >= c_all) return;
    const int c = min(16, c_all - mt0);
    if (tid < c) {
        const int slot = int(__ldg(lists + list_row + 1 + mt0 + tid));
        s_slot[tid] = slot;
        s_tok[tid] = slot / TOP_K;
    }
    const int mtiles = 1;
    const int mrows = 16;
    const size_t rb0 = size_t(expert) * (N / ROWS) + size_t(tile) * 4;

    float acc[1][NT][4];
#pragma unroll
    for (int a = 0; a < 1; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[a][b][i] = 0.f;

    __syncthreads();

    // A trip's global loads in registers, each thread's fixed share: two activation
    // float4s, eight pairs of weight words and two scale bytes. The next trip's are
    // loaded before this trip's products, so their latency hides behind them.
    float4 xa[2];
    uint32_t wq0[8], wq1[8], scb[2];
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = tid + i * THREADS;
            const int m = e / (KC / 4), q = (e % (KC / 4)) * 4;
            xa[i] = m < c ? __ldg(reinterpret_cast<const float4*>(x + size_t(s_tok[m]) * K + k0 + q))
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = tid + i * THREADS;
            const int rq = e % (ROWS / 4), kp = (e / (ROWS / 4)) % (KC / 2), rbi = e / ((ROWS / 4) * (KC / 2));
            const uint8_t* base = w + ((rb0 + rbi) * size_t(K) + k0 + 2 * kp) * ROWS + rq * 4;
            wq0[i] = __ldg(reinterpret_cast<const uint32_t*>(base));
            wq1[i] = __ldg(reinterpret_cast<const uint32_t*>(base + ROWS));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = tid + i * THREADS;
            const int b = e / TILE, r = e % TILE;
            scb[i] = __ldg(s + (rb0 + r / ROWS) * size_t(K / 32) * ROWS + size_t(k0 / 32 + b) * ROWS + (r % ROWS));
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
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
        for (int i = 0; i < 8; ++i) {
            const int e = tid + i * THREADS;
            const int rq = e % (ROWS / 4), kp = (e / (ROWS / 4)) % (KC / 2), rbi = e / ((ROWS / 4) * (KC / 2));
#pragma unroll
            for (int b = 0; b < 4; ++b)
                *reinterpret_cast<uint32_t*>(&s_w[rbi * ROWS + rq * 4 + b][2 * kp]) =
                    e4m3_pair((wq0[i] >> (8 * b)) & 0xFFu, (wq1[i] >> (8 * b)) & 0xFFu);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = tid + i * THREADS;
            s_sc[e % TILE][e / TILE] = e8m0(scb[i]) * 256.f;
        }
    };

    load(0);
    for (int k0 = 0; k0 < K; k0 += KC) {
        store();
        __syncthreads();
        if (k0 + KC < K) load(k0 + KC);

#pragma unroll
        for (int sb = 0; sb < KC / 32; ++sb) {
            uint32_t bf[2][NT][2];
            float w0[NT], w1[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int col = warp * (NT * 8) + nt * 8;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int kk = sb * 32 + h * 16;
                    bf[h][nt][0] = ld32(&s_w[col + g][kk + t4 * 2]);
                    bf[h][nt][1] = ld32(&s_w[col + g][kk + t4 * 2 + 8]);
                }
                w0[nt] = s_sc[col + t4 * 2][sb];
                w1[nt] = s_sc[col + t4 * 2 + 1][sb];
            }
#pragma unroll
            for (int mt = 0; mt < 1; ++mt) {
                if (mt >= mtiles) break;
                const int r = mt * 16 + g;
                float t[NT][4];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int i = 0; i < 4; ++i) t[nt][i] = 0.f;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int kk = sb * 32 + h * 16;
                    const uint32_t ah[4] = {ld32(&s_hi[r][kk + t4 * 2]), ld32(&s_hi[r + 8][kk + t4 * 2]),
                                            ld32(&s_hi[r][kk + t4 * 2 + 8]), ld32(&s_hi[r + 8][kk + t4 * 2 + 8])};
                    const uint32_t al[4] = {ld32(&s_lo[r][kk + t4 * 2]), ld32(&s_lo[r + 8][kk + t4 * 2]),
                                            ld32(&s_lo[r][kk + t4 * 2 + 8]), ld32(&s_lo[r + 8][kk + t4 * 2 + 8])};
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        mma_f16(t[nt], al, bf[h][nt][0], bf[h][nt][1]);
                        mma_f16(t[nt], ah, bf[h][nt][0], bf[h][nt][1]);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    acc[mt][nt][0] = fmaf(t[nt][0], w0[nt], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(t[nt][1], w1[nt], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(t[nt][2], w0[nt], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(t[nt][3], w1[nt], acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 1; ++mt) {
        if (mt >= mtiles) break;
        const int m0 = mt * 16 + g;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int n = tile * TILE + warp * (NT * 8) + nt * 8 + t4 * 2;
            if (m0 < c)
                *reinterpret_cast<float2*>(y + size_t(s_slot[m0]) * N + n) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
            if (m0 + 8 < c)
                *reinterpret_cast<float2*>(y + size_t(s_slot[m0 + 8]) * N + n) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
        }
    }
}
