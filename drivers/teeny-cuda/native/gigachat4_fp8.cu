// teeny:arch=compute_89
// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// GigaChat4's DSA indexer in FP8 (e4m3), for GPUs with FP8 tensor cores (compute
// capability 8.9 and up; build.rs compiles this file for compute_89). The indexer's
// scores only rank positions, and DeepSeek's own indexer runs in FP8: keys are stored
// as e4m3 with a scale per position, half the f16 keys' memory, and scored with FP8
// tensor cores at twice the f16 rate. gigachat4.cu keeps the f16 kernels for older GPUs.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace {
constexpr int IDX_HEADS = 64;  // DSA indexer heads
constexpr int IDX_DIM = 128;   // and their dimension

// Values are scaled so the largest of a row is FP8_TOP: products of two are then at
// most FP8_TOP^2 and a sum of IDX_DIM of them stays within f16, which accumulates.
constexpr float FP8_TOP = 16.f;

__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}
}  // namespace

extern "C" __global__ void gigachat4_fp8_native() {}

// The chunk's T keys, f16 [T][IDX_DIM] (from gigachat4_idx_key), into the cache at
// positions pos0 ..: keys [positions][IDX_DIM] e4m3 and scale [positions], so that
// key = scale * stored. A block of IDX_DIM threads per key.
extern "C" __global__ void __launch_bounds__(IDX_DIM) gigachat4_fp8_idx_quant(
    const __half* __restrict__ k, uint8_t* __restrict__ keys, float* __restrict__ scale, int pos0) {
    __shared__ float red[IDX_DIM / 32];
    const int i = threadIdx.x;
    const float v = __half2float(k[size_t(blockIdx.x) * IDX_DIM + i]);
    float m = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    if ((i & 31) == 0) red[i >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const float s = m > 0.f ? m / FP8_TOP : 1.f;
    const size_t p = size_t(pos0) + blockIdx.x;
    keys[p * IDX_DIM + i] = __nv_cvt_float_to_fp8(v / s, __NV_SATFINITE, __NV_E4M3);
    if (i == 0) scale[p] = s;
}

// The lightning indexer's scores, as gigachat4_idx_score_mma computes them, from the
// FP8 keys: for tokens t = 0 .. n of the chunk, token t seeing positions
// 0 .. pos0 + t, sum_h relu(q_h . k_p) w_h * wscale into score [T][sstride]. Tokens
// that see no more than `top` positions are skipped.
//
// A block takes IS_TOK tokens and IS_SPAN positions, the keys streaming through shared
// memory IS_POS at a time. A warp computes keys x queries for 16 positions and all 64
// heads of one token, so the sum over heads is mostly within each thread: its
// fragments hold two heads of each eight. Each warp quantises its token's queries with
// a scale per head and keeps them in registers. The scales factor out of the relu: a
// head's goes into its weight, a position's onto its score. Grid (spans, token
// groups), 32 * 4 * IS_TOK threads: warp w takes token w / 4 and positions
// 16 (w % 4) .. of each tile.
constexpr int IS_POS = 64, IS_SPAN = 2048, IS_LD = IDX_DIM + 16;

template <int IS_TOK>
__device__ __forceinline__ void fp8_idx_score(
    const float* __restrict__ q, const uint8_t* __restrict__ keys, const float* __restrict__ kscale,
    const float* __restrict__ w, float* __restrict__ score, int pos0, int sstride, int top, float wscale,
    int n) {
    // Two tiles: the next one's keys load (cp.async) while this one's are scored.
    __shared__ __align__(16) uint8_t sk2[2][IS_POS][IS_LD];
    __shared__ float sks2[2][IS_POS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int tok = warp >> 2, pw = 16 * (warp & 3);
    const int t0 = blockIdx.y * IS_TOK;
    const int last = min(n, t0 + IS_TOK) - 1;
    const int span0 = blockIdx.x * IS_SPAN;
    const int end = min(span0 + IS_SPAN, pos0 + last + 1);
    if (span0 >= end || pos0 + last + 1 <= top) return;
    const int t = min(t0 + tok, last);
    const int seen = pos0 + t + 1;
    const bool live = t0 + tok <= last && seen > top;

    // The token's queries as mma B fragments: for heads 8 j .. 8 j + 7 and each 32 of
    // the dimension, lane (g, c) holds head 8 j + g, columns 4c .. 4c + 3 and 16 + 4c ...
    // Its weights: heads 8 j + 2c and 8 j + 2c + 1, the columns of its accumulators.
    uint32_t qb[IDX_HEADS / 8][IDX_DIM / 32][2];
    float wt[IDX_HEADS / 8][2];
    {
        const float* qt = q + size_t(t) * IDX_HEADS * IDX_DIM;
        #pragma unroll
        for (int j = 0; j < IDX_HEADS / 8; ++j) {
            const float* r = qt + (8 * j + g) * IDX_DIM;
            float m = 0.f;
            #pragma unroll
            for (int d = 0; d < IDX_DIM; d += 16) {
                const float4 a = *reinterpret_cast<const float4*>(r + d + 4 * c);
                m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
            }
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
            const float sc = m > 0.f ? m / FP8_TOP : 1.f, inv = 1.f / sc;
            #pragma unroll
            for (int d = 0; d < IDX_DIM / 32; ++d)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float4 a = *reinterpret_cast<const float4*>(r + 32 * d + 16 * h + 4 * c);
                    qb[j][d][h] = fp8x4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
                }
            // Head 8 j + g's scale, for the lanes holding its weight.
            const float s0 = __shfl_sync(0xFFFFFFFFu, sc, 4 * (2 * c));
            const float s1 = __shfl_sync(0xFFFFFFFFu, sc, 4 * (2 * c + 1));
            const float* wr = w + size_t(t) * IDX_HEADS + 8 * j + 2 * c;
            wt[j][0] = wr[0] * wscale * s0;
            wt[j][1] = wr[1] * wscale * s1;
        }
    }

    // Rows past `end` are fetched from a valid row (zero bytes would also do, but
    // cp.async's zero fill needs the src-size form); their scores are never written.
    auto fetch = [&](int buf, int p0) {
        for (int i = tid; i < IS_POS * IDX_DIM / 16; i += blockDim.x) {
            const int r = i / (IDX_DIM / 16), col = 16 * (i % (IDX_DIM / 16));
            const int p = min(p0 + r, end - 1);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(
                             uint32_t(__cvta_generic_to_shared(&sk2[buf][r][col]))),
                         "l"(keys + size_t(p) * IDX_DIM + col));
        }
        if (tid < IS_POS) sks2[buf][tid] = p0 + tid < end ? kscale[p0 + tid] : 0.f;
        asm volatile("cp.async.commit_group;\n" ::);
    };
    fetch(0, span0);
    int buf = 0;
    for (int p0 = span0; p0 < end; p0 += IS_POS, buf ^= 1) {
        if (p0 + IS_POS < end) {
            fetch(buf ^ 1, p0 + IS_POS);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        auto& sk = sk2[buf];
        const float* sks = sks2[buf];
        if (live && p0 + pw < seen) {
        uint32_t acc[IDX_HEADS / 8][2];
        #pragma unroll
        for (int j = 0; j < IDX_HEADS / 8; ++j) acc[j][0] = acc[j][1] = 0u;
        #pragma unroll
        for (int d = 0; d < IDX_DIM / 32; ++d) {
            // The keys as the A fragment: positions pw + g and pw + g + 8, the two
            // 16-byte halves of these 32 dimensions.
            uint32_t a[4];
            const uint8_t* kr = &sk[pw + (lane & 7) + 8 * ((lane >> 3) & 1)][32 * d + 16 * (lane >> 4)];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"(uint32_t(__cvta_generic_to_shared(kr))));
            #pragma unroll
            for (int j = 0; j < IDX_HEADS / 8; ++j)
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                    "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                    : "+r"(acc[j][0]), "+r"(acc[j][1])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(qb[j][d][0]), "r"(qb[j][d][1]));
        }
        // relu and the weights over this thread's heads, then over the four lanes
        // sharing its positions.
        float s0 = 0.f, s1 = 0.f;
        #pragma unroll
        for (int j = 0; j < IDX_HEADS / 8; ++j) {
            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&acc[j][0]));
            const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&acc[j][1]));
            s0 += fmaxf(lo.x, 0.f) * wt[j][0] + fmaxf(lo.y, 0.f) * wt[j][1];
            s1 += fmaxf(hi.x, 0.f) * wt[j][0] + fmaxf(hi.y, 0.f) * wt[j][1];
        }
        for (int o = 1; o < 4; o <<= 1) {
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, o);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, o);
        }
        if (c == 0) {
            float* row = score + size_t(t) * sstride;
            const int pa = p0 + pw + g, pb = pa + 8;
            if (pa < seen) row[pa] = sks[pw + g] * s0;
            if (pb < seen) row[pb] = sks[pw + g + 8] * s1;
        }
        }
        __syncthreads();  // this tile is read before the next fetch overwrites it
    }
}

#define FP8_SCORE_ARGS                                                                                   \
    const float* __restrict__ q, const uint8_t* __restrict__ keys, const float* __restrict__ kscale,     \
        const float* __restrict__ w, float* __restrict__ score, int pos0, int sstride, int top, float wscale, \
        int n
#define FP8_SCORE_PASS q, keys, kscale, w, score, pos0, sstride, top, wscale, n
// Four tokens a block for chunks, one for decoding: a block of four would leave three
// quarters of its warps idle.
extern "C" __global__ void __launch_bounds__(512) gigachat4_fp8_idx_score(FP8_SCORE_ARGS) {
    fp8_idx_score<4>(FP8_SCORE_PASS);
}
extern "C" __global__ void __launch_bounds__(128) gigachat4_fp8_idx_score1(FP8_SCORE_ARGS) {
    fp8_idx_score<1>(FP8_SCORE_PASS);
}
