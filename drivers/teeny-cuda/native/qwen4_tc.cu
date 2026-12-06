// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Qwen4's projections of a chunk of prompt on tensor cores, straight from the GGUF's
// IQ3_S, Q4_K and Q6_K blocks (the decoders of iq_gemv.cuh):
//
//   y[s, n] = sum_k x[row(s), k] * w[expert, n, k]
//
// for the slots of each expert (a dense projection is one expert whose slots are the
// chunk's tokens). The shared expert_gemm_tc takes 32 rows by 32 slots and splits each
// f32 activation into two f16 halves; here a block takes 64 rows by 128 slots, so each
// weight is decoded once for 128 slots, and the activations are f16, converted once
// per projection by qwen4_tc_half (llama.cpp's own kernels round them to 8 bits).
//
// lists: per expert, a count then up to `list` slot numbers. Slot s reads x row
// s / TOP_K and writes y row s. Grid: x = ceil(N / 64), y = experts,
// z = ceil(list / 128) * kparts (kparts divides K / 256);
// 256 threads. K is a multiple of 256. `qwen4_tc_native` is the build's entry.

#include "iq_gemv.cuh"

namespace tc {
namespace wm = nvcuda::wmma;
constexpr int ROWS = 64, SLOTS = 128, KS = 64, PAD = KS + 8;

template <class Q>
__device__ __forceinline__ void gemm(const __half* __restrict__ x, const uint8_t* __restrict__ w,
                                     const int* __restrict__ lists, float* __restrict__ y, int N, int K,
                                     int TOP_K, int list, int kparts, int dense, size_t pstride) {
    __shared__ __align__(32) __half sw[ROWS][PAD];
    __shared__ __align__(32) __half sx[SLOTS][PAD];
    __shared__ int slot[SLOTS];
    const int expert = blockIdx.y;
    const int* mine = lists + size_t(expert) * (list + 1);
    // dense > 0: the slots are 0 .. dense - 1 (a dense projection), no list.
    const int count = dense > 0 ? dense : mine[0];
    // z: the slot block, then (split-K) the part of K; parts add into a zeroed y.
    const int sblocks = (list + SLOTS - 1) / SLOTS;
    const int kp = blockIdx.z / sblocks;
    const int kn = K / kparts, kbeg = kp * kn;
    const int s0 = (blockIdx.z % sblocks) * SLOTS;
    if (s0 >= count) return;
    const int sn = min(SLOTS, count - s0);
    const int tid = threadIdx.x, warp = tid >> 5;
    if (tid < SLOTS) slot[tid] = tid < sn ? (dense > 0 ? s0 + tid : mine[1 + s0 + tid]) : -1;
    const int n0 = blockIdx.x * ROWS;
    const size_t row_bytes = size_t(K / iq::QK) * Q::BYTES;
    const uint8_t* rows = w + (size_t(expert) * N + n0) * row_bytes;
    // Warp w: rows 32 (w & 1), slots 32 (w >> 1); 2 x 2 fragments of 16 x 16.
    const int wr = (warp & 1) * 32, ws = (warp >> 1) * 32;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) wm::fill_fragment(acc[a][b], 0.f);
    __syncthreads();
    for (int k0 = kbeg; k0 < kbeg + kn; k0 += KS) {
        const int blk = k0 / iq::QK, piece0 = (k0 % iq::QK) / 8;
        // 64 rows x 8 eight-element pieces, two per thread.
#pragma unroll
        for (int i = tid; i < ROWS * (KS / 8); i += 256) {
            const int r = i / (KS / 8), p = i % (KS / 8);
            float v[8] = {};
            if (n0 + r < N) Q::decode(rows + size_t(r) * row_bytes + size_t(blk) * Q::BYTES, piece0 + p, v);
            __half2* d = reinterpret_cast<__half2*>(&sw[r][p * 8]);
#pragma unroll
            for (int j = 0; j < 4; ++j) d[j] = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
        }
        // 128 slots x 64 activations, as 16-byte pieces: four per thread.
#pragma unroll
        for (int i = tid; i < SLOTS * (KS / 8); i += 256) {
            const int si = i / (KS / 8), p = i % (KS / 8);
            const int sl = slot[si];
            uint4 v = make_uint4(0, 0, 0, 0);
            if (sl >= 0) v = *reinterpret_cast<const uint4*>(x + size_t(sl / TOP_K) * K + k0 + p * 8);
            *reinterpret_cast<uint4*>(&sx[si][p * 8]) = v;
        }
        __syncthreads();
        // An expert's slots rarely fill the tile: warps past them skip their MMAs.
        if (ws < sn)
#pragma unroll
        for (int kk = 0; kk < KS; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa[2];
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb[2];
#pragma unroll
            for (int a = 0; a < 2; ++a) wm::load_matrix_sync(fa[a], &sw[wr + 16 * a][kk], PAD);
#pragma unroll
            for (int b = 0; b < 2; ++b) wm::load_matrix_sync(fb[b], &sx[ws + 16 * b][kk], PAD);
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int b = 0; b < 2; ++b) wm::mma_sync(acc[a][b], fa[a], fb[b], acc[a][b]);
        }
        __syncthreads();
    }
    // Through shared memory (reusing sx as f32 [8 warps][32][32] would not fit; one
    // 16 x 16 tile at a time per warp).
    __shared__ __align__(32) float out[8][16][16];
    const int lane = tid & 31;
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            wm::store_matrix_sync(&out[warp][0][0], acc[a][b], 16, wm::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                const int r = i >> 4, c = i & 15;
                const int sl = slot[ws + 16 * b + c];
                const int n = n0 + wr + 16 * a + r;
                if (sl >= 0 && n < N) {
                    float* d = y + size_t(sl) * N + n;
                    // Each K part into its own copy of y (qwen4_tc_reduce adds them in
                    // order): an atomic sum's order, and so its rounding, varies by run.
                    d[size_t(kp) * pstride] = out[warp][r][c];
                }
            }
            __syncwarp();
        }
}
}  // namespace tc

extern "C" __global__ void qwen4_tc_native() {}

extern "C" __global__ void qwen4_tc_zero(float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 0.f;
}

// y [n] = the sum of `parts` K parts' copies, pstride apart, in order.
extern "C" __global__ void qwen4_tc_reduce(const float* __restrict__ part, float* __restrict__ y, int n,
                                           long long pstride, int parts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = part[i];
    for (int p = 1; p < parts; ++p) a += part[size_t(p) * pstride + i];
    y[i] = a;
}

// x [n] f32 to f16.
extern "C" __global__ void qwen4_tc_half(const float* __restrict__ x, __half* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

#define QWEN4_TC(NAME, FORMAT)                                                                           \
    extern "C" __global__ void __launch_bounds__(256)                                                    \
        NAME(const __half* __restrict__ x, const uint8_t* __restrict__ w, const int* __restrict__ lists, \
             float* __restrict__ y, int N, int K, int TOP_K, int list, int kparts, int dense, size_t pstride) {                     \
        tc::gemm<FORMAT>(x, w, lists, y, N, K, TOP_K, list, kparts, dense, pstride);                                   \
    }

QWEN4_TC(qwen4_tc_iq3s, iq::Iq3s)
QWEN4_TC(qwen4_tc_q4k, iq::Q4k)
QWEN4_TC(qwen4_tc_q6k, iq::Q6k)
