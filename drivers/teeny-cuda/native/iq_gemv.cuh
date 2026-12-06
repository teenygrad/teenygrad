// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// GigaChat4's expert projection for a decoded token, straight from the GGUF's
// i-quant blocks (teeny-llm models/gigachat4/quants.rs decodes the same bytes on the CPU):
//
//   y[s, n] = sum_k x[token(s), k] * w[expert(s), n, k]
//
// The experts are 15.7 GB in IQ3_XXS, IQ3_S and IQ4_XS. Any format teeny already runs
// (NVFP4, MXFP8, int8) is at least 4.5 bits a weight, about 20 GB, more than the two
// GPUs hold beside everything else, so the kernels read the codebook formats as they
// are.
//
// Weights: the stacked GGUF tensor, ne = [K, N, experts]: row n of expert e is K / 256
// blocks at (e * N + n) * row_bytes. A block of 128 threads takes ROWS rows, a warp
// ROWS / 4 of them; lane l decodes elements 8l .. 8l + 7 of every 256-element block
// (one sign byte's worth), and the lanes' sums meet with warp shuffles. Grid: x = N /
// ROWS, y = routed slots, the arguments of the inkling2 expert projections.

#pragma once
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

#include "iq_tables.cuh"

namespace iq {
constexpr int THREADS = 128;
constexpr int ROWS = 8;
constexpr int QK = 256;

__device__ __forceinline__ float half_at(const uint8_t* p) {
    const uint32_t h = uint32_t(p[0]) | (uint32_t(p[1]) << 8);
    return __half2float(__ushort_as_half(uint16_t(h)));
}

__device__ __forceinline__ float grid_byte(uint32_t g, int j) { return float((g >> (8 * j)) & 0xFFu); }

__device__ __forceinline__ float signed_(float v, uint32_t bits, int j) { return (bits >> j) & 1u ? -v : v; }

// Each decoder writes elements 8 * lane .. 8 * lane + 7 of block `b` (lane < 32).
struct Iq3xxs {
    static constexpr int BYTES = 98;
    __device__ static void decode(const uint8_t* b, int lane, float* v) {
        const int ib32 = lane >> 2, l = lane & 3;
        const uint8_t* aux = b + 66 + 4 * ib32;
        const uint32_t a = uint32_t(aux[0]) | (uint32_t(aux[1]) << 8) | (uint32_t(aux[2]) << 16) |
                           (uint32_t(aux[3]) << 24);
        const float db = half_at(b) * (0.5f + float(a >> 28)) * 0.5f;
        const uint32_t signs = ksigns_iq2xs[(a >> (7 * l)) & 127u];
        const uint32_t g1 = iq3xxs_grid[b[2 + 8 * ib32 + 2 * l]];
        const uint32_t g2 = iq3xxs_grid[b[2 + 8 * ib32 + 2 * l + 1]];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = signed_(db * grid_byte(g1, j), signs, j);
            v[j + 4] = signed_(db * grid_byte(g2, j), signs, j + 4);
        }
    }
};

struct Iq3s {
    static constexpr int BYTES = 110;
    __device__ static void decode(const uint8_t* b, int lane, float* v) {
        const int ib32 = lane >> 2, l = lane & 3;
        const uint32_t s = (b[106 + ib32 / 2] >> (4 * (ib32 & 1))) & 0x0Fu;
        const float db = half_at(b) * float(1 + 2 * s);
        const uint32_t h = b[66 + ib32];
        const uint8_t* q = b + 2 + 8 * ib32 + 2 * l;
        const uint32_t g1 = iq3s_grid[q[0] | ((h << (8 - 2 * l)) & 256u)];
        const uint32_t g2 = iq3s_grid[q[1] | ((h << (7 - 2 * l)) & 256u)];
        const uint32_t bits = b[74 + 4 * ib32 + l];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = signed_(db * grid_byte(g1, j), bits, j);
            v[j + 4] = signed_(db * grid_byte(g2, j), bits, j + 4);
        }
    }
};

struct Iq4xs {
    static constexpr int BYTES = 136;
    __device__ static void decode(const uint8_t* b, int lane, float* v) {
        const int ib = lane >> 2, l = lane & 3;
        const uint32_t scales_h = uint32_t(b[2]) | (uint32_t(b[3]) << 8);
        const int ls = int((b[4 + ib / 2] >> (4 * (ib & 1))) & 0x0Fu) | int(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = half_at(b) * float(ls - 32);
        // Elements 0..15 of the 32 are the low nibbles of qs[0..15], 16..31 the high.
        const uint8_t* qs = b + 8 + 16 * ib + 8 * (l & 1);
        const int shift = (l >> 1) * 4;
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = dl * float(kvalues_iq4nl[(qs[j] >> shift) & 0x0F]);
    }
};

// Q4_K: an f16 scale and min, twelve bytes of six-bit sub-block scales and mins, and
// 128 bytes of nibbles; sub-blocks 2j and 2j + 1 are the low and high nibbles of
// bytes 32j .. 32j + 31.
struct Q4k {
    static constexpr int BYTES = 144;
    __device__ static void decode(const uint8_t* b, int lane, float* v) {
        const int ib = lane >> 2, l = lane & 3;
        const uint8_t* sc = b + 4;
        int s, m;
        if (ib < 4) {
            s = sc[ib] & 63;
            m = sc[ib + 4] & 63;
        } else {
            s = (sc[ib + 4] & 0x0F) | ((sc[ib - 4] >> 6) << 4);
            m = (sc[ib + 4] >> 4) | ((sc[ib] >> 6) << 4);
        }
        const float d = half_at(b) * float(s), dm = half_at(b + 2) * float(m);
        const uint8_t* qs = b + 16 + 32 * (ib >> 1) + 8 * l;
        const int shift = (ib & 1) * 4;
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = d * float((qs[j] >> shift) & 0x0F) - dm;
    }
};
// Q6_K: low nibbles ql[128], high bit pairs qh[64], int8 scales[16] (one per 16) and
// an f16 scale at 208. Element e of a half (128) is quarter e / 32, l = e % 32 of it.
struct Q6k {
    static constexpr int BYTES = 210;
    __device__ static void decode(const uint8_t* b, int lane, float* v) {
        const int n = lane >> 4, quarter = (lane >> 2) & 3, l0 = 8 * (lane & 3);
        const uint8_t* ql = b + 64 * n + (quarter & 1) * 32;
        const uint8_t* qh = b + 128 + 32 * n;
        const float d = half_at(b + 208) * float(int8_t(b[192 + 8 * n + l0 / 16 + 2 * quarter]));
        const int lshift = (quarter >> 1) * 4, hshift = 2 * quarter;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int l = l0 + j;
            const int q = ((ql[l] >> lshift) & 0x0F) | (((qh[l] >> hshift) & 3) << 4);
            v[j] = d * float(q - 32);
        }
    }
};
template <class Q>
__device__ __forceinline__ void expert_gemv(const float* __restrict__ x, const uint8_t* __restrict__ w,
                                            const float* __restrict__ ids, float* __restrict__ y, int N, int K,
                                            int TOP_K, int IDS_STRIDE, int IDS_OFFSET) {
    const int slot = blockIdx.y;
    const int token = slot / TOP_K;
    const int which = slot - token * TOP_K;
    const int expert = int(__ldg(ids + token * IDS_STRIDE + IDS_OFFSET + which));
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int blocks = K / QK;
    const size_t row_bytes = size_t(blocks) * Q::BYTES;
    const float* xr = x + size_t(token) * K + 8 * lane;
    // The warp's rows advance together, two blocks at a time, so their loads (and the
    // codebook lookups that depend on them) are in flight at once: one row block by
    // block waits out a chain of memory latencies. Each row still sums in order.
    constexpr int R = ROWS / 4;
    const int n0 = blockIdx.x * ROWS + warp * R;
    const uint8_t* rows[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        rows[r] = w + (size_t(expert) * N + n0 + r) * row_bytes;
        acc[r] = 0.f;
    }
#pragma unroll 2
    for (int b = 0; b < blocks; ++b) {
        const float4 x0 = *reinterpret_cast<const float4*>(xr + b * QK);
        const float4 x1 = *reinterpret_cast<const float4*>(xr + b * QK + 4);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v[8];
            Q::decode(rows[r] + size_t(b) * Q::BYTES, lane, v);
            acc[r] += v[0] * x0.x + v[1] * x0.y + v[2] * x0.z + v[3] * x0.w + v[4] * x1.x + v[5] * x1.y +
                      v[6] * x1.z + v[7] * x1.w;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, o);
        if (lane == 0) y[size_t(slot) * N + n0 + r] = a;
    }
}

// The routed experts' gate and up projections and their SwiGLU in one pass: act[s, n] =
// silu(min(g, limit)) * clamp(u, -limit, limit) (gigachat4_swiglu's expression), g and
// u summed in expert_gemv's order, so act matches the three-kernel path bit for bit.
// A warp takes one output, its gate and up rows' loads in flight together: as many
// warps as the two projections' launches had, in one launch rather than three.
// Grid: x = N / 4, y = routed slots.
__device__ __forceinline__ float gateup_silu(float x) { return x * (1.f / (1.f + expf(-x))); }
template <class Q>
__device__ __forceinline__ void expert_gateup(const float* __restrict__ x, const uint8_t* __restrict__ wg,
                                              const uint8_t* __restrict__ wu, const float* __restrict__ ids,
                                              float* __restrict__ act, int N, int K, int TOP_K, float limit) {
    const int slot = blockIdx.y;
    const int token = slot / TOP_K;
    const int expert = int(__ldg(ids + slot));
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int blocks = K / QK;
    const size_t row_bytes = size_t(blocks) * Q::BYTES;
    const float* xr = x + size_t(token) * K + 8 * lane;
    const uint8_t* rows[2] = {wg + (size_t(expert) * N + n) * row_bytes, wu + (size_t(expert) * N + n) * row_bytes};
    float acc[2] = {0.f, 0.f};
#pragma unroll 2
    for (int b = 0; b < blocks; ++b) {
        const float4 x0 = *reinterpret_cast<const float4*>(xr + b * QK);
        const float4 x1 = *reinterpret_cast<const float4*>(xr + b * QK + 4);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float v[8];
            Q::decode(rows[r] + size_t(b) * Q::BYTES, lane, v);
            acc[r] += v[0] * x0.x + v[1] * x0.y + v[2] * x0.z + v[3] * x0.w + v[4] * x1.x + v[5] * x1.y +
                      v[6] * x1.z + v[7] * x1.w;
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], o);
    if (lane == 0)
        act[size_t(slot) * N + n] = gateup_silu(fminf(acc[0], limit)) * fminf(fmaxf(acc[1], -limit), limit);
}

// A dense projection of TN decoded tokens (y [TN][N] = x [TN][K] W^T, one "expert"):
// each block of weights decoded once for all of them, each token's sum taken in
// expert_gemv's order, so its result matches a lone token's bit for bit. Grid: x = N / ROWS.
template <class Q, int TN>
__device__ __forceinline__ void dense_gemv(const float* __restrict__ x, const uint8_t* __restrict__ w,
                                           float* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int blocks = K / QK;
    const size_t row_bytes = size_t(blocks) * Q::BYTES;
    // As in expert_gemv, the warp's rows advance together to keep loads in flight.
    constexpr int R = ROWS / 4;
    const int n0 = blockIdx.x * ROWS + warp * R;
    float acc[R][TN];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TN; ++t) acc[r][t] = 0.f;
#pragma unroll 4
    for (int b = 0; b < blocks; ++b) {
        float v[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r) Q::decode(w + size_t(n0 + r) * row_bytes + size_t(b) * Q::BYTES, lane, v[r]);
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            const float* xr = x + size_t(t) * K + 8 * lane + b * QK;
            const float4 x0 = *reinterpret_cast<const float4*>(xr);
            const float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
#pragma unroll
            for (int r = 0; r < R; ++r)
                acc[r][t] += v[r][0] * x0.x + v[r][1] * x0.y + v[r][2] * x0.z + v[r][3] * x0.w +
                             v[r][4] * x1.x + v[r][5] * x1.y + v[r][6] * x1.z + v[r][7] * x1.w;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            float a = acc[r][t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, o);
            if (lane == 0) y[size_t(t) * N + n0 + r] = a;
        }
}

// Slots a grouped program keeps sums for per pass over its weights.
constexpr int SLOT_TILE = 8;

// The projection of a chunk of prompt, each expert's weights decoded once for all the
// slots routed to it. lists: per expert, a count then up to `list` slot numbers
// (gigachat4_expert_lists). Slot s reads x row s / TOP_K and writes y row s.
// Grid: x = N / ROWS, y = experts.
template <class Q>
__device__ __forceinline__ void expert_gemm(const float* __restrict__ x, const uint8_t* __restrict__ w,
                                            const int* __restrict__ lists, float* __restrict__ y, int N, int K,
                                            int TOP_K, int list) {
    const int expert = blockIdx.y;
    const int* mine = lists + size_t(expert) * (list + 1);
    const int count = mine[0];
    if (count == 0) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int blocks = K / QK;
    const size_t row_bytes = size_t(blocks) * Q::BYTES;
#pragma unroll 1
    for (int r = 0; r < ROWS / 4; ++r) {
        const int n = blockIdx.x * ROWS + warp * (ROWS / 4) + r;
        const uint8_t* row = w + (size_t(expert) * N + n) * row_bytes;
        for (int s0 = 0; s0 < count; s0 += SLOT_TILE) {
            const int sn = min(SLOT_TILE, count - s0);
            int slot[SLOT_TILE];
            float acc[SLOT_TILE];
#pragma unroll
            for (int j = 0; j < SLOT_TILE; ++j) {
                slot[j] = j < sn ? mine[1 + s0 + j] : 0;
                acc[j] = 0.f;
            }
            for (int b = 0; b < blocks; ++b) {
                float v[8];
                Q::decode(row + size_t(b) * Q::BYTES, lane, v);
#pragma unroll
                for (int j = 0; j < SLOT_TILE; ++j) {
                    if (j < sn) {
                        const float* xr = x + size_t(slot[j] / TOP_K) * K + b * QK + 8 * lane;
                        const float4 x0 = *reinterpret_cast<const float4*>(xr);
                        const float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
                        acc[j] += v[0] * x0.x + v[1] * x0.y + v[2] * x0.z + v[3] * x0.w + v[4] * x1.x +
                                  v[5] * x1.y + v[6] * x1.z + v[7] * x1.w;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < SLOT_TILE; ++j) {
                if (j < sn) {
                    float a = acc[j];
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, o);
                    if (lane == 0) y[size_t(slot[j]) * N + n] = a;
                }
            }
        }
    }
}

// expert_gemm on tensor cores: a block of 128 threads takes 32 rows of one expert and
// 32 of its slots (grid: N / 32, experts, list / 32). Each step of 128 columns decodes
// the rows' half super-blocks to f16 in shared memory and gathers the slots'
// activations as f16 high and low halves, whose two products sum to the f32
// activation's within about 2^-22. Warp w takes rows 16 (w & 1) and slots 16 (w >> 1).
// K is a multiple of 256, N of 32.
namespace wm = nvcuda::wmma;
constexpr int TCR = 32, TCS = 32, TCK = 128, TCP = TCK + 8;
template <class Q>
__device__ __forceinline__ void expert_gemm_tc(const float* __restrict__ x, const uint8_t* __restrict__ w,
                                               const int* __restrict__ lists, float* __restrict__ y, int N,
                                               int K, int TOP_K, int list) {
    __shared__ __align__(32) half sw[TCR][TCP];
    __shared__ __align__(32) half sxh[TCS][TCP];
    __shared__ __align__(32) half sxl[TCS][TCP];
    __shared__ __align__(32) float out[4][16][16];
    __shared__ int slot[TCS];
    const int expert = blockIdx.y;
    const int* mine = lists + size_t(expert) * (list + 1);
    const int count = mine[0];
    const int s0 = blockIdx.z * TCS;
    if (s0 >= count) return;
    const int sn = min(TCS, count - s0);
    const int tid = threadIdx.x, warp = tid >> 5;
    if (tid < TCS) slot[tid] = tid < sn ? mine[1 + s0 + tid] : -1;
    const int n0 = blockIdx.x * TCR;
    const size_t row_bytes = size_t(K / QK) * Q::BYTES;
    const uint8_t* rows = w + (size_t(expert) * N + n0) * row_bytes;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.f);
    const int rw = (warp & 1) * 16, sw16 = (warp >> 1) * 16;
    __syncthreads();
    for (int kb = 0; kb < K / TCK; ++kb) {
        const int b = kb >> 1, half_ = kb & 1;
        // 32 rows x 16 eight-element pieces of this half block, four per thread.
#pragma unroll
        for (int i = tid; i < TCR * 16; i += 128) {
            const int r = i >> 4, piece = i & 15;
            float v[8];
            Q::decode(rows + size_t(r) * row_bytes + size_t(b) * Q::BYTES, half_ * 16 + piece, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) sw[r][piece * 8 + j] = __float2half(v[j]);
        }
        // 32 slots x 128 activations, 32 per thread.
        {
            const int si = tid >> 2, c = (tid & 3) * 32;
            const int sl = slot[si];
            const float* xr = x + size_t(sl < 0 ? 0 : sl / TOP_K) * K + kb * TCK + c;
#pragma unroll
            for (int j = 0; j < 32; j += 4) {
                const float4 v = sl < 0 ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(xr + j);
                const float vs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const half hi = __float2half(vs[e]);
                    sxh[si][c + j + e] = hi;
                    sxl[si][c + j + e] = __float2half(vs[e] - __half2float(hi));
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TCK; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
            wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> bf;
            wm::load_matrix_sync(a, &sw[rw][kk], TCP);
            wm::load_matrix_sync(bf, &sxh[sw16][kk], TCP);
            wm::mma_sync(acc, a, bf, acc);
            wm::load_matrix_sync(bf, &sxl[sw16][kk], TCP);
            wm::mma_sync(acc, a, bf, acc);
        }
        __syncthreads();
    }
    wm::store_matrix_sync(&out[warp][0][0], acc, 16, wm::mem_row_major);
    __syncwarp();
    const int lane = tid & 31;
    for (int i = lane; i < 256; i += 32) {
        const int r = i >> 4, c = i & 15;
        const int sl = slot[sw16 + c];
        if (sl >= 0) y[size_t(sl) * N + n0 + rw + r] = out[warp][r][c];
    }
}
}  // namespace iq

// Per format, the build's `<file stem>_native` for a decoded token,
// `<file stem>_native_grouped` and `<file stem>_native_tc` (tensor cores) for a chunk
// of prompt, and `<file stem>_native_dense2` to `_dense8` for a dense projection of two
// to eight tokens.
#define IQ_EXPERT_GEMV(NAME, FORMAT)                                                                         \
    extern "C" __global__ void __launch_bounds__(iq::THREADS)                                                \
        NAME(const float* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ ids,       \
             float* __restrict__ y, int N, int K, int TOP_K, int IDS_STRIDE, int IDS_OFFSET,                 \
             void* global_scratch, void* profile_scratch) {                                                   \
        (void)global_scratch;                                                                                \
        (void)profile_scratch;                                                                               \
        iq::expert_gemv<FORMAT>(x, w, ids, y, N, K, TOP_K, IDS_STRIDE, IDS_OFFSET);                          \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(iq::THREADS)                                                \
        NAME##_grouped(const float* __restrict__ x, const uint8_t* __restrict__ w,                            \
                       const int* __restrict__ lists, float* __restrict__ y, int N, int K, int TOP_K,         \
                       int list) {                                                                           \
        iq::expert_gemm<FORMAT>(x, w, lists, y, N, K, TOP_K, list);                                          \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(iq::THREADS)                                                \
        NAME##_tc(const float* __restrict__ x, const uint8_t* __restrict__ w, const int* __restrict__ lists,  \
                  float* __restrict__ y, int N, int K, int TOP_K, int list) {                                \
        iq::expert_gemm_tc<FORMAT>(x, w, lists, y, N, K, TOP_K, list);                                       \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(iq::THREADS)                                                \
        NAME##_dense2(const float* __restrict__ x, const uint8_t* __restrict__ w, float* __restrict__ y,      \
                      int N, int K) {                                                                        \
        iq::dense_gemv<FORMAT, 2>(x, w, y, N, K);                                                            \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(iq::THREADS)                                                \
        NAME##_dense3(const float* __restrict__ x, const uint8_t* __restrict__ w, float* __restrict__ y,      \
                      int N, int K) {                                                                        \
        iq::dense_gemv<FORMAT, 3>(x, w, y, N, K);                                                            \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(iq::THREADS)                                                \
        NAME##_dense4(const float* __restrict__ x, const uint8_t* __restrict__ w, float* __restrict__ y,      \
                      int N, int K) {                                                                        \
        iq::dense_gemv<FORMAT, 4>(x, w, y, N, K);                                                            \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(iq::THREADS)                                                \
        NAME##_dense5(const float* __restrict__ x, const uint8_t* __restrict__ w, float* __restrict__ y,      \
                      int N, int K) {                                                                        \
        iq::dense_gemv<FORMAT, 5>(x, w, y, N, K);                                                            \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(iq::THREADS)                                                \
        NAME##_dense6(const float* __restrict__ x, const uint8_t* __restrict__ w, float* __restrict__ y,      \
                      int N, int K) {                                                                        \
        iq::dense_gemv<FORMAT, 6>(x, w, y, N, K);                                                            \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(iq::THREADS)                                                \
        NAME##_dense7(const float* __restrict__ x, const uint8_t* __restrict__ w, float* __restrict__ y,      \
                      int N, int K) {                                                                        \
        iq::dense_gemv<FORMAT, 7>(x, w, y, N, K);                                                            \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(iq::THREADS)                                                \
        NAME##_dense8(const float* __restrict__ x, const uint8_t* __restrict__ w, float* __restrict__ y,      \
                      int N, int K) {                                                                        \
        iq::dense_gemv<FORMAT, 8>(x, w, y, N, K);                                                            \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(iq::THREADS)                                                \
        NAME##_gateup(const float* __restrict__ x, const uint8_t* __restrict__ wg,                            \
                      const uint8_t* __restrict__ wu, const float* __restrict__ ids, float* __restrict__ act, \
                      int N, int K, int TOP_K, float limit) {                                                \
        iq::expert_gateup<FORMAT>(x, wg, wu, ids, act, N, K, TOP_K, limit);                                  \
    }
