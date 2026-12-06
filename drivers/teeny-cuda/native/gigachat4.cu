// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// GigaChat4's own kernels for a chunk of T tokens (T = 1 decoding): dense projections,
// norms, routing, the Gated DeltaNet scan, YaRN RoPE, the DSA indexer and the absorbed
// multi-head latent attention. Per-token rows are contiguous: row t of a [T][n]
// buffer starts at t * n. Each follows teeny-llm's CPU reference
// (models/gigachat4/reference.rs), which follows llama.cpp's gigachat4 graph; the
// host loads this module and resolves the kernels by name. `gigachat4_native` is the
// entry the build's metadata names and does nothing.
//
// Shapes are GigaChat4's and fixed here: the host checks them against the GGUF.

#include <cstdint>
#include <cuda_fp16.h>
#include <mma.h>

namespace {
constexpr int SV = 128;       // GDN key/value head dimension
constexpr int K_HEADS = 16;   // GDN key heads
constexpr int V_HEADS = 32;   // GDN value heads
constexpr int KEY_DIM = K_HEADS * SV;
constexpr int VALUE_DIM = V_HEADS * SV;
constexpr int CONV_DIM = 2 * KEY_DIM + VALUE_DIM;
constexpr int CONV_K = 4;

constexpr int LAT = 512;      // MLA kv_lora
constexpr int ROPE = 64;      // MLA rope dims
constexpr int NOPE = 128;     // MLA no-rope query part
constexpr int HEAD_K = NOPE + ROPE;
constexpr int HEAD_V = 128;
constexpr int CACHE_ROW = LAT + ROPE;
// Scores a block keeps for one head: the most positions an attention layer reads,
// the DSA indexer's top-k.
constexpr int MAX_SEEN = 2048;
constexpr int IDX_HEADS = 64;  // DSA indexer heads
constexpr int IDX_DIM = 128;   // and their dimension

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ float softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// The sum over a block of 128 threads, returned to every thread.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
}
}  // namespace

extern "C" __global__ void gigachat4_native() {}

// Tokens a dense projection's warp takes per pass over its weight row.
constexpr int TT = 16;

// gigachat4_gemv_q8 for TN decoded tokens: no per-token accumulators to carry beyond
// TN. 16 quants a lane, so each warp load is 512 bytes and several are in flight: a
// 4-byte load at a time left the row's reads bound by their latency.
template <int TN>
__device__ __forceinline__ void gemv_q8_wide(const int* __restrict__ qr, const float* __restrict__ sr,
                                             const float* __restrict__ x, float* __restrict__ y,
                                             int N, int K, int n, int lane) {
    float acc[TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) acc[t] = 0.f;
    const int K512 = K & ~511;
#pragma unroll 4
    for (int k0 = 0; k0 < K512; k0 += 512) {
        const int k = k0 + 16 * lane;
        const int4 w = __ldg(reinterpret_cast<const int4*>(qr + k / 4));
        const float d = __ldg(sr + k / 32);
        const int ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + size_t(t) * K + k);
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 xv = xp[j];
                a += float(int8_t(ws[j])) * xv.x + float(int8_t(ws[j] >> 8)) * xv.y +
                     float(int8_t(ws[j] >> 16)) * xv.z + float(int8_t(ws[j] >> 24)) * xv.w;
            }
            acc[t] += d * a;
        }
    }
    for (int k0 = K512; k0 < K; k0 += 128) {
        const int k = k0 + 4 * lane;
        const int w = __ldg(qr + k / 4);
        const float d = __ldg(sr + k / 32);
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            const float4 xv = *reinterpret_cast<const float4*>(x + size_t(t) * K + k);
            acc[t] += d * (float(int8_t(w)) * xv.x + float(int8_t(w >> 8)) * xv.y +
                           float(int8_t(w >> 16)) * xv.z + float(int8_t(w >> 24)) * xv.w);
        }
    }
#pragma unroll
    for (int t = 0; t < TN; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[size_t(t) * N + n] = v;
    }
}

// Y = X W^T for a dense weight stored as int8 rows and one f32 scale per 32 (Q8_0's
// values, re-laid at load so the quants are aligned): q [N][K], s [N][K / 32];
// X [T][K], Y [T][N]. A warp per row, four rows per block of 128; grid N / 4. Each
// pass reads the row once for TT tokens. K is a multiple of 128.
extern "C" __global__ void __launch_bounds__(128) gigachat4_gemv_q8(
    const int8_t* __restrict__ q, const float* __restrict__ s, const float* __restrict__ x,
    float* __restrict__ y, int N, int K, int T) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= N) return;
    if (gridDim.y > 1) {
        // A token per block row (grid y = T): a small N gives too few warps to carry
        // several tokens each, and the weights come from L2 after the first.
        x += size_t(blockIdx.y) * K;
        y += size_t(blockIdx.y) * N;
        T = 1;
    }
    const int* qr = reinterpret_cast<const int*>(q + size_t(n) * K);
    const float* sr = s + size_t(n) * (K / 32);
    if (T == 1) return gemv_q8_wide<1>(qr, sr, x, y, N, K, n, lane);
    // A speculative step's two or three tokens, or a batch's four sequences: the same
    // wide loads, each token summed in the same order as alone, so their logits match
    // a lone decode's.
    if (T == 2) return gemv_q8_wide<2>(qr, sr, x, y, N, K, n, lane);
    if (T == 3) return gemv_q8_wide<3>(qr, sr, x, y, N, K, n, lane);
    if (T == 4) return gemv_q8_wide<4>(qr, sr, x, y, N, K, n, lane);
    // Batched speculative steps: up to eight tokens at a time, each summed as alone.
    if (T <= 4 * 8) {
        for (int t0 = 0; t0 < T; t0 += 8) {
            const float* xt = x + size_t(t0) * K;
            float* yt = y + size_t(t0) * N;
            switch (min(8, T - t0)) {
                case 1: gemv_q8_wide<1>(qr, sr, xt, yt, N, K, n, lane); break;
                case 2: gemv_q8_wide<2>(qr, sr, xt, yt, N, K, n, lane); break;
                case 3: gemv_q8_wide<3>(qr, sr, xt, yt, N, K, n, lane); break;
                case 4: gemv_q8_wide<4>(qr, sr, xt, yt, N, K, n, lane); break;
                case 5: gemv_q8_wide<5>(qr, sr, xt, yt, N, K, n, lane); break;
                case 6: gemv_q8_wide<6>(qr, sr, xt, yt, N, K, n, lane); break;
                case 7: gemv_q8_wide<7>(qr, sr, xt, yt, N, K, n, lane); break;
                default: gemv_q8_wide<8>(qr, sr, xt, yt, N, K, n, lane); break;
            }
        }
        return;
    }
    for (int t0 = 0; t0 < T; t0 += TT) {
        const int tn = min(TT, T - t0);
        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.f;
        // Lane l takes four quants at 4l of each 128: one 32-block per eight lanes.
        for (int k0 = 0; k0 < K; k0 += 128) {
            const int k = k0 + 4 * lane;
            const int w = __ldg(qr + k / 4);
            const float d = __ldg(sr + k / 32);
            const float w0 = d * float(int8_t(w)), w1 = d * float(int8_t(w >> 8)),
                        w2 = d * float(int8_t(w >> 16)), w3 = d * float(int8_t(w >> 24));
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t < tn) {
                    const float4 xv = *reinterpret_cast<const float4*>(x + size_t(t0 + t) * K + k);
                    acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t < tn) {
                const float v = warp_sum(acc[t]);
                if (lane == 0) y[size_t(t0 + t) * N + n] = v;
            }
        }
    }
}

// gigachat4_gemv_q8 for a chunk of prompt, on tensor cores: a block of 128 threads
// takes 32 rows and up to 64 tokens. Each 32-wide step of K dequantises the rows to
// f16 (an int8 times its scale: f16's rounding is far below Q8_0's) and splits the
// activations into f16 high and low halves, so the two products sum to the f32
// activation's within about 2^-22. Warp w takes rows 16 (w & 1) and tokens 32 (w >> 1).
// Grid: (ceil(N / 32), ceil(T / 64)), blockIdx.y the block of 64 tokens.
namespace wm = nvcuda::wmma;
constexpr int TC_ROWS = 32, TC_TOK = 64, TC_K = 32, TC_PAD = TC_K + 8;
extern "C" __global__ void __launch_bounds__(128) gigachat4_gemm_q8(
    const int8_t* __restrict__ q, const float* __restrict__ s, const float* __restrict__ x,
    float* __restrict__ y, int N, int K, int T) {
    __shared__ __align__(32) half sw[TC_ROWS][TC_PAD];
    __shared__ __align__(32) half sxh[TC_TOK][TC_PAD];
    __shared__ __align__(32) half sxl[TC_TOK][TC_PAD];
    __shared__ __align__(32) float out[4][16][32];
    const int tid = threadIdx.x, warp = tid >> 5;
    const int n0 = blockIdx.x * TC_ROWS;
    x += size_t(blockIdx.y) * TC_TOK * K;
    y += size_t(blockIdx.y) * TC_TOK * N;
    T = min(T - int(blockIdx.y) * TC_TOK, TC_TOK);
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2];
    wm::fill_fragment(acc[0], 0.f);
    wm::fill_fragment(acc[1], 0.f);
    for (int k0 = 0; k0 < K; k0 += TC_K) {
        // Rows: 32 x 32 quants, eight per thread.
        {
            const int r = tid >> 2, c = (tid & 3) * 8;
            const int n = n0 + r;
            if (n < N) {
                const float d = s[size_t(n) * (K / 32) + k0 / 32];
                const int2 w = *reinterpret_cast<const int2*>(q + size_t(n) * K + k0 + c);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sw[r][c + i] = __float2half(d * float(int8_t(w.x >> (8 * i))));
                    sw[r][c + 4 + i] = __float2half(d * float(int8_t(w.y >> (8 * i))));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) sw[r][c + i] = __float2half(0.f);
            }
        }
        // Activations: 64 x 32, sixteen per thread.
        {
            const int t = tid >> 1, c = (tid & 1) * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float v = t < T ? x[size_t(t) * K + k0 + c + i] : 0.f;
                const half hi = __float2half(v);
                sxh[t][c + i] = hi;
                sxl[t][c + i] = __float2half(v - __half2float(hi));
            }
        }
        __syncthreads();
        const int rw = (warp & 1) * 16, tw = (warp >> 1) * 32;
#pragma unroll
        for (int kk = 0; kk < TC_K; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
            wm::load_matrix_sync(a, &sw[rw][kk], TC_PAD);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                wm::load_matrix_sync(b, &sxh[tw + 16 * j][kk], TC_PAD);
                wm::mma_sync(acc[j], a, b, acc[j]);
                wm::load_matrix_sync(b, &sxl[tw + 16 * j][kk], TC_PAD);
                wm::mma_sync(acc[j], a, b, acc[j]);
            }
        }
        __syncthreads();
    }
    // Rows x tokens to y [T][N], skipping padding.
    const int rw = (warp & 1) * 16, tw = (warp >> 1) * 32;
#pragma unroll
    for (int j = 0; j < 2; ++j) wm::store_matrix_sync(&out[warp][0][16 * j], acc[j], 32, wm::mem_row_major);
    __syncwarp();
    const int lane = tid & 31;
    for (int i = lane; i < 16 * 32; i += 32) {
        const int r = i >> 5, t = i & 31;
        const int n = n0 + rw + r, tok = tw + t;
        if (n < N && tok < T) y[size_t(tok) * N + n] = out[warp][r][t];
    }
}

// Y = X W^T for an f32 weight [N][K]; as gigachat4_gemv_q8.
extern "C" __global__ void __launch_bounds__(128) gigachat4_gemv_f32(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int N, int K, int T) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= N) return;
    const float* wr = w + size_t(n) * K;
    for (int t0 = 0; t0 < T; t0 += TT) {
        const int tn = min(TT, T - t0);
        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.f;
        for (int k = 4 * lane; k < K; k += 128) {
            const float4 a = *reinterpret_cast<const float4*>(wr + k);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t < tn) {
                    const float4 b = *reinterpret_cast<const float4*>(x + size_t(t0 + t) * K + k);
                    acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t < tn) {
                const float v = warp_sum(acc[t]);
                if (lane == 0) y[size_t(t0 + t) * N + n] = v;
            }
        }
    }
}

// GigaChat4's gated RMS norm of each row (build_gated_norm), times `mult`:
// r = rms(x) w * 2 sigmoid(down(silu(up(rms(x) w)))). up: [GATE_RANK][dim], down:
// [dim][GATE_RANK]. With `residual` set, residual += r and `out` is unused; else
// out = r. Row t of x starts at t * in_stride, of out and residual at t * out_stride.
// A block of 256 threads per row; dim <= 4096.
constexpr int GATE_RANK = 16;
extern "C" __global__ void __launch_bounds__(256) gigachat4_gated_norm(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ up,
    const float* __restrict__ down, float* __restrict__ out, float* __restrict__ residual, int dim,
    float eps, float mult, int in_stride, int out_stride) {
    __shared__ float nx[4096];
    __shared__ float act[GATE_RANK];
    __shared__ float red[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    x += size_t(blockIdx.x) * in_stride;
    if (residual) residual += size_t(blockIdx.x) * out_stride;
    else out += size_t(blockIdx.x) * out_stride;
    float ss = 0.f;
    for (int i = tid; i < dim; i += 256) ss += x[i] * x[i];
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float r = rsqrtf(tot / float(dim) + eps);
    for (int i = tid; i < dim; i += 256) nx[i] = x[i] * r * w[i];
    __syncthreads();
    for (int g = warp; g < GATE_RANK; g += 8) {
        const float* ur = up + size_t(g) * dim;
        float d = 0.f;
        for (int i = lane; i < dim; i += 32) d += ur[i] * nx[i];
        d = warp_sum(d);
        if (lane == 0) act[g] = silu(d);
    }
    __syncthreads();
    for (int i = tid; i < dim; i += 256) {
        float g = 0.f;
#pragma unroll
        for (int j = 0; j < GATE_RANK; ++j) g += down[i * GATE_RANK + j] * act[j];
        const float v = nx[i] * 2.f * sigmoid(g) * mult;
        if (residual) residual[i] += v;
        else out[i] = v;
    }
}

// gigachat4_gated_norm for a few rows, spread over many blocks: one block alone is
// bound by its own memory latency on the 2 * GATE_RANK * dim weights. Block (g, t) of
// gigachat4_gated_norm_gate leaves silu(up[g] . rms(x_t) w) in act[t][g];
// gigachat4_gated_norm_apply's block (c, t) then writes columns 256 c .. of row t.
// Both recompute the row's rms, a read of dim floats.
__device__ __forceinline__ float gn_rms(const float* x, int dim, float eps, float* red) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float ss = 0.f;
    for (int i = tid; i < dim; i += 256) ss += x[i] * x[i];
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    return rsqrtf(tot / float(dim) + eps);
}

extern "C" __global__ void __launch_bounds__(256) gigachat4_gated_norm_gate(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ up,
    float* __restrict__ act, int dim, float eps, int in_stride) {
    __shared__ float red[8];
    const int g = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    x += size_t(t) * in_stride;
    const float r = gn_rms(x, dim, eps, red);
    const float* ur = up + size_t(g) * dim;
    float d = 0.f;
    for (int i = tid; i < dim; i += 256) d += ur[i] * x[i] * r * w[i];
    d = warp_sum(d);
    __syncthreads();
    if (lane == 0) red[warp] = d;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += red[i];
        act[t * GATE_RANK + g] = silu(tot);
    }
}

extern "C" __global__ void __launch_bounds__(256) gigachat4_gated_norm_apply(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ down,
    const float* __restrict__ act, float* __restrict__ out, float* __restrict__ residual, int dim,
    float eps, float mult, int in_stride, int out_stride) {
    __shared__ float red[8];
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    x += size_t(t) * in_stride;
    const float r = gn_rms(x, dim, eps, red);
    if (i >= dim) return;
    const float* a = act + t * GATE_RANK;
    float g = 0.f;
#pragma unroll
    for (int j = 0; j < GATE_RANK; ++j) g += down[i * GATE_RANK + j] * a[j];
    const float v = x[i] * r * w[i] * 2.f * sigmoid(g) * mult;
    if (residual) residual[size_t(t) * out_stride + i] += v;
    else out[size_t(t) * out_stride + i] = v;
}

// Sigmoid routing (build_moe_ffn) of token blockIdx.x: the `top` experts by
// sigmoid(logit) + bias, then their unbiased probabilities, normalised when `norm`,
// times `scale`. A block of 256 threads per token, experts <= 256. ids as floats, the
// expert projections' format; logits [T][experts], ids and wts [T][top].
extern "C" __global__ void __launch_bounds__(256) gigachat4_route(
    const float* __restrict__ logits, const float* __restrict__ bias, float* __restrict__ ids,
    float* __restrict__ wts, int experts, int top, float scale, int norm) {
    __shared__ float key[256];
    __shared__ float prob[256];
    __shared__ int pick[32];
    const int t = threadIdx.x;
    logits += size_t(blockIdx.x) * experts;
    ids += size_t(blockIdx.x) * top;
    wts += size_t(blockIdx.x) * top;
    if (t < experts) {
        prob[t] = sigmoid(logits[t]);
        key[t] = prob[t] + bias[t];
    }
    __syncthreads();
    if (t < 32) {
        // One warp: `top` rounds of argmax, lowest index first on ties.
        for (int r = 0; r < top; ++r) {
            float best = -INFINITY;
            int bi = 0x7FFFFFFF;
            for (int e = t; e < experts; e += 32) {
                if (key[e] > best) { best = key[e]; bi = e; }
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float ob = __shfl_xor_sync(0xFFFFFFFFu, best, o);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
            }
            if (t == 0) { pick[r] = bi; key[bi] = -INFINITY; }
            __syncwarp();
        }
        if (t == 0) {
            float sum = 0.f;
            for (int r = 0; r < top; ++r) sum += prob[pick[r]];
            sum = norm ? fmaxf(sum, 6.1035156e-5f) : 1.f;
            for (int r = 0; r < top; ++r) {
                ids[r] = float(pick[r]);
                wts[r] = prob[pick[r]] / sum * scale;
            }
        }
    }
}

// out = silu(min(g, limit)) * clamp(u, -limit, limit) (ggml_swiglu_clamp).
extern "C" __global__ void gigachat4_swiglu(const float* __restrict__ g, const float* __restrict__ u,
                                            float* __restrict__ out, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = silu(fminf(g[i], limit)) * fminf(fmaxf(u[i], -limit), limit);
}

// out[t][i] += sum_s wts[t][s] * down[t * slots + s][i]: the routed experts into the
// shared expert's. Grid (n / 256, T).
extern "C" __global__ void gigachat4_moe_combine(float* __restrict__ out, const float* __restrict__ down,
                                                 const float* __restrict__ wts, int n, int slots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t t = blockIdx.y;
    out += t * n;
    down += t * slots * n;
    wts += t * slots;
    float s = out[i];
    for (int k = 0; k < slots; ++k) s += wts[k] * down[size_t(k) * n + i];
    out[i] = s;
}

// Each expert's routed slots, for the grouped expert projections: lists [experts][1 +
// list], a count then the slot numbers in order. ids [slots] as floats. A thread per
// expert, so the lists come out in slot order.
extern "C" __global__ void gigachat4_expert_lists(const float* __restrict__ ids, int slots, int experts,
                                                  int list, int* __restrict__ lists) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= experts) return;
    int* mine = lists + size_t(e) * (list + 1);
    int c = 0;
    for (int s = 0; s < slots; ++s)
        if (int(ids[s]) == e && c < list) mine[1 + c++] = s;
    mine[0] = c;
}

// x = cap tanh(x / cap), the final logits' softcap.
extern "C" __global__ void gigachat4_softcap(float* __restrict__ x, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// T GDN tokens for one value head per block of 128 (SV) threads; grid V_HEADS.
//
// The convolution reads the last CONV_K - 1 inputs before the chunk from `ring_in`
// ([CONV_K - 1][CONV_DIM], oldest first, zero at the start) and writes the chunk's
// last ones to `ring_out`; the host swaps the two each chunk. Two value heads share a
// key head, so both blocks write its channels to `ring_out`, the same values, and
// neither reads it. Thread j owns its q, k and v channel j.
//
// The state of head h is stored column-major for thread j's row: m[h][i][j] = S[j][i],
// so the 128 threads' loads at one i are contiguous.
//
// qkv [T][CONV_DIM]; z [T][VALUE_DIM]; beta, alpha [T][V_HEADS]; dt, a: V_HEADS;
// conv_w: [CONV_DIM][CONV_K]; norm_w: SV; y [T][VALUE_DIM], normed and gated, ready
// for ssm_out.
extern "C" __global__ void __launch_bounds__(SV) gigachat4_gdn_chunk(
    const float* __restrict__ qkv, const float* __restrict__ z, const float* __restrict__ beta,
    const float* __restrict__ alpha, const float* __restrict__ dt, const float* __restrict__ a,
    const float* __restrict__ conv_w, const float* __restrict__ norm_w, const float* __restrict__ ring_in,
    float* __restrict__ ring_out, float* __restrict__ state, float* __restrict__ y, int T, float eps) {
    __shared__ float red[4];
    __shared__ float sq[SV], sk[SV];
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const int kh = h / (V_HEADS / K_HEADS);
    const int chans[3] = {kh * SV + j, KEY_DIM + kh * SV + j, 2 * KEY_DIM + h * SV + j};
    // Input i of the chunk (i >= -(CONV_K - 1)) of channel ch.
    auto input = [&](int i, int ch) {
        return i < 0 ? ring_in[(i + CONV_K - 1) * CONV_DIM + ch] : qkv[size_t(i) * CONV_DIM + ch];
    };
    float wconv[3][CONV_K];
#pragma unroll
    for (int c = 0; c < 3; ++c)
#pragma unroll
        for (int i = 0; i < CONV_K; ++i) wconv[c][i] = conv_w[chans[c] * CONV_K + i];
    const float bn = rsqrtf(float(SV));
    const float dth = dt[h], ah = a[h], nw = norm_w[j];
    float* m = state + size_t(h) * SV * SV + j;
    for (int t = 0; t < T; ++t) {
        float mixed[3];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < CONV_K; ++i) s += input(t - (CONV_K - 1) + i, chans[c]) * wconv[c][i];
            mixed[c] = silu(s);
        }
        // ggml's GDN L2 norm, x / sqrt(sum x^2 + eps), on the query and key heads.
        const float q = mixed[0] * rsqrtf(block_sum(mixed[0] * mixed[0], red) + 1e-6f);
        const float k = mixed[1] * rsqrtf(block_sum(mixed[1] * mixed[1], red) + 1e-6f);
        sq[j] = q;
        sk[j] = k;
        __syncthreads();
        const float b = sigmoid(beta[t * V_HEADS + h]);
        const float decay = expf(softplus(alpha[t * V_HEADS + h] + dth) * ah);
        float kv = 0.f;
        for (int i = 0; i < SV; ++i) kv += m[i * SV] * decay * sk[i];
        const float delta = (mixed[2] - kv) * b;
        float out = 0.f;
        for (int i = 0; i < SV; ++i) {
            const float s = m[i * SV] * decay + sk[i] * delta;
            m[i * SV] = s;
            out += s * sq[i];
        }
        out *= bn;
        // rms(ssm_norm) per head, then 2 sigmoid(z).
        const float r = rsqrtf(block_sum(out * out, red) / float(SV) + eps);
        y[size_t(t) * VALUE_DIM + h * SV + j] = out * r * nw * 2.f * sigmoid(z[size_t(t) * VALUE_DIM + h * SV + j]);
        __syncthreads();  // sq and sk are rewritten by the next token
    }
#pragma unroll
    for (int c = 0; c < 3; ++c)
#pragma unroll
        for (int i = 0; i < CONV_K - 1; ++i) ring_out[i * CONV_DIM + chans[c]] = input(T - (CONV_K - 1) + i, chans[c]);
}

// The YaRN angle of rotated pair `i` at `pos` (Config::rope_theta).
__device__ __forceinline__ float yarn_theta(int i, int pos, float base, float scale, float corr0, float corr1) {
    const float extrap = float(pos) * powf(base, -2.f * float(i) / float(ROPE));
    const float interp = scale * extrap;
    const float t = (float(i) - corr0) / fmaxf(corr1 - corr0, 0.001f);
    const float ramp = 1.f - fminf(fmaxf(t, 0.f), 1.f);
    return interp * (1.f - ramp) + extrap * ramp;
}

// The indexer's rotation (LLAMA_ROPE_TYPE_NEOX over the first ROPE of each row):
// element i pairs with i + ROPE / 2. Grid (rows, T): row r of token t starts at
// t * tstride + r * stride, at position pos0 + t. ROPE / 2 threads.
extern "C" __global__ void gigachat4_rope_neox(float* __restrict__ v, int stride, int tstride, int pos0,
                                               float base, float scale, float corr0, float corr1) {
    const int i = threadIdx.x;
    float* row = v + size_t(blockIdx.y) * tstride + size_t(blockIdx.x) * stride;
    float s, c;
    sincosf(yarn_theta(i, pos0 + blockIdx.y, base, scale, corr0, corr1), &s, &c);
    const float x0 = row[i], x1 = row[i + ROPE / 2];
    row[i] = x0 * c - x1 * s;
    row[i + ROPE / 2] = x0 * s + x1 * c;
}

// The indexer key of token blockIdx.x (position pos0 + t): rms(k) w with eps 1e-6,
// NEOX-rotated. k [T][IDX_DIM], out [T][IDX_DIM] in f16: the keys only rank positions,
// and at a million positions their cache must fit beside the weights. A block of
// IDX_DIM threads per token.
extern "C" __global__ void __launch_bounds__(IDX_DIM) gigachat4_idx_key(
    const float* __restrict__ k, const float* __restrict__ w, __half* __restrict__ out, int pos0, float base,
    float scale, float corr0, float corr1) {
    __shared__ float red[4];
    __shared__ float row[IDX_DIM];
    const int i = threadIdx.x;
    k += size_t(blockIdx.x) * IDX_DIM;
    out += size_t(blockIdx.x) * IDX_DIM;
    const float v = k[i];
    row[i] = v * rsqrtf(block_sum(v * v, red) / float(IDX_DIM) + 1e-6f) * w[i];
    __syncthreads();
    if (i < ROPE / 2) {
        float s, c;
        sincosf(yarn_theta(i, pos0 + blockIdx.x, base, scale, corr0, corr1), &s, &c);
        const float x0 = row[i], x1 = row[i + ROPE / 2];
        out[i] = __float2half(x0 * c - x1 * s);
        out[i + ROPE / 2] = __float2half(x0 * s + x1 * c);
    } else if (i >= ROPE) {
        out[i] = __float2half(row[i]);
    }
}

// For token t = blockIdx.x, which sees n = pos0 + t + 1 positions, the positions of
// its `k` highest scores, in no order, into sel [T][k]: a radix select of the k-th
// largest key, then everything above it and enough of its ties. Tokens that see no
// more than k positions are skipped. A block of 1024 threads per token.
__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The radix select of one block of 1024 threads over n scores; sel gets idx[i] (or i
// without idx) of the k largest.
__device__ void topk_block(const float* __restrict__ score, const int* __restrict__ idx, int n, int k,
                           int* __restrict__ sel) {
    __shared__ int count;
    __shared__ int taken;
    __shared__ int hist[256];
    __shared__ uint32_t pick;
    __shared__ int left;
    // A radix select, eight bits a pass: each pass counts the next digit of the keys
    // that share the digits found so far, and takes the digit where the k-th falls.
    uint32_t prefix = 0, mask = 0;
    int need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += 1024) {
            const uint32_t key = order_key(score[i]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            // Warp 0 scans from the top digit: each lane sums eight bins.
            const int lane = threadIdx.x;
            int mine = 0;
            for (int b = 0; b < 8; ++b) mine += hist[255 - 8 * lane - b];
            // Inclusive count of keys in this lane's bins and above.
            int incl = mine;
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xFFFFFFFFu, incl, o);
                if (lane >= o) incl += v;
            }
            const int excl = incl - mine;
            if (excl < need && incl >= need) {
                int above = excl;
                for (int b = 0; b < 8; ++b) {
                    const int d = 255 - 8 * lane - b, h = hist[d];
                    if (above + h >= need) {
                        pick = uint32_t(d);
                        left = need - above;
                        break;
                    }
                    above += h;
                }
            }
        }
        __syncthreads();
        prefix |= pick << shift;
        mask |= 255u << shift;
        need = left;
        __syncthreads();
    }
    // `prefix` is the k-th largest key; `need` of its ties complete the k.
    if (threadIdx.x == 0) { count = 0; taken = 0; }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += 1024) {
        const uint32_t key = order_key(score[i]);
        if (key > prefix) {
            sel[atomicAdd(&count, 1)] = idx ? idx[i] : i;
        } else if (key == prefix) {
            const int t = atomicAdd(&taken, 1);
            // Ties fill the slots after the k - need strictly greater ones.
            if (t < need) sel[k - need + t] = idx ? idx[i] : i;
        }
    }
}

extern "C" __global__ void __launch_bounds__(1024) gigachat4_topk(const float* __restrict__ score, int pos0,
                                                                  int sstride, int k, int* __restrict__ sel) {
    const int n = pos0 + blockIdx.x + 1;
    if (n <= k) return;
    topk_block(score + size_t(blockIdx.x) * sstride, nullptr, n, k, sel + size_t(blockIdx.x) * k);
}

// gigachat4_topk for a few decoded tokens over many positions, where one block per
// token is bound by its own reads. topk_hist (grid [blocks, T], 256 threads) counts
// the scores' top TOPK_BITS bits into hist [T][TOPK_BINS]; topk_cut (grid T) finds the
// bin holding the k-th; topk_gather (grid [blocks, T]) keeps the scores from that bin
// up in cand [T][TOPK_CAP], and topk_cand (grid T) selects among them, or among all
// the scores when more than TOPK_CAP tie at the cut. tops [T][2]: the cut, the count.
constexpr int TOPK_BITS = 12, TOPK_BINS = 1 << TOPK_BITS, TOPK_CAP = 32768;
extern "C" __global__ void __launch_bounds__(256) gigachat4_topk_hist(const float* __restrict__ score, int pos0,
                                                                     int sstride, int k, int* __restrict__ hist) {
    __shared__ int h[TOPK_BINS];
    const int t = blockIdx.y, n = pos0 + t + 1;
    if (n <= k) return;
    for (int i = threadIdx.x; i < TOPK_BINS; i += 256) h[i] = 0;
    __syncthreads();
    score += size_t(t) * sstride;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256)
        atomicAdd(&h[order_key(score[i]) >> (32 - TOPK_BITS)], 1);
    __syncthreads();
    hist += size_t(t) * TOPK_BINS;
    for (int i = threadIdx.x; i < TOPK_BINS; i += 256)
        if (h[i]) atomicAdd(&hist[i], h[i]);
}

extern "C" __global__ void __launch_bounds__(1024) gigachat4_topk_cut(int pos0, int k, int* __restrict__ hist,
                                                                     int* __restrict__ tops) {
    __shared__ int part[1024];
    const int t = blockIdx.x, n = pos0 + t + 1, tid = threadIdx.x;
    hist += size_t(t) * TOPK_BINS;
    // Thread i sums the bins 4i .. 4i + 3, counted from the top.
    constexpr int PER = TOPK_BINS / 1024;
    int mine = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) mine += hist[TOPK_BINS - 1 - PER * tid - j];
    part[tid] = mine;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int v = tid >= o ? part[tid - o] : 0;
        __syncthreads();
        part[tid] += v;
        __syncthreads();
    }
    const int incl = part[tid], excl = incl - mine;
    if (n > k && excl < k && incl >= k) {
        int above = excl;
        for (int j = 0; j < PER; ++j) {
            const int d = TOPK_BINS - 1 - PER * tid - j;
            above += hist[d];
            if (above >= k) {
                tops[2 * t] = d;
                break;
            }
        }
    }
    if (tid == 0) tops[2 * t + 1] = 0;
    __syncthreads();
    // Leave the counts zeroed for the next token.
#pragma unroll
    for (int j = 0; j < PER; ++j) hist[PER * tid + j] = 0;
}

extern "C" __global__ void __launch_bounds__(256) gigachat4_topk_gather(const float* __restrict__ score, int pos0,
                                                                       int sstride, int k, const int* __restrict__ tops_in,
                                                                       int* __restrict__ tops, float* __restrict__ cand,
                                                                       int* __restrict__ cidx) {
    const int t = blockIdx.y, n = pos0 + t + 1;
    if (n <= k) return;
    const uint32_t cut = uint32_t(tops_in[2 * t]);
    score += size_t(t) * sstride;
    cand += size_t(t) * TOPK_CAP;
    cidx += size_t(t) * TOPK_CAP;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const float v = score[i];
        if ((order_key(v) >> (32 - TOPK_BITS)) >= cut) {
            const int at = atomicAdd(&tops[2 * t + 1], 1);
            if (at < TOPK_CAP) {
                cand[at] = v;
                cidx[at] = i;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(1024) gigachat4_topk_cand(const float* __restrict__ score, int pos0,
                                                                     int sstride, int k, const int* __restrict__ tops,
                                                                     const float* __restrict__ cand,
                                                                     const int* __restrict__ cidx, int* __restrict__ sel) {
    const int t = blockIdx.x, n = pos0 + t + 1;
    if (n <= k) return;
    const int c = tops[2 * t + 1];
    sel += size_t(t) * k;
    if (c <= TOPK_CAP)
        topk_block(cand + size_t(t) * TOPK_CAP, cidx + size_t(t) * TOPK_CAP, c, k, sel);
    else
        topk_block(score + size_t(t) * sstride, nullptr, n, k, sel);
}

// YaRN rotation of consecutive pairs (LLAMA_ROPE_TYPE_NORM), in place. Grid (rows,
// T): row r of token t starts at t * tstride + r * stride + offset, at position
// pos0 + t. ROPE / 2 threads.
extern "C" __global__ void gigachat4_rope(float* __restrict__ v, int stride, int offset, int tstride, int pos0,
                                          float base, float scale, float corr0, float corr1) {
    const int i = threadIdx.x;
    float* pair = v + size_t(blockIdx.y) * tstride + size_t(blockIdx.x) * stride + offset + 2 * i;
    float s, c;
    sincosf(yarn_theta(i, pos0 + blockIdx.y, base, scale, corr0, corr1), &s, &c);
    const float x0 = pair[0], x1 = pair[1];
    pair[0] = x0 * c - x1 * s;
    pair[1] = x0 * s + x1 * c;
}

// ---- A prompt chunk's MLA on tensor cores: gigachat4_mla split in three. ----

// The absorbed queries of token t = blockIdx.y, head blockIdx.x: qa [T][heads][CACHE_ROW]
// = wk_b^T q_nope, then the rotated q_rope. 128 threads.
extern "C" __global__ void __launch_bounds__(128) gigachat4_mla_absorb(const float* __restrict__ q,
                                                                       const float* __restrict__ wk_b,
                                                                       float* __restrict__ qa) {
    const int h = blockIdx.x, heads = gridDim.x;
    const size_t t = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* qh = q + (t * heads + h) * HEAD_K;
    float* out = qa + (t * heads + h) * CACHE_ROW;
    for (int ci = warp; ci < LAT; ci += 4) {
        const float* w = wk_b + (size_t(h) * LAT + ci) * NOPE;
        float s = 0.f;
        for (int e = lane; e < NOPE; e += 32) s += w[e] * qh[e];
        s = warp_sum(s);
        if (lane == 0) out[ci] = s;
    }
    if (tid < ROPE) out[LAT + tid] = qh[NOPE + tid];
}

// One token's 32 heads against its keys (positions 0 .. pos0 + t, or its MAX_SEEN
// selected ones), 128 threads a block, grid T: the heads share the keys, so one block
// reads each key row once for all of them.
//
// Two passes over the keys in tiles of 64: the first finds each head's softmax max and
// sum, the second weights the latents by the exact probabilities, so the accumulators
// need no rescaling. Queries and probabilities go in as f16 high and low halves, the
// keys too, the latents as f16. ol [T][heads][LAT] gets the weighted latents.
//
// With `rng`, one block of a paged cache: `cache` holds positions lo .. and token t's
// picks are rng[2t + 1] entries of its row of sel from rng[2t], sorted. The block's
// attention merges into ol with the softmax max and sum so far in ml [T][heads][2]
// (sum 0: nothing yet), so ol is exact after the last block.
constexpr int AH = 32;  // heads, the query rows
constexpr int AK = 64;  // keys a tile
constexpr int AD = 64;  // query and key columns a step
constexpr int AV = 128; // latent columns a step
extern "C" __global__ void __launch_bounds__(128) gigachat4_mla_attn_tc(
    const float* __restrict__ qa, const float* __restrict__ cache, float* __restrict__ ol, int pos0,
    float kq_scale, const int* __restrict__ sel, int lo, const int* __restrict__ rng,
    float* __restrict__ ml) {
    __shared__ __align__(32) half sqh[AH][AD + 8];
    __shared__ __align__(32) half sql[AH][AD + 8];
    __shared__ __align__(32) half skv[AK][AV + 8];
    __shared__ __align__(32) half skl[AK][AD + 8];
    __shared__ __align__(32) float ss[AH][AK + 4];
    // The probabilities reuse the query tiles: a tile's scores are done before they
    // are written, and the next tile's scores start after they are read.
    half (*sph)[AK + 8] = sqh;
    half (*spl)[AK + 8] = sql;
    __shared__ int rows[AK];
    __shared__ float rmax[AH], rsum[AH];
    const size_t t = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int all = pos0 + int(t) + 1;
    bool sparse = all > MAX_SEEN;
    int seen = sparse ? MAX_SEEN : all;
    const int* tsel = sel + t * MAX_SEEN;
    if (rng) {
        tsel += rng[2 * t];
        seen = rng[2 * t + 1];
        sparse = true;
        if (seen == 0) return;
    }
    const float* qt = qa + t * AH * CACHE_ROW;
    const int wr = 16 * (warp & 1);  // the warp's query rows
    if (tid < AH) { rmax[tid] = -INFINITY; rsum[tid] = 0.f; }

    // S = Q K^T * scale for keys k0 .. k0 + 63 into ss; the warp computes rows wr and
    // keys 32 (warp >> 1) .. + 31.
    auto scores = [&](int k0) {
        if (tid < AK) rows[tid] = k0 + tid < seen ? (sparse ? tsel[k0 + tid] - lo : k0 + tid) : -1;
        wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2];
        wm::fill_fragment(acc[0], 0.f);
        wm::fill_fragment(acc[1], 0.f);
        const int wk = 32 * (warp >> 1);
        for (int d0 = 0; d0 < CACHE_ROW; d0 += AD) {
            __syncthreads();
            // Four floats a load: 16 per row.
#pragma unroll
            for (int i = tid; i < AH * AD / 4; i += 128) {
                const int r = i >> 4, c = (i & 15) * 4;
                const float4 v = *reinterpret_cast<const float4*>(qt + r * CACHE_ROW + d0 + c);
                const half2 h01 = __floats2half2_rn(v.x, v.y), h23 = __floats2half2_rn(v.z, v.w);
                *reinterpret_cast<half2*>(&sqh[r][c]) = h01;
                *reinterpret_cast<half2*>(&sqh[r][c + 2]) = h23;
                const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
                *reinterpret_cast<half2*>(&sql[r][c]) = __floats2half2_rn(v.x - f01.x, v.y - f01.y);
                *reinterpret_cast<half2*>(&sql[r][c + 2]) = __floats2half2_rn(v.z - f23.x, v.w - f23.y);
            }
#pragma unroll
            for (int i = tid; i < AK * AD / 4; i += 128) {
                const int r = i >> 4, c = (i & 15) * 4;
                const int p = rows[r];
                const float4 v = p < 0 ? make_float4(0.f, 0.f, 0.f, 0.f)
                                       : *reinterpret_cast<const float4*>(cache + size_t(p) * CACHE_ROW + d0 + c);
                const half2 h01 = __floats2half2_rn(v.x, v.y), h23 = __floats2half2_rn(v.z, v.w);
                *reinterpret_cast<half2*>(&skv[r][c]) = h01;
                *reinterpret_cast<half2*>(&skv[r][c + 2]) = h23;
                const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
                *reinterpret_cast<half2*>(&skl[r][c]) = __floats2half2_rn(v.x - f01.x, v.y - f01.y);
                *reinterpret_cast<half2*>(&skl[r][c + 2]) = __floats2half2_rn(v.z - f23.x, v.w - f23.y);
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < AD; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> ah, al;
                wm::load_matrix_sync(ah, &sqh[wr][kk], AD + 8);
                wm::load_matrix_sync(al, &sql[wr][kk], AD + 8);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                    wm::load_matrix_sync(b, &skv[wk + 16 * j][kk], AV + 8);
                    wm::mma_sync(acc[j], ah, b, acc[j]);
                    wm::mma_sync(acc[j], al, b, acc[j]);
                    wm::load_matrix_sync(b, &skl[wk + 16 * j][kk], AD + 8);
                    wm::mma_sync(acc[j], ah, b, acc[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) wm::store_matrix_sync(&ss[wr][wk + 16 * j], acc[j], AK + 4, wm::mem_row_major);
        __syncthreads();
        // Scale and mask in place: a warp per row pair, lanes over keys.
        for (int i = tid; i < AH * AK; i += 128) {
            const int r = i / AK, c = i % AK;
            ss[r][c] = rows[c] < 0 ? -INFINITY : ss[r][c] * kq_scale;
        }
        __syncthreads();
    };

    // Pass 1: each row's max and sum of exponentials.
    for (int k0 = 0; k0 < seen; k0 += AK) {
        scores(k0);
        // Warp w takes rows 8w .. 8w + 7, lanes over keys.
        for (int r = warp * 8; r < warp * 8 + 8; ++r) {
            float m = fmaxf(ss[r][lane], ss[r][lane + 32]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
            const float mn = fmaxf(rmax[r], m);
            float e = expf(ss[r][lane] - mn) + expf(ss[r][lane + 32] - mn);
            e = warp_sum(e);
            if (lane == 0) {
                rsum[r] = rsum[r] * expf(rmax[r] - mn) + e;
                rmax[r] = mn;
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Pass 2: O = P V with the final probabilities. The warp owns rows wr and latent
    // columns 64 (warp >> 1) .. + 63 of each 128-column step: 4 steps x 4 fragments.
    wm::fragment<wm::accumulator, 16, 16, 16, float> o[LAT / AV][4];
#pragma unroll
    for (int s = 0; s < LAT / AV; ++s)
#pragma unroll
        for (int j = 0; j < 4; ++j) wm::fill_fragment(o[s][j], 0.f);
    const int wc = 64 * (warp >> 1);
    for (int k0 = 0; k0 < seen; k0 += AK) {
        scores(k0);
        for (int i = tid; i < AH * AK; i += 128) {
            const int r = i / AK, c = i % AK;
            const float p = expf(ss[r][c] - rmax[r]) / rsum[r];
            const half hi = __float2half(p);
            sph[r][c] = hi;
            spl[r][c] = __float2half(p - __half2float(hi));
        }
#pragma unroll
        for (int s = 0; s < LAT / AV; ++s) {
            __syncthreads();
#pragma unroll
            for (int i = tid; i < AK * AV / 4; i += 128) {
                const int r = i >> 5, c = (i & 31) * 4;
                const int p = rows[r];
                const float4 v = p < 0 ? make_float4(0.f, 0.f, 0.f, 0.f)
                                       : *reinterpret_cast<const float4*>(cache + size_t(p) * CACHE_ROW + s * AV + c);
                *reinterpret_cast<half2*>(&skv[r][c]) = __floats2half2_rn(v.x, v.y);
                *reinterpret_cast<half2*>(&skv[r][c + 2]) = __floats2half2_rn(v.z, v.w);
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < AK; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> ph, pl;
                wm::load_matrix_sync(ph, &sph[wr][kk], AK + 8);
                wm::load_matrix_sync(pl, &spl[wr][kk], AK + 8);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::row_major> b;
                    wm::load_matrix_sync(b, &skv[kk][wc + 16 * j], AV + 8);
                    wm::mma_sync(o[s][j], ph, b, o[s][j]);
                    wm::mma_sync(o[s][j], pl, b, o[s][j]);
                }
            }
        }
    }
    float* ot = ol + t * AH * LAT;
    if (!rng) {
#pragma unroll
        for (int s = 0; s < LAT / AV; ++s)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                wm::store_matrix_sync(ot + wr * LAT + s * AV + wc + 16 * j, o[s][j], LAT, wm::mem_row_major);
        return;
    }
    // Merge: each head's weights for what ol holds and for this block.
    __shared__ float wa[AH], wb[AH];
    __syncthreads();
    if (tid < AH) {
        float* m = ml + (t * AH + tid) * 2;
        const float mo = m[0], so = m[1], mb = rmax[tid], sb = rsum[tid];
        const float mn = so > 0.f ? fmaxf(mo, mb) : mb;
        const float a = so > 0.f ? so * expf(mo - mn) : 0.f, b = sb * expf(mb - mn);
        wa[tid] = a / (a + b);
        wb[tid] = b / (a + b);
        m[0] = mn;
        m[1] = a + b;
    }
    __syncthreads();
    // Each fragment through a warp's own 16x16 tile of ss, whose scores are done.
    float* tile = &ss[0][0] + warp * 256;
#pragma unroll
    for (int s = 0; s < LAT / AV; ++s)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wm::store_matrix_sync(tile, o[s][j], 16, wm::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int r = wr + e / 16;
                float* d = ot + r * LAT + s * AV + wc + 16 * j + e % 16;
                *d = *d * wa[r] + tile[e] * wb[r];
            }
            __syncwarp();
        }
}

// Attention for a few tokens (decoding), split over the keys: block (split, t) takes
// token t's keys SPLIT_ROWS * split .. (positions 0 .. pos0 + t, or its MAX_SEEN
// selected ones in sel [T][MAX_SEEN]) for all AH heads, an online softmax over them in
// f32, and leaves the unnormalised weighted latents with the max and sum in
// part [T][splits][AH][LAT + 2] for gigachat4_mla_combine. qa [T][AH][CACHE_ROW] are
// the absorbed queries, cache the rows. 256 threads: warp w takes heads 4w .. 4w + 3,
// its lanes the columns.
constexpr int SPLIT_ROWS = 32, SPLIT_TILE = 16;
extern "C" __global__ void __launch_bounds__(256) gigachat4_mla_split(
    const float* __restrict__ qa, const float* __restrict__ cache, const int* __restrict__ sel,
    float* __restrict__ part, int pos0, float kq_scale, int splits) {
    __shared__ __align__(16) float rows[SPLIT_TILE][CACHE_ROW];
    const int t = blockIdx.y, sp = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int all = pos0 + t + 1;
    const bool sparse = all > MAX_SEEN;
    const int seen = sparse ? MAX_SEEN : all;
    const int* tsel = sel + size_t(t) * MAX_SEEN;
    const int k0 = sp * SPLIT_ROWS, k1 = min(seen, k0 + SPLIT_ROWS);
    constexpr int QC = CACHE_ROW / 32, OC = LAT / 32;
    float q[4][QC], o[4][OC], m[4], l[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qh = qa + (size_t(t) * AH + 4 * warp + h) * CACHE_ROW;
#pragma unroll
        for (int i = 0; i < QC; ++i) q[h][i] = qh[lane + 32 * i] * kq_scale;
#pragma unroll
        for (int i = 0; i < OC; ++i) o[h][i] = 0.f;
        m[h] = -INFINITY;
        l[h] = 0.f;
    }
    for (int kt = k0; kt < k1; kt += SPLIT_TILE) {
        const int nr = min(SPLIT_TILE, k1 - kt);
        __syncthreads();
        for (int i = tid; i < nr * CACHE_ROW / 4; i += 256) {
            const int r = i / (CACHE_ROW / 4), c = 4 * (i % (CACHE_ROW / 4));
            const int p = sparse ? tsel[kt + r] : kt + r;
            *reinterpret_cast<float4*>(&rows[r][c]) =
                *reinterpret_cast<const float4*>(cache + size_t(p) * CACHE_ROW + c);
        }
        __syncthreads();
        for (int r = 0; r < nr; ++r) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < QC; ++i) s += q[h][i] * rows[r][lane + 32 * i];
                s = warp_sum(s);
                const float mn = fmaxf(m[h], s);
                const float sc = expf(m[h] - mn), p = expf(s - mn);
                l[h] = l[h] * sc + p;
                m[h] = mn;
#pragma unroll
                for (int i = 0; i < OC; ++i) o[h][i] = o[h][i] * sc + p * rows[r][lane + 32 * i];
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float* out = part + ((size_t(t) * splits + sp) * AH + 4 * warp + h) * (LAT + 2);
#pragma unroll
        for (int i = 0; i < OC; ++i) out[lane + 32 * i] = o[h][i];
        if (lane == 0) {
            out[LAT] = m[h];
            out[LAT + 1] = l[h];
        }
    }
}

// The splits of gigachat4_mla_split merged: ol [T][AH][LAT], the weighted latents of
// token blockIdx.y and head blockIdx.x. 128 threads.
extern "C" __global__ void __launch_bounds__(128) gigachat4_mla_combine(const float* __restrict__ part,
                                                                        float* __restrict__ ol, int splits) {
    const int h = blockIdx.x, t = blockIdx.y;
    const float* base = part + (size_t(t) * splits * AH + h) * (LAT + 2);
    const size_t stride = size_t(AH) * (LAT + 2);
    float mx = -INFINITY;
    for (int s = 0; s < splits; ++s) mx = fmaxf(mx, base[s * stride + LAT]);
    float sum = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float* b = base + s * stride;
        if (b[LAT + 1] > 0.f) sum += b[LAT + 1] * expf(b[LAT] - mx);
    }
    for (int d = threadIdx.x; d < LAT; d += 128) {
        float acc = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float* b = base + s * stride;
            if (b[LAT + 1] > 0.f) acc += b[d] * expf(b[LAT] - mx);
        }
        ol[(size_t(t) * AH + h) * LAT + d] = acc / sum;
    }
}

// out [T][heads * HEAD_V] = wv_b ol, gated: token blockIdx.y, head blockIdx.x.
extern "C" __global__ void __launch_bounds__(128) gigachat4_mla_out(const float* __restrict__ ol,
                                                                    const float* __restrict__ wv_b,
                                                                    const float* __restrict__ gate,
                                                                    float* __restrict__ out) {
    __shared__ float sl[LAT];
    const int h = blockIdx.x, heads = gridDim.x;
    const size_t t = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < LAT; i += 128) sl[i] = ol[(t * heads + h) * LAT + i];
    __syncthreads();
    const size_t o = t * heads * HEAD_V + h * HEAD_V;
    for (int e = warp; e < HEAD_V; e += 4) {
        const float* w = wv_b + (size_t(h) * HEAD_V + e) * LAT;
        float s = 0.f;
        for (int ci = lane; ci < LAT; ci += 32) s += w[ci] * sl[ci];
        s = warp_sum(s);
        if (lane == 0) out[o + e] = s * sigmoid(gate[o + e]);
    }
}


// The lightning indexer's scores for tokens t = 0 .. n of the chunk, token t seeing
// positions 0 .. pos0 + t: sum_h relu(q_h . k_p) w_h * wscale. q [T][IDX_HEADS][IDX_DIM],
// w [T][IDX_HEADS], keys [positions][IDX_DIM] f16, score [T][sstride]. Tokens that see
// no more than `top` positions are skipped.
//
// A GEMM of every head's query against the keys, on tensor cores in f16 (DeepSeek's
// indexer runs in FP8: the scores only rank positions). A block takes IS_TOK tokens
// and IS_SPAN positions; each warp keeps its 16 query rows (one token's heads
// 16 (warp % 4) ..) in registers for the whole span, so only the keys stream through
// shared memory, IS_POS positions at a time. Grid (spans, token groups), 32 * 4 *
// IS_TOK threads.
constexpr int IS_TOK = 4, IS_POS = 64, IS_SPAN = 2048, IS_LD = IDX_DIM + 8;

__device__ __forceinline__ uint32_t pack_half2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

extern "C" __global__ void __launch_bounds__(32 * 4 * IS_TOK) gigachat4_idx_score_mma(
    const float* __restrict__ q, const __half* __restrict__ keys, const float* __restrict__ w,
    float* __restrict__ score, int pos0, int sstride, int top, float wscale, int n) {
    __shared__ __align__(16) half sk[IS_POS][IS_LD];
    __shared__ float red[4 * IS_TOK][IS_POS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int tok = warp >> 2, h0 = 16 * (warp & 3);
    const int t0 = blockIdx.y * IS_TOK;
    const int last = min(n, t0 + IS_TOK) - 1;
    const int span0 = blockIdx.x * IS_SPAN;
    // Positions of the span that some token of the group sees, and that one needs.
    const int end = min(span0 + IS_SPAN, pos0 + last + 1);
    if (span0 >= end || pos0 + last + 1 <= top) return;
    const int t = min(t0 + tok, last);

    // This warp's query rows as mma A fragments, for each 16 of the dimension.
    uint32_t qa[IDX_DIM / 16][4];
    float wt[2];
    {
        const float* qr = q + (size_t(t) * IDX_HEADS + h0) * IDX_DIM;
        for (int d = 0; d < IDX_DIM / 16; ++d) {
            const int col = 16 * d + 2 * c;
            const float2 r0 = *reinterpret_cast<const float2*>(qr + g * IDX_DIM + col);
            const float2 r1 = *reinterpret_cast<const float2*>(qr + (g + 8) * IDX_DIM + col);
            const float2 r2 = *reinterpret_cast<const float2*>(qr + g * IDX_DIM + col + 8);
            const float2 r3 = *reinterpret_cast<const float2*>(qr + (g + 8) * IDX_DIM + col + 8);
            qa[d][0] = pack_half2(r0.x, r0.y);
            qa[d][1] = pack_half2(r1.x, r1.y);
            qa[d][2] = pack_half2(r2.x, r2.y);
            qa[d][3] = pack_half2(r3.x, r3.y);
        }
        const float* wr = w + size_t(t) * IDX_HEADS + h0;
        wt[0] = wr[g] * wscale;
        wt[1] = wr[g + 8] * wscale;
    }

    for (int p0 = span0; p0 < end; p0 += IS_POS) {
        __syncthreads();  // the previous tile's keys and sums are read
        for (int i = tid; i < IS_POS * IDX_DIM / 8; i += blockDim.x) {
            const int r = i / (IDX_DIM / 8), col = 8 * (i % (IDX_DIM / 8));
            const int p = p0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (p < end) v = *reinterpret_cast<const uint4*>(keys + size_t(p) * IDX_DIM + col);
            *reinterpret_cast<uint4*>(&sk[r][col]) = v;
        }
        __syncthreads();
        // Accumulated in f16, at twice the f32 rate on GeForce tensor cores: 128 products
        // of f16 values only rank positions.
        uint32_t acc[IS_POS / 8][2];
        for (int j = 0; j < IS_POS / 8; ++j) acc[j][0] = acc[j][1] = 0u;
        for (int d = 0; d < IDX_DIM / 16; ++d) {
            for (int j = 0; j < IS_POS / 8; j += 2) {
                // Both halves of the dimension for positions 8 j .. 8 j + 15, the eight
                // lanes of each quarter addressing one 8x8 matrix's rows.
                uint32_t b[4];
                const half* kr = &sk[8 * j + 8 * (lane >> 4) + (lane & 7)][16 * d + 8 * ((lane >> 3) & 1)];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                             : "r"(uint32_t(__cvta_generic_to_shared(kr))));
                for (int u = 0; u < 2; ++u)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                        : "+r"(acc[j + u][0]), "+r"(acc[j + u][1])
                        : "r"(qa[d][0]), "r"(qa[d][1]), "r"(qa[d][2]), "r"(qa[d][3]), "r"(b[2 * u]),
                          "r"(b[2 * u + 1]));
            }
        }
        // relu, the head weights, and the sum over this warp's 16 heads.
        for (int j = 0; j < IS_POS / 8; ++j) {
            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&acc[j][0]));
            const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&acc[j][1]));
            float s0 = fmaxf(lo.x, 0.f) * wt[0] + fmaxf(hi.x, 0.f) * wt[1];
            float s1 = fmaxf(lo.y, 0.f) * wt[0] + fmaxf(hi.y, 0.f) * wt[1];
            for (int o = 4; o < 32; o <<= 1) {
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, o);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, o);
            }
            if (g == 0) {
                red[warp][8 * j + 2 * c] = s0;
                red[warp][8 * j + 2 * c + 1] = s1;
            }
        }
        __syncthreads();
        // The four warps of each token.
        for (int i = tid; i < IS_TOK * IS_POS; i += blockDim.x) {
            const int k = i / IS_POS, p = i % IS_POS;
            const int tt = t0 + k, pp = p0 + p;
            if (tt > last || pos0 + tt + 1 <= top || pp >= pos0 + tt + 1) continue;
            score[size_t(tt) * sstride + pp] =
                red[4 * k][p] + red[4 * k + 1][p] + red[4 * k + 2][p] + red[4 * k + 3][p];
        }
    }
}

// Rows src [n][CACHE_ROW] into the rows idx[i] of dst: a decoded token's newly picked
// cache rows into the slots they take in a paged layer's resident rows. Grid n, 128
// threads.
extern "C" __global__ void __launch_bounds__(128) gigachat4_scatter_rows(const __half* __restrict__ src,
                                                                         float* __restrict__ dst,
                                                                         const int* __restrict__ idx) {
    const __half2* s = reinterpret_cast<const __half2*>(src + size_t(blockIdx.x) * CACHE_ROW);
    float2* d = reinterpret_cast<float2*>(dst + size_t(idx[blockIdx.x]) * CACHE_ROW);
    for (int i = threadIdx.x; i < CACHE_ROW / 2; i += 128) d[i] = __half22float2(s[i]);
}
