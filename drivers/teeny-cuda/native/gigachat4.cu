// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// GigaChat4's own kernels for a decoded token: the Gated DeltaNet step, YaRN RoPE and
// the absorbed multi-head latent attention. Each follows teeny-llm's CPU reference
// (models/gigachat4/reference.rs), which follows llama.cpp's gigachat4 graph; the
// host loads this module and resolves the kernels by name. `gigachat4_native` is the
// entry the build's metadata names and does nothing.
//
// Shapes are GigaChat4's and fixed here: the host checks them against the GGUF.

#include <cstdint>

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
// Scores a block keeps for one head: positions the attention can see until the DSA
// indexer, which caps them at its top-k (2048), is in.
constexpr int MAX_SEEN = 4096;

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ float softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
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

// One GDN token for one value head per block of 128 (SV) threads; grid V_HEADS.
//
// The convolution inputs live in a ring of CONV_K rows indexed by position, so the
// two value heads that share a key head may both write its key channels' row for
// `pos` (the same values) while every block reads only rows pos - 3 .. pos - 1.
// The ring starts zeroed. The state of head h is stored column-major for thread j's
// row: m[h][i][j] = S[j][i], so the 128 threads' loads at one i are contiguous.
//
// qkv: CONV_DIM projections; z: VALUE_DIM gate; beta, alpha: V_HEADS; dt, a: V_HEADS;
// conv_w: [CONV_DIM][CONV_K]; norm_w: SV; y: VALUE_DIM, normed and gated, ready for
// ssm_out.
extern "C" __global__ void __launch_bounds__(SV) gigachat4_gdn_step(
    const float* __restrict__ qkv, const float* __restrict__ z, const float* __restrict__ beta,
    const float* __restrict__ alpha, const float* __restrict__ dt, const float* __restrict__ a,
    const float* __restrict__ conv_w, const float* __restrict__ norm_w, float* __restrict__ ring,
    float* __restrict__ state, float* __restrict__ y, int pos, float eps) {
    __shared__ float red[4];
    __shared__ float sq[SV], sk[SV];
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const int kh = h / (V_HEADS / K_HEADS);
    const int chans[3] = {kh * SV + j, KEY_DIM + kh * SV + j, 2 * KEY_DIM + h * SV + j};
    float mixed[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int ch = chans[c];
        const float cur = qkv[ch];
        float s = cur * conv_w[ch * CONV_K + CONV_K - 1];
#pragma unroll
        for (int i = 0; i < CONV_K - 1; ++i) {
            // Input i of the window is position pos - (CONV_K - 1) + i.
            const int p = pos - (CONV_K - 1) + i;
            if (p >= 0) s += ring[(p % CONV_K) * CONV_DIM + ch] * conv_w[ch * CONV_K + i];
        }
        mixed[c] = silu(s);
        ring[(pos % CONV_K) * CONV_DIM + ch] = cur;
    }
    // ggml's GDN L2 norm, x / sqrt(sum x^2 + eps), on the query and key heads.
    const float q = mixed[0] * rsqrtf(block_sum(mixed[0] * mixed[0], red) + 1e-6f);
    const float k = mixed[1] * rsqrtf(block_sum(mixed[1] * mixed[1], red) + 1e-6f);
    sq[j] = q;
    sk[j] = k;
    __syncthreads();

    const float b = sigmoid(beta[h]);
    const float decay = expf(softplus(alpha[h] + dt[h]) * a[h]);
    float* m = state + size_t(h) * SV * SV + j;
    float kv = 0.f;
    for (int i = 0; i < SV; ++i) kv += m[i * SV] * decay * sk[i];
    const float delta = (mixed[2] - kv) * b;
    float out = 0.f;
    for (int i = 0; i < SV; ++i) {
        const float s = m[i * SV] * decay + sk[i] * delta;
        m[i * SV] = s;
        out += s * sq[i];
    }
    out *= rsqrtf(float(SV));
    // rms(ssm_norm) per head, then 2 sigmoid(z).
    const float r = rsqrtf(block_sum(out * out, red) / float(SV) + eps);
    y[h * SV + j] = out * r * norm_w[j] * 2.f * sigmoid(z[h * SV + j]);
}

// YaRN rotation of consecutive pairs (LLAMA_ROPE_TYPE_NORM) at `pos`, in place, for
// `rows` rows of `stride` floats each starting `offset` in: grid rows, ROPE / 2
// threads. Config::rope_theta's formula.
extern "C" __global__ void gigachat4_rope(float* __restrict__ v, int stride, int offset, int pos, float base,
                                          float scale, float corr0, float corr1) {
    const int i = threadIdx.x;
    float* pair = v + size_t(blockIdx.x) * stride + offset + 2 * i;
    const float extrap = float(pos) * powf(base, -2.f * float(i) / float(ROPE));
    const float interp = scale * extrap;
    const float t = (float(i) - corr0) / fmaxf(corr1 - corr0, 0.001f);
    const float ramp = 1.f - fminf(fmaxf(t, 0.f), 1.f);
    const float th = interp * (1.f - ramp) + extrap * ramp;
    float s, c;
    sincosf(th, &s, &c);
    const float x0 = pair[0], x1 = pair[1];
    pair[0] = x0 * c - x1 * s;
    pair[1] = x0 * s + x1 * c;
}

// One decoded token's absorbed MLA for one head per block of 128 threads; grid heads.
//
// q: [heads][HEAD_K], its RoPE part already rotated; cache: [seen][CACHE_ROW], the
// normalised latents and rotated keys of positions 0 .. seen - 1 (this token's
// included); wk_b: [heads][LAT][NOPE]; wv_b: [heads][HEAD_V][LAT]; gate: heads *
// HEAD_V logits; out: heads * HEAD_V, gated, ready for attn_output.
extern "C" __global__ void __launch_bounds__(128) gigachat4_mla_decode(
    const float* __restrict__ q, const float* __restrict__ cache, const float* __restrict__ wk_b,
    const float* __restrict__ wv_b, const float* __restrict__ gate, float* __restrict__ out, int seen,
    float kq_scale) {
    __shared__ float qa[CACHE_ROW];  // the absorbed query, then the RoPE query
    __shared__ float sc[MAX_SEEN];
    __shared__ float ol[LAT];
    __shared__ float red[4];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* qh = q + size_t(h) * HEAD_K;

    // wk_b^T q_nope, lane-parallel over NOPE per latent channel: four channels per
    // warp step, so each row of wk_b is read contiguously.
    for (int ci = warp; ci < LAT; ci += 4) {
        const float* w = wk_b + (size_t(h) * LAT + ci) * NOPE;
        float s = 0.f;
        for (int e = lane; e < NOPE; e += 32) s += w[e] * qh[e];
        s = warp_sum(s);
        if (lane == 0) qa[ci] = s;
    }
    if (tid < ROPE) qa[LAT + tid] = qh[NOPE + tid];
    __syncthreads();

    // A warp per position.
    float mx = -INFINITY;
    for (int p = warp; p < seen; p += 4) {
        const float* kr = cache + size_t(p) * CACHE_ROW;
        float s = 0.f;
        for (int e = lane; e < CACHE_ROW; e += 32) s += qa[e] * kr[e];
        s = warp_sum(s) * kq_scale;
        if (lane == 0) sc[p] = s;
        mx = fmaxf(mx, s);
    }
    __syncthreads();
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    float part = 0.f;
    for (int p = tid; p < seen; p += 128) {
        const float e = expf(sc[p] - mx);
        sc[p] = e;
        part += e;
    }
    const float inv = 1.f / block_sum(part, red);

    // The weighted latent, each thread four channels so the cache rows read in order.
    for (int ci = tid; ci < LAT; ci += 128) {
        float s = 0.f;
        for (int p = 0; p < seen; ++p) s += sc[p] * cache[size_t(p) * CACHE_ROW + ci];
        ol[ci] = s * inv;
    }
    __syncthreads();

    // wv_b per output channel, a warp per channel.
    for (int e = warp; e < HEAD_V; e += 4) {
        const float* w = wv_b + (size_t(h) * HEAD_V + e) * LAT;
        float s = 0.f;
        for (int ci = lane; ci < LAT; ci += 32) s += w[ci] * ol[ci];
        s = warp_sum(s);
        if (lane == 0) out[h * HEAD_V + e] = s * sigmoid(gate[h * HEAD_V + e]);
    }
}
