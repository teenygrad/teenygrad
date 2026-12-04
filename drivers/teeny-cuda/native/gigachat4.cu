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

// y = W x for a dense weight stored as int8 rows and one f32 scale per 32 (Q8_0's
// values, re-laid at load so the quants are aligned): q [N][K], s [N][K / 32].
// A warp per row, four rows per block of 128; grid N / 4. K is a multiple of 128.
extern "C" __global__ void __launch_bounds__(128) gigachat4_gemv_q8(
    const int8_t* __restrict__ q, const float* __restrict__ s, const float* __restrict__ x,
    float* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= N) return;
    const int* qr = reinterpret_cast<const int*>(q + size_t(n) * K);
    const float* sr = s + size_t(n) * (K / 32);
    float acc = 0.f;
    // Lane l takes four quants at 4l of each 128: one 32-block per eight lanes.
    for (int k0 = 0; k0 < K; k0 += 128) {
        const int k = k0 + 4 * lane;
        const int w = __ldg(qr + k / 4);
        const float4 xv = *reinterpret_cast<const float4*>(x + k);
        const float d = __ldg(sr + k / 32);
        acc += d * (float(int8_t(w)) * xv.x + float(int8_t(w >> 8)) * xv.y + float(int8_t(w >> 16)) * xv.z +
                    float(int8_t(w >> 24)) * xv.w);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[n] = acc;
}

// y = W x for an f32 weight [N][K]; as gigachat4_gemv_q8. K is a multiple of 128.
extern "C" __global__ void __launch_bounds__(128) gigachat4_gemv_f32(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= N) return;
    const float* wr = w + size_t(n) * K;
    float acc = 0.f;
    for (int k = 4 * lane; k < K; k += 128) {
        const float4 a = *reinterpret_cast<const float4*>(wr + k);
        const float4 b = *reinterpret_cast<const float4*>(x + k);
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[n] = acc;
}

// GigaChat4's gated RMS norm of one row (build_gated_norm), times `mult`:
// r = rms(x) w * 2 sigmoid(down(silu(up(rms(x) w)))). up: [GATE_RANK][dim], down:
// [dim][GATE_RANK]. With `residual` set, residual += r and `out` is unused; else
// out = r. One block of 256 threads; dim <= 4096.
constexpr int GATE_RANK = 16;
extern "C" __global__ void __launch_bounds__(256) gigachat4_gated_norm(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ up,
    const float* __restrict__ down, float* __restrict__ out, float* __restrict__ residual, int dim,
    float eps, float mult) {
    __shared__ float nx[4096];
    __shared__ float act[GATE_RANK];
    __shared__ float red[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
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

// Sigmoid routing (build_moe_ffn): the `top` experts by sigmoid(logit) + bias, then
// their unbiased probabilities, normalised when `norm`, times `scale`. One block of
// 256 threads, experts <= 256. ids as floats, the expert projections' format.
extern "C" __global__ void __launch_bounds__(256) gigachat4_route(
    const float* __restrict__ logits, const float* __restrict__ bias, float* __restrict__ ids,
    float* __restrict__ wts, int experts, int top, float scale, int norm) {
    __shared__ float key[256];
    __shared__ float prob[256];
    __shared__ int pick[32];
    const int t = threadIdx.x;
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

// out[i] += sum_s wts[s] * down[s][i]: the routed experts into the shared expert's.
extern "C" __global__ void gigachat4_moe_combine(float* __restrict__ out, const float* __restrict__ down,
                                                 const float* __restrict__ wts, int n, int slots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = out[i];
    for (int k = 0; k < slots; ++k) s += wts[k] * down[size_t(k) * n + i];
    out[i] = s;
}

// x = cap tanh(x / cap), the final logits' softcap.
extern "C" __global__ void gigachat4_softcap(float* __restrict__ x, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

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

// The YaRN angle of rotated pair `i` at `pos` (Config::rope_theta).
__device__ __forceinline__ float yarn_theta(int i, int pos, float base, float scale, float corr0, float corr1) {
    const float extrap = float(pos) * powf(base, -2.f * float(i) / float(ROPE));
    const float interp = scale * extrap;
    const float t = (float(i) - corr0) / fmaxf(corr1 - corr0, 0.001f);
    const float ramp = 1.f - fminf(fmaxf(t, 0.f), 1.f);
    return interp * (1.f - ramp) + extrap * ramp;
}

// The indexer's rotation (LLAMA_ROPE_TYPE_NEOX over the first ROPE of each row):
// element i pairs with i + ROPE / 2. Rows of `stride`; grid rows, ROPE / 2 threads.
extern "C" __global__ void gigachat4_rope_neox(float* __restrict__ v, int stride, int pos, float base,
                                               float scale, float corr0, float corr1) {
    const int i = threadIdx.x;
    float* row = v + size_t(blockIdx.x) * stride;
    float s, c;
    sincosf(yarn_theta(i, pos, base, scale, corr0, corr1), &s, &c);
    const float x0 = row[i], x1 = row[i + ROPE / 2];
    row[i] = x0 * c - x1 * s;
    row[i + ROPE / 2] = x0 * s + x1 * c;
}

// The indexer key of one token: rms(k) w with eps 1e-6, NEOX-rotated, into `out`.
// One block of IDX_DIM threads.
extern "C" __global__ void __launch_bounds__(IDX_DIM) gigachat4_idx_key(
    const float* __restrict__ k, const float* __restrict__ w, float* __restrict__ out, int pos, float base,
    float scale, float corr0, float corr1) {
    __shared__ float red[4];
    __shared__ float row[IDX_DIM];
    const int i = threadIdx.x;
    const float v = k[i];
    row[i] = v * rsqrtf(block_sum(v * v, red) / float(IDX_DIM) + 1e-6f) * w[i];
    __syncthreads();
    if (i < ROPE / 2) {
        float s, c;
        sincosf(yarn_theta(i, pos, base, scale, corr0, corr1), &s, &c);
        const float x0 = row[i], x1 = row[i + ROPE / 2];
        out[i] = x0 * c - x1 * s;
        out[i + ROPE / 2] = x0 * s + x1 * c;
    } else if (i >= ROPE) {
        out[i] = row[i];
    }
}

// The lightning indexer's score of each position p < seen for one token:
// sum_h relu(q_h . k_p) w_h * wscale. q: [IDX_HEADS][IDX_DIM]; keys: [seen][IDX_DIM].
// A warp per position, 128 threads a block.
extern "C" __global__ void __launch_bounds__(128) gigachat4_idx_score(
    const float* __restrict__ q, const float* __restrict__ keys, const float* __restrict__ w,
    float* __restrict__ score, int seen, float wscale) {
    __shared__ float sq[IDX_HEADS * IDX_DIM];
    __shared__ float sw[IDX_HEADS];
    for (int i = threadIdx.x; i < IDX_HEADS * IDX_DIM; i += 128) sq[i] = q[i];
    if (threadIdx.x < IDX_HEADS) sw[threadIdx.x] = w[threadIdx.x] * wscale;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    for (int p = blockIdx.x * 4 + (threadIdx.x >> 5); p < seen; p += gridDim.x * 4) {
        const float4 k = *reinterpret_cast<const float4*>(keys + size_t(p) * IDX_DIM + 4 * lane);
        float total = 0.f;
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float* qh = sq + h * IDX_DIM + 4 * lane;
            const float d = warp_sum(qh[0] * k.x + qh[1] * k.y + qh[2] * k.z + qh[3] * k.w);
            total += fmaxf(d, 0.f) * sw[h];
        }
        if (lane == 0) score[p] = total;
    }
}

// The positions of the `k` highest of `n` scores, in no order, into `sel`: a radix
// select of the k-th largest key, then everything above it and enough of its ties.
// One block of 1024 threads.
__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

extern "C" __global__ void __launch_bounds__(1024) gigachat4_topk(const float* __restrict__ score, int n, int k,
                                                                  int* __restrict__ sel) {
    __shared__ int count;
    __shared__ int taken;
    uint32_t prefix = 0, mask = 0;
    int need = k;
    for (int b = 31; b >= 0; --b) {
        const uint32_t cand = prefix | (1u << b), m = mask | (1u << b);
        if (threadIdx.x == 0) count = 0;
        __syncthreads();
        int local = 0;
        for (int i = threadIdx.x; i < n; i += 1024) local += (order_key(score[i]) & m) == cand;
        local = __reduce_add_sync(0xFFFFFFFFu, local);
        if ((threadIdx.x & 31) == 0 && local) atomicAdd(&count, local);
        __syncthreads();
        const int c = count;
        if (c >= need) prefix = cand;
        else need -= c;
        mask = m;
        __syncthreads();
    }
    // `prefix` is the k-th largest key; `need` of its ties complete the k.
    if (threadIdx.x == 0) { count = 0; taken = 0; }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += 1024) {
        const uint32_t key = order_key(score[i]);
        if (key > prefix) {
            sel[atomicAdd(&count, 1)] = i;
        } else if (key == prefix) {
            const int t = atomicAdd(&taken, 1);
            // Ties fill the slots after the k - need strictly greater ones.
            if (t < need) sel[k - need + t] = i;
        }
    }
}

// YaRN rotation of consecutive pairs (LLAMA_ROPE_TYPE_NORM) at `pos`, in place, for
// `rows` rows of `stride` floats each starting `offset` in: grid rows, ROPE / 2
// threads. Config::rope_theta's formula.
extern "C" __global__ void gigachat4_rope(float* __restrict__ v, int stride, int offset, int pos, float base,
                                          float scale, float corr0, float corr1) {
    const int i = threadIdx.x;
    float* pair = v + size_t(blockIdx.x) * stride + offset + 2 * i;
    float s, c;
    sincosf(yarn_theta(i, pos, base, scale, corr0, corr1), &s, &c);
    const float x0 = pair[0], x1 = pair[1];
    pair[0] = x0 * c - x1 * s;
    pair[1] = x0 * s + x1 * c;
}

// One decoded token's absorbed MLA for one head per block of 128 threads; grid heads.
//
// q: [heads][HEAD_K], its RoPE part already rotated; cache: [positions][CACHE_ROW],
// the normalised latents and rotated keys (this token's included). The attention reads
// positions sel[0 .. seen - 1], or 0 .. seen - 1 when `sel` is null (seen <= MAX_SEEN); wk_b: [heads][LAT][NOPE]; wv_b: [heads][HEAD_V][LAT]; gate: heads *
// HEAD_V logits; out: heads * HEAD_V, gated, ready for attn_output.
extern "C" __global__ void __launch_bounds__(128) gigachat4_mla_decode(
    const float* __restrict__ q, const float* __restrict__ cache, const float* __restrict__ wk_b,
    const float* __restrict__ wv_b, const float* __restrict__ gate, float* __restrict__ out, int seen,
    float kq_scale, const int* __restrict__ sel) {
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
        const float* kr = cache + size_t(sel ? sel[p] : p) * CACHE_ROW;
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
        for (int p = 0; p < seen; ++p) s += sc[p] * cache[size_t(sel ? sel[p] : p) * CACHE_ROW + ci];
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
