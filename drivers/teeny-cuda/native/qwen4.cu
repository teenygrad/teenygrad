// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Qwen4's own kernels for a chunk of T tokens (T = 1 decoding): the hyper-connection
// mix and combine, the Gated DeltaNet scan, gated attention with an f16 cache, softmax
// routing and the n-gram embedding's gate and convolution. Row t of a [T][n] buffer
// starts at t * n. Each follows teeny-llm's CPU reference (models/qwen4/reference.rs);
// SPEC.md there describes the model. `qwen4_native` is the entry the build's metadata
// names and does nothing. The projections themselves run on the shared gemv kernels.
//
// Shapes are Qwen4-35B-A3B's and fixed here: the host checks them against the GGUF.

#include <cstdint>
#include <cuda_fp16.h>
#include <mma.h>

namespace {
constexpr int E = 2048;          // embedding
constexpr int HC = 4;            // hyper-connection streams
constexpr int HCD = HC * E;
constexpr int LR = 256;          // hyper-connection gate rank
constexpr int SV = 128;          // GDN key/value head dimension
constexpr int K_HEADS = 16;      // GDN key heads
constexpr int V_HEADS = 32;      // GDN value heads
constexpr int KEY_DIM = K_HEADS * SV;
constexpr int VALUE_DIM = V_HEADS * SV;
constexpr int CONV_DIM = 2 * KEY_DIM + VALUE_DIM;
constexpr int QKVZ = CONV_DIM + VALUE_DIM;  // the fused projection's row
constexpr int CONV_K = 4;
constexpr int HEADS = 16;        // attention
constexpr int KV_HEADS = 2;
constexpr int D = 256;           // attention head dimension
constexpr int ROPE = 64;         // rotated dims of each head
constexpr int EXPERTS = 256;
constexpr int PLE_TAPS = 4;      // n-gram convolution taps
constexpr int PLE_N = 3;         // and its dilation, the n-gram size
constexpr int PLE_HIST = (PLE_TAPS - 1) * PLE_N;

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ float softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// The sum over a block of blockDim.x threads (a multiple of 32, up to 1024), to all.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < int(blockDim.x >> 5); ++i) s += red[i];
    __syncthreads();
    return s;
}

// 1 / rms of `n` values spread over the block, `per` a thread from x[threadIdx.x * per].
__device__ __forceinline__ float inv_rms(const float* x, int n, float eps, float* red) {
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    return rsqrtf(block_sum(s, red) / float(n) + eps);
}
}  // namespace

extern "C" __global__ void qwen4_native() {}

// Each stream's RMS norm times its gamma: x, w and y [T][HC][E]. Grid (HC, T), 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_norm(const float* __restrict__ x,
                                                                const float* __restrict__ w,
                                                                float* __restrict__ y, float eps) {
    __shared__ float red[8];
    const size_t off = size_t(blockIdx.y) * HCD + size_t(blockIdx.x) * E;
    const float r = inv_rms(x + off, E, eps, red);
    for (int i = threadIdx.x; i < E; i += blockDim.x)
        y[off + i] = x[off + i] * r * w[blockIdx.x * E + i];
}

// The gate's low-rank activations: lo = silu(both[:LR] / HC), both [T][stride]. Grid T, LR.
extern "C" __global__ void qwen4_hc_act(const float* __restrict__ both, int stride, float* __restrict__ lo) {
    const int i = threadIdx.x;
    lo[blockIdx.x * LR + i] = silu(both[size_t(blockIdx.x) * stride + i] * (1.f / HC));
}

// The block's input: h = sum_s xn[s] sigmoid(gate[s]) / HC. Grid (E / 256, T), 256.
extern "C" __global__ void qwen4_hc_collapse(const float* __restrict__ xn, const float* __restrict__ gate,
                                             float* __restrict__ h) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y;
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const size_t i = t * HCD + c * E + e;
        s += xn[i] * sigmoid(gate[i]);
    }
    h[t * E + e] = s * (1.f / HC);
}

// The block's output back into each stream: r[s] += 2 sigmoid(inj[s] / HC) y, the
// injection at both[LR..LR + HC] of each [T][stride] row. Grid (E / 256, T), 256.
extern "C" __global__ void qwen4_hc_combine(float* __restrict__ r, const float* __restrict__ y,
                                            const float* __restrict__ both, int stride) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y;
    const float v = y[t * E + e];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float w = 2.f * sigmoid(both[t * stride + LR + c] * (1.f / HC));
        r[t * HCD + c * E + e] += w * v;
    }
}

// T GDN tokens for one value head per block of SV threads; grid V_HEADS. As
// gigachat4_gdn_chunk, but value head h reads key head h % K_HEADS (ggml's tiled
// broadcast), and the output gate is sigmoid(z).
//
// qkvz [T][QKVZ]: q, k, v then z; ba [T][2 V_HEADS]: beta then alpha logits; dt, a:
// V_HEADS; conv_w [CONV_DIM][CONV_K]; norm_w SV; ring_in / ring_out [CONV_K - 1][CONV_DIM]
// oldest first (the host swaps them each chunk); state [V_HEADS][SV][SV] with
// m[h][i][j] = S[j][i]; y [T][VALUE_DIM].
extern "C" __global__ void __launch_bounds__(SV) qwen4_gdn(
    const float* __restrict__ qkvz, const float* __restrict__ ba, const float* __restrict__ dt,
    const float* __restrict__ a, const float* __restrict__ conv_w, const float* __restrict__ norm_w,
    const float* __restrict__ ring_in, float* __restrict__ ring_out, float* __restrict__ state,
    float* __restrict__ y, int T, float eps) {
    __shared__ float red[4];
    __shared__ float sq[SV], sk[SV];
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const int kh = h % K_HEADS;
    const int chans[3] = {kh * SV + j, KEY_DIM + kh * SV + j, 2 * KEY_DIM + h * SV + j};
    auto input = [&](int i, int ch) {
        return i < 0 ? ring_in[(i + CONV_K - 1) * CONV_DIM + ch] : qkvz[size_t(i) * QKVZ + ch];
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
        const float q = mixed[0] * rsqrtf(block_sum(mixed[0] * mixed[0], red) + eps);
        const float k = mixed[1] * rsqrtf(block_sum(mixed[1] * mixed[1], red) + eps);
        sq[j] = q;
        sk[j] = k;
        __syncthreads();
        const float b = sigmoid(ba[t * 2 * V_HEADS + h]);
        const float decay = expf(softplus(ba[t * 2 * V_HEADS + V_HEADS + h] + dth) * ah);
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
        const float r = rsqrtf(block_sum(out * out, red) / float(SV) + eps);
        const float z = qkvz[size_t(t) * QKVZ + CONV_DIM + h * SV + j];
        y[size_t(t) * VALUE_DIM + h * SV + j] = out * r * nw * sigmoid(z);
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < 3; ++c)
#pragma unroll
        for (int i = 0; i < CONV_K - 1; ++i)
            ring_out[i * CONV_DIM + chans[c]] = input(T - (CONV_K - 1) + i, chans[c]);
}

// The GDN scan with each state column in registers: column j of head h's state only
// meets the others through q and k, so a column's 128 values are held by two lanes (64
// each, their sums meeting by a shuffle), a warp takes 16 columns and a head spreads
// over SV / 16 warps (grid (V_HEADS, SV / 16), 32 threads). Every warp works
// out the head's q and k (conv, SiLU, L2 norm) itself. The output is left unnormed in
// `raw` [T][VALUE_DIM] for qwen4_gdn_norm. Otherwise as qwen4_gdn.
extern "C" __global__ void __launch_bounds__(32) qwen4_gdn_cols(
    const float* __restrict__ qkvz, const float* __restrict__ ba, const float* __restrict__ dt,
    const float* __restrict__ a, const float* __restrict__ conv_w, const float* __restrict__ ring_in,
    float* __restrict__ ring_out, float* __restrict__ state, float* __restrict__ raw, int T, float eps,
    float* __restrict__ snap) {
    constexpr int PER = SV / 32;  // q and k channels per lane
    __shared__ float sq[SV], sk[SV];
    __shared__ float wq[SV][CONV_K], wk[SV][CONV_K];
    const int h = blockIdx.x, lane = threadIdx.x;
    const int j = blockIdx.y * 16 + (lane >> 1);  // this thread's column
    const int i0 = (lane & 1) * (SV / 2);        // and its half of it
    const int kh = h % K_HEADS;
    auto input = [&](int i, int ch) {
        return i < 0 ? ring_in[(i + CONV_K - 1) * CONV_DIM + ch] : qkvz[size_t(i) * QKVZ + ch];
    };
    // Lane l's q and k channels l, l + 32, ...; and its value channel.
    int qch[PER], kch[PER];
    float wv[CONV_K];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        qch[p] = kh * SV + lane + 32 * p;
        kch[p] = KEY_DIM + kh * SV + lane + 32 * p;
#pragma unroll
        for (int i = 0; i < CONV_K; ++i) {
            wq[lane + 32 * p][i] = conv_w[qch[p] * CONV_K + i];
            wk[lane + 32 * p][i] = conv_w[kch[p] * CONV_K + i];
        }
    }
    __syncwarp();
    const int vch = 2 * KEY_DIM + h * SV + j;
#pragma unroll
    for (int i = 0; i < CONV_K; ++i) wv[i] = conv_w[vch * CONV_K + i];
    float s[SV / 2];
    float* m = state + size_t(h) * SV * SV + j;
#pragma unroll
    for (int i = 0; i < SV / 2; ++i) s[i] = m[(i0 + i) * SV];
    const float scale = rsqrtf(float(SV));
    const float dth = dt[h], ah = a[h];
    for (int t = 0; t < T; ++t) {
        float qv[PER], kv[PER], q2 = 0.f, k2 = 0.f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            float x = 0.f, y = 0.f;
#pragma unroll
            for (int i = 0; i < CONV_K; ++i) {
                x += input(t - (CONV_K - 1) + i, qch[p]) * wq[lane + 32 * p][i];
                y += input(t - (CONV_K - 1) + i, kch[p]) * wk[lane + 32 * p][i];
            }
            qv[p] = silu(x);
            kv[p] = silu(y);
            q2 += qv[p] * qv[p];
            k2 += kv[p] * kv[p];
        }
        const float rq = rsqrtf(warp_sum(q2) + eps), rk = rsqrtf(warp_sum(k2) + eps);
        __syncwarp();
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            sq[lane + 32 * p] = qv[p] * rq;
            sk[lane + 32 * p] = kv[p] * rk;
        }
        __syncwarp();
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < CONV_K; ++i) v += input(t - (CONV_K - 1) + i, vch) * wv[i];
        v = silu(v);
        const float b = sigmoid(ba[t * 2 * V_HEADS + h]);
        const float decay = expf(softplus(ba[t * 2 * V_HEADS + V_HEADS + h] + dth) * ah);
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < SV / 2; ++i) {
            s[i] *= decay;
            mem += s[i] * sk[i0 + i];
        }
        mem += __shfl_xor_sync(0xFFFFFFFFu, mem, 1);
        const float delta = (v - mem) * b;
        float out = 0.f;
#pragma unroll
        for (int i = 0; i < SV / 2; ++i) {
            s[i] += sk[i0 + i] * delta;
            out += s[i] * sq[i0 + i];
        }
        out += __shfl_xor_sync(0xFFFFFFFFu, out, 1);
        if ((lane & 1) == 0) raw[size_t(t) * VALUE_DIM + h * SV + j] = out * scale;
        if (snap != nullptr && t < T - 1) {
            // The state and ring after token t, for rolling back rejected drafts: per
            // token [V_HEADS][SV][SV] then [CONV_K - 1][CONV_DIM], as state and ring_out.
            float* base = snap + size_t(t) * (size_t(V_HEADS) * SV * SV + (CONV_K - 1) * CONV_DIM);
            float* ms = base + size_t(h) * SV * SV + j;
#pragma unroll
            for (int i = 0; i < SV / 2; ++i) ms[(i0 + i) * SV] = s[i];
            float* ring1 = base + size_t(V_HEADS) * SV * SV;
#pragma unroll
            for (int i = 0; i < CONV_K - 1; ++i) {
                ring1[i * CONV_DIM + vch] = input(t + 1 - (CONV_K - 1) + i, vch);
#pragma unroll
                for (int p = 0; p < PER; ++p) {
                    ring1[i * CONV_DIM + qch[p]] = input(t + 1 - (CONV_K - 1) + i, qch[p]);
                    ring1[i * CONV_DIM + kch[p]] = input(t + 1 - (CONV_K - 1) + i, kch[p]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < SV / 2; ++i) m[(i0 + i) * SV] = s[i];
    // The last inputs for the next chunk: each warp its value channel, the first warp
    // of a head its q and k channels (the head's other warps write the same values).
#pragma unroll
    for (int i = 0; i < CONV_K - 1; ++i) {
        ring_out[i * CONV_DIM + vch] = input(T - (CONV_K - 1) + i, vch);
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            ring_out[i * CONV_DIM + qch[p]] = input(T - (CONV_K - 1) + i, qch[p]);
            ring_out[i * CONV_DIM + kch[p]] = input(T - (CONV_K - 1) + i, kch[p]);
        }
    }
}

// The GDN output's per-head RMS norm (ssm_norm) and sigmoid(z) gate: raw and y
// [T][VALUE_DIM]. Grid (V_HEADS, T), SV threads.
extern "C" __global__ void __launch_bounds__(SV) qwen4_gdn_norm(const float* __restrict__ raw,
                                                                const float* __restrict__ qkvz,
                                                                const float* __restrict__ norm_w,
                                                                float* __restrict__ y, float eps) {
    __shared__ float red[4];
    const int h = blockIdx.x, j = threadIdx.x;
    const size_t t = blockIdx.y;
    const float out = raw[t * VALUE_DIM + h * SV + j];
    const float r = rsqrtf(block_sum(out * out, red) / float(SV) + eps);
    const float z = qkvz[t * QKVZ + CONV_DIM + h * SV + j];
    y[t * VALUE_DIM + h * SV + j] = out * r * norm_w[j] * sigmoid(z);
}

// Softmax routing: the `top` most probable experts and their probabilities
// renormalised over the picks. logits [T][EXPERTS]; ids (as floats) and wts [T][top].
// A block of EXPERTS threads per token.
extern "C" __global__ void __launch_bounds__(EXPERTS) qwen4_route(const float* __restrict__ logits,
                                                                  float* __restrict__ ids,
                                                                  float* __restrict__ wts, int top,
                                                                  int stride) {
    __shared__ float prob[EXPERTS];
    __shared__ float red[8];
    __shared__ int pick[32];
    const int t = threadIdx.x;
    logits += size_t(blockIdx.x) * stride;  // a row may carry the shared gate after
    ids += size_t(blockIdx.x) * top;
    wts += size_t(blockIdx.x) * top;
    const float l = logits[t];
    float mx = l;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    if ((t & 31) == 0) red[t >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < EXPERTS / 32; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    const float e = expf(l - mx);
    const float total = block_sum(e, red);
    prob[t] = e / total;
    __syncthreads();
    if (t < 32) {
        for (int r = 0; r < top; ++r) {
            float best = -1.f;
            int bi = 0x7FFFFFFF;
            for (int x = t; x < EXPERTS; x += 32)
                if (prob[x] > best) { best = prob[x]; bi = x; }
            for (int o = 16; o > 0; o >>= 1) {
                const float ob = __shfl_xor_sync(0xFFFFFFFFu, best, o);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
            }
            if (t == 0) { pick[r] = bi; red[0] = prob[bi]; prob[bi] = -2.f; }
            __syncwarp();
            if (t == 0) wts[r] = red[0];
            __syncwarp();
        }
        if (t == 0) {
            float sum = 0.f;
            for (int r = 0; r < top; ++r) sum += wts[r];
            sum = fmaxf(sum, 6.1035156e-5f);
            for (int r = 0; r < top; ++r) {
                ids[r] = float(pick[r]);
                wts[r] /= sum;
            }
        }
    }
}

// y[t] *= sigmoid(g[t]), the shared expert's gate. Grid (E / 256, T), 256.
extern "C" __global__ void qwen4_scale_sigmoid(float* __restrict__ y, const float* __restrict__ g,
                                               int stride) {
    const size_t t = blockIdx.y;
    y[t * E + blockIdx.x * blockDim.x + threadIdx.x] *= sigmoid(g[t * stride]);
}

// The rope position of cache row `row` for pair i of the first ROPE dims: the row
// itself, or with an image in the sequence, its entry in rp [rows][3] (the interleaved
// M-RoPE of llama.cpp's qwen4exp, sections 11, 11 and 10 over the 32 pairs: pair i
// turns by component i % 3, the temporal position, the patch row or its column).
__device__ __forceinline__ float rope_pos(const int* rp, int row, int i) {
    return rp ? float(rp[3 * row + i % 3]) : float(row);
}

// Attention inputs of token t (position pos0 + t): the query heads split from their
// gates, q and k RMS-normed per head and rotated (NEOX pairs i, i + ROPE / 2 on the
// first ROPE dims), k and v stored to the f16 caches. qg [T][HEADS][2 D] (q then gate
// per head), k and v [T][KV_HEADS D]; q and gate out [T][HEADS D]; caches [ctx][KV_HEADS D].
// Grid (HEADS + 2 KV_HEADS, T), D threads.
extern "C" __global__ void __launch_bounds__(D) qwen4_attn_prep(
    const float* __restrict__ qg, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm, float* __restrict__ q,
    float* __restrict__ gate, __half* __restrict__ kc, __half* __restrict__ vc, int pos0, float base,
    float eps, const int* __restrict__ rp) {
    __shared__ float red[8];
    __shared__ float row[D];
    const int b = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int pos = pos0 + t;
    float x;
    const float* w;
    if (b < HEADS) {
        const float* src = qg + size_t(t) * HEADS * 2 * D + b * 2 * D;
        x = src[j];
        gate[size_t(t) * HEADS * D + b * D + j] = src[D + j];
        w = q_norm;
    } else if (b < HEADS + KV_HEADS) {
        x = k[size_t(t) * KV_HEADS * D + (b - HEADS) * D + j];
        w = k_norm;
    } else {
        const int vh = b - HEADS - KV_HEADS;
        vc[size_t(pos) * KV_HEADS * D + vh * D + j] = __float2half(v[size_t(t) * KV_HEADS * D + vh * D + j]);
        return;
    }
    const float r = rsqrtf(block_sum(x * x, red) / float(D) + eps);
    row[j] = x * r * w[j];
    __syncthreads();
    float out = row[j];
    if (j < ROPE) {
        const int i = j % (ROPE / 2);
        const float theta = rope_pos(rp, pos, i) * powf(base, -2.f * float(i) / float(ROPE));
        float sn, cs;
        sincosf(theta, &sn, &cs);
        out = j < ROPE / 2 ? row[j] * cs - row[j + ROPE / 2] * sn : row[j - ROPE / 2] * sn + row[j] * cs;
    }
    if (b < HEADS) q[size_t(t) * HEADS * D + b * D + j] = out;
    else kc[size_t(pos) * KV_HEADS * D + (b - HEADS) * D + j] = __float2half(out);
}

// A split of token t's attention for head h over cache positions [s * per, ...), up to
// pos0 + t: its running max, sum and unnormalised output, part [T][HEADS][splits][2 + D].
// Grid (HEADS, T, splits), 256 threads: warp w takes keys w, w + 8, ...; lane l holds
// dims 8l .. 8l + 7. A split takes `min_per` keys, or more so that 32 splits cover the
// token's keys: each token's splits hang on its own position only, so a token sums the
// same alone, in a verify or in a batch (splits past its keys are empty and skipped).
extern "C" __global__ void __launch_bounds__(256) qwen4_attn_split(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
    float* __restrict__ part, int pos0, int min_per, float scale) {
    __shared__ float wm[8], wl[8];
    __shared__ float wo[8][D];
    const int h = blockIdx.x, t = blockIdx.y, s = blockIdx.z, splits = gridDim.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = h / (HEADS / KV_HEADS);
    const int last = pos0 + t;
    const int per = max(min_per, (last + 32) / 32);
    const int from = s * per, to = min(from + per, last + 1);
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = q[size_t(t) * HEADS * D + h * D + 8 * lane + i] * scale;
    float mx = -INFINITY, sum = 0.f, acc[8] = {};
    for (int p = from + warp; p < to; p += 8) {
        const __half* kr = kc + size_t(p) * KV_HEADS * D + kvh * D + 8 * lane;
        const uint4 kraw = *reinterpret_cast<const uint4*>(kr);
        const __half2* k2 = reinterpret_cast<const __half2*>(&kraw);
        float dotp = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __half22float2(k2[i]);
            dotp += qv[2 * i] * kf.x + qv[2 * i + 1] * kf.y;
        }
        dotp = warp_sum(dotp);
        const float nm = fmaxf(mx, dotp);
        const float c = expf(mx - nm), e = expf(dotp - nm);
        sum = sum * c + e;
        const uint4 vraw = *reinterpret_cast<const uint4*>(vc + size_t(p) * KV_HEADS * D + kvh * D + 8 * lane);
        const __half2* v2 = reinterpret_cast<const __half2*>(&vraw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __half22float2(v2[i]);
            acc[2 * i] = acc[2 * i] * c + e * vf.x;
            acc[2 * i + 1] = acc[2 * i + 1] * c + e * vf.y;
        }
        mx = nm;
    }
    if (lane == 0) { wm[warp] = mx; wl[warp] = sum; }
#pragma unroll
    for (int i = 0; i < 8; ++i) wo[warp][8 * lane + i] = acc[i];
    __syncthreads();
    float m = -INFINITY;
    for (int w = 0; w < 8; ++w) m = fmaxf(m, wm[w]);
    float* out = part + ((size_t(t) * HEADS + h) * splits + s) * (2 + D);
    const int j = threadIdx.x;
    float o = 0.f, l = 0.f;
    for (int w = 0; w < 8; ++w) {
        const float c = wm[w] == -INFINITY ? 0.f : expf(wm[w] - m);
        o += wo[w][j] * c;
        l += wl[w] * c;
    }
    out[2 + j] = o;
    if (j == 0) { out[0] = m; out[1] = l; }
}

// Merges the splits and applies the gate: o [T][HEADS D] = attention * sigmoid(gate).
// Grid (HEADS, T), D threads.
extern "C" __global__ void __launch_bounds__(D) qwen4_attn_combine(const float* __restrict__ part,
                                                                   const float* __restrict__ gate,
                                                                   float* __restrict__ o, int splits) {
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const float* p = part + (size_t(t) * HEADS + h) * splits * (2 + D);
    float m = -INFINITY;
    for (int s = 0; s < splits; ++s) m = fmaxf(m, p[s * (2 + D)]);
    float acc = 0.f, l = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float ms = p[s * (2 + D)];
        if (ms == -INFINITY) continue;
        const float c = expf(ms - m);
        acc += p[s * (2 + D) + 2 + j] * c;
        l += p[s * (2 + D) + 1] * c;
    }
    const size_t i = size_t(t) * HEADS * D + h * D + j;
    o[i] = acc / l * sigmoid(gate[i]);
}

// The n-gram embedding's gate, per token and stream (spec 2.3): the key and the
// residual's query, normed per stream, score the value into `gated`, which is also
// normed into `xn` for the convolution. key, r, gated, xn [T][HC][E]; value [T][E];
// norms [HC][E]. Grid (HC, T), 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_ple_gate(
    const float* __restrict__ key, const float* __restrict__ value, const float* __restrict__ r,
    const float* __restrict__ nk, const float* __restrict__ nq, const float* __restrict__ nc,
    float* __restrict__ gated, float* __restrict__ xn, float eps) {
    __shared__ float red[8];
    const int c = blockIdx.x;
    const size_t t = blockIdx.y, off = t * HCD + c * E;
    const float rk = inv_rms(key + off, E, eps, red);
    const float rq = inv_rms(r + off, E, eps, red);
    float d = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x)
        d += key[off + i] * rk * nk[c * E + i] * r[off + i] * rq * nq[c * E + i];
    const float score = block_sum(d, red) * rsqrtf(float(E));
    const float g = score == 0.f ? 0.5f : sigmoid(copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score));
    float sq = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = value[t * E + i] * g;
        gated[off + i] = v;
        sq += v * v;
    }
    const float rc = rsqrtf(block_sum(sq, red) / float(E) + eps);
    for (int i = threadIdx.x; i < E; i += blockDim.x) xn[off + i] = gated[off + i] * rc * nc[c * E + i];
}

// The n-gram embedding's depthwise causal convolution (dilation PLE_N) and its sum
// into the residual: r += gated + silu(conv(xn)). hist [PLE_HIST][HCD], the last inputs
// oldest first, updated here; w [HCD][PLE_TAPS]. A thread per channel, T tokens in order.
extern "C" __global__ void qwen4_ple_conv(float* __restrict__ r, const float* __restrict__ gated,
                                          const float* __restrict__ xn, float* __restrict__ hist,
                                          const float* __restrict__ w, int T,
                                          float* __restrict__ snap) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= HCD) return;
    auto at = [&](int i) { return i >= 0 ? xn[size_t(i) * HCD + ch] : hist[(PLE_HIST + i) * HCD + ch]; };
    float wk[PLE_TAPS];
#pragma unroll
    for (int k = 0; k < PLE_TAPS; ++k) wk[k] = w[ch * PLE_TAPS + k];
    for (int t = 0; t < T; ++t) {
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < PLE_TAPS; ++k) acc += wk[k] * at(t - (PLE_TAPS - 1 - k) * PLE_N);
        r[size_t(t) * HCD + ch] += gated[size_t(t) * HCD + ch] + silu(acc);
    }
    float keep[PLE_HIST];
    if (snap != nullptr) {
        // The history after each token but the last, for rolling back rejected drafts.
        for (int t = 0; t < T - 1; ++t) {
#pragma unroll
            for (int i = 0; i < PLE_HIST; ++i) keep[i] = at(t + 1 - PLE_HIST + i);
#pragma unroll
            for (int i = 0; i < PLE_HIST; ++i) snap[(size_t(t) * PLE_HIST + i) * HCD + ch] = keep[i];
        }
    }
#pragma unroll
    for (int i = 0; i < PLE_HIST; ++i) keep[i] = at(T - PLE_HIST + i);
#pragma unroll
    for (int i = 0; i < PLE_HIST; ++i) hist[i * HCD + ch] = keep[i];
}

// The MTP block's input (llama.cpp qwen4exp graph_mtp): the trunk's residual h [T][HCD]
// RMS-normed over all its streams (hnorm), the next token's embedding e [T][E] RMS-normed
// (enorm), and for each stream the pair [enorm(e), hnorm(h) of that stream] into out
// [T][HC][2E], the rows nextn.eh_proj takes. A block of 256 per token.
extern "C" __global__ void __launch_bounds__(256) qwen4_mtp_in(
    const float* __restrict__ h, const float* __restrict__ e, const float* __restrict__ hnorm,
    const float* __restrict__ enorm, float* __restrict__ out, float eps) {
    __shared__ float red[8];
    const size_t t = blockIdx.x;
    h += t * HCD;
    e += t * E;
    out += t * HC * 2 * E;
    float sh = 0.f, se = 0.f;
    for (int i = threadIdx.x; i < HCD; i += blockDim.x) sh += h[i] * h[i];
    for (int i = threadIdx.x; i < E; i += blockDim.x) se += e[i] * e[i];
    const float rh = rsqrtf(block_sum(sh, red) / float(HCD) + eps);
    const float re = rsqrtf(block_sum(se, red) / float(E) + eps);
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float en = e[i] * re * enorm[i];
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            out[s * 2 * E + i] = en;
            out[s * 2 * E + E + i] = h[s * E + i] * rh * hnorm[s * E + i];
        }
    }
}

// Y [T][N] = X [T][K] W^T for an f32 weight [N][K], over a chunk of prompt: 64 x 64
// tiles of Y, 4 x 4 per thread, so each weight is read once per 64 tokens (the
// router's gemv rereads it per token and fills only N / 4 blocks). K is a multiple of 16.
extern "C" __global__ void __launch_bounds__(256) qwen4_gemm_f32(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int N, int K, int T) {
    __shared__ float sx[16][64 + 4];
    __shared__ float sw[16][64 + 4];
    const int t0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const int tid = threadIdx.x, tr = (tid >> 4) * 4, nc = (tid & 15) * 4;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        // 64 rows x 16 of each, as float4: one per thread.
        const int r = tid >> 2, c = (tid & 3) * 4;
        float4 a = make_float4(0, 0, 0, 0), b = a;
        if (t0 + r < T) a = *reinterpret_cast<const float4*>(x + size_t(t0 + r) * K + k0 + c);
        if (n0 + r < N) b = *reinterpret_cast<const float4*>(w + size_t(n0 + r) * K + k0 + c);
        sx[c][r] = a.x; sx[c + 1][r] = a.y; sx[c + 2][r] = a.z; sx[c + 3][r] = a.w;
        sw[c][r] = b.x; sw[c + 1][r] = b.y; sw[c + 2][r] = b.z; sw[c + 3][r] = b.w;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float xv[4], wv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = sx[kk][tr + i], wv[i] = sw[kk][nc + i];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(xv[i], wv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (t0 + tr + i < T && n0 + nc + j < N) y[size_t(t0 + tr + i) * N + n0 + nc + j] = acc[i][j];
}

// ---- The Gated DeltaNet over a chunk of prompt, in 64-token pieces (the chunked delta
// rule). qwen4_gdn_cols walks the tokens one by one with 256 warps; here only the carry of
// the state between pieces is sequential, and it is matrix products:
//
//   G = cumulative log decay within the piece,  A[t][j] = b_t e^(G_t - G_j) k_t.k_j (j < t)
//   (I + A) [U | W] = [b v | b e^G k]           (forward substitution)
//   D = U - W S                                  (the deltas)
//   o = (e^G q) S + tril(q k^T e^(G_t - G_j)) D
//   S = e^G_last S + (e^(G_last - G) k)^T D
//
// Scratch g (per call): qn, kn [T][KEY_DIM], v [T][VALUE_DIM], b, lg [T][V_HEADS]; then
// per head, over Tp = T rounded up to 64: w, u, qg, kd [V_HEADS][Tp][SV], p [V_HEADS][Tp/64][64][64],
// gl [V_HEADS][Tp/64].
// TF32 tensor-core helpers (mma.sync m16n8k8, f32 accumulate).
__device__ __forceinline__ uint32_t tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

namespace gdc {
constexpr int C = 64;
struct Bufs {
    float *qn, *kn, *v, *b, *lg, *w, *u, *qg, *kd, *p, *gl;
    __device__ Bufs(float* g, int T) {
        const int Tp = (T + C - 1) / C * C;
        qn = g; kn = qn + size_t(T) * KEY_DIM; v = kn + size_t(T) * KEY_DIM;
        b = v + size_t(T) * VALUE_DIM; lg = b + size_t(T) * V_HEADS;
        w = lg + size_t(T) * V_HEADS; u = w + size_t(V_HEADS) * Tp * SV;
        qg = u + size_t(V_HEADS) * Tp * SV; kd = qg + size_t(V_HEADS) * Tp * SV;
        p = kd + size_t(V_HEADS) * Tp * SV; gl = p + size_t(V_HEADS) * Tp * C;
    }
};
}  // namespace gdc

// Per token: the convolution, SiLU and (q, k) L2 norm; b and the log decay. Writes the next
// chunk's convolution history. Grid (T, 2 K_HEADS + V_HEADS), SV threads.
extern "C" __global__ void __launch_bounds__(SV) qwen4_gdc_prep(
    const float* __restrict__ qkvz, const float* __restrict__ ba, const float* __restrict__ dt,
    const float* __restrict__ a, const float* __restrict__ conv_w, const float* __restrict__ ring_in,
    float* __restrict__ ring_out, float* __restrict__ g, int T, float eps) {
    __shared__ float red[SV / 32];
    const gdc::Bufs B(g, T);
    const int t = blockIdx.x, hb = blockIdx.y, i = threadIdx.x;
    int ch;
    if (hb < K_HEADS) ch = hb * SV + i;
    else if (hb < 2 * K_HEADS) ch = KEY_DIM + (hb - K_HEADS) * SV + i;
    else ch = 2 * KEY_DIM + (hb - 2 * K_HEADS) * SV + i;
    auto input = [&](int s) {
        return s < 0 ? ring_in[(s + CONV_K - 1) * CONV_DIM + ch] : qkvz[size_t(s) * QKVZ + ch];
    };
    float x = 0.f;
#pragma unroll
    for (int j = 0; j < CONV_K; ++j) x += input(t - (CONV_K - 1) + j) * conv_w[ch * CONV_K + j];
    x = silu(x);
    if (hb < 2 * K_HEADS) {
        float s2 = warp_sum(x * x);
        if ((i & 31) == 0) red[i >> 5] = s2;
        __syncthreads();
        s2 = 0.f;
#pragma unroll
        for (int w = 0; w < SV / 32; ++w) s2 += red[w];
        x *= rsqrtf(s2 + eps);
        (hb < K_HEADS ? B.qn : B.kn)[size_t(t) * KEY_DIM + (hb % K_HEADS) * SV + i] = x;
    } else {
        const int h = hb - 2 * K_HEADS;
        B.v[size_t(t) * VALUE_DIM + h * SV + i] = x;
        if (i == 0) {
            B.b[t * V_HEADS + h] = sigmoid(ba[t * 2 * V_HEADS + h]);
            B.lg[t * V_HEADS + h] = softplus(ba[t * 2 * V_HEADS + V_HEADS + h] + dt[h]) * a[h];
        }
    }
    if (t == 0)
#pragma unroll
        for (int j = 0; j < CONV_K - 1; ++j) ring_out[j * CONV_DIM + ch] = input(T - (CONV_K - 1) + j);
}

// Per (head, piece): A, the forward substitution into w and u, p, qg, kd and the piece's
// total decay. Grid (V_HEADS, Tp / 64), 256 threads.
extern "C" __global__ void __launch_bounds__(256) qwen4_gdc_piece(float* __restrict__ g, int T) {
    using gdc::C;
    __shared__ float G[C], bt[C];
    __shared__ float A[C][C + 1];
    const gdc::Bufs B(g, T);
    const int Tp = (T + C - 1) / C * C;
    const int h = blockIdx.x, c = blockIdx.y, kh = h % K_HEADS, tid = threadIdx.x;
    const int t0 = c * C, n = min(C, T - t0);
    if (tid == 0) {
        float acc = 0.f;
        for (int t = 0; t < C; ++t) {
            if (t < n) acc += B.lg[(t0 + t) * V_HEADS + h];
            G[t] = acc;
            bt[t] = t < n ? B.b[(t0 + t) * V_HEADS + h] : 0.f;
        }
    }
    __syncthreads();
    const float* kb = B.kn + size_t(t0) * KEY_DIM + kh * SV;
    const float* qb = B.qn + size_t(t0) * KEY_DIM + kh * SV;
    float* pp = B.p + (size_t(h) * (Tp / C) + c) * C * C;
    // kk = K K^T and qk = Q K^T on TF32 tensor cores: warp w takes rows 16 (w & 3) and
    // the 4 column tiles of half w >> 2, of both.
    {
        const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, q4 = lane & 3;
        const int m0 = 16 * (warp & 3), nb = 32 * (warp >> 2);
        auto row = [&](const float* base, int t, int d) { return t < n ? base[size_t(t) * KEY_DIM + d] : 0.f; };
        float kk[4][4] = {}, qk[4][4] = {};
        for (int d = 0; d < SV; d += 8) {
            uint32_t ak[4], aq[4];
            const int ra = m0 + g, rb = m0 + g + 8;
            ak[0] = tf32(row(kb, ra, d + q4)); ak[1] = tf32(row(kb, rb, d + q4));
            ak[2] = tf32(row(kb, ra, d + q4 + 4)); ak[3] = tf32(row(kb, rb, d + q4 + 4));
            aq[0] = tf32(row(qb, ra, d + q4)); aq[1] = tf32(row(qb, rb, d + q4));
            aq[2] = tf32(row(qb, ra, d + q4 + 4)); aq[3] = tf32(row(qb, rb, d + q4 + 4));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = nb + 8 * j + g;
                const uint32_t b0 = tf32(row(kb, col, d + q4)), b1 = tf32(row(kb, col, d + q4 + 4));
                mma_tf32(kk[j], ak, b0, b1);
                mma_tf32(qk[j], aq, b0, b1);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = m0 + g + 8 * (e >> 1), jj = nb + 8 * j + 2 * q4 + (e & 1);
                float a = 0.f, b = 0.f;
                if (jj <= t && t < n) {
                    const float dcy = expf(G[t] - G[jj]);
                    a = kk[j][e] * bt[t] * dcy;
                    b = qk[j][e] * dcy;
                }
                A[t][jj] = jj < t ? a : 0.f;
                pp[t * C + jj] = b;
            }
    }
    __syncthreads();
    // Column tid: u's (tid < SV, b v) or w's (b e^G k).
    {
        const int col = tid & (SV - 1);
        const bool is_u = tid < SV;
        float* out = (is_u ? B.u : B.w) + (size_t(h) * Tp + t0) * SV + col;
        float xcol[C];
#pragma unroll
        for (int t = 0; t < C; ++t) {
            float r = 0.f;
            if (t < n)
                r = bt[t] * (is_u ? B.v[size_t(t0 + t) * VALUE_DIM + h * SV + col]
                                  : expf(G[t]) * kb[size_t(t) * KEY_DIM + col]);
#pragma unroll
            for (int j = 0; j < t; ++j) r -= A[t][j] * xcol[j];
            xcol[t] = r;
            out[size_t(t) * SV] = r;
        }
    }
    const float gl = G[C - 1];
    for (int e = tid; e < C * SV; e += 256) {
        const int t = e / SV, i = e % SV;
        const size_t o = (size_t(h) * Tp + t0 + t) * SV + i;
        const bool ok = t < n;
        B.qg[o] = ok ? qb[size_t(t) * KEY_DIM + i] * expf(G[t]) : 0.f;
        B.kd[o] = ok ? kb[size_t(t) * KEY_DIM + i] * expf(gl - G[t]) : 0.f;
    }
    if (tid == 0) B.gl[h * (Tp / C) + c] = expf(gl);
}

// The state's carry through the pieces, a quarter of the value columns per block: o into
// raw (scaled), the state back to `state`. The products run on TF32 tensor cores, the
// state and D in shared memory (rows padded to 40: fragment loads hit distinct banks).
// Grid (V_HEADS, SV / 32), 256 threads.
extern "C" __global__ void __launch_bounds__(256) qwen4_gdc_carry(
    float* __restrict__ g, float* __restrict__ state, float* __restrict__ raw, int T) {
    using gdc::C;
    constexpr int CW = 32, LD = CW + 8;
    __shared__ float S[SV][LD];
    __shared__ float Dl[C][LD];
    const gdc::Bufs B(g, T);
    const int Tp = (T + C - 1) / C * C;
    const int h = blockIdx.x, c0 = blockIdx.y * CW, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
    float* st = state + size_t(h) * SV * SV;
    for (int e = tid; e < SV * CW; e += 256) S[e / CW][e % CW] = st[(e / CW) * SV + c0 + e % CW];
    __syncthreads();
    const float scale = rsqrtf(float(SV));
    // Steps 1 and 2: warp w takes rows 16 (w >> 1) and column tiles 2 (w & 1) + {0, 1}.
    const int m0 = 16 * (warp >> 1), n0 = 16 * (warp & 1);
    // A fragment of row-major X [64][ld] at rows m0, columns k .. k + 8.
    auto frag = [&](const float* x, int ld, int k, uint32_t* a) {
        a[0] = tf32(x[size_t(m0 + gr) * ld + k + q4]);
        a[1] = tf32(x[size_t(m0 + gr + 8) * ld + k + q4]);
        a[2] = tf32(x[size_t(m0 + gr) * ld + k + q4 + 4]);
        a[3] = tf32(x[size_t(m0 + gr + 8) * ld + k + q4 + 4]);
    };
    for (int c = 0; c < Tp / C; ++c) {
        const size_t base = (size_t(h) * Tp + c * C) * SV;
        // D = U - W S.
        {
            float acc[2][4] = {};
            for (int k = 0; k < SV; k += 8) {
                uint32_t a[4];
                frag(B.w + base, SV, k, a);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = n0 + 8 * j + gr;
                    mma_tf32(acc[j], a, tf32(S[k + q4][col]), tf32(S[k + q4 + 4][col]));
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = m0 + gr + 8 * (e >> 1), col = n0 + 8 * j + 2 * q4 + (e & 1);
                    Dl[r][col] = B.u[base + size_t(r) * SV + c0 + col] - acc[j][e];
                }
        }
        __syncthreads();
        // o = qg S + p D (p is lower triangular: k-steps past the rows are zero).
        {
            float acc[2][4] = {};
            for (int k = 0; k < SV; k += 8) {
                uint32_t a[4];
                frag(B.qg + base, SV, k, a);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = n0 + 8 * j + gr;
                    mma_tf32(acc[j], a, tf32(S[k + q4][col]), tf32(S[k + q4 + 4][col]));
                }
            }
            const float* pc = B.p + (size_t(h) * (Tp / C) + c) * C * C;
            for (int k = 0; k < m0 + 16; k += 8) {
                uint32_t a[4];
                frag(pc, C, k, a);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = n0 + 8 * j + gr;
                    mma_tf32(acc[j], a, tf32(Dl[k + q4][col]), tf32(Dl[k + q4 + 4][col]));
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int t = c * C + m0 + gr + 8 * (e >> 1), col = n0 + 8 * j + 2 * q4 + (e & 1);
                    if (t < T) raw[size_t(t) * VALUE_DIM + h * SV + c0 + col] = acc[j][e] * scale;
                }
        }
        // S = e^G_last S + kd^T D: warp w takes rows 16 w, all 4 column tiles.
        {
            const float gl = B.gl[h * (Tp / C) + c];
            const int s0 = 16 * warp;
            float acc[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[j][e] = gl * S[s0 + gr + 8 * (e >> 1)][8 * j + 2 * q4 + (e & 1)];
            const float* kd = B.kd + base;
            for (int k = 0; k < C; k += 8) {
                // A [i][j] = kd [j][i].
                uint32_t a[4];
                a[0] = tf32(kd[size_t(k + q4) * SV + s0 + gr]);
                a[1] = tf32(kd[size_t(k + q4) * SV + s0 + gr + 8]);
                a[2] = tf32(kd[size_t(k + q4 + 4) * SV + s0 + gr]);
                a[3] = tf32(kd[size_t(k + q4 + 4) * SV + s0 + gr + 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_tf32(acc[j], a, tf32(Dl[k + q4][8 * j + gr]), tf32(Dl[k + q4 + 4][8 * j + gr]));
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) S[s0 + gr + 8 * (e >> 1)][8 * j + 2 * q4 + (e & 1)] = acc[j][e];
        }
        __syncthreads();
    }
    for (int e = tid; e < SV * CW; e += 256) st[(e / CW) * SV + c0 + e % CW] = S[e / CW][e % CW];
}

// ---- QSA (spec 4.3): the indexer picks, per token, the top IDX_TOP 4-token blocks of
// the cache by sum_h relu(q_h . K_b) / sqrt(IDX_D), K_b the block's pooled key; the
// token attends to those blocks and its unfinished tail block. With IDX_TOP or fewer
// finished blocks that is every earlier token, so dense attention serves until then.
constexpr int IDX_H = 4, IDX_D = 128, KPOOL = 4, IDX_TOP = 512;
// Raw keys are read only to pool their block, so the cache keeps the last RAW_RING
// positions (at pos % RAW_RING), not all of them: 512 bytes a token a layer saved. A
// call writes at most RAW_RING - KPOOL tokens, so an unfinished block's earlier members
// survive until it is pooled. Matches gpu.rs.
constexpr int RAW_RING = 2048;

// The indexer's queries (normed, rotated, in place in iq [T][IDX_H IDX_D]) and raw keys
// into the cache (raw [RAW_RING][IDX_D], unnormed and unrotated). Grid (IDX_H + 1, T), IDX_D threads.
extern "C" __global__ void __launch_bounds__(IDX_D) qwen4_idx_prep(
    float* __restrict__ iq, const float* __restrict__ ik, const float* __restrict__ q_norm,
    float* __restrict__ raw, int pos0, float base, float eps, const int* __restrict__ rp) {
    __shared__ float red[4];
    __shared__ float row[IDX_D];
    const int b = blockIdx.x, t = blockIdx.y, j = threadIdx.x, pos = pos0 + t;
    if (b == IDX_H) {
        raw[size_t(pos % RAW_RING) * IDX_D + j] = ik[size_t(t) * IDX_D + j];
        return;
    }
    float* q = iq + size_t(t) * IDX_H * IDX_D + b * IDX_D;
    const float x = q[j];
    float s = warp_sum(x * x);
    if ((j & 31) == 0) red[j >> 5] = s;
    __syncthreads();
    s = red[0] + red[1] + red[2] + red[3];
    row[j] = x * rsqrtf(s / float(IDX_D) + eps) * q_norm[j];
    __syncthreads();
    float out = row[j];
    if (j < ROPE) {
        const int i = j % (ROPE / 2);
        const float theta = rope_pos(rp, pos, i) * powf(base, -2.f * float(i) / float(ROPE));
        float sn, cs;
        sincosf(theta, &sn, &cs);
        out = j < ROPE / 2 ? row[j] * cs - row[j + ROPE / 2] * sn : row[j - ROPE / 2] * sn + row[j] * cs;
    }
    q[j] = out;
}

// The pooled keys of blocks b0 .. b0 + gridDim.x - 1: the mean of their raw keys, normed,
// rotated to the first member's position. IDX_D threads.
extern "C" __global__ void __launch_bounds__(IDX_D) qwen4_idx_pool(
    const float* __restrict__ raw, const float* __restrict__ k_norm, float* __restrict__ pooled, int b0,
    float base, float eps, const int* __restrict__ rp) {
    __shared__ float red[4];
    __shared__ float row[IDX_D];
    const int b = b0 + blockIdx.x, j = threadIdx.x;
    float x = 0.f;
#pragma unroll
    for (int m = 0; m < KPOOL; ++m) x += raw[size_t((b * KPOOL + m) % RAW_RING) * IDX_D + j];
    x /= float(KPOOL);
    float s = warp_sum(x * x);
    if ((j & 31) == 0) red[j >> 5] = s;
    __syncthreads();
    s = red[0] + red[1] + red[2] + red[3];
    row[j] = x * rsqrtf(s / float(IDX_D) + eps) * k_norm[j];
    __syncthreads();
    float out = row[j];
    if (j < ROPE) {
        const int i = j % (ROPE / 2);
        const float theta = rope_pos(rp, b * KPOOL, i) * powf(base, -2.f * float(i) / float(ROPE));
        float sn, cs;
        sincosf(theta, &sn, &cs);
        out = j < ROPE / 2 ? row[j] * cs - row[j + ROPE / 2] * sn : row[j - ROPE / 2] * sn + row[j] * cs;
    }
    pooled[size_t(b) * IDX_D + j] = out;
}

// score [T][NB] for tokens t0 .. t0 + T - 1 of the chunk: the indexer score of each
// finished block, -inf for blocks the token cannot see yet. 64 x 64 tiles, 4 x 4 a
// thread, one ReLU per head. Grid (ceil(NB / 64), ceil(T / 64)), 256 threads.
extern "C" __global__ void __launch_bounds__(256) qwen4_idx_score(
    const float* __restrict__ iq, const float* __restrict__ pooled, float* __restrict__ score, int pos0, int t0,
    int T, int NB) {
    __shared__ float sq[16][64 + 4];
    __shared__ float sk[16][64 + 4];
    const int r0 = blockIdx.y * 64, b0 = blockIdx.x * 64;
    const int tid = threadIdx.x, tr = (tid >> 4) * 4, bc = (tid & 15) * 4;
    float tot[4][4] = {};
    for (int h = 0; h < IDX_H; ++h) {
        float acc[4][4] = {};
        for (int d0 = 0; d0 < IDX_D; d0 += 16) {
            const int r = tid >> 2, c = (tid & 3) * 4;
            float4 a = make_float4(0, 0, 0, 0), b = a;
            if (r0 + r < T)
                a = *reinterpret_cast<const float4*>(iq + size_t(t0 + r0 + r) * IDX_H * IDX_D + h * IDX_D + d0 + c);
            if (b0 + r < NB) b = *reinterpret_cast<const float4*>(pooled + size_t(b0 + r) * IDX_D + d0 + c);
            sq[c][r] = a.x; sq[c + 1][r] = a.y; sq[c + 2][r] = a.z; sq[c + 3][r] = a.w;
            sk[c][r] = b.x; sk[c + 1][r] = b.y; sk[c + 2][r] = b.z; sk[c + 3][r] = b.w;
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                float qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = sq[kk][tr + i], kv[i] = sk[kk][bc + i];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(qv[i], kv[j], acc[i][j]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) tot[i][j] += fmaxf(acc[i][j], 0.f);
    }
    const float scale = rsqrtf(float(IDX_D));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + tr + i;
        if (r >= T) continue;
        const int vis = (pos0 + t0 + r + 1) / KPOOL;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = b0 + bc + j;
            if (b < NB) score[size_t(r) * NB + b] = b < vis ? tot[i][j] * scale : -INFINITY;
        }
    }
}

// Each token's top IDX_TOP visible blocks into sel [T][IDX_TOP] (unordered; all of
// them when it sees no more), by a radix select over the scores' bits (non-negative
// floats order as their bits). Ties at the threshold are taken in no set order, as
// llama.cpp's top_k. Grid T, TOPK_THREADS threads; sel rows are of tokens t0 ..
constexpr int TOPK_THREADS = 1024;
extern "C" __global__ void __launch_bounds__(TOPK_THREADS) qwen4_idx_topk(const float* __restrict__ score,
                                                                int* __restrict__ sel, int pos0, int t0, int NB) {
    __shared__ int hist[256];
    __shared__ int fill, ties;
    __shared__ uint32_t prefix_s, need_s;
    const int r = blockIdx.x, tid = threadIdx.x;
    const int vis = min((pos0 + t0 + r + 1) / KPOOL, NB);
    int* out = sel + size_t(t0 + r) * IDX_TOP;
    if (vis <= IDX_TOP) {
        for (int b = tid; b < IDX_TOP; b += TOPK_THREADS) out[b] = b < vis ? b : -1;
        return;
    }
    const uint32_t* bits = reinterpret_cast<const uint32_t*>(score + size_t(r) * NB);
    // Find the IDX_TOP-th largest bit pattern, 8 bits at a time from the top.
    uint32_t prefix = 0, mask = 0, need = IDX_TOP;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int b = tid; b < vis; b += TOPK_THREADS) {
            const uint32_t v = bits[b];
            if ((v & mask) == prefix) atomicAdd(&hist[(v >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, d = 255;
            for (; d > 0; --d) {
                if (acc + hist[d] >= int(need)) break;
                acc += hist[d];
            }
            prefix_s = prefix | (uint32_t(d) << shift);
            need_s = need - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        need = need_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix is the threshold: take all above it, then `need` of those equal, lowest first.
    if (tid == 0) fill = 0, ties = 0;
    __syncthreads();
    for (int b = tid; b < vis; b += TOPK_THREADS)
        if (bits[b] > prefix) out[atomicAdd(&fill, 1)] = b;
    __syncthreads();
    const int above = fill;
    for (int b = tid; b < vis; b += TOPK_THREADS)
        if (bits[b] == prefix) {
            const int k = atomicAdd(&ties, 1);
            if (k < int(need)) out[above + k] = b;
        }
}

// The K and V rows qwen4_attn_sparse reads at `near` and after (in host memory) copied
// to kfar/vfar, packed by token and selection slot (the tail last): row
// (t (IDX_TOP + 1) + slot) KPOOL + its place in the block. Once, where the attention's
// 16 heads would each read them over PCIe. Grid (IDX_TOP + 1, T), 128 threads.
extern "C" __global__ void __launch_bounds__(128) qwen4_kv_gather(
    const __half* __restrict__ kc, const __half* __restrict__ vc, const int* __restrict__ sel, int pos0,
    int near, __half* __restrict__ kfar, __half* __restrict__ vfar) {
    const int i = blockIdx.x, t = blockIdx.y, pos = pos0 + t;
    int p0, p1;
    if (i < IDX_TOP) {
        const int b = sel[size_t(t) * IDX_TOP + i];
        if (b < 0) return;
        p0 = b * KPOOL;
        p1 = p0 + KPOOL;
    } else {
        p0 = (pos + 1) / KPOOL * KPOOL;
        p1 = pos + 1;
    }
    constexpr int ROW = KV_HEADS * D / 8;  // uint4s a row
    for (int p = max(p0, near); p < p1; ++p)
        for (int j = threadIdx.x; j < 2 * ROW; j += 128) {
            const bool v = j >= ROW;
            const size_t slot = (size_t(t) * (IDX_TOP + 1) + i) * KPOOL + (p - p0);
            const size_t at = size_t(p) * ROW + (v ? j - ROW : j), to = slot * ROW + (v ? j - ROW : j);
            reinterpret_cast<uint4*>(v ? vfar : kfar)[to] = reinterpret_cast<const uint4*>(v ? vc : kc)[at];
        }
}

// Attention over each token's selected blocks and tail: as qwen4_attn_split, the keys
// being the IDX_TOP blocks of sel (-1: none) then the last (pos + 1) % KPOOL positions.
// Rows at `near` and after are read from kfar/vfar, packed by qwen4_kv_gather.
// Grid (HEADS, T, splits), 256 threads; `per` keys a split, of IDX_TOP KPOOL + KPOOL.
extern "C" __global__ void __launch_bounds__(256) qwen4_attn_sparse(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
    const int* __restrict__ sel, float* __restrict__ part, int pos0, int per, float scale, int near,
    const __half* __restrict__ kfar, const __half* __restrict__ vfar) {
    __shared__ float wm[8], wl[8];
    __shared__ float wo[8][D];
    const int h = blockIdx.x, t = blockIdx.y, s = blockIdx.z, splits = gridDim.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = h / (HEADS / KV_HEADS);
    const int pos = pos0 + t;
    const int tail0 = (pos + 1) / KPOOL * KPOOL;  // the unfinished block's first position
    const int* mine = sel + size_t(t) * IDX_TOP;
    constexpr int L = IDX_TOP * KPOOL + KPOOL;
    const int from = s * per, to = min(from + per, L);
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = q[size_t(t) * HEADS * D + h * D + 8 * lane + i] * scale;
    float mx = -INFINITY, sum = 0.f, acc[8] = {};
    for (int e = from + warp; e < to; e += 8) {
        int p;
        if (e < IDX_TOP * KPOOL) {
            const int b = mine[e / KPOOL];
            if (b < 0) continue;
            p = b * KPOOL + e % KPOOL;
        } else {
            p = tail0 + (e - IDX_TOP * KPOOL);
            if (p > pos) continue;
        }
        // e is the key's packed place among this token's: (slot) KPOOL + its place.
        const bool far = p >= near;
        const size_t at = far ? size_t(t) * (IDX_TOP + 1) * KPOOL + e : size_t(p);
        const size_t row = at * KV_HEADS * D + kvh * D + 8 * lane;
        const __half* kr = (far ? kfar : kc) + row;
        const uint4 kraw = *reinterpret_cast<const uint4*>(kr);
        const __half2* k2 = reinterpret_cast<const __half2*>(&kraw);
        float dotp = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __half22float2(k2[i]);
            dotp += qv[2 * i] * kf.x + qv[2 * i + 1] * kf.y;
        }
        dotp = warp_sum(dotp);
        const float nm = fmaxf(mx, dotp);
        const float c = expf(mx - nm), ex = expf(dotp - nm);
        sum = sum * c + ex;
        const uint4 vraw = *reinterpret_cast<const uint4*>((far ? vfar : vc) + row);
        const __half2* v2 = reinterpret_cast<const __half2*>(&vraw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __half22float2(v2[i]);
            acc[2 * i] = acc[2 * i] * c + ex * vf.x;
            acc[2 * i + 1] = acc[2 * i + 1] * c + ex * vf.y;
        }
        mx = nm;
    }
    if (lane == 0) { wm[warp] = mx; wl[warp] = sum; }
#pragma unroll
    for (int i = 0; i < 8; ++i) wo[warp][8 * lane + i] = acc[i];
    __syncthreads();
    float m = -INFINITY;
    for (int w = 0; w < 8; ++w) m = fmaxf(m, wm[w]);
    float* out = part + ((size_t(t) * HEADS + h) * splits + s) * (2 + D);
    const int j = threadIdx.x;
    float o = 0.f, l = 0.f;
    for (int w = 0; w < 8; ++w) {
        const float c = wm[w] == -INFINITY ? 0.f : expf(wm[w] - m);
        o += wo[w][j] * c;
        l += wl[w] * c;
    }
    out[2 + j] = o;
    if (j == 0) { out[0] = m; out[1] = l; }
}

// ---- Flash attention of a chunk of prompt on mma.sync m16n8k16 (f16 in, f32 sums), the
// running output in registers. A block takes 16 queries and the 8 heads that share a KV
// head, a warp each, so each K/V tile in shared memory serves 8 heads; tiles of 16 keys,
// double-buffered with cp.async. mask (null: every earlier key): per token, `words`
// words holding a bit per KPOOL-key block it may see (QSA's selection, qwen4_sel_mask);
// its unfinished block is always seen. Each of `splits` blocks along z takes an equal
// share of the key tiles in [lo, hi) (multiples of KT) and writes split zbase + z of the
// zall in qwen4_attn_combine's part: a launch per key window adds its splits to one
// part. Keys at `near` and after come from kfar/vfar (row near first) instead of kc/vc.
// Grid (KV_HEADS, ceil(T / 16), splits), 256 threads.
namespace fa2 {
constexpr int QT = 16, KT = 16;  // 4 K/V tiles of 16 keys fit the 48 KB static limit
// Words of qwen4_attn_fa's selection bitmap, a bit per KPOOL keys: 262144 positions.
constexpr int FA_WORDS = 262144 / KPOOL / 32;
constexpr int LD = D + 8;  // a padded row: the fragment loads hit 32 distinct banks
constexpr float LOG2E = 1.4426950408889634f;
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack(float x, float y) {
    __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
}  // namespace fa2

extern "C" __global__ void __launch_bounds__(256, 1) qwen4_attn_fa(
    const __half* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
    const uint32_t* __restrict__ mask, int words, float* __restrict__ part, int pos0, int T,
    float scale, int zall, int zbase, int lo, int hi, int near, const __half* __restrict__ kfar,
    const __half* __restrict__ vfar) {
    using namespace fa2;
    __shared__ __align__(16) __half sk[2][KT][LD];
    __shared__ __align__(16) __half sv[2][KT][LD];
    const int kvh = blockIdx.x, t0 = blockIdx.y * QT;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int h = kvh * (HEADS / KV_HEADS) + warp;
    const int tn = min(QT, T - t0);
    const int last = pos0 + t0 + tn - 1;
    const int ldk = KV_HEADS * D;
    const float sc = scale * LOG2E;  // exp2 below

    // This thread's rows: g and g + 8 of the block's 16 tokens.
    const int r[2] = {t0 + g, t0 + g + 8};
    uint32_t qa[D / 16][4];
#pragma unroll
    for (int ks = 0; ks < D / 16; ++ks)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r[i & 1], col = 16 * ks + 2 * c + 8 * (i >> 1);
            qa[ks][i] = row < T ? *reinterpret_cast<const uint32_t*>(q + size_t(row) * HEADS * D + h * D + col)
                                : 0u;
        }

    // The KPOOL-key blocks some token of this block sees, OR'd once into shared memory:
    // walking the tiles then reads bits, where testing each tile against every token's
    // mask cost a block barrier per tile, linear in the context however few it selects.
    __shared__ uint32_t seen[FA_WORDS];
    if (mask) {
        for (int w = tid; w < words; w += 256) {
            uint32_t u = 0;
            for (int i = 0; i < tn; ++i) u |= mask[size_t(t0 + i) * words + w];
            seen[w] = u;
        }
        __syncthreads();
        // Each token's unfinished block is always seen.
        if (tid < tn) {
            const int pos = pos0 + t0 + tid;
            for (int b = (pos + 1) / KPOOL; b <= pos / KPOOL; ++b) atomicOr(&seen[b / 32], 1u << (b % 32));
        }
        __syncthreads();
    }
    // This split's share of the key tiles: [first, tiles).
    const int splits = gridDim.z;
    const int t_lo = lo / KT, t_hi = min(last / KT + 1, hi / KT);
    const int share = (max(0, t_hi - t_lo) + splits - 1) / splits;
    const int first = min(t_hi, t_lo + int(blockIdx.z) * share), tiles = min(t_hi, first + share);
    constexpr uint32_t TILE_BITS = (1u << (KT / KPOOL)) - 1;
    auto needed = [&](int j) {
        const int b = j * (KT / KPOOL);
        return ((seen[b / 32] >> (b % 32)) & TILE_BITS) != 0;
    };
    auto next = [&](int j) {
        if (!mask) return j + 1 < tiles ? j + 1 : -1;
        for (++j; j < tiles; ++j) {
            // A word with nothing seen skips its tiles at once.
            const int b = j * (KT / KPOOL);
            if (b % 32 == 0 && seen[b / 32] == 0) {
                j += 32 / (KT / KPOOL) - 1;
                continue;
            }
            if (needed(j)) return j;
        }
        return -1;
    };
    // Keys from `near` on are in host memory, staged into kfar/vfar for this call: a
    // tile (near is a multiple of KT) reads one or the other.
    auto load = [&](int buf, int j) {
        const int p0 = j * KT;
        const bool far = p0 >= near;
        const __half* kb = far ? kfar : kc;
        const __half* vb = far ? vfar : vc;
        const int q0 = far ? p0 - near : p0;
        for (int i = tid; i < KT * D / 8; i += 256) {
            const int row = i / (D / 8), col = (i % (D / 8)) * 8;
            const size_t off = size_t(q0 + row) * ldk + kvh * D + col;
            cp16(&sk[buf][row][col], kb + off);
            cp16(&sv[buf][row][col], vb + off);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float o[D / 8][4];
#pragma unroll
    for (int n = 0; n < D / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    int j = first >= tiles ? -1 : (!mask || needed(first)) ? first : next(first), buf = 0;
    if (j >= 0) load(0, j);
    while (j >= 0) {
        const int jn = next(j);
        if (jn >= 0) {
            load(buf ^ 1, jn);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        const int p0 = j * KT;
        // S [16][KT] = Q K^T.
        float s[KT / 8][4];
#pragma unroll
        for (int n = 0; n < KT / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks)
#pragma unroll
            for (int n = 0; n < KT / 8; ++n) {
                const __half* kr = &sk[buf][8 * n + g][16 * ks + 2 * c];
                mma(s[n], qa[ks], *reinterpret_cast<const uint32_t*>(kr),
                    *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        // Mask, then the online softmax of each row (4 lanes share a row).
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int pos = pos0 + r[i];
            const int tail0 = (pos + 1) / KPOOL * KPOOL;
            uint32_t bits = ~0u;
            if (mask && r[i] < T)
                bits = mask[size_t(r[i]) * words + p0 / KPOOL / 32] >> (p0 / KPOOL % 32);
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < KT / 8; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int p = p0 + 8 * n + 2 * c + e;
                    const bool see = p <= pos && (p >= tail0 || ((bits >> ((p - p0) / KPOOL)) & 1u));
                    float& v = s[n][2 * i + e];
                    v = see ? v * sc : -INFINITY;
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            const float mn = fmaxf(m[i], mx);
            const float corr = mn == -INFINITY ? 1.f : exp2f(m[i] - mn);
            float sum = 0.f;
#pragma unroll
            for (int n = 0; n < KT / 8; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float& v = s[n][2 * i + e];
                    v = mn == -INFINITY ? 0.f : exp2f(v - mn);
                    sum += v;
                }
            l[i] = l[i] * corr + sum;
            m[i] = mn;
#pragma unroll
            for (int n = 0; n < D / 8; ++n) {
                o[n][2 * i] *= corr;
                o[n][2 * i + 1] *= corr;
            }
        }
        // O += P V: P's accumulator layout is the A operand's; V through ldmatrix.trans.
#pragma unroll
        for (int kk = 0; kk < KT / 16; ++kk) {
            const uint32_t pa[4] = {pack(s[2 * kk][0], s[2 * kk][1]), pack(s[2 * kk][2], s[2 * kk][3]),
                                    pack(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                    pack(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (int n2 = 0; n2 < D / 16; ++n2) {
                const __half* vr = &sv[buf][16 * kk + (lane & 15)][16 * n2 + (lane >> 4) * 8];
                const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(vr));
                uint32_t b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                             : "r"(addr));
                mma(o[2 * n2], pa, b0, b1);
                mma(o[2 * n2 + 1], pa, b2, b3);
            }
        }
        __syncthreads();
        buf ^= 1;
        j = jn;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffff, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffff, l[i], 2);
        if (r[i] >= T) continue;
        float* out = part + ((size_t(r[i]) * HEADS + h) * zall + zbase + blockIdx.z) * (2 + D);
#pragma unroll
        for (int n = 0; n < D / 8; ++n) {
            out[2 + 8 * n + 2 * c] = o[n][2 * i];
            out[2 + 8 * n + 2 * c + 1] = o[n][2 * i + 1];
        }
        if (c == 0) { out[0] = m[i] / LOG2E; out[1] = l[i]; }
    }
}

// Each token's QSA selection (sel: IDX_TOP blocks, -1 none) as qwen4_attn_fa's bitmap.
// Grid T, 256 threads.
extern "C" __global__ void qwen4_sel_mask(const int* __restrict__ sel, uint32_t* __restrict__ mask,
                                          int words) {
    uint32_t* mine = mask + size_t(blockIdx.x) * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) mine[i] = 0u;
    __syncthreads();
    for (int i = threadIdx.x; i < IDX_TOP; i += blockDim.x) {
        const int b = sel[size_t(blockIdx.x) * IDX_TOP + i];
        if (b >= 0) atomicOr(&mine[b >> 5], 1u << (b & 31));
    }
}
