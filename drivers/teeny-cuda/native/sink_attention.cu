// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// teeny-llm's Inkling-2 sink attention (models/inkling2/kernels/attention.rs,
// sink_attention_tiled_forward) for a GPU: the same arguments and result, on a grid
// of x = T * KVH (a token and a kv head), y = S splits of the token's keys.
//
// The Triton kernel runs one program per (token, query head) and walks every key in
// turn, so a decode step is 24 programs on a 70-SM GPU, and each kv head's keys are
// read once per query head sharing it. Here a block takes one kv head for all of its
// query heads (GQA: each key is read once, not H / KVH times), and a token's keys
// are split S ways across blocks (flash-decoding), so a long context spreads over
// the whole GPU.
//
// Each warp walks keys of its block's share in turn; a lane holds 4 of a head's 128
// dimensions, so a key is one 16-byte load a lane (bf16 pairs) and a warp reduction
// per query head. The block's four warps meet in shared memory. With S > 1 each
// block leaves its partial softmax in `g_part` and the last block of a (token, kv
// head) to finish -- counted in `g_count` -- combines them, adds the sink and writes
// the output, then clears the count for the next launch. Launches on one stream run
// in order, so the buffers are never shared between two at once.
//
// Requires HD == 128 and H / KVH <= MAX_GROUP; the op uses Triton's kernel otherwise.

#include <cstdint>

namespace {
constexpr int THREADS = 128;
constexpr int WARPS = THREADS / 32;
constexpr int HD = 128;
constexpr int MAX_GROUP = 8;
// (token, kv head, split) partials the buffers hold; the op keeps T * KVH * S within.
constexpr int MAX_PARTS = 2048;
constexpr int MAX_COUNTERS = 1024;
constexpr float NEG = -1.0e30f;

__device__ float g_part[MAX_PARTS * MAX_GROUP * (HD + 2)];
__device__ unsigned int g_count[MAX_COUNTERS];

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Four consecutive elements of a key or value row: f32, or bf16 pairs where word w
// holds element w in its high half and element w + half in its low half.
__device__ __forceinline__ float4 load_row4(const float* row, int er, int half, bool packed) {
    if (!packed) return __ldg(reinterpret_cast<const float4*>(row + er));
    const bool upper = er < half;
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(row + (upper ? er : er - half)));
    auto pick = [upper](uint32_t x) {
        return __uint_as_float(upper ? (x & 0xFFFF0000u) : (x << 16));
    };
    return make_float4(pick(w.x), pick(w.y), pick(w.z), pick(w.w));
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) sink_attention_native(
    const float* __restrict__ q, const float* __restrict__ kn, const float* __restrict__ vn,
    const float* __restrict__ kc, const float* __restrict__ vc, const float* __restrict__ bias,
    const float* __restrict__ sinks, float* __restrict__ out, int H, int KVH, int hd, int P, int LO,
    int W, int BSTRIDE, int BBASE, int EXT, int RING, int QKV, float scale, void* global_scratch,
    void* profile_scratch) {
    (void)hd;
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ float s_m[WARPS][MAX_GROUP];
    __shared__ float s_l[WARPS][MAX_GROUP];
    __shared__ float s_acc[WARPS][MAX_GROUP][HD];
    __shared__ bool s_last;

    const int G = H / KVH;
    const int t = blockIdx.x / KVH;
    const int kvh = blockIdx.x % KVH;
    const int split = blockIdx.y;
    const int S = gridDim.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qpos = P + t;
    const int kv_row = KVH * HD;
    const bool packed = QKV == 2;
    const int half = kv_row / 2;
    const int crow = packed ? half : kv_row;
    const int er = kvh * HD + lane * 4;

    // This token's keys, and this block's share of them.
    const int lo = max(LO, qpos - W + 1);
    const int n = qpos + 1 - lo;
    const int per = (n + S - 1) / S;
    const int j0 = lo + split * per;
    const int j1 = min(qpos + 1, j0 + per);

    float qv[MAX_GROUP][4];
    float m[MAX_GROUP], l[MAX_GROUP], acc[MAX_GROUP][4];
#pragma unroll
    for (int g = 0; g < MAX_GROUP; ++g) {
        m[g] = NEG;
        l[g] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = 0.f;
        if (g < G) {
            const float4 x = __ldg(reinterpret_cast<const float4*>(q + (t * H + kvh * G + g) * HD + lane * 4));
            qv[g][0] = x.x * scale;
            qv[g][1] = x.y * scale;
            qv[g][2] = x.z * scale;
            qv[g][3] = x.w * scale;
        }
    }

    // A key's row of keys and values and its query heads' biases, for the warp.
    auto fetch = [&](int j, float4& k, float4& v, float (&b)[MAX_GROUP]) {
        if (j < P) {
            const int r = j % RING;
            k = load_row4(kc + size_t(r) * crow, er, half, packed);
            v = load_row4(vc + size_t(r) * crow, er, half, packed);
        } else {
            const size_t r = size_t(j - P) * kv_row;
            k = __ldg(reinterpret_cast<const float4*>(kn + r + er));
            v = __ldg(reinterpret_cast<const float4*>(vn + r + er));
        }
        const bool near = j > qpos - EXT;
#pragma unroll
        for (int g = 0; g < MAX_GROUP; ++g)
            b[g] = near && g < G ? __ldg(bias + size_t(t * H + kvh * G + g) * BSTRIDE + (j - BBASE)) : 0.f;
    };

    // Each warp's keys in turn, the next key's loads issued before this one is
    // scored: one at a time, every key waited out its loads' latency (the bias's
    // after the key's), and a decode step ran at a sixth of the memory's bandwidth.
    float4 k_next, v_next;
    float b_next[MAX_GROUP];
    if (j0 + warp < j1) fetch(j0 + warp, k_next, v_next, b_next);
    for (int j = j0 + warp; j < j1; j += WARPS) {
        const float4 k = k_next, v = v_next;
        float b[MAX_GROUP];
#pragma unroll
        for (int g = 0; g < MAX_GROUP; ++g) b[g] = b_next[g];
        if (j + WARPS < j1) fetch(j + WARPS, k_next, v_next, b_next);
#pragma unroll
        for (int g = 0; g < MAX_GROUP; ++g) {
            if (g >= G) break;
            const float s = warp_sum(qv[g][0] * k.x + qv[g][1] * k.y + qv[g][2] * k.z + qv[g][3] * k.w) + b[g];
            const float mn = fmaxf(m[g], s);
            const float a = __expf(m[g] - mn);
            const float p = __expf(s - mn);
            l[g] = l[g] * a + p;
            acc[g][0] = acc[g][0] * a + p * v.x;
            acc[g][1] = acc[g][1] * a + p * v.y;
            acc[g][2] = acc[g][2] * a + p * v.z;
            acc[g][3] = acc[g][3] * a + p * v.w;
            m[g] = mn;
        }
    }

    // The block's four warps, met in shared memory.
#pragma unroll
    for (int g = 0; g < MAX_GROUP; ++g) {
        if (g >= G) break;
        if (lane == 0) {
            s_m[warp][g] = m[g];
            s_l[warp][g] = l[g];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) s_acc[warp][g][lane * 4 + i] = acc[g][i];
    }
    __syncthreads();

    // Thread d of the block owns dimension d of every query head from here on.
    const int d = threadIdx.x;
    float bm[MAX_GROUP], bl[MAX_GROUP], bacc[MAX_GROUP];
    for (int g = 0; g < G; ++g) {
        float mm = NEG;
        for (int w = 0; w < WARPS; ++w) mm = fmaxf(mm, s_m[w][g]);
        float ll = 0.f, aa = 0.f;
        for (int w = 0; w < WARPS; ++w) {
            const float f = __expf(s_m[w][g] - mm);
            ll += s_l[w][g] * f;
            aa += s_acc[w][g][d] * f;
        }
        bm[g] = mm;
        bl[g] = ll;
        bacc[g] = aa;
    }

    const int pair = t * KVH + kvh;
    if (S > 1) {
        // Leave this split's partial, and let the last split of the pair combine.
        for (int g = 0; g < G; ++g) {
            float* p = g_part + (size_t(pair * S + split) * MAX_GROUP + g) * (HD + 2);
            p[2 + d] = bacc[g];
            if (d == 0) {
                p[0] = bm[g];
                p[1] = bl[g];
            }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) s_last = atomicAdd(&g_count[pair], 1u) == unsigned(S - 1);
        __syncthreads();
        if (!s_last) return;
        __threadfence();
        for (int g = 0; g < G; ++g) {
            float mm = NEG;
            for (int s = 0; s < S; ++s)
                mm = fmaxf(mm, __ldcg(g_part + (size_t(pair * S + s) * MAX_GROUP + g) * (HD + 2)));
            float ll = 0.f, aa = 0.f;
            for (int s = 0; s < S; ++s) {
                const float* p = g_part + (size_t(pair * S + s) * MAX_GROUP + g) * (HD + 2);
                const float f = __expf(__ldcg(p) - mm);
                ll += __ldcg(p + 1) * f;
                aa += __ldcg(p + 2 + d) * f;
            }
            bm[g] = mm;
            bl[g] = ll;
            bacc[g] = aa;
        }
        if (threadIdx.x == 0) g_count[pair] = 0;
    }

    // The sink: a key with no value, so it adds to the denominator only.
    for (int g = 0; g < G; ++g) {
        const int qh = t * H + kvh * G + g;
        const float sink = __ldg(sinks + qh);
        const float mm = fmaxf(bm[g], sink);
        const float f = __expf(bm[g] - mm);
        out[size_t(qh) * HD + d] = bacc[g] * f / (bl[g] * f + __expf(sink - mm));
    }
}
