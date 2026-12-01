// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// teeny-llm's Inkling-2 sink attention for a chunk of prompt: the arguments of
// native/sink_attention.cu and the same result, on a grid of x = ceil(T / 16) token
// blocks, y = KVH kv heads.
//
// The decode kernel gives each block one token, so in a 64-token chunk every token
// read its kv head's whole key range again: half a gigabyte a launch at 4K keys,
// which is what it took to run. Here a block takes sixteen tokens and the G query
// heads of one kv head, 16 * G query rows, and reads each key tile once for all of
// them.
//
// A trip stages 16 keys and their values in shared memory, the keys transposed so
// each lane reads its own key's column without bank conflicts. Warp w owns tokens
// 4w .. 4w + 3 of the block, 4 * G rows; for the scores, lane j < 16 takes key j
// against the first half of those rows and lane j + 16 against the second, then an
// online softmax per row across the half-warp. For the values, each lane owns four of
// the head's 128 dimensions for all of the warp's rows, taking each key's weights
// from the lane that scored it. The sink joins at the end as in decode: a key with
// no value.
//
// A chunk has few token blocks (four, for 64 tokens), so a long context's keys are
// also split z = S ways across blocks, as in decode: each leaves its rows' partial
// softmax in `g_part`, and the last of a token block's S to finish -- counted in
// `g_count` -- combines them in order, adds the sink and writes the output.
//
// Requires HD == 128 and G = H / KVH <= 3; the op uses the decode kernel otherwise.

#include <cstdint>

namespace {
constexpr int THREADS = 128;
constexpr int HD = 128;
constexpr int TQ = 16;            // tokens a block
constexpr int TPW = 4;            // tokens a warp
constexpr int MAXG = 3;
constexpr int KT = 16;            // keys a trip
constexpr int MAXRW = TPW * MAXG; // rows a warp
constexpr int HALF = MAXRW / 2;   // rows a half-warp scores
constexpr float NEG = -1.0e30f;
// (token block, kv head, split) partials the buffers hold; the op keeps within.
constexpr int MAX_PARTS = 512;
constexpr int MAX_COUNTERS = 256;
// A row's partial: m, l, two words of padding, then 128 values, 16-byte aligned.
constexpr int PROW = HD + 4;
constexpr int PART = TQ * MAXG * PROW;

__device__ float g_part[MAX_PARTS * PART];
__device__ unsigned int g_count[MAX_COUNTERS];

__device__ __forceinline__ float load_elem(const float* row, int er, int half, bool packed) {
    if (!packed) return row[er];
    const bool upper = er < half;
    const uint32_t w = __float_as_uint(row[upper ? er : er - half]);
    return __uint_as_float(upper ? (w & 0xFFFF0000u) : (w << 16));
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) sink_attention_chunk_native(
    const float* __restrict__ q, const float* __restrict__ kn, const float* __restrict__ vn,
    const float* __restrict__ kc, const float* __restrict__ vc, const float* __restrict__ bias,
    const float* __restrict__ sinks, float* __restrict__ out, int H, int KVH, int hd, int P, int LO,
    int W, int BSTRIDE, int BBASE, int EXT, int RING, int QKV, float scale, int T, void* global_scratch,
    void* profile_scratch) {
    (void)hd;
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ __align__(16) float s_q[TQ * MAXG][HD];
    // Keys row-major, rows padded so sixteen lanes' float4 reads of sixteen keys
    // spread over the banks.
    __shared__ __align__(16) float s_k[KT][HD + 4];
    __shared__ float s_v[KT][HD];

    const int G = H / KVH;
    const int RW = TPW * G;
    const int t0 = blockIdx.x * TQ;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_row = KVH * HD;
    const bool packed = QKV == 2;
    const int half = kv_row / 2;
    const int crow = packed ? half : kv_row;

    // The block's real tokens: the last block of a chunk may have fewer than 16.
    const int tokens = min(TQ, T - t0);

    // Queries of the block's rows, scaled: row r = token (r / G), head kvh * G + r % G.
    for (int e = tid; e < TQ * G * (HD / 4); e += THREADS) {
        const int r = e / (HD / 4);
        const int d = (e % (HD / 4)) * 4;
        const int t = t0 + r / G;
        const int qh = t * H + kvh * G + r % G;
        const float4 v = r / G < tokens ? __ldg(reinterpret_cast<const float4*>(q + size_t(qh) * HD + d))
                                         : make_float4(0.f, 0.f, 0.f, 0.f);
        s_q[r][d] = v.x * scale;
        s_q[r][d + 1] = v.y * scale;
        s_q[r][d + 2] = v.z * scale;
        s_q[r][d + 3] = v.w * scale;
    }

    // This warp's rows and, for scoring, this half-warp's.
    const int wr0 = warp * RW;           // the warp's first block row
    const int key = lane & 15;
    const int hr0 = (lane >> 4) * (RW / 2);
    float m[HALF], l[HALF];
#pragma unroll
    for (int i = 0; i < HALF; ++i) {
        m[i] = NEG;
        l[i] = 0.f;
    }
    float acc[MAXRW][4];
#pragma unroll
    for (int i = 0; i < MAXRW; ++i)
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[i][d] = 0.f;

    // The keys any of the block's tokens sees.
    const int qlast = P + t0 + tokens - 1;
    const int kfirst = max(LO, P + t0 - W + 1);
    // This split's share of the keys, whole tiles each.
    const int S = gridDim.z;
    const int split = blockIdx.z;
    const int tiles = (qlast - kfirst + KT) / KT;
    const int per = (tiles + S - 1) / S;
    const int kbeg = kfirst + split * per * KT;
    const int kend = min(qlast, kfirst + (split + 1) * per * KT - 1);
    __syncthreads();

    for (int j0 = kbeg; j0 <= kend; j0 += KT) {
        // Stage KT keys (transposed) and values.
        for (int e = tid; e < KT * HD; e += THREADS) {
            const int jj = e / HD;
            const int d = e % HD;
            const int j = j0 + jj;
            float kvk = 0.f, kvv = 0.f;
            if (j <= kend) {
                const int er = kvh * HD + d;
                if (j < P) {
                    const int r = j % RING;
                    kvk = load_elem(kc + size_t(r) * crow, er, half, packed);
                    kvv = load_elem(vc + size_t(r) * crow, er, half, packed);
                } else {
                    kvk = kn[size_t(j - P) * kv_row + er];
                    kvv = vn[size_t(j - P) * kv_row + er];
                }
            }
            s_k[jj][d] = kvk;
            s_v[jj][d] = kvv;
        }
        __syncthreads();

        // Scores: this lane's key against its half-warp's rows.
        const int j = j0 + key;
        float sc[HALF], p[HALF];
#pragma unroll
        for (int i = 0; i < HALF; ++i) sc[i] = 0.f;
        // Four dimensions a step: one float4 of the key and one of each row's query,
        // where one dimension a step took a load for every multiply.
        for (int d = 0; d < HD; d += 4) {
            const float4 kd = *reinterpret_cast<const float4*>(&s_k[key][d]);
#pragma unroll
            for (int i = 0; i < HALF; ++i) {
                if (i < RW / 2) {
                    const float4 qd = *reinterpret_cast<const float4*>(&s_q[wr0 + hr0 + i][d]);
                    sc[i] = fmaf(qd.x, kd.x, sc[i]);
                    sc[i] = fmaf(qd.y, kd.y, sc[i]);
                    sc[i] = fmaf(qd.z, kd.z, sc[i]);
                    sc[i] = fmaf(qd.w, kd.w, sc[i]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < HALF; ++i) {
            if (i >= RW / 2) break;
            const int r = wr0 + hr0 + i;
            const int t = t0 + r / G;
            const int qpos = P + t;
            const int qh = t * H + kvh * G + r % G;
            const bool seen = r / G < tokens && j <= kend && j <= qpos && j >= max(LO, qpos - W + 1);
            float s = NEG;
            if (seen) {
                s = sc[i];
                if (j > qpos - EXT) s += __ldg(bias + size_t(qh) * BSTRIDE + (j - BBASE));
            }
            // Online softmax across the half-warp's 16 keys.
            float mx = s;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mn = fmaxf(m[i], mx);
            const float pe = seen ? __expf(s - mn) : 0.f;
            float sum = pe;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float alpha = __expf(m[i] - mn);
            l[i] = l[i] * alpha + sum;
            m[i] = mn;
            p[i] = pe;
            sc[i] = alpha;  // kept for the values' rescale
        }

        // Values: lane owns dimensions 4 * lane .. 4 * lane + 3 of every warp row.
#pragma unroll
        for (int rr = 0; rr < MAXRW; ++rr) {
            if (rr >= RW) break;
            const int src_half = rr < RW / 2 ? 0 : 16;
            const int i = rr < RW / 2 ? rr : rr - RW / 2;
            // alpha of row rr, from any lane of its half-warp.
            float alpha = 0.f;
#pragma unroll
            for (int k = 0; k < HALF; ++k)
                if (k == i) alpha = sc[k];
            alpha = __shfl_sync(0xffffffffu, alpha, src_half);
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[rr][d] *= alpha;
            float pi = 0.f;
#pragma unroll
            for (int k = 0; k < HALF; ++k)
                if (k == i) pi = p[k];
#pragma unroll
            for (int jj = 0; jj < KT; ++jj) {
                const float pj = __shfl_sync(0xffffffffu, pi, src_half + jj);
                const float4 v = *reinterpret_cast<const float4*>(&s_v[jj][lane * 4]);
                acc[rr][0] = fmaf(pj, v.x, acc[rr][0]);
                acc[rr][1] = fmaf(pj, v.y, acc[rr][1]);
                acc[rr][2] = fmaf(pj, v.z, acc[rr][2]);
                acc[rr][3] = fmaf(pj, v.w, acc[rr][3]);
            }
        }
        __syncthreads();
    }

    // Each row's m and l, which are on every lane of its half-warp, to every lane.
    float rm[MAXRW], rl[MAXRW];
#pragma unroll
    for (int rr = 0; rr < MAXRW; ++rr) {
        const int src_half = rr < RW / 2 ? 0 : 16;
        const int i = rr < RW / 2 ? rr : rr - RW / 2;
        float mi = 0.f, li = 0.f;
#pragma unroll
        for (int k = 0; k < HALF; ++k)
            if (k == i) {
                mi = m[k];
                li = l[k];
            }
        rm[rr] = __shfl_sync(0xffffffffu, mi, src_half);
        rl[rr] = __shfl_sync(0xffffffffu, li, src_half);
    }

    if (S > 1) {
        __shared__ bool s_last;
        const int pair = blockIdx.x * KVH + kvh;
        // This split's rows: m, l and the lane's four dimensions of each.
#pragma unroll
        for (int rr = 0; rr < MAXRW; ++rr) {
            if (rr >= RW) break;
            float* p = g_part + (size_t(pair * S + split) * (TQ * MAXG) + wr0 + rr) * PROW;
            if (lane == 0) {
                p[0] = rm[rr];
                p[1] = rl[rr];
            }
            *reinterpret_cast<float4*>(p + 4 + lane * 4) =
                make_float4(acc[rr][0], acc[rr][1], acc[rr][2], acc[rr][3]);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) s_last = atomicAdd(&g_count[pair], 1u) == unsigned(S - 1);
        __syncthreads();
        if (!s_last) return;
        __threadfence();
#pragma unroll
        for (int rr = 0; rr < MAXRW; ++rr) {
            if (rr >= RW) break;
            float mm = NEG;
            for (int z = 0; z < S; ++z)
                mm = fmaxf(mm, __ldcg(g_part + (size_t(pair * S + z) * (TQ * MAXG) + wr0 + rr) * PROW));
            float ll = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int z = 0; z < S; ++z) {
                const float* p = g_part + (size_t(pair * S + z) * (TQ * MAXG) + wr0 + rr) * PROW;
                const float f = __expf(__ldcg(p) - mm);
                ll += __ldcg(p + 1) * f;
                const float4 v = __ldcg(reinterpret_cast<const float4*>(p + 4 + lane * 4));
                a0 += v.x * f;
                a1 += v.y * f;
                a2 += v.z * f;
                a3 += v.w * f;
            }
            rm[rr] = mm;
            rl[rr] = ll;
            acc[rr][0] = a0;
            acc[rr][1] = a1;
            acc[rr][2] = a2;
            acc[rr][3] = a3;
        }
        if (tid == 0) g_count[pair] = 0;
    }

    // The sink, and the outputs.
#pragma unroll
    for (int rr = 0; rr < MAXRW; ++rr) {
        if (rr >= RW) break;
        const float mi = rm[rr], li = rl[rr];
        const int r = wr0 + rr;
        if (r / G >= tokens) break;
        const int t = t0 + r / G;
        const int qh = t * H + kvh * G + r % G;
        const float sink = __ldg(sinks + qh);
        const float mm = fmaxf(mi, sink);
        const float f = __expf(mi - mm);
        const float inv = 1.f / (li * f + __expf(sink - mm));
        float4 o;
        o.x = acc[rr][0] * f * inv;
        o.y = acc[rr][1] * f * inv;
        o.z = acc[rr][2] * f * inv;
        o.w = acc[rr][3] * f * inv;
        *reinterpret_cast<float4*>(out + size_t(qh) * HD + lane * 4) = o;
    }
}
