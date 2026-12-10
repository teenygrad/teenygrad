// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Qwen4's IQ3_S and Q4_K projections of a chunk of prompt on int8 tensor cores, as
// llama.cpp's MMQ does it: the activations are rounded to int8 with an f32 scale per 32
// (qwen4_i8_quant), each weight group of 32 is decoded to its integers once (IQ3_S: the
// signed grid values; Q4_K: the 4-bit values, its min taken out through the activation
// group's sum), and mma.sync m16n8k32 multiplies them; each group's int32 result is scaled
// into f32 accumulators in registers. qwen4_tc.cu's f16 kernel spends as long decoding to
// floats as multiplying; here a decoded weight is a byte.
//
//   y[s, n] = sum_g ws[n, g] xs[s, g] (q_w . q_x)[g] - wm[n, g] xm[s, g]
//
// lists, slots, split-K and the grid as qwen4_tc: x = ceil(N / ROWS), y = experts,
// z = ceil(list / SL) * kparts; 256 threads. K is a multiple of 256.
// `qwen4_i8_native` is the build's entry.

#include "iq_gemv.cuh"

namespace i8 {
constexpr int SLOTS = 128, KS = 128, G = KS / 32;
constexpr int STRIDE = KS / 4 + 4;  // words a row: conflict-free fragment loads

struct Iq3s {
    static constexpr int BYTES = 110;
    static constexpr bool MIN = false;
    // A piece's raw bytes, fetched in one pass so a thread's pieces load in parallel.
    struct Raw {
        uint32_t h, q0, q1, bits;
    };
    __device__ static void fetch(const uint8_t* b, int lane, Raw& r) {
        const int ib32 = lane >> 2, l = lane & 3;
        r.h = b[66 + ib32];
        r.q0 = b[2 + 8 * ib32 + 2 * l];
        r.q1 = b[3 + 8 * ib32 + 2 * l];
        r.bits = b[74 + 4 * ib32 + l];
    }
    // The 8 values of piece `lane` (0..31) as int8.
    __device__ static void decode(const Raw& r, int lane, uint32_t* q) {
        const int l = lane & 3;
        const uint32_t h = r.h;
        const uint32_t g1 = iq3s_grid[r.q0 | ((h << (8 - 2 * l)) & 256u)];
        const uint32_t g2 = iq3s_grid[r.q1 | ((h << (7 - 2 * l)) & 256u)];
        const uint32_t bits = r.bits;
        // Negate the bytes whose sign bit is set: (g ^ m) - m per byte, m = 0xFF where set.
        auto neg = [](uint32_t g, uint32_t s4) {
            uint32_t m = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) m |= ((s4 >> j) & 1u) * (0xFFu << (8 * j));
            return __vsub4(g ^ m, m);
        };
        q[0] = neg(g1, bits & 15u);
        q[1] = neg(g2, bits >> 4);
    }
    __device__ static void scale(const uint8_t* b, int ib32, float& s, float& m) {
        const uint32_t sc = (b[106 + ib32 / 2] >> (4 * (ib32 & 1))) & 0x0Fu;
        s = iq::half_at(b) * float(1 + 2 * sc);
        m = 0.f;
    }
};

struct Q4k {
    static constexpr int BYTES = 144;
    static constexpr bool MIN = true;
    struct Raw {
        uint32_t w0, w1;
    };
    __device__ static void fetch(const uint8_t* b, int lane, Raw& r) {
        const int ib = lane >> 2, l = lane & 3;
        const uint8_t* qs = b + 16 + 32 * (ib >> 1) + 8 * l;
        r.w0 = *reinterpret_cast<const uint32_t*>(qs);
        r.w1 = *reinterpret_cast<const uint32_t*>(qs + 4);
    }
    __device__ static void decode(const Raw& r, int lane, uint32_t* q) {
        const int shift = ((lane >> 2) & 1) * 4;
        q[0] = (r.w0 >> shift) & 0x0F0F0F0Fu;
        q[1] = (r.w1 >> shift) & 0x0F0F0F0Fu;
    }
    __device__ static void scale(const uint8_t* b, int ib, float& s, float& m) {
        const uint8_t* sc = b + 4;
        int a, c;
        if (ib < 4) {
            a = sc[ib] & 63;
            c = sc[ib + 4] & 63;
        } else {
            a = (sc[ib + 4] & 0x0F) | ((sc[ib - 4] >> 6) << 4);
            c = (sc[ib + 4] >> 4) | ((sc[ib] >> 6) << 4);
        }
        s = iq::half_at(b) * float(a);
        m = iq::half_at(b + 2) * float(c);
    }
};

__device__ __forceinline__ void mma(int* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// A block takes ROWS rows by SL slots; each warp 16 MT rows by 8 NT slots.
template <class Q, int SL, int ROWS, int MT, int NT>
__device__ __forceinline__ void gemm(const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                     const float* __restrict__ xm, const uint8_t* __restrict__ w,
                                     const int* __restrict__ lists, float* __restrict__ y, int N, int K, int TOP_K,
                                     int list, int kparts, int dense, size_t pstride) {
    __shared__ __align__(16) uint32_t sw[ROWS][STRIDE];
    __shared__ __align__(16) uint32_t sx[SL][STRIDE];
    __shared__ float wsc[ROWS][G], wmn[ROWS][G], xsc[SL][G], xsm[SL][G];
    __shared__ int slot[SL];
    const int expert = blockIdx.y;
    const int* mine = lists + size_t(expert) * (list + 1);
    // dense > 0: the slots are 0 .. dense - 1 (a dense projection), no list.
    const int count = dense > 0 ? dense : mine[0];
    const int sblocks = (list + SL - 1) / SL;
    const int kp = blockIdx.z / sblocks;
    const int kn = K / kparts, kbeg = kp * kn;
    const int s0 = (blockIdx.z % sblocks) * SL;
    if (s0 >= count) return;
    const int sn = min(SL, count - s0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    if (tid < SL) slot[tid] = tid < sn ? (dense > 0 ? s0 + tid : mine[1 + s0 + tid]) : -1;
    const int n0 = blockIdx.x * ROWS;
    const size_t row_bytes = size_t(K / iq::QK) * Q::BYTES;
    const uint8_t* rows = w + (size_t(expert) * N + n0) * row_bytes;
    constexpr int RW = ROWS / (16 * MT);
    static_assert(RW * (SL / (8 * NT)) == 8, "8 warps cover the tile");
    const int wr = (warp % RW) * 16 * MT, ws = (warp / RW) * 8 * NT;
    const bool live = ws < sn;
    float acc[MT][NT][4] = {};
    __syncthreads();
    for (int k0 = kbeg; k0 < kbeg + kn; k0 += KS) {
        const int blk = k0 / iq::QK, piece0 = (k0 % iq::QK) / 8;
        // Weights: ROWS rows x 16 pieces of 8. All of a thread's raw bytes are fetched
        // first, so its loads are in flight together, then decoded. A thread's piece
        // number is the same for each of its rows (256 is a multiple of 16).
        {
            constexpr int PER = ROWS * (KS / 8) / 256;
            const int p = tid % (KS / 8);
            typename Q::Raw raw[PER];
            float s[PER], m[PER];
#pragma unroll
            for (int u = 0; u < PER; ++u) {
                const int r = (tid + 256 * u) / (KS / 8);
                const uint8_t* b = rows + size_t(r) * row_bytes + size_t(blk) * Q::BYTES;
                raw[u] = {};
                s[u] = m[u] = 0.f;
                if (n0 + r < N) {
                    Q::fetch(b, piece0 + p, raw[u]);
                    if ((p & 3) == 0) Q::scale(b, (piece0 + p) >> 2, s[u], m[u]);
                }
            }
#pragma unroll
            for (int u = 0; u < PER; ++u) {
                const int r = (tid + 256 * u) / (KS / 8);
                uint32_t q[2];
                Q::decode(raw[u], piece0 + p, q);
                if (n0 + r >= N) q[0] = q[1] = 0;
                sw[r][2 * p] = q[0];
                sw[r][2 * p + 1] = q[1];
                if ((p & 3) == 0) {
                    wsc[r][p >> 2] = s[u];
                    wmn[r][p >> 2] = m[u];
                }
            }
        }
        // Activations: SL slots x 128 bytes as 16-byte pieces, four per thread.
#pragma unroll
        for (int i = tid; i < SL * (KS / 16); i += 256) {
            const int si = i / (KS / 16), p = i % (KS / 16);
            const int sl = slot[si];
            uint4 v = make_uint4(0, 0, 0, 0);
            if (sl >= 0) v = *reinterpret_cast<const uint4*>(xq + size_t(sl / TOP_K) * K + k0 + 16 * p);
            *reinterpret_cast<uint4*>(&sx[si][4 * p]) = v;
        }
        for (int i = tid; i < SL * G; i += 256) {
            const int si = i / G, gi = i % G;
            const int sl = slot[si];
            float a = 0.f, m = 0.f;
            if (sl >= 0) {
                const size_t o = size_t(sl / TOP_K) * (K / 32) + k0 / 32 + gi;
                a = xs[o];
                m = xm[o];
            }
            xsc[si][gi] = a;
            xsm[si][gi] = m;
        }
        __syncthreads();
        if (live) {
#pragma unroll
            for (int gi = 0; gi < G; ++gi) {
                // The warp's weight fragments and row scales, then the slot tiles one at a
                // time: each B fragment and its column scales are loaded just before use.
                uint32_t a[MT][4];
                float s0r[MT], s1r[MT], m0r[MT], m1r[MT];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int r = wr + 16 * mt + g;
                    a[mt][0] = sw[r][8 * gi + tig];
                    a[mt][1] = sw[r + 8][8 * gi + tig];
                    a[mt][2] = sw[r][8 * gi + 4 + tig];
                    a[mt][3] = sw[r + 8][8 * gi + 4 + tig];
                    s0r[mt] = wsc[r][gi];
                    s1r[mt] = wsc[r + 8][gi];
                    if constexpr (Q::MIN) {
                        m0r[mt] = wmn[r][gi];
                        m1r[mt] = wmn[r + 8][gi];
                    }
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (ws + 8 * nt >= sn) break;  // warp-uniform: an expert's slots end early
                    const int c = ws + 8 * nt + g, col = ws + 8 * nt + 2 * tig;
                    const uint32_t bf[2] = {sx[c][8 * gi + tig], sx[c][8 * gi + 4 + tig]};
                    const float x0 = xsc[col][gi], x1 = xsc[col + 1][gi];
                    float n0s = 0.f, n1s = 0.f;
                    if constexpr (Q::MIN) {
                        n0s = xsm[col][gi];
                        n1s = xsm[col + 1][gi];
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        int cc[4] = {0, 0, 0, 0};
                        mma(cc, a[mt], bf);
                        float* o = acc[mt][nt];
                        o[0] = fmaf(float(cc[0]), s0r[mt] * x0, o[0]);
                        o[1] = fmaf(float(cc[1]), s0r[mt] * x1, o[1]);
                        o[2] = fmaf(float(cc[2]), s1r[mt] * x0, o[2]);
                        o[3] = fmaf(float(cc[3]), s1r[mt] * x1, o[3]);
                        if constexpr (Q::MIN) {
                            o[0] = fmaf(-m0r[mt], n0s, o[0]);
                            o[1] = fmaf(-m0r[mt], n1s, o[1]);
                            o[2] = fmaf(-m1r[mt], n0s, o[2]);
                            o[3] = fmaf(-m1r[mt], n1s, o[3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!live) return;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int n = n0 + wr + 16 * mt + g + 8 * (e >> 1);
                const int sl = slot[ws + 8 * nt + 2 * tig + (e & 1)];
                if (sl < 0 || n >= N) continue;
                float* d = y + size_t(sl) * N + n;
                d[size_t(kp) * pstride] = acc[mt][nt][e];  // as in qwen4_tc
            }
}

// Dense projections (a slot per token, all 128 of a block's slots full): one block an
// SM (a thread may hold 255 registers), 128 rows by 128 slots, a warp 16 rows by all 128
// slots so its fragment and row scales serve 16 independent accumulator tiles. Nothing
// waits on global memory outside the MMAs: each GGUF block's raw bytes (a 4-byte aligned
// window a row) and each k-step's activations and their scales arrive by cp.async while
// the tensor cores work on the previous step, the activations double-buffered. Dynamic
// shared memory: DENSE_SMEM<Q> bytes. Grid x = ceil(N / 128), z = ceil(T / 128) * kparts.
constexpr int DR = 128, DS = 128;
template <class Q>
struct DenseSmem {
    static constexpr int RAWW = (Q::BYTES + 3) / 4 + 1;
    uint32_t sw[DR][STRIDE];
    uint32_t sx[2][DS][STRIDE];
    uint32_t raw[DR][RAWW];
    float wsc[DR][G], wmn[DR][G], xsc[2][DS][G], xsm[2][DS][G];
};
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}
template <class Q>
__device__ __forceinline__ void gemm_dense(const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                           const float* __restrict__ xm, const uint8_t* __restrict__ w,
                                           float* __restrict__ y, int N, int K, int T, int kparts, size_t pstride) {
    constexpr int NT = DS / 8, RAWW = DenseSmem<Q>::RAWW;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    DenseSmem<Q>& sm = *reinterpret_cast<DenseSmem<Q>*>(smem_raw);
    const int sblocks = (T + DS - 1) / DS;
    const int kp = blockIdx.z / sblocks;
    const int kn = K / kparts, kbeg = kp * kn;
    const int s0 = (blockIdx.z % sblocks) * DS;
    const int sn = min(DS, T - s0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int n0 = blockIdx.x * DR;
    const size_t row_bytes = size_t(K / iq::QK) * Q::BYTES;
    const size_t wbase = reinterpret_cast<size_t>(w) + size_t(n0) * row_bytes;
    const int wr = warp * 16;
    // Raw bytes of GGUF block `blk` of every row; words that start past the block's end
    // are skipped (the last row's window would run off the tensor).
    auto fetch_raw = [&](int blk) {
        for (int i = tid; i < DR * RAWW; i += 256) {
            const int r = i / RAWW, ww = i % RAWW;
            const size_t start = wbase + size_t(r) * row_bytes + size_t(blk) * Q::BYTES;
            const size_t at = (start & ~size_t(3)) + 4 * ww;
            if (n0 + r < N && at < start + Q::BYTES) cp4(&sm.raw[r][ww], reinterpret_cast<const void*>(at));
        }
    };
    // Activations of k-step k0 into buffer `buf`; rows past T are zero (written once).
    auto fetch_x = [&](int buf, int k0) {
#pragma unroll
        for (int i = tid; i < DS * (KS / 16); i += 256) {
            const int si = i / (KS / 16), pp = i % (KS / 16);
            if (si < sn) cp16(&sm.sx[buf][si][4 * pp], xq + size_t(s0 + si) * K + k0 + 16 * pp);
        }
        for (int i = tid; i < DS * G; i += 256) {
            const int si = i / G, gi = i % G;
            if (si < sn) {
                const size_t o = size_t(s0 + si) * (K / 32) + k0 / 32 + gi;
                cp4(&sm.xsc[buf][si][gi], xs + o);
                cp4(&sm.xsm[buf][si][gi], xm + o);
            }
        }
    };
    for (int i = tid; i < 2 * DS * STRIDE; i += 256) {
        const int b = i / (DS * STRIDE), si = (i / STRIDE) % DS;
        if (si >= sn) (&sm.sx[b][0][0])[i % (DS * STRIDE)] = 0u;
    }
    for (int i = tid; i < 2 * DS * G; i += 256) {
        const int b = i / (DS * G), si = (i / G) % DS;
        if (si >= sn) { sm.xsc[b][si][i % G] = 0.f; sm.xsm[b][si][i % G] = 0.f; }
    }
    for (int i = tid; i < DR * RAWW; i += 256) sm.raw[i / RAWW][i % RAWW] = 0u;
    __syncthreads();
    float acc[NT][4] = {};
    constexpr int PER = DR * (KS / 8) / 256;
    const int p = tid % (KS / 8);
    fetch_raw(kbeg / iq::QK);
    fetch_x(0, kbeg);
    asm volatile("cp.async.commit_group;\n");
    int buf = 0;
    for (int k0 = kbeg; k0 < kbeg + kn; k0 += KS) {
        const int piece0 = (k0 % iq::QK) / 8;
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        // Decode this k-step's half of the raw block.
#pragma unroll
        for (int u = 0; u < PER; ++u) {
            const int r = (tid + 256 * u) / (KS / 8);
            const uint8_t* b = reinterpret_cast<const uint8_t*>(&sm.raw[r][0]) +
                               ((wbase + size_t(r) * row_bytes + size_t(k0 / iq::QK) * Q::BYTES) & 3);
            typename Q::Raw rw;
            Q::fetch(b, piece0 + p, rw);
            uint32_t q[2];
            Q::decode(rw, piece0 + p, q);
            sm.sw[r][2 * p] = q[0];
            sm.sw[r][2 * p + 1] = q[1];
            if ((p & 3) == 0) {
                float sc, mn;
                Q::scale(b, (piece0 + p) >> 2, sc, mn);
                sm.wsc[r][p >> 2] = sc;
                sm.wmn[r][p >> 2] = mn;
            }
        }
        __syncthreads();
        // The next step's data, in flight during this step's MMAs: its activations, and
        // after a block's second half its next block's raw bytes.
        const bool more = k0 + KS < kbeg + kn;
        if (more) {
            if (piece0 + KS / 8 == iq::QK / 8) fetch_raw((k0 + KS) / iq::QK);
            fetch_x(buf ^ 1, k0 + KS);
        }
        asm volatile("cp.async.commit_group;\n");
#pragma unroll 1
        for (int gi = 0; gi < G; ++gi) {
            const int r = wr + g;
            const uint32_t a[4] = {sm.sw[r][8 * gi + tig], sm.sw[r + 8][8 * gi + tig], sm.sw[r][8 * gi + 4 + tig],
                                   sm.sw[r + 8][8 * gi + 4 + tig]};
            const float s0r = sm.wsc[r][gi], s1r = sm.wsc[r + 8][gi];
            float m0r = 0.f, m1r = 0.f;
            if constexpr (Q::MIN) {
                m0r = sm.wmn[r][gi];
                m1r = sm.wmn[r + 8][gi];
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int c = 8 * nt + g, col = 8 * nt + 2 * tig;
                const uint32_t bf[2] = {sm.sx[buf][c][8 * gi + tig], sm.sx[buf][c][8 * gi + 4 + tig]};
                int cc[4] = {0, 0, 0, 0};
                mma(cc, a, bf);
                const float x0 = sm.xsc[buf][col][gi], x1 = sm.xsc[buf][col + 1][gi];
                float* o = acc[nt];
                o[0] = fmaf(float(cc[0]), s0r * x0, o[0]);
                o[1] = fmaf(float(cc[1]), s0r * x1, o[1]);
                o[2] = fmaf(float(cc[2]), s1r * x0, o[2]);
                o[3] = fmaf(float(cc[3]), s1r * x1, o[3]);
                if constexpr (Q::MIN) {
                    const float n0s = sm.xsm[buf][col][gi], n1s = sm.xsm[buf][col + 1][gi];
                    o[0] = fmaf(-m0r, n0s, o[0]);
                    o[1] = fmaf(-m0r, n1s, o[1]);
                    o[2] = fmaf(-m1r, n0s, o[2]);
                    o[3] = fmaf(-m1r, n1s, o[3]);
                }
            }
        }
        buf ^= 1;
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int n = n0 + wr + g + 8 * (e >> 1);
            const int sl = 8 * nt + 2 * tig + (e & 1);
            if (sl >= sn || n >= N) continue;
            float* d = y + size_t(s0 + sl) * N + n;
            d[size_t(kp) * pstride] = acc[nt][e];  // as in qwen4_tc
        }
}
}  // namespace i8

extern "C" __global__ void qwen4_i8_native() {}

// x [rows][K] f32 to int8 with a scale per 32 (xs) and the group's sum (xm = xs * sum q).
// A warp per group of 32; 256 threads.
extern "C" __global__ void __launch_bounds__(256) qwen4_i8_quant(const float* __restrict__ x,
                                                               int8_t* __restrict__ xq, float* __restrict__ xs,
                                                               float* __restrict__ xm, int groups) {
    const int gi = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (gi >= groups) return;
    const float v = x[size_t(gi) * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    const float d = amax / 127.f;
    const int q = d == 0.f ? 0 : __float2int_rn(v / d);
    xq[size_t(gi) * 32 + lane] = int8_t(q);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    if (lane == 0) {
        xs[gi] = d;
        xm[gi] = d * float(sum);
    }
}

#define QWEN4_I8(NAME, FORMAT, SL, ROWS, MT, NT)                                                                                 \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                       \
        NAME(const int8_t* __restrict__ xq, const float* __restrict__ xs, const float* __restrict__ xm,       \
             const uint8_t* __restrict__ w, const int* __restrict__ lists, float* __restrict__ y, int N, int K, \
             int TOP_K, int list, int kparts, int dense, size_t pstride) {                                                                \
        i8::gemm<FORMAT, SL, ROWS, MT, NT>(xq, xs, xm, w, lists, y, N, K, TOP_K, list, kparts, dense, pstride);                               \
    }

QWEN4_I8(qwen4_i8_iq3s, i8::Iq3s, 128, 64, 2, 4)
QWEN4_I8(qwen4_i8_q4k, i8::Q4k, 128, 64, 2, 4)
// Experts: a prompt chunk gives each about 32 tokens, so half-width slot tiles.
QWEN4_I8(qwen4_i8_iq3s_e, i8::Iq3s, 64, 128, 2, 4)
QWEN4_I8(qwen4_i8_q4k_e, i8::Q4k, 64, 128, 2, 4)

#define QWEN4_I8D(NAME, FORMAT)                                                                         \
    extern "C" __global__ void __launch_bounds__(256, 1)                                               \
        NAME(const int8_t* __restrict__ xq, const float* __restrict__ xs, const float* __restrict__ xm, \
             const uint8_t* __restrict__ w, float* __restrict__ y, int N, int K, int T, int kparts, size_t pstride) {   \
        i8::gemm_dense<FORMAT>(xq, xs, xm, w, y, N, K, T, kparts, pstride);                                   \
    }

QWEN4_I8D(qwen4_i8d_iq3s, i8::Iq3s)
QWEN4_I8D(qwen4_i8d_q4k, i8::Q4k)
// The host launches these with this much dynamic shared memory (gpu.rs I8D_SMEM_*).
static_assert(sizeof(i8::DenseSmem<i8::Iq3s>) == 82432, "update I8D_SMEM_IQ3S");
static_assert(sizeof(i8::DenseSmem<i8::Q4k>) == 86528, "update I8D_SMEM_Q4K");
