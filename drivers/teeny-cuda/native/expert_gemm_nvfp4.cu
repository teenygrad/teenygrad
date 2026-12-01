// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// teeny-llm's NVFP4 expert projection for a chunk of prompt
// (models/inkling2/kernels/expert_gemv_nvfp4.rs, expert_gemm_nvfp4_forward) on int8
// tensor cores: the same arguments and arithmetic, in another summation order, on a
// grid of x = N / 128 row tiles (NATIVE_GEMM_ROWS), y = experts, z = 4 tiles of 16
// slots. A block whose slot tile is past its expert's count returns at once: a chunk
// routes about four slots to an expert, so most experts need one tile, and holding
// accumulators for all four capped the GPU at three blocks an SM, too few to keep
// its memory busy.
//
// The arithmetic is the decode kernel's, which is integer: an activation is an int8
// times a scale per 16 elements (quant_rows_q8), and a weight is twice its E2M1 code,
// an integer in -12..12, times an E4M3 scale per 16 elements and a scale per expert.
// So each 16-element block of a dot is an exact int8 product, here one
// mma.m16n8k16.s8 for 16 slots and 8 rows, which the two blocks' scales then
// multiply into an f32 sum.
//
// A block takes its expert's routed slots (from route_list) against 128 rows of
// weights -- four of the weights' 32-row blocks -- staging 64 elements of each
// through shared memory a trip. Each warp takes 32 rows, 16 slots at a time. A slot's
// activations are read once for the 128 rows; with 32 rows a block they were read as
// many times over as the weights, and the projection ran at the speed of reading
// both from L2.
//
// Weights: row block rb of expert e is [K / 2 bytes][32 rows], byte j of row r at
// ((e * N / 32 + rb) * K / 2 + j) * 32 + r, element 2j in the low nibble. Scales:
// [blocks][32 rows] bytes after the same row-block offset, and the experts' f32
// scales from word ES_OFFSET of the same buffer. Activations: [K int8 values as f32]
// then [K / 16 scales] a token row, X_STRIDE words apart.

#include <cstdint>

namespace {
constexpr int THREADS = 128;
constexpr int ROWS = 32;              // a row block of the weights' layout
constexpr int TILE = 4 * ROWS;        // rows a program takes
constexpr int KC = 64;                // elements staged a trip
constexpr int MAX_SLOTS = 128;        // GEMM_LIST: one slot a token, a chunk of 128
constexpr int KPAD = KC + 16;         // shared row pitch in bytes, against bank conflicts
constexpr int NT = 4;                 // 8-row mma tiles a warp takes: 32 rows
// A thread's share of a trip's loads is fixed by these sizes (see `load` below).
static_assert(16 * (KC / 4) == 2 * THREADS, "two activation float4s a thread");
static_assert(16 * (KC / 16) <= THREADS, "at most one activation scale a thread");
static_assert(4 * (KC / 4) * (ROWS / 4) == 4 * THREADS, "four weight words a thread");
static_assert((KC / 16) * TILE == 4 * THREADS, "four weight scales a thread");

__device__ __forceinline__ float e4m3(uint32_t b) {
    b &= 0x7Fu;
    return b < 8u ? float(b) * 0.001953125f : __uint_as_float((b + 960u) << 20);
}

// Twice the E2M1 code in each nibble of `nib` (low nibble first), as packed int8:
// the four codes of two bytes become one word of int8 values.
__device__ __forceinline__ uint32_t e2m1x2_pair(uint32_t lo_byte, uint32_t hi_byte) {
    // |2 * E2M1| for codes 0..7: 0 1 2 3 4 6 8 12, as a byte lookup by prmt.
    const uint32_t mag_lo = 0x03020100u;  // codes 0..3
    const uint32_t mag_hi = 0x0C080604u;  // codes 4..7
    const uint32_t codes = (lo_byte & 0xFu) | ((lo_byte >> 4) << 8) | ((hi_byte & 0xFu) << 16) |
                           ((hi_byte >> 4) << 24);
    // prmt's selector is four nibbles, one a result byte, each picking one of the
    // eight bytes of (mag_lo, mag_hi).
    const uint32_t sel = (lo_byte & 7u) | (((lo_byte >> 4) & 7u) << 4) | ((hi_byte & 7u) << 8) |
                         (((hi_byte >> 4) & 7u) << 12);
    const uint32_t mags = __byte_perm(mag_lo, mag_hi, sel);
    // Negate the bytes whose sign bit (bit 3 of the code) is set: two's complement
    // of each byte as (m ^ 0xFF) + 1, done bytewise by subtracting from zero.
    const uint32_t sign = (codes >> 3) & 0x01010101u;
    const uint32_t neg = __vsub4(0u, mags);
    const uint32_t mask = sign * 0xFFu;
    return (mags & ~mask) | (neg & mask);
}

__device__ __forceinline__ void mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
        "{%7,%8,%9,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
}
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) expert_gemm_nvfp4_native(
    const float* __restrict__ xq, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const float* __restrict__ es, const float* __restrict__ ids, float* __restrict__ y, int N, int K,
    int TOP_K, int IDS_STRIDE, int IDS_OFFSET, int X_STRIDE, int SLOTS, int ES_OFFSET,
    const float* __restrict__ lists, void* global_scratch, void* profile_scratch) {
    (void)ids;
    (void)IDS_STRIDE;
    (void)IDS_OFFSET;
    (void)SLOTS;
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ int s_tok[16];
    __shared__ int s_slot[16];
    __shared__ __align__(16) int8_t s_a[16][KPAD];
    __shared__ __align__(16) int8_t s_b[TILE][KPAD];
    __shared__ float s_as[16][KC / 16];
    __shared__ float s_bs[TILE][KC / 16];

    const int tile = blockIdx.x;
    const int expert = blockIdx.y;
    const int mt0 = blockIdx.z * 16;   // this block's slots: mt0 .. mt0 + 15
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // mma group: a row of A and C, a column of B
    const int t4 = lane & 3;   // its thread within the group

    const int list_row = expert * (MAX_SLOTS + 1);
    const int c_all = int(__ldg(lists + list_row));
    if (mt0 >= c_all) return;
    const int c = min(16, c_all - mt0);   // this block's slots
    if (tid < c) {
        const int slot = int(__ldg(lists + list_row + 1 + mt0 + tid));
        s_slot[tid] = slot;
        s_tok[tid] = slot / TOP_K;
    }
    const int mtiles = 1;
    const int mrows = 16;

    const int blocks = K / 16;
    const size_t rb0 = size_t(expert) * (N / ROWS) + size_t(tile) * 4;
    const float scale_e = __ldg(es + ES_OFFSET + expert);

    float acc[1][NT][4];
#pragma unroll
    for (int mt = 0; mt < 1; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.f;

    __syncthreads();

    // A trip's global loads, held in registers: each thread's fixed share of the
    // activations (two float4s of 256), their scales (one of 64), the weights (four
    // pairs of words of 512) and the weights' scales (four bytes of 512). The next
    // trip's are loaded before this trip's products, so its memory latency hides
    // behind them; loading, waiting and then computing left DRAM a third busy.
    float4 xa[2];
    float xs = 0.f;
    uint32_t wp0[4], wp1[4], wsb[4];
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = tid + i * THREADS;
            const int m = e / (KC / 4), q = (e % (KC / 4)) * 4;
            xa[i] = m < c ? __ldg(reinterpret_cast<const float4*>(xq + size_t(s_tok[m]) * X_STRIDE + k0 + q))
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (tid < 16 * (KC / 16)) {
            const int m = tid / (KC / 16), b = tid % (KC / 16);
            xs = m < c ? __ldg(xq + size_t(s_tok[m]) * X_STRIDE + K + k0 / 16 + b) : 0.f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = tid + i * THREADS;
            const int rq = e % (ROWS / 4), jj = (e / (ROWS / 4)) % (KC / 4), rbi = e / ((ROWS / 4) * (KC / 4));
            const uint8_t* wb = w + (rb0 + rbi) * size_t(K / 2) * ROWS + size_t(k0 / 2 + 2 * jj) * ROWS + rq * 4;
            wp0[i] = __ldg(reinterpret_cast<const uint32_t*>(wb));
            wp1[i] = __ldg(reinterpret_cast<const uint32_t*>(wb + ROWS));
            const int b = e / TILE, r = e % TILE;
            wsb[i] = __ldg(s + (rb0 + r / ROWS) * size_t(blocks) * ROWS + size_t(k0 / 16 + b) * ROWS + (r % ROWS));
        }
    };
    // The loaded trip into shared memory: activations as int8, weights decoded.
    auto store = [&]() {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = tid + i * THREADS;
            const int m = e / (KC / 4), q = (e % (KC / 4)) * 4;
            const float4 v = xa[i];
            *reinterpret_cast<uint32_t*>(&s_a[m][q]) =
                (uint32_t(uint8_t(int8_t(__float2int_rn(v.x))))) |
                (uint32_t(uint8_t(int8_t(__float2int_rn(v.y)))) << 8) |
                (uint32_t(uint8_t(int8_t(__float2int_rn(v.z)))) << 16) |
                (uint32_t(uint8_t(int8_t(__float2int_rn(v.w)))) << 24);
        }
        if (tid < 16 * (KC / 16)) s_as[tid / (KC / 16)][tid % (KC / 16)] = xs;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = tid + i * THREADS;
            const int rq = e % (ROWS / 4), jj = (e / (ROWS / 4)) % (KC / 4), rbi = e / ((ROWS / 4) * (KC / 4));
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int r = rbi * ROWS + rq * 4 + b;
                *reinterpret_cast<uint32_t*>(&s_b[r][4 * jj]) =
                    e2m1x2_pair((wp0[i] >> (8 * b)) & 0xFFu, (wp1[i] >> (8 * b)) & 0xFFu);
            }
            s_bs[e % TILE][e / TILE] = e4m3(wsb[i]);
        }
    };

    load(0);
    for (int k0 = 0; k0 < K; k0 += KC) {
        store();
        __syncthreads();
        if (k0 + KC < K) load(k0 + KC);

#pragma unroll
        for (int kb = 0; kb < KC / 16; ++kb) {
            uint32_t bf[NT];
            float ws0[NT], ws1[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int col = warp * (NT * 8) + nt * 8;
                bf[nt] = *reinterpret_cast<const uint32_t*>(&s_b[col + g][kb * 16 + t4 * 4]);
                ws0[nt] = s_bs[col + t4 * 2][kb];
                ws1[nt] = s_bs[col + t4 * 2 + 1][kb];
            }
#pragma unroll
            for (int mt = 0; mt < 1; ++mt) {
                if (mt >= mtiles) break;
                const int m = mt * 16 + g;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[m][kb * 16 + t4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[m + 8][kb * 16 + t4 * 4]);
                const float x0 = s_as[m][kb];
                const float x1 = s_as[m + 8][kb];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int d[4];
                    mma_s8(d, a0, a1, bf[nt]);
                    acc[mt][nt][0] = fmaf(float(d[0]), x0 * ws0[nt], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(float(d[1]), x0 * ws1[nt], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(float(d[2]), x1 * ws0[nt], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(float(d[3]), x1 * ws1[nt], acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // C fragment: rows g and g + 8 of the slot tile, columns 2 * t4 and 2 * t4 + 1.
#pragma unroll
    for (int mt = 0; mt < 1; ++mt) {
        if (mt >= mtiles) break;
        const int m0 = mt * 16 + g;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int n = tile * TILE + warp * (NT * 8) + nt * 8 + t4 * 2;
            if (m0 < c) {
                float2* yr = reinterpret_cast<float2*>(y + size_t(s_slot[m0]) * N + n);
                *yr = make_float2(acc[mt][nt][0] * scale_e, acc[mt][nt][1] * scale_e);
            }
            if (m0 + 8 < c) {
                float2* yr = reinterpret_cast<float2*>(y + size_t(s_slot[m0 + 8]) * N + n);
                *yr = make_float2(acc[mt][nt][2] * scale_e, acc[mt][nt][3] * scale_e);
            }
        }
    }
}
