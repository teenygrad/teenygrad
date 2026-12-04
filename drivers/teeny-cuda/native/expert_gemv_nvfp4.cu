// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Inkling-2's NVFP4 expert projection for one decoded token, written for the GPU
// (teeny-llm's models/inkling2/kernels/expert_gemv_nvfp4.rs): the same arguments,
// grid and integer arithmetic as the Triton kernels, whose E2M1 decode bound them.
//
// Grid: x = N / 32 row blocks, y = routed slots; 128 threads. The first slot routed
// to an expert computes every slot routed to it, as in the Triton kernel.
//
// Weights: [expert][row block][byte j][row], a byte holding elements 2j (low nibble)
// and 2j + 1 (high). Scales: one E4M3 byte per (row block, 16-element block, row),
// and after them one f32 a expert, E2M1's half folded in. Activations: a token's K
// int8 values as exact f32, then its K / 16 block scales.
//
// A thread takes four rows and every 16th block. A block's eight bytes for its rows
// are eight coalesced words, regrouped per row with byte permutes; sixteen bits of a
// row are four consecutive codes, which three permutes against tables of E2M1 times
// two decode to four signed bytes, and one dp4a multiplies by the activations. Each
// block's integer sum is exact; its scales multiply it as the Triton kernel's do, and
// the threads' sums meet in a fixed order.

#include <cstdint>

namespace {

constexpr int ROWS = 32;
constexpr int THREADS = 128;
constexpr int LANES = THREADS / 8;  // threads sharing a row group, each a block in 16
constexpr int MAX_K = 4096;

// E2M1 times two by code 0..7, and its negation, four bytes to a word.
constexpr uint32_t POS_LO = 0x03020100u, POS_HI = 0x0C080604u;
constexpr uint32_t NEG_LO = 0xFDFEFF00u, NEG_HI = 0xF4F8FAFCu;

__device__ __forceinline__ uint32_t decode4(uint32_t chunk) {
    const uint32_t sel = chunk & 0x7777u;
    const uint32_t neg = (chunk >> 3) & 0x1111u;
    const uint32_t pos = __byte_perm(POS_LO, POS_HI, sel);
    const uint32_t ngv = __byte_perm(NEG_LO, NEG_HI, sel);
    const uint32_t mask = __byte_perm(0x0000FF00u, 0u, neg);
    return (pos & ~mask) | (ngv & mask);
}

__device__ __forceinline__ float e4m3(uint32_t b) {
    b &= 0x7Fu;
    return b < 8u ? float(b) * 0.001953125f : __int_as_float(int((b + 960u) << 20));
}

__device__ __forceinline__ int slot_id(const float* ids, int s, int top_k, int stride, int offset) {
    const int t = s / top_k;
    return int(ids[t * stride + offset + (s - t * top_k)]);
}

}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) expert_gemv_nvfp4_native(
    const float* __restrict__ xq, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const float* __restrict__ es, const float* __restrict__ ids, float* __restrict__ y, int N, int K,
    int TOP_K, int IDS_STRIDE, int IDS_OFFSET, int X_STRIDE, int SLOTS, int ES_OFFSET,
    const float* __restrict__ lists, void* global_scratch, void* profile_scratch) {
    (void)lists;
    (void)global_scratch;
    (void)profile_scratch;
    __shared__ __align__(16) int8_t xs8[MAX_K];
    __shared__ float xsc[MAX_K / 16];
    __shared__ float red[LANES][ROWS];

    const int rb = blockIdx.x;
    const int slot = blockIdx.y;
    const int tid = threadIdx.x;
    const int expert = slot_id(ids, slot, TOP_K, IDS_STRIDE, IDS_OFFSET);
    for (int e = 0; e < slot; ++e) {
        if (slot_id(ids, e, TOP_K, IDS_STRIDE, IDS_OFFSET) == expert) return;
    }

    const int g = tid & 7;      // rows 4g .. 4g + 3
    const int lane = tid >> 3;  // blocks lane, lane + 16, ...
    const int blocks = K / 16;
    const int row_block = expert * (N / ROWS) + rb;
    const uint8_t* wb = w + size_t(row_block) * size_t(K / 2) * ROWS;
    const uint8_t* sb = s + size_t(row_block) * size_t(blocks) * ROWS;
    const float ex = es[ES_OFFSET + expert];

    // Byte j of block b for rows 4g .. 4g + 3, one word each, and the rows' scales. The
    // next block's are loaded before this one is decoded, and the first block's before
    // the activations are staged: weights are fixed, so nothing an earlier kernel writes
    // can change them, and their round trip overlaps the staging's.
    auto fetch = [&](int b, uint32_t (&W)[8], uint32_t& sw) {
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(wb + size_t(b) * 8 * ROWS) + g;
#pragma unroll
        for (int j = 0; j < 8; ++j) W[j] = __ldg(wp + j * (ROWS / 4));
        sw = __ldg(reinterpret_cast<const uint32_t*>(sb + size_t(b) * ROWS) + g);
    };
    uint32_t W_next[8], sw_next = 0;
    if (lane < blocks) fetch(lane, W_next, sw_next);
    bool first = true;

    for (int sl = slot; sl < SLOTS; ++sl) {
        if (slot_id(ids, sl, TOP_K, IDS_STRIDE, IDS_OFFSET) != expert) continue;
        const float* xr = xq + size_t(sl / TOP_K) * X_STRIDE;
        __syncthreads();  // the last slot's reads of xs8 and red are done
        for (int i = tid; i < K; i += THREADS) xs8[i] = int8_t(int(xr[i]));
        for (int i = tid; i < blocks; i += THREADS) xsc[i] = xr[K + i];
        __syncthreads();

        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        // The first slot's first block was loaded before its activations were staged.
        if (!first && lane < blocks) fetch(lane, W_next, sw_next);
        first = false;
        for (int b = lane; b < blocks; b += LANES) {
            uint32_t W[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) W[j] = W_next[j];
            const uint32_t sw = sw_next;
            if (b + LANES < blocks) fetch(b + LANES, W_next, sw_next);
            const uint32_t* xp = reinterpret_cast<const uint32_t*>(xs8 + b * 16);
            const uint32_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float xs = xsc[b];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                // Row r's bytes 0..3 and 4..7 of the block.
                const uint32_t sel = uint32_t(r) | (uint32_t(4 + r) << 4);
                const uint32_t lo = __byte_perm(__byte_perm(W[0], W[1], sel), __byte_perm(W[2], W[3], sel), 0x5410u);
                const uint32_t hi = __byte_perm(__byte_perm(W[4], W[5], sel), __byte_perm(W[6], W[7], sel), 0x5410u);
                int isum = 0;
                isum = __dp4a(int(decode4(lo & 0xFFFFu)), int(x0), isum);
                isum = __dp4a(int(decode4(lo >> 16)), int(x1), isum);
                isum = __dp4a(int(decode4(hi & 0xFFFFu)), int(x2), isum);
                isum = __dp4a(int(decode4(hi >> 16)), int(x3), isum);
                const float ws = e4m3((sw >> (8 * r)) & 0xFFu) * ex;
                acc[r] = acc[r] + float(isum) * ws * xs;
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) red[lane][4 * g + r] = acc[r];
        __syncthreads();
        if (tid < ROWS) {
            float sum = 0.f;
#pragma unroll
            for (int l = 0; l < LANES; ++l) sum += red[l][tid];
            y[size_t(sl) * N + size_t(rb) * ROWS + tid] = sum;
        }
    }
}
