// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The vision tower's axial rotary embedding (teeny-llm, models/inkling2/vision.rs),
// in place on the queries and keys of a fused qkv buffer, a block a row:
//
//   x'[2j]     = x[2j] * cos[j] - x[2j+1] * sin[j]
//   x'[2j + 1] = x[2j + 1] * cos[j] + x[2j] * sin[j]
//
// for each head's interleaved channel pairs, as transformers' `rotate_pairwise`.
// cos and sin are [T, HD / 2], one value a pair, computed on the host from each
// patch's (row, column) position. The queries are columns 0 .. D of a row of width
// ld, the keys D .. 2D.

#include <cstdint>

namespace {
constexpr int THREADS = 128;
}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS) vision_rope_native(
    float* qkv, const float* __restrict__ cos_t, const float* __restrict__ sin_t, int D, int HD, int ld,
    void* global_scratch, void* profile_scratch) {
    (void)global_scratch;
    (void)profile_scratch;
    const int row = blockIdx.x;
    float* base = qkv + size_t(row) * ld;
    const float* c = cos_t + size_t(row) * (HD / 2);
    const float* s = sin_t + size_t(row) * (HD / 2);
    // Pairs of the queries then the keys: 2 * D / 2 of them.
    for (int p = threadIdx.x; p < D; p += THREADS) {
        const int col = (p < D / 2 ? 0 : D) + 2 * (p % (D / 2));
        const int j = (col % HD) / 2;
        const float2 v = *reinterpret_cast<const float2*>(base + col);
        const float cj = __ldg(c + j), sj = __ldg(s + j);
        *reinterpret_cast<float2*>(base + col) = make_float2(v.x * cj - v.y * sj, v.y * cj + v.x * sj);
    }
}
