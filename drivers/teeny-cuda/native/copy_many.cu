// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Up to eight device copies of f32 words in one launch (teeny-llm,
// models/inkling2/engine.rs): a decoded layer appends its keys and values to their
// caches and its four convolution windows' rows to theirs, six copies of a few
// kilobytes each. As copy nodes in a step graph they cost about a microsecond apiece,
// mostly the gaps between nodes, 300 a token.
//
// Grid: x blocks striding each copy's words, y = the copy. The copies must not
// overlap one another: they run at once, not in order.

#include <cstdint>

namespace {
constexpr int THREADS = 128;
}  // namespace

// The copies as plain parameters (the launch packs each argument by itself):
// destinations, then sources, then word counts, eight of each, unused ones zero.
#define P8(T, n) T n##0, T n##1, T n##2, T n##3, T n##4, T n##5, T n##6, T n##7
#define PICK(n) (i == 0 ? n##0 : i == 1 ? n##1 : i == 2 ? n##2 : i == 3 ? n##3 : \
                 i == 4 ? n##4 : i == 5 ? n##5 : i == 6 ? n##6 : n##7)

extern "C" __global__ void __launch_bounds__(THREADS) copy_many_native(
    P8(float*, d), P8(const float*, s), P8(int, n), void* global_scratch, void* profile_scratch) {
    (void)global_scratch;
    (void)profile_scratch;
    const int i = blockIdx.y;
    float* __restrict__ dst = PICK(d);
    const float* __restrict__ src = PICK(s);
    const int words = PICK(n);
    for (int j = blockIdx.x * THREADS + threadIdx.x; j < words; j += gridDim.x * THREADS) dst[j] = src[j];
}
