// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// teeny-llm's bf16 KV row packing (models/inkling2/kernels/kv_pack16.rs,
// kv_pack16_forward): the same arguments, grid and bits. The Triton kernel does not
// compile with teenyc's MLIR backend (a broadcast it lowers wrongly), and a long
// context's cache needs it on CUDA.
//
// A row of R floats becomes R / 2 words: word i holds element i's bf16 in its high
// half and element i + R / 2's in its low half, rounded to nearest, ties to even.
// Grid: x = rows; the block's 128 threads stride the row's words.

#include <cstdint>

extern "C" __global__ void __launch_bounds__(128) kv_pack16_native(
    const float* __restrict__ x, uint32_t* __restrict__ y, int R, void* global_scratch,
    void* profile_scratch) {
    (void)global_scratch;
    (void)profile_scratch;
    const int row = blockIdx.x;
    const int half = R / 2;
    const uint32_t* xr = reinterpret_cast<const uint32_t*>(x) + size_t(row) * R;
    auto round = [](uint32_t b) { return (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u; };
    for (int i = threadIdx.x; i < half; i += blockDim.x)
        y[size_t(row) * half + i] = round(xr[i]) | (round(xr[i + half]) >> 16);
}
