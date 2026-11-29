// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The int8 linear for Intel GPUs: teeny-llm's `linear_lanes_i8_forward`
// (kernels/linear.rs) with the same parameters and grid, shaped for a GPU.
//
// y[r][n] = scale[n] * sum_k x[r][k] * (w[n][k] - 128), weights stored as q + 128.
// Grid: x = N / 32 column blocks, y = ceil(M / 4) row tiles; one 1024-item work-group per
// program. The weights arrive in `vnni_lanes_i8`'s layout (the loader relays them on this
// backend): per column block and 16-element block, [4 groups][32 columns][4 elements], so
// a 32-bit word holds 4 consecutive k of one column and a sub-group of 32 reads 128
// contiguous bytes per step. The 32 sub-groups take interleaved 4-element steps of K, two
// loads in flight each; their partial sums are added in a fixed order through local memory.
// A decode step's projections are small (a few MB, as few as 4 column blocks), so the time
// is the latency of each sub-group's chain of loads: 32 sub-groups of 2 loads made the
// int8 linears 23.4 to 19.2 ms a token on the Arc B390, against 8 sub-groups of 1.
#include <sycl/sycl.hpp>

#include <cstdint>

namespace syclexp = sycl::ext::oneapi::experimental;

constexpr int LANES = 32, GROUPS = 32, TILE = 4, INFLIGHT = 2;

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void linear_lanes_i8(const float *x, const uint8_t *w, const float *s, float *y, int M, int N, int K) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<2>();
  const int nb = it.get_group(1);
  const int r0 = it.get_group(0) * TILE;
  const int lid = it.get_local_id(1);
  const int lane = lid % LANES, sg = lid / LANES;
  const int rows = sycl::min(TILE, M - r0);

  const uint32_t *w32 = reinterpret_cast<const uint32_t *>(w + (size_t)nb * K * LANES);
  float acc[TILE] = {0, 0, 0, 0};
  const int steps = K / 4;
  auto step = [&](int q, uint32_t v) {
    const float w0 = (float)((int)(v & 255) - 128);
    const float w1 = (float)((int)((v >> 8) & 255) - 128);
    const float w2 = (float)((int)((v >> 16) & 255) - 128);
    const float w3 = (float)((int)(v >> 24) - 128);
#pragma unroll
    for (int r = 0; r < TILE; r++) {
      if (r < rows) {
        const sycl::float4 xv = *reinterpret_cast<const sycl::float4 *>(x + (size_t)(r0 + r) * K + q * 4);
        acc[r] += w0 * xv.x() + w1 * xv.y() + w2 * xv.z() + w3 * xv.w();
      }
    }
  };
  int q = sg;
  for (; q + (INFLIGHT - 1) * GROUPS < steps; q += INFLIGHT * GROUPS) {
    uint32_t v[INFLIGHT];
#pragma unroll
    for (int u = 0; u < INFLIGHT; u++) v[u] = w32[(q + u * GROUPS) * LANES + lane];
#pragma unroll
    for (int u = 0; u < INFLIGHT; u++) step(q + u * GROUPS, v[u]);
  }
  for (; q < steps; q += GROUPS) step(q, w32[q * LANES + lane]);

  auto &part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[GROUPS][TILE][LANES]>(it.get_group());
#pragma unroll
  for (int r = 0; r < TILE; r++) part[sg][r][lane] = acc[r];
  sycl::group_barrier(it.get_group());
  if (sg == 0) {
    const float scale = s[(size_t)N * K / 4 + nb * LANES + lane];
    for (int r = 0; r < rows; r++) {
      float sum = 0;
#pragma unroll
      for (int g = 0; g < GROUPS; g++) sum += part[g][r][lane];
      y[(size_t)(r0 + r) * N + nb * LANES + lane] = sum * scale;
    }
  }
}
