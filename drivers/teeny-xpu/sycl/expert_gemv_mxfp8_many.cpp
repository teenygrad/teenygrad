// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The MXFP8 expert projection for a prompt chunk: `expert_gemv_mxfp8.cpp`'s arithmetic, with
// the parameters and grid of it, for launches with many slots. Each weight word is decoded
// once for up to MAXS slots routed to the same expert, where the one-token kernel reads an
// expert's weights once per slot; a popular expert's slots spread over several groups,
// MAXS each. Every slot's sums run in the one-token kernel's order, so results match it.
#include <sycl/sycl.hpp>

#include <cstdint>

namespace syclexp = sycl::ext::oneapi::experimental;

constexpr int ROWS = 32, GROUPS = 8, MAXS = 8;

static inline float e4m3(uint32_t b) {
  const uint32_t rest = b & 0x7F;
  const float mag = rest < 8 ? (float)rest * 0.001953125f : sycl::bit_cast<float>((rest + 960) << 20);
  return b > 127 ? -mag : mag;
}

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void expert_gemv_mxfp8_many(const float *x, const uint8_t *w, const uint8_t *s, const float *ids, float *y, int N, int K,
                            int TOP_K, int IDS_STRIDE, int IDS_OFFSET) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<2>();
  const int rb = it.get_group(1);
  const int slot = it.get_group(0);
  const int SLOTS = (int)it.get_group_range(0);
  const int lid = it.get_local_id(1);
  const int lane = lid % 32, sg = lid / 32;
  const int j = lane % 8, kk = lane / 8;

  auto id_of = [&](int sl) {
    const int t = sl / TOP_K;
    return (int)ids[t * IDS_STRIDE + IDS_OFFSET + (sl - t * TOP_K)];
  };
  const int expert = id_of(slot);
  // An expert's slots go MAXS to a group: the group whose slot is the expert's 0th,
  // MAXS-th, ... occurrence computes it and the next MAXS - 1.
  int earlier = 0;
  for (int e = lid; e < slot; e += GROUPS * ROWS) earlier += id_of(e) == expert;
  const int rank = sycl::reduce_over_group(it.get_group(), earlier, sycl::plus<int>());
  if (rank % MAXS != 0) return;

  // This slot and the expert's next MAXS - 1, in order, found 32 slots at a time.
  auto sgp = it.get_sub_group();
  int list[MAXS];
  int n = 0;
#pragma unroll
  for (int q = 0; q < MAXS; q++) list[q] = slot;
  for (int base = slot; base < SLOTS && n < MAXS; base += ROWS) {
    const int e = base + lane;
    const int hit = e < SLOTS && id_of(e) == expert ? 1 : 0;
    const int pos = n + sycl::exclusive_scan_over_group(sgp, hit, sycl::plus<int>());
#pragma unroll
    for (int q = 0; q < MAXS; q++) {
      const int owner = sycl::reduce_over_group(sgp, hit && pos == q ? e + 1 : 0, sycl::plus<int>());
      if (owner > 0 && q >= n) list[q] = owner - 1;
    }
    n = sycl::min(MAXS, n + sycl::reduce_over_group(sgp, hit, sycl::plus<int>()));
  }

  const int blocks = K / 32;
  const size_t row_block = (size_t)expert * (N / ROWS) + rb;
  const uint32_t *wr = reinterpret_cast<const uint32_t *>(w + row_block * K * ROWS);
  const uint8_t *sr = s + row_block * blocks * ROWS;
  const float *xts[MAXS];
#pragma unroll
  for (int q = 0; q < MAXS; q++) xts[q] = x + (size_t)(list[q] / TOP_K) * K;

  // Each weight word is decoded once and applied to every slot, each slot's sums
  // in the order the one-slot kernel adds them.
  float acc[MAXS][4];
#pragma unroll
  for (int q = 0; q < MAXS; q++)
#pragma unroll
    for (int r = 0; r < 4; r++) acc[q][r] = 0.0f;
  for (int b = sg; b < blocks; b += GROUPS) {
    float bs[MAXS][4];
#pragma unroll
    for (int q = 0; q < MAXS; q++)
#pragma unroll
      for (int r = 0; r < 4; r++) bs[q][r] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int k = b * 32 + i * 4 + kk;
      const uint32_t word = wr[(size_t)k * 8 + j];
      float wv[4];
#pragma unroll
      for (int r = 0; r < 4; r++) wv[r] = e4m3((word >> (8 * r)) & 255);
#pragma unroll
      for (int q = 0; q < MAXS; q++) {
        if (q < n) {
          const float xk = xts[q][k];
#pragma unroll
          for (int r = 0; r < 4; r++) bs[q][r] += wv[r] * xk;
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const uint32_t sb = sr[b * ROWS + 4 * j + r];
      const float scale = sb == 0 ? 5.877471754111438e-39f : sycl::bit_cast<float>(sb << 23);
#pragma unroll
      for (int q = 0; q < MAXS; q++)
        if (q < n) acc[q][r] += bs[q][r] * scale;
    }
  }

  auto &part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[GROUPS][4][ROWS]>(it.get_group());
#pragma unroll
  for (int q = 0; q < MAXS; q++) {
    if (q < n) {
#pragma unroll
      for (int r = 0; r < 4; r++) part[sg][kk][4 * j + r] = acc[q][r];
      sycl::group_barrier(it.get_group());
      if (sg == 0) {
        float sum = 0;
        for (int g = 0; g < GROUPS; g++)
#pragma unroll
          for (int p = 0; p < 4; p++) sum += part[g][p][lane];
        y[(size_t)list[q] * N + rb * ROWS + lane] = sum;
      }
      sycl::group_barrier(it.get_group());
    }
  }
}
