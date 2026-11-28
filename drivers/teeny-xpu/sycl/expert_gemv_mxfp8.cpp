// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The MXFP8 expert projection for Intel GPUs: teeny-llm's `expert_gemv_mxfp8_forward`
// (models/inkling2/kernels/expert_gemv_mxfp8.rs) with the same parameters and grid, shaped
// for a GPU.
//
// Grid: x = N / 32 row blocks, y = slots; one 256-item work-group per program. Weights are
// [expert][row block][k][32 rows] E4M3 bytes, scales [expert][row block][k / 32][32 rows]
// E8M0 bytes. Lane l of a sub-group reads one word: rows 4 (l % 8) .. +3 at k offset l / 8,
// so a sub-group reads 4 k of all 32 rows, 128 contiguous bytes, per step. The 8 sub-groups
// take interleaved 32-element blocks; partial sums meet through local memory in a fixed
// order.
#include <sycl/sycl.hpp>

#include <cstdint>

namespace syclexp = sycl::ext::oneapi::experimental;

constexpr int ROWS = 32, GROUPS = 8;

static inline float e4m3(uint32_t b) {
  const uint32_t rest = b & 0x7F;
  const float mag = rest < 8 ? (float)rest * 0.001953125f : sycl::bit_cast<float>((rest + 960) << 20);
  return b > 127 ? -mag : mag;
}

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void expert_gemv_mxfp8(const float *x, const uint8_t *w, const uint8_t *s, const float *ids, float *y, int N, int K,
                       int TOP_K, int IDS_STRIDE, int IDS_OFFSET) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<2>();
  const int rb = it.get_group(1);
  const int slot = it.get_group(0);
  const int lid = it.get_local_id(1);
  const int lane = lid % 32, sg = lid / 32;
  const int j = lane % 8, kk = lane / 8;

  const int token = slot / TOP_K;
  const int expert = (int)ids[token * IDS_STRIDE + IDS_OFFSET + (slot - token * TOP_K)];
  const int blocks = K / 32;
  const size_t row_block = (size_t)expert * (N / ROWS) + rb;
  const uint32_t *wr = reinterpret_cast<const uint32_t *>(w + row_block * K * ROWS);
  const uint8_t *sr = s + row_block * blocks * ROWS;
  const float *xt = x + (size_t)token * K;

  float acc[4] = {0, 0, 0, 0};
  for (int b = sg; b < blocks; b += GROUPS) {
    float bs[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int k = b * 32 + i * 4 + kk;
      const uint32_t word = wr[(size_t)k * 8 + j];
      const float xk = xt[k];
#pragma unroll
      for (int r = 0; r < 4; r++) bs[r] += e4m3((word >> (8 * r)) & 255) * xk;
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const uint32_t sb = sr[b * ROWS + 4 * j + r];
      const float scale = sb == 0 ? 5.877471754111438e-39f : sycl::bit_cast<float>(sb << 23);
      acc[r] += bs[r] * scale;
    }
  }

  auto &part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[GROUPS][4][ROWS]>(it.get_group());
#pragma unroll
  for (int r = 0; r < 4; r++) part[sg][kk][4 * j + r] = acc[r];
  sycl::group_barrier(it.get_group());
  if (sg == 0) {
    float sum = 0;
    for (int g = 0; g < GROUPS; g++)
#pragma unroll
      for (int q = 0; q < 4; q++) sum += part[g][q][lane];
    y[(size_t)slot * N + rb * ROWS + lane] = sum;
  }
}
