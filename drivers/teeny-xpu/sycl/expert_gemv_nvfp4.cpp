// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The NVFP4 expert projection for Intel GPUs: teeny-llm's `expert_gemv_nvfp4_forward`
// (kernels/expert_gemv_nvfp4.rs) with the same parameters, grid and arithmetic, written as a
// SYCL free-function kernel so the launcher can call it like the Triton kernel it replaces.
//
// Grid: x = N / ROWS row blocks, y = slots; one work-group of ROWS work-items per program,
// work-item `l` computing row `l` of the block. Weights are interleaved by row blocks
// ([expert][row block][byte][row]); a byte holds a row's elements 2j (low nibble) and 2j+1.
// Activations are int8 per 16-element block (exact integers in f32), then the block scales.
#include <sycl/sycl.hpp>

#include <cstdint>

namespace syclexp = sycl::ext::oneapi::experimental;

constexpr int ROWS = 32;

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void expert_gemv_nvfp4(const float *xq, const uint8_t *w, const uint8_t *s, const float *es_ptr, const float *ids,
                       float *y, int N, int K, int TOP_K, int IDS_STRIDE, int IDS_OFFSET, int X_STRIDE, int SLOTS,
                       int ES_OFFSET) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<2>();
  // Level Zero's x is SYCL's last dimension.
  const int rb = it.get_group(1);
  const int slot = it.get_group(0);
  const int l = it.get_local_id(1);

  const int token = slot / TOP_K;
  const int expert = (int)ids[token * IDS_STRIDE + IDS_OFFSET + (slot - token * TOP_K)];
  // The first slot routed to an expert computes every slot routed to it.
  for (int earlier = 0; earlier < slot; earlier++) {
    const int t = earlier / TOP_K;
    if ((int)ids[t * IDS_STRIDE + IDS_OFFSET + (earlier - t * TOP_K)] == expert) return;
  }

  // E2M1 times two, by code.
  constexpr int8_t lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  const float es = es_ptr[ES_OFFSET + expert];
  const float sub9 = 0.001953125f;

  const int bytes_per_row = K / 2;
  const int blocks = K / 16;
  const int row_block = expert * (N / ROWS) + rb;
  const uint8_t *wr = w + (size_t)row_block * bytes_per_row * ROWS + l;
  const uint8_t *sr = s + (size_t)row_block * blocks * ROWS + l;

  for (int sl = slot; sl < SLOTS; sl++) {
    const int st = sl / TOP_K;
    if ((int)ids[st * IDS_STRIDE + IDS_OFFSET + (sl - st * TOP_K)] != expert) continue;
    const float *xb = xq + (size_t)st * X_STRIDE;
    float acc = 0.0f;
    for (int b = 0; b < blocks; b++) {
      int iacc = 0;
#pragma unroll
      for (int t = 0; t < 8; t++) {
        const int j = b * 8 + t;
        const uint8_t byte = wr[j * ROWS];
        const int x0 = (int8_t)(int)xb[j * 2];
        const int x1 = (int8_t)(int)xb[j * 2 + 1];
        iacc += lut[byte & 15] * x0 + lut[byte >> 4] * x1;
      }
      const int sb = sr[b * ROWS] & 0x7F;
      const float scale = sb < 8 ? (float)sb * sub9 : sycl::bit_cast<float>((uint32_t)(sb + 960) << 20);
      const float ws = scale * es;
      acc = acc + (float)(int16_t)iacc * ws * xb[K + b];
    }
    y[(size_t)sl * N + rb * ROWS + l] = acc;
  }
}
