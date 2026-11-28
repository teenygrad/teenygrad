// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The NVFP4 expert projection for Intel GPUs on `vnni_interleave`'s layout: teeny-llm's
// `expert_gemv_nvfp4_vnni_forward` (kernels/expert_gemv_nvfp4.rs) with the same parameters
// and grid, shaped for a GPU.
//
// Grid: x = N / 32 row blocks, y = slots; one 256-item work-group per program. Per row
// block and 16-element block, the weights are [2][32 rows][4] bytes: byte (g, r, i) holds
// element 8g + i of row r in its low nibble and 8g + 4 + i in its high one, so lane r of a
// sub-group reads one word per half block and the sub-group 128 contiguous bytes. The 8
// sub-groups take interleaved blocks of K; their partial sums are added in a fixed order
// through local memory.
#include <sycl/sycl.hpp>

#include <cstdint>

namespace syclexp = sycl::ext::oneapi::experimental;

constexpr int ROWS = 32, GROUPS = 8;

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void expert_gemv_nvfp4_vnni(const float *xq, const uint8_t *w, const uint8_t *s, const float *es_ptr,
                            const float *ids, float *y, int N, int K, int TOP_K, int IDS_STRIDE,
                            int IDS_OFFSET, int X_STRIDE, int SLOTS, int ES_OFFSET) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<2>();
  const int rb = it.get_group(1);
  const int slot = it.get_group(0);
  const int lid = it.get_local_id(1);
  const int lane = lid % ROWS, sg = lid / ROWS;

  const int token = slot / TOP_K;
  const int expert = (int)ids[token * IDS_STRIDE + IDS_OFFSET + (slot - token * TOP_K)];
  // The first slot routed to an expert computes every slot routed to it (uniform per group).
  for (int earlier = 0; earlier < slot; earlier++) {
    const int t = earlier / TOP_K;
    if ((int)ids[t * IDS_STRIDE + IDS_OFFSET + (earlier - t * TOP_K)] == expert) return;
  }

  // E2M1 times two, by code.
  constexpr int8_t lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  const float es = es_ptr[ES_OFFSET + expert];
  const float sub9 = 0.001953125f;

  const int blocks = K / 16;
  const int row_block = expert * (N / ROWS) + rb;
  const uint32_t *wr = reinterpret_cast<const uint32_t *>(w + (size_t)row_block * blocks * ROWS * 8);
  const uint8_t *sr = s + (size_t)row_block * blocks * ROWS + lane;
  auto &part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[GROUPS][ROWS]>(it.get_group());

  for (int sl = slot; sl < SLOTS; sl++) {
    const int st = sl / TOP_K;
    if ((int)ids[st * IDS_STRIDE + IDS_OFFSET + (sl - st * TOP_K)] != expert) continue;
    const float *xb = xq + (size_t)st * X_STRIDE;
    float acc = 0.0f;
    for (int b = sg; b < blocks; b += GROUPS) {
      int iacc = 0;
#pragma unroll
      for (int g = 0; g < 2; g++) {
        const uint32_t word = wr[(b * 2 + g) * ROWS + lane];
        const sycl::float4 xl = *reinterpret_cast<const sycl::float4 *>(xb + b * 16 + g * 8);
        const sycl::float4 xh = *reinterpret_cast<const sycl::float4 *>(xb + b * 16 + g * 8 + 4);
        const float xlv[4] = {xl.x(), xl.y(), xl.z(), xl.w()};
        const float xhv[4] = {xh.x(), xh.y(), xh.z(), xh.w()};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t byte = (word >> (8 * i)) & 255;
          iacc += lut[byte & 15] * (int)(int8_t)(int)xlv[i] + lut[byte >> 4] * (int)(int8_t)(int)xhv[i];
        }
      }
      const int sb = sr[b * ROWS] & 0x7F;
      const float scale = sb < 8 ? (float)sb * sub9 : sycl::bit_cast<float>((uint32_t)(sb + 960) << 20);
      acc = acc + (float)(int16_t)iacc * (scale * es) * xb[K + b];
    }
    part[sg][lane] = acc;
    sycl::group_barrier(it.get_group());
    if (sg == 0) {
      float sum = 0;
#pragma unroll
      for (int g = 0; g < GROUPS; g++) sum += part[g][lane];
      y[(size_t)sl * N + rb * ROWS + lane] = sum;
    }
    sycl::group_barrier(it.get_group());
  }
}
