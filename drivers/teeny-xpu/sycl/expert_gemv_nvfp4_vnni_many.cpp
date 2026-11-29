// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The NVFP4 expert projection for a prompt chunk, for Intel GPUs on `vnni_interleave`'s layout: teeny-llm's
// `expert_gemv_nvfp4_vnni_forward` (kernels/expert_gemv_nvfp4.rs) with the same parameters
// and grid, shaped for a GPU.
//
// Grid: x = N / 32 row blocks, y = slots; one 256-item work-group per program. Per row
// block and 16-element block, the weights are [2][32 rows][4] bytes: byte (g, r, i) holds
// element 8g + i of row r in its low nibble and 8g + 4 + i in its high one, so lane r of a
// sub-group reads one word per half block and the sub-group 128 contiguous bytes. The 8
// sub-groups take interleaved blocks of K; their partial sums are added in a fixed order
// through local memory.
//
// The first slot routed to an expert computes every slot routed to it, MAXS at a time:
// each weight word is decoded once and applied to all of them, one accumulator each, so
// a prompt chunk (64 tokens, 512 slots, an expert often taking several) reads and
// decodes an expert's weights once per MAXS slots instead of once per slot. Each slot's
// sum runs in the same order as when slots went one by one, so results are unchanged.
//
// The slots' activations (int8 values held as f32) are packed into int8 words in local
// memory once per batch, and each 8-element half block is two 4-way int8 dot products
// against the weights' decoded nibbles: the integer sum is exact in any order.
#include <sycl/sycl.hpp>

#include <cstdint>
#include <sycl/ext/oneapi/dot_product.hpp>

namespace syclexp = sycl::ext::oneapi::experimental;

constexpr int ROWS = 32, GROUPS = 8, MAXS = 8, MAXK = 2304, MAXSLOTS = 512;

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void expert_gemv_nvfp4_vnni_many(const float *xq, const uint8_t *w, const uint8_t *s, const float *es_ptr,
                            const float *ids, float *y, int N, int K, int TOP_K, int IDS_STRIDE,
                            int IDS_OFFSET, int X_STRIDE, int SLOTS, int ES_OFFSET) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<2>();
  const int rb = it.get_group(1);
  const int slot = it.get_group(0);
  const int lid = it.get_local_id(1);
  const int lane = lid % ROWS, sg = lid / ROWS;

  const int token = slot / TOP_K;
  const int expert = (int)ids[token * IDS_STRIDE + IDS_OFFSET + (slot - token * TOP_K)];
  auto id_of = [&](int sl) {
    const int t = sl / TOP_K;
    return (int)ids[t * IDS_STRIDE + IDS_OFFSET + (sl - t * TOP_K)];
  };
  // An expert's slots go MAXS to a group: the group whose slot is the expert's 0th,
  // MAXS-th, 2*MAXS-th ... occurrence computes it and the next MAXS - 1, so a popular
  // expert's slots spread over several groups. The rank is counted by the whole group.
  int earlier = 0;
  for (int e = lid; e < slot; e += GROUPS * ROWS) earlier += id_of(e) == expert;
  const int rank = sycl::reduce_over_group(it.get_group(), earlier, sycl::plus<int>());
  if (rank % MAXS != 0) return;

  // E2M1 times two, by code.
  constexpr int8_t lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  const float es = es_ptr[ES_OFFSET + expert];
  const float sub9 = 0.001953125f;

  const int blocks = K / 16;
  const int row_block = expert * (N / ROWS) + rb;
  const uint32_t *wr = reinterpret_cast<const uint32_t *>(w + (size_t)row_block * blocks * ROWS * 8);
  const uint8_t *sr = s + (size_t)row_block * blocks * ROWS + lane;
  auto &part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[GROUPS][MAXS][ROWS]>(it.get_group());
  auto &xs = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[MAXS][MAXK / 4]>(it.get_group());

  // This slot and the expert's next MAXS - 1, in order: each sub-group walks the slots
  // 32 at a time, placing its matches with a prefix count (every sub-group finds the
  // same list).
  auto sgp = it.get_sub_group();
  int list[MAXS];
  int n = 0;
#pragma unroll
  for (int j = 0; j < MAXS; j++) list[j] = slot;
  for (int base = slot; base < SLOTS && n < MAXS; base += ROWS) {
    const int e = base + lane;
    const int hit = e < SLOTS && id_of(e) == expert ? 1 : 0;
    const int pos = n + sycl::exclusive_scan_over_group(sgp, hit, sycl::plus<int>());
#pragma unroll
    for (int j = 0; j < MAXS; j++) {
      // Lane-uniform register writes: the matching lane's slot, broadcast.
      const int owner = sycl::reduce_over_group(sgp, hit && pos == j ? e + 1 : 0, sycl::plus<int>());
      if (owner > 0 && j >= n) list[j] = owner - 1;
    }
    n = sycl::min(MAXS, n + sycl::reduce_over_group(sgp, hit, sycl::plus<int>()));
  }
  {
    const float *xbs[MAXS];
#pragma unroll
    for (int j = 0; j < MAXS; j++) xbs[j] = xq + (size_t)(list[j < n ? j : 0] / TOP_K) * X_STRIDE;
    // Pack each slot's activations: four int8 values a word, element order kept.
    for (int j = 0; j < n; j++) {
      for (int w4 = lid; w4 < K / 4; w4 += GROUPS * ROWS) {
        const sycl::float4 v = *reinterpret_cast<const sycl::float4 *>(xbs[j] + w4 * 4);
        const uint32_t p = (uint32_t)(uint8_t)(int8_t)(int)v.x() | ((uint32_t)(uint8_t)(int8_t)(int)v.y() << 8) |
                           ((uint32_t)(uint8_t)(int8_t)(int)v.z() << 16) | ((uint32_t)(uint8_t)(int8_t)(int)v.w() << 24);
        xs[j][w4] = (int32_t)p;
      }
    }
    sycl::group_barrier(it.get_group());
    float acc[MAXS];
#pragma unroll
    for (int j = 0; j < MAXS; j++) acc[j] = 0.0f;
    for (int b = sg; b < blocks; b += GROUPS) {
      const uint32_t w0 = wr[(b * 2) * ROWS + lane];
      const uint32_t w1 = wr[(b * 2 + 1) * ROWS + lane];
      const int sb = sr[b * ROWS] & 0x7F;
      const float scale = sb < 8 ? (float)sb * sub9 : sycl::bit_cast<float>((uint32_t)(sb + 960) << 20);
      // The weights' 16 values as four words of int8: half block g, low nibbles
      // (elements 8g..8g+3) then high (8g+4..8g+7).
      int32_t wv[4];
#pragma unroll
      for (int g = 0; g < 2; g++) {
        const uint32_t word = g == 0 ? w0 : w1;
        uint32_t lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t byte = (word >> (8 * i)) & 255;
          lo |= (uint32_t)(uint8_t)lut[byte & 15] << (8 * i);
          hi |= (uint32_t)(uint8_t)lut[byte >> 4] << (8 * i);
        }
        wv[2 * g] = (int32_t)lo;
        wv[2 * g + 1] = (int32_t)hi;
      }
#pragma unroll
      for (int j = 0; j < MAXS; j++) {
        if (j < n) {
          int iacc = 0;
#pragma unroll
          for (int q4 = 0; q4 < 4; q4++) iacc = sycl::ext::oneapi::dot_acc(wv[q4], xs[j][b * 4 + q4], iacc);
          acc[j] = acc[j] + (float)(int16_t)iacc * (scale * es) * xbs[j][K + b];
        }
      }
    }
#pragma unroll
    for (int j = 0; j < MAXS; j++) part[sg][j][lane] = acc[j];
    sycl::group_barrier(it.get_group());
    if (sg == 0) {
      for (int j = 0; j < n; j++) {
        float sum = 0;
#pragma unroll
        for (int g = 0; g < GROUPS; g++) sum += part[g][j][lane];
        y[(size_t)list[j] * N + rb * ROWS + lane] = sum;
      }
    }
    sycl::group_barrier(it.get_group());
  }
}
