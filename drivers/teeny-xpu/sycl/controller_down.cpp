// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The loop controller's down projection for Intel GPUs: teeny-llm's
// `controller_down_forward` (models/inkling2/kernels/controller.rs) with the same
// parameters and grid. g[t, r] = down[r] . cat(norm(h[t]), norm(m[t])), four outputs per
// program. A weight row holds bf16 pairs: word j is column j (h) in its low half and
// column j + HID (m) in its high half. One 256-item work-group per program.
#include <sycl/sycl.hpp>

#include <cstdint>

namespace syclexp = sycl::ext::oneapi::experimental;

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void controller_down(const float *h, const float *m, const uint32_t *w, float *g, int HID, int RANK) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<2>();
  auto grp = it.get_group();
  const int r = it.get_group(1) * 4;
  const int t = it.get_group(0);
  const int lid = it.get_local_id(1);
  const int n = it.get_local_range(1);
  const float *ht = h + (size_t)t * HID;
  const float *mt = m + (size_t)t * HID;
  float sh = 0, sm = 0, hd[4] = {0, 0, 0, 0}, md[4] = {0, 0, 0, 0};
  for (int j = lid; j < HID; j += n) {
    const float hv = ht[j], mv = mt[j];
    sh += hv * hv;
    sm += mv * mv;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint32_t word = w[(size_t)(r + q) * HID + j];
      hd[q] += hv * sycl::bit_cast<float>(word << 16);
      md[q] += mv * sycl::bit_cast<float>(word & 0xFFFF0000u);
    }
  }
  sh = sycl::reduce_over_group(grp, sh, sycl::plus<float>());
  sm = sycl::reduce_over_group(grp, sm, sycl::plus<float>());
  float out[4];
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const float a = sycl::reduce_over_group(grp, hd[q], sycl::plus<float>());
    const float b = sycl::reduce_over_group(grp, md[q], sycl::plus<float>());
    out[q] = a * sycl::rsqrt(sh / (float)HID + 1e-6f) + b * sycl::rsqrt(sm / (float)HID + 1e-6f);
  }
  if (lid < 4) g[(size_t)t * RANK + r + lid] = out[lid];
}
