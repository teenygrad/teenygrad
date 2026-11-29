// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Inkling-2's int8 key/value rows for a long cache (teeny-llm's models/inkling2/kernels/
// kv_quant.rs): each (token, kv head) row of HD floats becomes HD signed bytes, HD / 4
// words, then its f32 scale max|x| / 127, which sink_attention reads with QKV set.
//
// Grid: x = T * KVH, one HD-item work-group (HD <= 256) per row.
#include <sycl/sycl.hpp>

namespace syclexp = sycl::ext::oneapi::experimental;

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void kv_quant(const float *x, float *y, int HD) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  const int row = it.get_group(0);
  const int d = it.get_local_id(0);
  const float v = d < HD ? x[(size_t)row * HD + d] : 0.0f;
  const float amax = sycl::reduce_over_group(it.get_group(), sycl::fabs(v), sycl::maximum<float>());
  const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
  float *out = y + (size_t)row * (HD / 4 + 1);
  if (d < HD) {
    const float r = sycl::clamp(sycl::rint(v / s), -127.0f, 127.0f);
    reinterpret_cast<signed char *>(out)[d] = (signed char)(int)r;
  }
  if (d == 0) out[HD / 4] = s;
}
