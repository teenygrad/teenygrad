// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// RMS norm for Intel GPUs: teeny-llm's `rmsnorm_forward` (models/inkling2/kernels/norm.rs)
// with the same parameters and grid. y = x / sqrt(mean(x^2) + 1e-6) * w, one row per
// program, the row handled by one 32-lane sub-group.
#include <sycl/sycl.hpp>

namespace syclexp = sycl::ext::oneapi::experimental;

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void rmsnorm(const float *x, const float *w, float *y, int R) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  auto sg = it.get_sub_group();
  const int lane = it.get_local_id(0);
  const float *xr = x + (size_t)it.get_group(0) * R;
  float *yr = y + (size_t)it.get_group(0) * R;
  float ss = 0;
  for (int i = lane; i < R; i += 32) ss += xr[i] * xr[i];
  ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
  const float inv = sycl::rsqrt(ss / (float)R + 1e-6f);
  for (int i = lane; i < R; i += 32) yr[i] = xr[i] * inv * w[i];
}
