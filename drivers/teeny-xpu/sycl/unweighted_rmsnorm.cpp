// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Unweighted RMS norm for Intel GPUs: teeny-llm's `unweighted_rmsnorm_forward`
// (models/inkling2/kernels/norm.rs) with the same parameters and grid.
// y = x / sqrt(mean(x^2) + 1e-6), one row per program, spread over a
// 256-item work-group: a row is a single program at decode, so its latency is the kernel's.
#include <sycl/sycl.hpp>

namespace syclexp = sycl::ext::oneapi::experimental;

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void unweighted_rmsnorm(const float *x, float *y, int R) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  const int lid = it.get_local_id(0);
  const int n = it.get_local_range(0);
  const float *xr = x + (size_t)it.get_group(0) * R;
  float *yr = y + (size_t)it.get_group(0) * R;
  float ss = 0;
  for (int i = lid; i < R; i += n) ss += xr[i] * xr[i];
  ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
  const float inv = sycl::rsqrt(ss / (float)R + 1e-6f);
  for (int i = lid; i < R; i += n) yr[i] = xr[i] * inv;
}
