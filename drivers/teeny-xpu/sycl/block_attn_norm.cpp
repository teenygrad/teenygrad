// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Block attention with its input norm fused, for Intel GPUs: teeny-llm's
// `block_attn_forward` (models/inkling2/kernels/block_attn.rs) on states and partial that
// are NOT yet normalised, each row normalised here as `unweighted_rmsnorm` would
// (x / sqrt(mean(x^2) + 1e-6)). Same parameters and grid as the Triton kernel; one
// 128-item work-group per token.
//
//   out[t] = sum_s softmax_s(scale * query . norm(states[t, s])) norm(states[t, s])
//
// over the S committed states then the partial.
#include <sycl/sycl.hpp>

namespace syclexp = sycl::ext::oneapi::experimental;

constexpr int MAXE = 32;  // elements per item: hidden up to 128 * 32

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void block_attn_norm(const float *st, const float *partial, const float *query, float *y, int S, int H, int QI,
                     float scale) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  auto grp = it.get_group();
  const int token = it.get_group(0);
  const int lid = it.get_local_id(0);
  const int n = it.get_local_range(0);
  const int e = (H + n - 1) / n;

  float q[MAXE], acc[MAXE], x[MAXE];
#pragma unroll
  for (int i = 0; i < MAXE; i++) {
    const int d = lid + i * n;
    q[i] = (i < e && d < H) ? query[(size_t)QI * H + d] * scale : 0.0f;
    acc[i] = 0.0f;
  }
  float m_run = -1.0e30f, l_run = 0.0f;
  for (int s = 0; s <= S; s++) {
    const float *row = s < S ? st + ((size_t)token * S + s) * H : partial + (size_t)token * H;
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < MAXE; i++) {
      const int d = lid + i * n;
      x[i] = (i < e && d < H) ? row[d] : 0.0f;
      ss += x[i] * x[i];
    }
    ss = sycl::reduce_over_group(grp, ss, sycl::plus<float>());
    const float inv = sycl::rsqrt(ss / (float)H + 1e-6f);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < MAXE; i++) {
      x[i] *= inv;
      dot += q[i] * x[i];
    }
    const float logit = sycl::reduce_over_group(grp, dot, sycl::plus<float>());
    const float m_new = sycl::fmax(m_run, logit);
    const float p = sycl::exp(logit - m_new);
    const float alpha = sycl::exp(m_run - m_new);
    l_run = l_run * alpha + p;
#pragma unroll
    for (int i = 0; i < MAXE; i++) acc[i] = acc[i] * alpha + p * x[i];
    m_run = m_new;
  }
  const float inv_l = 1.0f / l_run;
#pragma unroll
  for (int i = 0; i < MAXE; i++) {
    const int d = lid + i * n;
    if (i < e && d < H) y[(size_t)token * H + d] = acc[i] * inv_l;
  }
}
