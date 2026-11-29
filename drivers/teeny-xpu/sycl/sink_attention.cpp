// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Inkling-2's attention for Intel GPUs: teeny-llm's `sink_attention_forward`
// (models/inkling2/kernels/attention.rs) with the same parameters and grid. Grouped-query
// attention over the KV cache plus this step's keys, a relative-position bias per logit,
// and a valueless sink logit per (token, head) that seeds the softmax.
//
// Grid: x = T * H, one 1024-item work-group per (token, head). The 32 sub-groups take
// interleaved keys, each keeping its own online softmax with lane l holding dims
// l, l + 32, ...; the partial states are merged in a fixed order at the end. 32 of them
// keep a long context's few (token, head) groups busy across the whole GPU.
//
// Cached keys sit in row j % RING (a sliding layer's cache is a ring). With QKV set the
// cache holds int8 rows: per (token, kv head) HD / 4 words of signed bytes, then the f32
// scale, as kv_quant writes them.
#include <sycl/sycl.hpp>

namespace syclexp = sycl::ext::oneapi::experimental;

constexpr int GROUPS = 32, MAXD = 8;  // head_dim up to 32 * 8

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void sink_attention(const float *q, const float *kn, const float *vn, const float *kc, const float *vc,
                    const float *bias, const float *sinks, float *o, int H, int KVH, int HD, int P, int LO,
                    int W, int BSTRIDE, int BBASE, int EXT, int RING, int QKV, float scale) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  auto sgp = it.get_sub_group();
  const int pid = it.get_group(0);
  const int lid = it.get_local_id(0);
  const int lane = lid % 32, sg = lid / 32;
  const int t = pid / H, h = pid % H;
  const int kvh = h / (H / KVH);
  const int qpos = P + t;
  const int kv_row = KVH * HD;
  const int qrow = HD / 4 + 1;  // words per (token, kv head) when quantised
  const int crow = QKV ? KVH * qrow : kv_row;
  const int nd = (HD + 31) / 32;

  float qv[MAXD], acc[MAXD];
#pragma unroll
  for (int i = 0; i < MAXD; i++) {
    const int d = lane + 32 * i;
    qv[i] = (i < nd && d < HD) ? q[((size_t)t * H + h) * HD + d] * scale : 0.0f;
    acc[i] = 0.0f;
  }
  // Keys this query sees: causal, inside the window (qpos - j < W), from LO on.
  const int lo = sycl::max(LO, qpos - W + 1);
  float m_run = -1.0e30f, l_run = 0.0f;
  for (int j = lo + sg; j <= qpos; j += GROUPS) {
    float dot = 0.0f, kscale = 1.0f, vscale = 1.0f;
    float vv[MAXD];
    if (j >= P) {
      const float *kr = kn + (size_t)(j - P) * kv_row + kvh * HD;
      const float *vr = vn + (size_t)(j - P) * kv_row + kvh * HD;
#pragma unroll
      for (int i = 0; i < MAXD; i++) {
        const int d = lane + 32 * i;
        const bool in = i < nd && d < HD;
        if (in) dot += qv[i] * kr[d];
        vv[i] = in ? vr[d] : 0.0f;
      }
    } else if (QKV) {
      const float *krow = kc + (size_t)(j % RING) * crow + kvh * qrow;
      const float *vrow = vc + (size_t)(j % RING) * crow + kvh * qrow;
      const signed char *kb = reinterpret_cast<const signed char *>(krow);
      const signed char *vb = reinterpret_cast<const signed char *>(vrow);
      kscale = krow[HD / 4];
      vscale = vrow[HD / 4];
#pragma unroll
      for (int i = 0; i < MAXD; i++) {
        const int d = lane + 32 * i;
        const bool in = i < nd && d < HD;
        if (in) dot += qv[i] * (float)kb[d];
        vv[i] = in ? (float)vb[d] : 0.0f;
      }
    } else {
      const float *kr = kc + (size_t)(j % RING) * crow + kvh * HD;
      const float *vr = vc + (size_t)(j % RING) * crow + kvh * HD;
#pragma unroll
      for (int i = 0; i < MAXD; i++) {
        const int d = lane + 32 * i;
        const bool in = i < nd && d < HD;
        if (in) dot += qv[i] * kr[d];
        vv[i] = in ? vr[d] : 0.0f;
      }
    }
    // The bias holds keys from BBASE on, and is zero EXT or more keys back.
    const float b = qpos - j < EXT ? bias[((size_t)t * H + h) * BSTRIDE + (j - BBASE)] : 0.0f;
    const float s = sycl::reduce_over_group(sgp, dot, sycl::plus<float>()) * kscale + b;
    const float m_new = sycl::fmax(m_run, s);
    const float p = sycl::exp(s - m_new);
    const float alpha = sycl::exp(m_run - m_new);
    l_run = l_run * alpha + p;
    const float pv = p * vscale;
#pragma unroll
    for (int i = 0; i < MAXD; i++) acc[i] = acc[i] * alpha + pv * vv[i];
    m_run = m_new;
  }

  struct Part {
    float m, l, acc[32 * MAXD];
  };
  auto &part = *sycl::ext::oneapi::group_local_memory_for_overwrite<Part[GROUPS]>(it.get_group());
  if (lane == 0) {
    part[sg].m = m_run;
    part[sg].l = l_run;
  }
#pragma unroll
  for (int i = 0; i < MAXD; i++) part[sg].acc[lane + 32 * i] = acc[i];
  sycl::group_barrier(it.get_group());
  if (sg == 0) {
    // The sink: a key with no value, exp(sink - sink) = 1 in the sum.
    float m = sinks[(size_t)t * H + h], l = 1.0f, a[MAXD];
#pragma unroll
    for (int i = 0; i < MAXD; i++) a[i] = 0.0f;
    for (int g = 0; g < GROUPS; g++) {
      const float mg = part[g].m;
      const float mn = sycl::fmax(m, mg);
      const float c0 = sycl::exp(m - mn), c1 = sycl::exp(mg - mn);
      l = l * c0 + part[g].l * c1;
#pragma unroll
      for (int i = 0; i < MAXD; i++) a[i] = a[i] * c0 + part[g].acc[lane + 32 * i] * c1;
      m = mn;
    }
    const float inv = 1.0f / l;
#pragma unroll
    for (int i = 0; i < MAXD; i++) {
      const int d = lane + 32 * i;
      if (i < nd && d < HD) o[((size_t)t * H + h) * HD + d] = a[i] * inv;
    }
  }
}
