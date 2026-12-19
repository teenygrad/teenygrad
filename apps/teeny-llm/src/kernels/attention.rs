/*
 * Copyright (c) 2026 teenygrad (https://teenygrad.org).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Grouped-query attention over a KV cache, for prompt processing and token-by-token
//! decoding alike: Gemma 3's, and with [`GqaAttentionOp::with_bias_and_sink`]
//! Inkling-2's, which adds a position bias and an attention sink.
//!
//! A step processes `T` new tokens at positions `P .. P + T`, where `P` tokens are
//! already in the cache. Query `t` (position `P + t`) attends to key position `j`
//! when `j <= P + t` (causal) and, on sliding-window layers, `P + t - j < W`. Keys
//! `j < P` come from the cache, keys `j >= P` from this step's `k_new` / `v_new`.
//!
//! ```text
//! out[t, h] = sum_j softmax_j(q[t, h] . k[j, kvh] * scale) v[j, kvh],  kvh = h / (H / KVH)
//! ```
//!
//! `P` is a launch argument read from a shared [`PastLen`], which the KV cache keeps
//! at its length. Each query loops only over the keys it can see (causal, and inside the
//! window). The softmax is online, with a one-element running max and sum so each key
//! costs one `exp`; one program per `(t, h)`, lanes on `head_dim`.
//!
//! **Layout**: `q` `[T, H * HD]`; `k_new`, `v_new` `[T, KVH * HD]`; `k_cache`,
//! `v_cache` `[S, KVH * HD]` with rows `0 .. P` valid; output `[T, H * HD]`.
//!
//! # The bias and the sink
//!
//! `SINK_BIAS`, fixed when the kernel compiles, adds two inputs; without it the kernel
//! has neither, at no cost.
//!
//! **The bias** `[T * H, BSTRIDE]` (Inkling-2's `rel_bias`: a trained bias-vs-distance
//! profile per query and head, gathered onto key positions) is added to each logit:
//!
//! ```text
//! s[t, h, j] = q[t, h] . k[j, kvh] * scale + bias[t * H + h, j]
//! ```
//!
//! Its row stride may exceed the keys in play: a graph reused across a whole sequence
//! pins the bias's width to the cache's capacity, and the extra columns are zero.
//!
//! **The sink** `[T, H]` is a learned logit per query and head that takes part in the
//! softmax but carries **no value vector**, so it absorbs probability mass and the
//! weights deliberately sum to less than one (why Inkling-2's reference can't use SDPA).
//! It needs no special case in the online softmax: it is exactly a key whose value is
//! zero, so the running maximum starts at the sink and the running sum at
//! `exp(sink - sink) = 1`, where plain attention starts them at `-1e30` and 0.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// The attention above.
#[allow(clippy::multiple_bound_locations)]
#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn gqa_attention_forward<T: Triton, D: Float, const BLOCK: i32, const SINK_BIAS: bool>(
    q_ptr: InPtr<T::Pointer<D>>,
    kn_ptr: InPtr<T::Pointer<D>>,
    vn_ptr: InPtr<T::Pointer<D>>,
    kc_ptr: InPtr<T::Pointer<D>>,
    vc_ptr: InPtr<T::Pointer<D>>,
    bias_ptr: InPtr<T::Pointer<D>>,
    sink_ptr: InPtr<T::Pointer<D>>,
    o_ptr: OutPtr<T::Pointer<D>>,
    H: i32,
    KVH: i32,
    HD: i32,
    P: i32,
    LO: i32,
    W: i32,
    BSTRIDE: i32,
    scale: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let t = pid / H;
    let h = pid % H;
    let kvh = h / (H / KVH);
    let qpos = P + t;
    let kv_row = KVH * HD;

    let d = T::arange(0, BLOCK);
    let dm = d.lt(HD);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let q = T::load(
        q_ptr.add_offsets(d + (t * H + h) * HD),
        Some(dm),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    ) * T::full(&[BLOCK], D::from_f64(scale as f64));

    // Keys this query sees: causal (j <= qpos) and inside the window (qpos - j < W).
    // `LO` (from the host) is the first key query 0 sees; later queries of a prompt
    // chunk start up to `T - 1` keys later, and those keys are masked. Keys `j < P` come
    // from the cache, the rest from this step's `k_new` / `v_new`; the other load is
    // masked off. (One loop: teenyc's RISC-V codegen mishandles two in a row here.)
    let first = qpos - W;
    let ione = T::zeros::<i32>(&[1]);
    let izero = T::zeros::<i32>(&[BLOCK]);

    // Online softmax with a one-element running max and sum: one exp per key, not one
    // per lane.
    let mut m_run = T::full(&[1], D::from_f64(-1.0e30));
    let mut l_run = T::zeros::<D>(&[1]);
    let zero1 = T::zeros::<D>(&[1]);
    if SINK_BIAS {
        // The sink seeds the running maximum, with weight exp(sink - sink) = 1 in the
        // running sum, and adds nothing to `acc`.
        m_run = T::load(
            sink_ptr.add_offsets(T::zeros::<i32>(&[1]) + (t * H + h)),
            None,
            Some(zero1),
            &[],
            None,
            None,
            None,
            false,
        );
        l_run = T::full(&[1], D::from_f64(1.0));
    }
    let mut acc = T::zeros::<D>(&[BLOCK]);
    // A loop from 0: for `LO..qpos + 1`, teenyc runs `qpos + 1` iterations starting at
    // `LO`, overrunning the query's own key once `LO > 0` (past the window).
    for jj in 0..(qpos + 1 - LO) {
        let j = LO + jj;
        let jt = izero + j;
        let from_cache = jt.lt(P);
        let from_new = jt.ge(P);
        let jc = T::minimum(jt, izero + (P - 1));
        let jn = T::maximum(jt + (-P), izero);
        let k = T::load(
            kc_ptr.add_offsets(d + jc * kv_row + kvh * HD),
            Some(from_cache),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        ) + T::load(
            kn_ptr.add_offsets(d + jn * kv_row + kvh * HD),
            Some(from_new),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let v = T::load(
            vc_ptr.add_offsets(d + jc * kv_row + kvh * HD),
            Some(from_cache),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        ) + T::load(
            vn_ptr.add_offsets(d + jn * kv_row + kvh * HD),
            Some(from_new),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let mut s = T::sum(q * k, Some(0), true);
        if SINK_BIAS {
            s = s + T::load(
                bias_ptr.add_offsets(ione + ((t * H + h) * BSTRIDE + j)),
                None,
                Some(zero1),
                &[],
                None,
                None,
                None,
                false,
            );
        }
        let seen = (ione + j).gt(first);
        let m_new = T::maximum(m_run, T::where_(seen, s, m_run));
        let p = T::where_(seen, T::exp(s - m_new), T::zeros::<D>(&[1]));
        let alpha = T::exp(m_run - m_new);
        l_run = l_run * alpha + p;
        acc = acc * (alpha + zeros) + (p + zeros) * v;
        m_run = m_new;
    }
    T::store(
        o_ptr.add_offsets(d + (t * H + h) * HD),
        acc / (l_run + zeros),
        Some(dm),
        &[],
        None,
        None,
    );
}

// ---------------------------------------------------------------------------
// Graph-level op
// ---------------------------------------------------------------------------

use core::marker::PhantomData;
use std::any::Any;
use std::sync::Arc;
use teeny_core::device::program::ArgVisitor;
use teeny_core::dtype::FloatBytes;
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};

/// The number of positions already in the KV cache: the cache keeps it up to date, and
/// every attention op of a compiled step graph passes it to its kernel.
pub use teeny_kvcache::PastLen;

/// Attention geometry.
#[derive(Clone, Copy, Debug)]
pub struct AttentionSpec {
    /// Query heads.
    pub heads: usize,
    /// Key/value heads (`heads` a multiple of it).
    pub kv_heads: usize,
    /// Lanes per head.
    pub head_dim: usize,
    /// Sliding window, or `None` for full attention.
    pub window: Option<usize>,
    /// Logit scale (`query_pre_attn_scalar ** -0.5`).
    pub scale: f32,
}

/// Graph-level attention: inputs `q`, `k_new`, `v_new`, `k_cache`, `v_cache`, and with
/// [`Self::with_bias_and_sink`] `bias` and `sinks` (see the module docs); output shaped
/// as `q`. No weights.
pub struct GqaAttentionOp<D: FloatBytes + Send + Sync + 'static> {
    spec: AttentionSpec,
    past: PastLen,
    sink_bias: bool,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> GqaAttentionOp<D> {
    /// Creates the op, reading the past length from `past` at each launch.
    pub fn new(spec: AttentionSpec, past: PastLen) -> Self {
        assert!(
            spec.heads.is_multiple_of(spec.kv_heads),
            "attention: {} heads not a multiple of {} kv heads",
            spec.heads,
            spec.kv_heads
        );
        Self {
            spec,
            past,
            sink_bias: false,
            _phantom: PhantomData,
        }
    }

    /// The attention with a logit bias and a valueless sink (Inkling-2's): two more
    /// inputs, `bias` `[T * H, >= P + T]` and `sinks` `[T, H]`.
    pub fn with_bias_and_sink(mut self) -> Self {
        self.sink_bias = true;
        self
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for GqaAttentionOp<D> {
    fn name(&self) -> &str {
        if self.sink_bias {
            "llm.sink_attention"
        } else {
            "llm.gqa_attention"
        }
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        input_shapes[0].clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let block = self.spec.head_dim.next_power_of_two() as i32;
        let kernel = GqaAttentionForward::<D>::new(block, self.sink_bias);
        Some((
            "gqa_attention_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(GqaAttentionRuntimeOp::<D> {
                spec: self.spec,
                past: self.past.clone(),
                sink_bias: self.sink_bias,
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`GqaAttentionOp`].
pub struct GqaAttentionRuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    spec: AttentionSpec,
    past: PastLen,
    sink_bias: bool,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for GqaAttentionRuntimeOp<D> {
    fn n_activation_inputs(&self) -> usize {
        if self.sink_bias { 7 } else { 5 }
    }

    /// The past length, and the first key the window lets query 0 see. (Seven pointers
    /// come first: the bias and sink pointers are passed, and unread, without them.)
    fn per_step_slots(&self) -> &'static [usize] {
        &[11, 12]
    }

    /// One block per query row and head: the past length only moves the keys read.
    fn static_launch_shape(&self) -> bool {
        true
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
    }

    fn pack_args(
        &self,
        inputs: &[(RawPtr, &[usize])],
        _params: &[RawPtr],
        output: RawPtr,
        output_shape: &[usize],
        _output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        let s = &self.spec;
        let past = self.past.get();
        let cache_rows = inputs[3].1[0];
        assert!(
            past <= cache_rows,
            "attention: past length {past} exceeds the {cache_rows}-row KV cache"
        );
        // Without a bias and sink, their (unread) pointers repeat `q`'s.
        let bias_stride = if self.sink_bias {
            // A graph reused across a whole sequence pins the bias's width to the cache
            // capacity; its extra columns are zero, so only the row stride differs.
            let stride = inputs[5].1[1];
            assert!(
                stride >= past + output_shape[0],
                "attention: a bias of {stride} keys per row cannot cover {past} cached \
                 plus {} new",
                output_shape[0]
            );
            stride
        } else {
            0
        };
        for (ptr, _) in &inputs[..5] {
            visitor.visit_ptr(*ptr);
        }
        let (bias, sinks) = if self.sink_bias {
            (inputs[5].0, inputs[6].0)
        } else {
            (inputs[0].0, inputs[0].0)
        };
        visitor.visit_ptr(bias);
        visitor.visit_ptr(sinks);
        visitor.visit_ptr(output);
        visitor.visit_i32(s.heads as i32);
        visitor.visit_i32(s.kv_heads as i32);
        visitor.visit_i32(s.head_dim as i32);
        visitor.visit_i32(past as i32);
        let window = s.window.map_or(i32::MAX / 2, |w| w as i32);
        assert!(
            output_shape[0] <= window as usize,
            "attention: a {}-token step is longer than the {window}-token window",
            output_shape[0]
        );
        // The first key query 0 (position `past`) sees.
        visitor.visit_i32((past as i64 - window as i64 + 1).max(0) as i32);
        visitor.visit_i32(window);
        visitor.visit_i32(bias_stride as i32);
        visitor.visit_f32(s.scale);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [(output_shape[0] * self.spec.heads) as u32, 1, 1]
    }
}

#[cfg(test)]
mod per_step_tests {
    use super::*;

    #[test]
    fn test_gqa_attention_declares_every_argument_past_len_feeds() {
        let past = PastLen::default();
        let op = GqaAttentionRuntimeOp::<f32> {
            spec: AttentionSpec {
                heads: 4,
                kv_heads: 2,
                head_dim: 8,
                window: Some(4),
                scale: 0.5,
            },
            past: past.clone(),
            sink_bias: false,
            _phantom: PhantomData,
        };
        let (q, kv, cache) = ([2usize, 32], [2usize, 16], [64usize, 16]);
        crate::kernels::per_step::check(&op, &past, &[&q, &kv, &kv, &cache, &cache], 0, &q, (3, 9));
    }

    #[test]
    fn test_sink_attention_declares_every_argument_past_len_feeds() {
        let past = PastLen::default();
        let op = GqaAttentionRuntimeOp::<f32> {
            spec: AttentionSpec {
                heads: 4,
                kv_heads: 2,
                head_dim: 8,
                window: Some(4),
                scale: 0.5,
            },
            past: past.clone(),
            sink_bias: true,
            _phantom: PhantomData,
        };
        let (q, kv, cache, bias, sinks) = (
            [2usize, 32],
            [2usize, 16],
            [64usize, 16],
            [8usize, 64],
            [4usize],
        );
        crate::kernels::per_step::check(
            &op,
            &past,
            &[&q, &kv, &kv, &cache, &cache, &bias, &sinks],
            0,
            &q,
            (3, 9),
        );
    }
}
