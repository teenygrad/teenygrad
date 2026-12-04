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

//! Inkling-2's block attention residual (`Inkling2LoopBlockAttentionResidual` and
//! `Inkling2LoopMessageAttentionResidual`): each token retrieves a message from the
//! block states accumulated so far, using **learned queries** shared by every token.
//!
//! ```text
//! out[t, q] = sum_s softmax_s(query[q] . states[t, s] * hidden^-0.5) states[t, s]
//! ```
//!
//! One head, `head_dim = hidden`, no mask and no causality: the states of a token
//! are block boundaries it has already passed, not a sequence.
//!
//! **The partial state is a separate input**, stacked on the end, because the
//! reference does `cat([block_states, partial.unsqueeze(-2)])` and the partial is
//! produced inside the graph: before attention it is the layer's input, before the
//! MLP it is the post-attention state. So the logical stack is `S + 1` deep with `S`
//! committed states and one partial.
//!
//! The queries are a parameter of `[Q, hidden]`, the same at every position; the
//! checkpoint stores them centrally as `attn_res.attn_queries.{layer}` (`Q = 3`) and
//! `attn_res.mlp_queries.{layer}` (`Q = 1`).
//!
//! The caller normalises `states` first, with
//! [`super::norm::UnweightedRmsNormOp`] over rows of `hidden`: the reference norms
//! the stack once and uses it as both keys and values.
//!
//! Grid: one program per `(token, query)`; `BLOCK` must be at least `hidden`.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// The block attention above.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn block_attn_forward<T: Triton, D: Float, const BLOCK: i32>(
    s_ptr: InPtr<T::Pointer<D>>,
    p_ptr: InPtr<T::Pointer<D>>,
    q_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    S: i32,
    H: i32,
    QI: i32,
    M: i32,
    scale: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    // One program per token: QI picks which of the Q learned queries this op uses,
    // so a layer that needs several records the op several times.
    let token = T::program_id(Axis::X);
    // Grid y runs consecutive queries from QI in one launch, each writing its own
    // `[M, H]` block of the output (see [`BlockAttnOp::count`]).
    let qy = T::program_id(Axis::Y);
    let qi = QI + qy;

    let d = T::arange(0, BLOCK);
    let dm = d.lt(H);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let q = T::load(
        q_ptr.add_offsets(d + qi * H),
        Some(dm),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    ) * T::full(&[BLOCK], D::from_f64(scale as f64));

    // Online softmax over the S states, as the attention kernel does over keys.
    let mut m_run = T::full(&[1], D::from_f64(-1.0e30));
    let mut l_run = T::zeros::<D>(&[1]);
    let mut acc = T::zeros::<D>(&[BLOCK]);
    // S committed states, then the partial: S + 1 in all.
    for s in 0..(S + 1) {
        let st = if s < S {
            T::load(
                s_ptr.add_offsets(d + (token * S + s) * H),
                Some(dm),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            )
        } else {
            T::load(
                p_ptr.add_offsets(d + token * H),
                Some(dm),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            )
        };
        let logit = T::sum(q * st, Some(0), true);
        let m_new = T::maximum(m_run, logit);
        let p = T::exp(logit - m_new);
        let alpha = T::exp(m_run - m_new);
        l_run = l_run * alpha + p;
        acc = acc * (alpha + zeros) + (p + zeros) * st;
        m_run = m_new;
    }
    T::store(
        y_ptr.add_offsets(d + (qy * M + token) * H),
        acc / (l_run + zeros),
        Some(dm),
        &[],
        None,
        None,
    );
}

/// [`block_attn_forward`] over inputs it normalises itself, each state row by
/// `rsqrt(mean(x^2) + 1e-6)` as [`super::norm::UnweightedRmsNormOp`] would: every row
/// is already whole in registers, so the norm costs one reduction and saves the two
/// norm launches per op that decode otherwise spends.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn block_attn_norm_forward<T: Triton, D: Float, const BLOCK: i32>(
    s_ptr: InPtr<T::Pointer<D>>,
    p_ptr: InPtr<T::Pointer<D>>,
    q_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    S: i32,
    H: i32,
    QI: i32,
    M: i32,
    scale: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    // One program per token: QI picks which of the Q learned queries this op uses,
    // so a layer that needs several records the op several times.
    let token = T::program_id(Axis::X);
    // Grid y runs consecutive queries from QI in one launch, each writing its own
    // `[M, H]` block of the output (see [`BlockAttnOp::count`]).
    let qy = T::program_id(Axis::Y);
    let qi = QI + qy;

    let d = T::arange(0, BLOCK);
    let dm = d.lt(H);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let q = T::load(
        q_ptr.add_offsets(d + qi * H),
        Some(dm),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    ) * T::full(&[BLOCK], D::from_f64(scale as f64));

    // Online softmax over the S states, as the attention kernel does over keys.
    let mut m_run = T::full(&[1], D::from_f64(-1.0e30));
    let mut l_run = T::zeros::<D>(&[1]);
    let mut acc = T::zeros::<D>(&[BLOCK]);
    // S committed states, then the partial: S + 1 in all.
    for s in 0..(S + 1) {
        let st = if s < S {
            T::load(
                s_ptr.add_offsets(d + (token * S + s) * H),
                Some(dm),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            )
        } else {
            T::load(
                p_ptr.add_offsets(d + token * H),
                Some(dm),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            )
        };
        let hn = T::cast::<i32, D>(T::zeros::<i32>(&[BLOCK]) + H, None, false);
        let st = st * T::rsqrt(T::sum(st * st, Some(0), true) / hn + T::full(&[BLOCK], D::from_f64(1e-6)));
        let logit = T::sum(q * st, Some(0), true);
        let m_new = T::maximum(m_run, logit);
        let p = T::exp(logit - m_new);
        let alpha = T::exp(m_run - m_new);
        l_run = l_run * alpha + p;
        acc = acc * (alpha + zeros) + (p + zeros) * st;
        m_run = m_new;
    }
    T::store(
        y_ptr.add_offsets(d + (qy * M + token) * H),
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

/// Graph-level block attention: inputs `states` `[T * S, hidden]` and `partial`
/// `[T, hidden]`, both already normalised, with a `[Q, hidden]` query parameter;
/// output `[T, hidden]` for the selected query.
pub struct BlockAttnOp<D: FloatBytes + Send + Sync + 'static> {
    /// Committed block states per token; the partial is a separate input.
    pub states: usize,
    /// Model width.
    pub hidden: usize,
    /// Learned queries the parameter holds.
    pub queries: usize,
    /// Which of them this op uses.
    pub query_index: usize,
    /// Whether the kernel normalises `states` and `partial` itself (see [`fused_norm`]).
    pub norm_inputs: bool,
    /// How many consecutive queries from `query_index` one launch runs. The output
    /// is then `count` planar `[T, hidden]` blocks, declared `[T, count * hidden]`,
    /// for views to hand on (see [`grouped_queries`]).
    pub count: usize,
    block: i32,
    _phantom: PhantomData<D>,
}

/// Whether a layer's block attentions over the same inputs run as one
/// [`BlockAttnOp`] with [`BlockAttnOp::count`] queries: not with teeny-xpu's SYCL
/// kernel, which takes one, nor with `INKLING2_GROUP_QUERIES=0`.
pub fn grouped_queries() -> bool {
    !cfg!(all(feature = "xpu", not(feature = "x86")))
        && std::env::var("INKLING2_GROUP_QUERIES").map_or(true, |v| v != "0")
}

/// Whether [`BlockAttnOp`]s normalise their own inputs, so the graph records no
/// [`super::norm::UnweightedRmsNormOp`] before them: on an Intel GPU with the SYCL
/// kernels on (teeny-xpu's `block_attn_norm`), one launch instead of three, and on
/// other devices through [`block_attn_norm_forward`].
pub fn fused_norm() -> bool {
    if cfg!(all(feature = "xpu", not(feature = "x86"))) {
        return crate::kernels::linear::xpu_sycl_linears();
    }
    // Elsewhere the Triton `block_attn_norm_forward` does it; `INKLING2_UNFUSED_NORM`
    // keeps the separate norms, for comparing the two.
    std::env::var_os("INKLING2_UNFUSED_NORM").is_none()
}

impl<D: FloatBytes + Send + Sync + 'static> BlockAttnOp<D> {
    /// Attention over `states` states of `hidden` lanes, using query `query_index`
    /// of the `queries` the parameter holds.
    /// `states` may be zero: the first block boundary has only the partial.
    pub fn new(states: usize, hidden: usize, queries: usize, query_index: usize) -> Self {
        assert!(
            query_index < queries,
            "block attn: query {query_index} is outside the {queries} the parameter holds"
        );
        Self {
            states,
            hidden,
            queries,
            query_index,
            norm_inputs: false,
            count: 1,
            block: hidden.next_power_of_two() as i32,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for BlockAttnOp<D> {
    fn name(&self) -> &str {
        "llm.block_attn"
    }
    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        // One row per token. The partial has exactly that, so prefer it; some
        // re-inference paths pass only the primary input, and then the token count
        // has to come from the committed states, which is impossible when there are
        // none (the first boundary) and the shape stays symbolic.
        let rows = match input_shapes.get(1) {
            Some(partial) => partial[0],
            None if self.states > 0 => input_shapes[0][0].map(|r| r / self.states),
            None => None,
        };
        vec![rows, Some(self.hidden * self.count)]
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let (name, source) = if self.norm_inputs {
            ("block_attn_norm_forward", BlockAttnNormForward::<D>::new(self.block).source)
        } else {
            ("block_attn_forward", BlockAttnForward::<D>::new(self.block).source)
        };
        Some((
            name.to_string(),
            source,
            "entry_point".to_string(),
            Arc::new(BlockAttnRuntimeOp::<D> {
                states: self.states,
                hidden: self.hidden,
                queries: self.queries,
                query_index: self.query_index,
                norm_inputs: self.norm_inputs,
                count: self.count,
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`BlockAttnOp`].
pub struct BlockAttnRuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    states: usize,
    hidden: usize,
    queries: usize,
    query_index: usize,
    norm_inputs: bool,
    count: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for BlockAttnRuntimeOp<D> {
    fn n_activation_inputs(&self) -> usize {
        2
    }
    fn param_shapes(&self, _i: &[&[usize]], _o: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.queries, self.hidden]]
    }
    fn param_names(&self) -> &'static [&'static str] {
        &["query"]
    }
    fn pack_args(
        &self,
        inputs: &[(RawPtr, &[usize])],
        params: &[RawPtr],
        output: RawPtr,
        output_shape: &[usize],
        _output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        assert_eq!(inputs[1].1[1], self.hidden, "block attn: partial width");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(inputs[1].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.states as i32);
        visitor.visit_i32(self.hidden as i32);
        visitor.visit_i32(self.query_index as i32);
        visitor.visit_i32(output_shape[0] as i32);
        // The reference scales by hidden ** -0.5, the full model width, not by a
        // per-head dimension: this attention has one head as wide as the model.
        visitor.visit_f32((self.hidden as f32).powf(-0.5));
    }
    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [output_shape[0] as u32, self.count as u32, 1]
    }

    /// With [`BlockAttnOp::norm_inputs`], teeny-xpu's SYCL `block_attn_norm`, which
    /// normalises the inputs itself; the graph then has no norm ops to do it.
    /// The SYCL kernel writes every output element, so the buffer needs no zeroing.
    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn writes_whole_output(&self) -> bool {
        self.native_library().is_some()
    }

    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn native_library(&self) -> Option<std::path::PathBuf> {
        if !self.norm_inputs {
            return None;
        }
        // No fallback: the inputs are not normalised, so Triton's kernel would be wrong.
        Some(teeny_xpu::native::kernel("block_attn_norm").expect("block_attn_norm: SYCL kernel"))
    }
}
