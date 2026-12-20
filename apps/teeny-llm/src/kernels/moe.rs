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

//! A mixture of experts' own kernels, besides the projections
//! ([`super::ggml::GgmlLinearOp`] with [`super::ggml::Routing::Experts`]) and the
//! weighted combination ([`super::expert_combine`]):
//!
//! - [`SoftmaxRouterOp`], llama.cpp's `build_moe_ffn` with softmax gating and
//!   normalised weights (Qwen's MoE models):
//!
//!   ```text
//!   p       = softmax(logits)                      over all experts
//!   ids     = topk(p, k)
//!   weights = p[ids] / max(sum(p[ids]), 6.103515625e-5)
//!   ```
//!
//!   Its row is `[weights | ids]`, as Inkling-2's sigmoid router writes it, so the
//!   projections read the ids after the weights and the combination the weights.
//! - [`SharedExpertGateOp`], a shared expert's sigmoid gate and the sum that closes
//!   the block: `out = moe + shared * sigmoid(dot(w, h))`, one scalar gate per token.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// The softmax router above, one program per token. `BLOCK` (a power of two) is at
/// least the expert count; `K` is `top_k`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn softmax_router_forward<T: Triton, D: Float, const BLOCK: i32, const K: i32>(
    logits_ptr: InPtr<T::Pointer<D>>,
    out_ptr: OutPtr<T::Pointer<D>>,
    EXPERTS: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let row = T::program_id(Axis::X);
    let lane = T::arange(0, BLOCK);
    let m = lane.lt(EXPERTS);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let sink = T::full(&[BLOCK], D::from_f64(-1.0e30));

    let logits = T::load(
        logits_ptr.add_offsets(lane + row * EXPERTS),
        Some(m),
        Some(sink),
        &[],
        None,
        None,
        None,
        false,
    );
    let top = T::broadcast_to(T::max(logits, Some(0), true), &[BLOCK]);
    let e = T::where_(m, T::exp(logits - top), zeros);
    let p = e / T::broadcast_to(T::sum(e, Some(0), true), &[BLOCK]);

    // Lanes past the expert count, and experts already chosen, sink below any
    // probability so argmax never returns them.
    let mut pool = T::where_(m, p, sink);
    let mut wvec = T::zeros::<D>(&[BLOCK]);
    let mut ivec = T::zeros::<D>(&[BLOCK]);
    let mut total = T::zeros::<D>(&[BLOCK]);
    for i in 0..K {
        let idx = T::argmax(pool, 0, true, true);
        let chosen = T::eq(lane, idx);
        let w = T::sum(T::where_(chosen, p, zeros), Some(0), true);
        let slot = lane.eq(i);
        wvec = T::where_(slot, w, wvec);
        ivec = T::where_(slot, T::cast::<i32, D>(idx, None, false), ivec);
        total = total + w;
        pool = T::where_(chosen, sink, pool);
    }

    let floor = T::full(&[BLOCK], D::from_f64(6.103515625e-5));
    let keep = lane.lt(K);
    T::store(
        out_ptr.add_offsets(lane + row * 2 * K),
        wvec / T::maximum(total, floor),
        Some(keep),
        &[],
        None,
        None,
    );
    T::store(
        out_ptr.add_offsets(lane + K + row * 2 * K),
        ivec,
        Some(keep),
        &[],
        None,
        None,
    );
}

/// `out[t] = moe[t] + shared[t] * sigmoid(dot(w, h[t]))`, one program per token.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn shared_expert_gate_forward<T: Triton, D: Float, const BLOCK: i32>(
    moe_ptr: InPtr<T::Pointer<D>>,
    shared_ptr: InPtr<T::Pointer<D>>,
    h_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    out_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let row = T::program_id(Axis::X);
    let offs = T::arange(0, BLOCK);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let chunks = (N + BLOCK - 1) / BLOCK;
    let mut dot = T::zeros::<D>(&[BLOCK]);
    for c in 0..chunks {
        let i = offs + c * BLOCK;
        let m = i.lt(N);
        let h = T::load(
            h_ptr.add_offsets(i + row * N),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let w = T::load(
            w_ptr.add_offsets(i),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        dot = dot + h * w;
    }
    let one = T::full(&[BLOCK], D::from_f64(1.0));
    let s = T::broadcast_to(T::sum(dot, Some(0), true), &[BLOCK]);
    let gate = one / (one + T::exp(zeros - s));
    for c in 0..chunks {
        let i = offs + c * BLOCK;
        let m = i.lt(N);
        let moe = T::load(
            moe_ptr.add_offsets(i + row * N),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let sh = T::load(
            shared_ptr.add_offsets(i + row * N),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        T::store(
            out_ptr.add_offsets(i + row * N),
            moe + sh * gate,
            Some(m),
            &[],
            None,
            None,
        );
    }
}

// ---------------------------------------------------------------------------
// Graph-level ops
// ---------------------------------------------------------------------------

use std::any::Any;
use std::sync::Arc;

use teeny_core::device::program::ArgVisitor;
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};

/// Lanes per program of [`SharedExpertGateOp`].
const GATE_BLOCK: i32 = 256;

/// The softmax router: `[T, experts]` of logits to `[T, 2 * top_k]` rows of weights,
/// then expert ids as f32.
pub struct SoftmaxRouterOp {
    /// Experts to choose from.
    pub experts: usize,
    /// Experts per token.
    pub top_k: usize,
}

impl SoftmaxRouterOp {
    /// A router picking `top_k` of `experts`.
    ///
    /// # Panics
    /// If `top_k` is not in `1..=experts`.
    pub fn new(experts: usize, top_k: usize) -> Self {
        assert!(
            top_k > 0 && top_k <= experts,
            "router: {top_k} of {experts} experts is not a valid choice"
        );
        Self { experts, top_k }
    }
}

impl CustomOp for SoftmaxRouterOp {
    fn name(&self) -> &str {
        "llm.softmax_router"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(2 * self.top_k)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = SoftmaxRouterForward::<f32>::new(
            self.experts.next_power_of_two() as i32,
            self.top_k as i32,
        );
        Some((
            "softmax_router_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(SoftmaxRouterRuntimeOp {
                experts: self.experts,
            }),
        ))
    }
}

/// Runtime dispatch for [`SoftmaxRouterOp`].
pub struct SoftmaxRouterRuntimeOp {
    experts: usize,
}

impl RuntimeOp for SoftmaxRouterRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
    }

    fn overwrites_output(&self) -> bool {
        true
    }

    fn pack_args(
        &self,
        inputs: &[(RawPtr, &[usize])],
        _params: &[RawPtr],
        output: RawPtr,
        _output_shape: &[usize],
        _output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        assert_eq!(inputs[0].1[1], self.experts, "router: logit width");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.experts as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [output_shape[0] as u32, 1, 1]
    }
}

/// A shared expert's gate and the block's sum. Inputs: the routed experts' combined
/// output, the shared expert's and the block's input `h`, each `[T, n]`; parameter:
/// `weight`, the gate's `[n]`.
pub struct SharedExpertGateOp {
    /// Model width.
    pub n: usize,
}

impl CustomOp for SharedExpertGateOp {
    fn name(&self) -> &str {
        "llm.shared_expert_gate"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        input_shapes[0].clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = SharedExpertGateForward::<f32>::new(GATE_BLOCK);
        Some((
            "shared_expert_gate_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(SharedExpertGateRuntimeOp { n: self.n }),
        ))
    }
}

/// Runtime dispatch for [`SharedExpertGateOp`].
pub struct SharedExpertGateRuntimeOp {
    n: usize,
}

impl RuntimeOp for SharedExpertGateRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        3
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.n]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight"]
    }

    fn overwrites_output(&self) -> bool {
        true
    }

    fn pack_args(
        &self,
        inputs: &[(RawPtr, &[usize])],
        params: &[RawPtr],
        output: RawPtr,
        _output_shape: &[usize],
        _output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        for (i, (_, shape)) in inputs.iter().enumerate() {
            assert_eq!(shape[1], self.n, "shared expert gate: input {i}'s width");
        }
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(inputs[1].0);
        visitor.visit_ptr(inputs[2].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.n as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [output_shape[0] as u32, 1, 1]
    }
}
