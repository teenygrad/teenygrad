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

//! Each expert's routed slots, listed on the device for the batched expert kernels.
//!
//! [`super::expert_gemv_nvfp4::expert_gemm_nvfp4_forward`] takes one expert's slots of
//! a prompt chunk together, and needs how many there are as a loop bound. A kernel
//! cannot make a scalar of a tensor, and scanning the slots one by one cost 1.1 ms a
//! projection; here one program per expert lists them with vector operations, and the
//! projection reads its count with one scalar load.
//!
//! Output `[experts, LIST + 1]`: an expert's row holds its count, then its slots in
//! order, as f32 (exact below 2^24). A chunk routes an expert at most one slot a token,
//! so `LIST` is the chunk's most tokens.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// One expert's row of the list. `SP` is a power of two at least `SLOTS`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn route_list_forward<T: Triton, D: Float, const SP: i32, const LIST: i32>(
    ids_ptr: InPtr<T::Pointer<f32>>,
    out_ptr: OutPtr<T::Pointer<f32>>,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    SLOTS: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Div<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let e = T::program_id(Axis::X);
    let sl = T::arange(0, SP);
    let st = sl / TOP_K;
    let ids = T::cast::<f32, i32>(
        T::load(
            ids_ptr.add_offsets(st * IDS_STRIDE + (sl - st * TOP_K) + IDS_OFFSET),
            Some(sl.lt(SLOTS)),
            Some(T::full(&[SP], -1.0f32)),
            &[],
            None,
            None,
            None,
            false,
        ),
        None,
        false,
    );
    let zeros = T::zeros::<i32>(&[SP]);
    let mine = T::where_(ids.eq(e), zeros + 1, zeros);
    // Each of the expert's slots goes to its place among them.
    let rank = T::cumsum(mine, 0, false) - mine;
    let row = e * (LIST + 1);
    T::store(
        out_ptr.add_offsets(rank + (row + 1)),
        T::cast::<i32, f32>(sl, None, false),
        Some(ids.eq(e)),
        &[],
        None,
        None,
    );
    T::store(
        out_ptr.add_offsets(T::zeros::<i32>(&[1]) + row),
        T::cast::<i32, f32>(T::sum(mine, Some(0), true), None, false),
        None,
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

/// The most slots listed for one expert: a chunk's most tokens.
pub const ROUTE_LIST: usize = 128;

/// The most routed slots one list reads: a chunk of [`ROUTE_LIST`] tokens of eight.
pub const ROUTE_SLOTS: usize = 1024;

/// Graph-level listing of each expert's slots, from the router's packed row (or the
/// down projection's ids): input `[T, >= top_k]` with the ids last, output
/// `[experts, ROUTE_LIST + 1]`.
pub struct RouteListOp<D: FloatBytes + Send + Sync + 'static> {
    experts: usize,
    top_k: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RouteListOp<D> {
    /// Lists `experts` experts' slots, `top_k` to a row of the input.
    pub fn new(experts: usize, top_k: usize) -> Self {
        Self {
            experts,
            top_k,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for RouteListOp<D> {
    fn name(&self) -> &str {
        "llm.route_list"
    }

    fn infer_output_shape(&self, _input_shapes: &[&Shape]) -> Shape {
        vec![Some(self.experts), Some(ROUTE_LIST + 1)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = RouteListForward::<D>::new(ROUTE_SLOTS as i32, ROUTE_LIST as i32);
        Some((
            "route_list_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(RouteListRuntimeOp {
                experts: self.experts,
                top_k: self.top_k,
            }),
        ))
    }
}

/// Runtime dispatch for [`RouteListOp`].
pub struct RouteListRuntimeOp {
    experts: usize,
    top_k: usize,
}

impl RuntimeOp for RouteListRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _i: &[&[usize]], _o: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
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
        let (rows, stride) = (inputs[0].1[0], inputs[0].1[1]);
        assert!(
            stride >= self.top_k,
            "route list: a row of {stride} cannot hold {} ids",
            self.top_k
        );
        let slots = rows * self.top_k;
        assert!(
            slots <= ROUTE_SLOTS,
            "route list: {slots} slots, more than {ROUTE_SLOTS}"
        );
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.top_k as i32);
        visitor.visit_i32(stride as i32);
        // The ids are the row's last `top_k`, after the router's weights.
        visitor.visit_i32((stride - self.top_k) as i32);
        visitor.visit_i32(slots as i32);
    }

    fn grid(&self, _output_shape: &[usize]) -> [u32; 3] {
        [self.experts as u32, 1, 1]
    }

    fn compute_concrete_output_shape(
        &self,
        _input_shapes: &[&[usize]],
        _resolved: &[usize],
    ) -> Vec<usize> {
        vec![self.experts, ROUTE_LIST + 1]
    }
}
