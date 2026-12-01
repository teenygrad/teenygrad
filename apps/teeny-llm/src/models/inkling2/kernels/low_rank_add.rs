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

//! A low-rank update added to a row:
//!
//! ```text
//! out[t, n] = x[t, n] + sum(j < RANK) U[n, j] * z[t, j]
//! ```
//!
//! An edited checkpoint whose expert down-projections differ from the shipped ones
//! by a rank-`RANK` term `U C_e` (an abliteration, for one) is the shipped experts
//! plus `U (sum_e w_e C_e h_e)`. The inner sum is a narrow expert gather and
//! scatter-add; this adds the outer `U` to the MoE output. Applying the edit at run
//! time keeps the quantised experts bit-identical, where folding it into them would
//! re-round every weight.
//!
//! Grid: `ceil(N / BLOCK)` by `T`.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// The update above.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn low_rank_add_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    z_ptr: InPtr<T::Pointer<D>>,
    u_ptr: InPtr<T::Pointer<D>>,
    out_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    RANK: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let bid = T::program_id(Axis::X);
    let token = T::program_id(Axis::Y);
    let offs = T::arange(0, BLOCK) + bid * BLOCK;
    let m = offs.lt(N);
    let zeros = T::zeros::<D>(&[BLOCK]);

    let mut acc = T::load(
        x_ptr.add_offsets(offs + token * N),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    for j in 0..RANK {
        let zj = T::load(
            z_ptr.add_offsets(T::zeros::<i32>(&[BLOCK]) + (token * RANK + j)),
            None,
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let u = T::load(
            u_ptr.add_offsets(offs * RANK + j),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        acc = acc + u * T::broadcast_to(zj, &[BLOCK]);
    }
    T::store(
        out_ptr.add_offsets(offs + token * N),
        acc,
        Some(m),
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

const BLOCK: i32 = 256;

/// Graph-level `x + z U^T`: `x` of `[T, n]` and `z` of `[T, rank]`, with the
/// parameter `weight` of `[n, rank]`.
pub struct LowRankAddOp<D: FloatBytes + Send + Sync + 'static> {
    /// Width of a row.
    pub n: usize,
    /// Rank of the update.
    pub rank: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> LowRankAddOp<D> {
    /// An update of rank `rank` to rows of `n`.
    pub fn new(n: usize, rank: usize) -> Self {
        assert!(rank > 0, "low-rank add: rank must be positive");
        Self {
            n,
            rank,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for LowRankAddOp<D> {
    fn name(&self) -> &str {
        "llm.low_rank_add"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        input_shapes[0].clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = LowRankAddForward::<D>::new(BLOCK);
        Some((
            "low_rank_add_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(LowRankAddRuntimeOp::<D> {
                n: self.n,
                rank: self.rank,
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`LowRankAddOp`].
pub struct LowRankAddRuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    n: usize,
    rank: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for LowRankAddRuntimeOp<D> {
    fn n_activation_inputs(&self) -> usize {
        2
    }

    fn compute_concrete_output_shape(
        &self,
        input_shapes: &[&[usize]],
        _resolved: &[usize],
    ) -> Vec<usize> {
        input_shapes[0].to_vec()
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.n, self.rank]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight"]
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
        assert_eq!(inputs[0].1[1], self.n, "low-rank add: row width");
        assert_eq!(inputs[1].1[1], self.rank, "low-rank add: update width");
        assert_eq!(inputs[0].1[0], inputs[1].1[0], "low-rank add: row counts");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(inputs[1].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.n as i32);
        visitor.visit_i32(self.rank as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [
            self.n.div_ceil(BLOCK as usize) as u32,
            output_shape[0] as u32,
            1,
        ]
    }
}
