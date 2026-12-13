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

//! Dynamic activation quantisation for int8 linears: each token's row to int8, with one
//! f32 scale.
//!
//! ```text
//! s[m] = max(k) |x[m, k]| / 127
//! q[m, k] = round(x[m, k] / s[m])
//! ```
//!
//! Symmetric, so there is no zero point, and -128 is never written. It is a node of its own
//! rather than part of the linear that reads it, so several linears on one activation share
//! it, and a profile shows what it costs.

use core::marker::PhantomData;
use std::any::Any;
use std::sync::Arc;

use teeny_core::device::program::ArgVisitor;
use teeny_core::dtype::{AddOffsets, Comparison, Float, FloatBytes, Tensor};
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// Elements a step of [`quant_token_i8_forward`] reads.
const BLOCK: usize = 64;

/// Words [`QuantTokenI8Op`] writes for each row of `k` activations: four int8 to a word, and
/// a scale.
pub const fn quant_token_words(k: usize) -> usize {
    k / 4 + 1
}

/// Quantises each row of `x` (`[M, K]`) to int8 by its largest magnitude.
///
/// The output is the int8 values, then `M` f32 scales; `q_ptr` and `s_ptr` are that buffer,
/// written as bytes and as f32. The values are in the 8x16 tiles a
/// W8A8 linear multiplies: 16 columns of rows 0 to 7, the next 16 of
/// the same rows, and so on, then rows 8 to 15. The last tiles have only the rows there are,
/// so one token's values are in order. A row of zeros has scale 0 and quantises to zeros.
///
/// Grid: `(M,)`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn quant_token_i8_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    q_ptr: OutPtr<T::Pointer<i8>>,
    s_ptr: OutPtr<T::Pointer<D>>,
    M: i32,
    K: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<i8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<i8>>>,
{
    let m = T::program_id(Axis::X);
    let offs = T::arange(0, BLOCK);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let n_chunks = (K + BLOCK - 1) / BLOCK;

    let mut lanes = T::zeros::<D>(&[BLOCK]);
    for i in 0..n_chunks {
        let k = offs + i * BLOCK;
        let x = T::load(
            x_ptr.add_offsets(k + m * K),
            Some(k.lt(K)),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        lanes = T::maximum(lanes, T::abs(x));
    }
    // The row's place in its tile: rows of a tile take turns, 16 values each.
    let first = m / 8 * 8;
    let left = M - first;
    let rows = if left < 8 { left } else { 8 };
    let cols = T::arange(0, 16);
    let zeros = T::zeros::<D>(&[16]);
    let one = T::full(&[16], D::from_f64(1.0));
    let half = T::full(&[16], D::from_f64(0.5));
    let c127 = T::full(&[16], D::from_f64(127.0));
    let amax = T::broadcast_to(T::max(lanes, Some(0), true), &[16]);
    let safe = T::where_(T::gt(amax, zeros), amax, one);
    for i in 0..K / 16 {
        let x = T::load(
            x_ptr.add_offsets(cols + (m * K + i * 16)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        );
        // Dividing before scaling keeps it finite for the largest values, and within 127.
        let v = x / safe * c127;
        // Half away from zero: the cast truncates towards zero.
        let r = T::where_(T::lt(v, zeros), v - half, v + half);
        T::store(
            q_ptr.add_offsets(cols + (first * K + (i * rows + m - first) * 16)),
            T::cast::<i32, i8>(T::cast::<D, i32>(r, None, false), None, false),
            None,
            &[],
            None,
            None,
        );
    }
    T::store(
        s_ptr.add_offsets(T::zeros::<i32>(&[16]) + (M * (K / 4) + m)),
        amax / c127,
        Some(cols.lt(1)),
        &[],
        None,
        None,
    );
}

/// Quantises `[M, k]` activations to int8, for a W8A8 linear. The output
/// is `[M, k / 4 + 1]` words ([`quant_token_words`]): the values in tiles, four to a word, then
/// the f32 scale of each row ([`quant_token_i8_forward`] has the layout).
pub struct QuantTokenI8Op<D: FloatBytes + Send + Sync + 'static> {
    /// Activations in a row, a multiple of 16.
    pub k: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> QuantTokenI8Op<D> {
    /// Quantises rows of `k` activations.
    ///
    /// # Panics
    ///
    /// Panics if `k` is 0 or not a multiple of 16: its values wouldn't fill whole tiles.
    pub fn new(k: usize) -> Self {
        assert!(
            k > 0 && k.is_multiple_of(16),
            "quantising a token to int8 needs a row length that is a multiple of 16, not {k}"
        );
        Self {
            k,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for QuantTokenI8Op<D> {
    fn name(&self) -> &str {
        "quant_token_i8"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(quant_token_words(self.k))]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = QuantTokenI8Forward::<D>::new(BLOCK as i32);
        Some((
            "quant_token_i8_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(QuantTokenI8RuntimeOp { k: self.k }),
        ))
    }
}

/// Runtime dispatch for [`QuantTokenI8Op`].
struct QuantTokenI8RuntimeOp {
    k: usize,
}

impl RuntimeOp for QuantTokenI8RuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
    }

    // The output is written as bytes, four to a word.
    fn check_shapes(
        &self,
        input_shapes: &[&[usize]],
        param_shapes: &[Vec<usize>],
        output_shape: &[usize],
    ) -> Result<(), teeny_core::model::index_range::IndexRangeError> {
        teeny_core::model::index_range::check_launch(input_shapes, param_shapes, output_shape, 1)?;
        teeny_core::model::index_range::check_tensor(
            "the int8 activations",
            &[output_shape[0], self.k + 4],
            1,
        )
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
        assert_eq!(inputs[0].1[1], self.k, "quant_token_i8: the row length");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(output);
        visitor.visit_ptr(output);
        visitor.visit_i32(output_shape[0] as i32);
        visitor.visit_i32(self.k as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [output_shape[0] as u32, 1, 1]
    }
}
