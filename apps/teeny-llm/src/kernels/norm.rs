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

//! RMSNorm over rows of `R` elements, in the forms models store it:
//!
//! ```text
//! RmsScale::OnePlusWeight:  y = x / sqrt(mean(x^2) + eps) * (1 + w)   (Gemma)
//! RmsScale::Weight:         y = x / sqrt(mean(x^2) + eps) * w         (Llama, Inkling-2)
//! RmsScale::Unweighted:     y = x / sqrt(mean(x^2) + eps)             (no learned scale)
//! ```
//!
//! Gemma stores the scale offset from one, so its parameter starts at zeros; most other
//! models store it directly, starting at ones. Using one form for the other adds (or
//! drops) one on every scale. The two weighted forms are one kernel, whose `offset` is
//! 1 or 0: `(0 + w)` is exactly `w`, so neither form loses a bit to the other.
//!
//! The row length need not be the tensor's last axis: a per-head `q_norm` normalises rows
//! of `head_dim` inside a `[T, heads * head_dim]` tensor. `eps` is 1e-6. Grid: one
//! program per row; `BLOCK` (a power of two) must be at least `R`.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// `y = x / sqrt(mean(x^2) + eps) * (offset + w)`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn rmsnorm_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    R: i32,
    offset: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let row = T::program_id(Axis::X);
    let offs = T::arange(0, BLOCK);
    let m = offs.lt(R);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let x = T::load(
        x_ptr.add_offsets(offs + row * R),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let w = T::load(
        w_ptr.add_offsets(offs),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let n = T::cast::<i32, D>(T::zeros::<i32>(&[BLOCK]) + R, None, false);
    let ms = T::sum(x * x, Some(0), true) / n;
    let inv = T::rsqrt(ms + T::full(&[BLOCK], D::from_f64(1e-6)));
    let off = T::full(&[BLOCK], D::from_f64(offset as f64));
    T::store(
        y_ptr.add_offsets(offs + row * R),
        x * inv * (off + w),
        Some(m),
        &[],
        None,
        None,
    );
}

/// `y = x / sqrt(mean(x^2) + eps)`, with no learned scale.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn unweighted_rmsnorm_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    R: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let row = T::program_id(Axis::X);
    let offs = T::arange(0, BLOCK);
    let m = offs.lt(R);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let x = T::load(
        x_ptr.add_offsets(offs + row * R),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let n = T::cast::<i32, D>(T::zeros::<i32>(&[BLOCK]) + R, None, false);
    let inv = T::rsqrt(T::sum(x * x, Some(0), true) / n + T::full(&[BLOCK], D::from_f64(1e-6)));
    T::store(
        y_ptr.add_offsets(offs + row * R),
        x * inv,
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

/// How an [`RmsNormOp`] scales its normalised rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RmsScale {
    /// By `1 + w`: Gemma, which stores the scale offset from one.
    OnePlusWeight,
    /// By `w`: the scale stored directly.
    Weight,
    /// Not at all: no learned scale, and no weight slot.
    Unweighted,
}

impl RmsScale {
    /// What the weighted kernel adds to `w`; `None` for the unweighted kernel.
    fn offset(self) -> Option<f32> {
        match self {
            Self::OnePlusWeight => Some(1.0),
            Self::Weight => Some(0.0),
            Self::Unweighted => None,
        }
    }
}

/// Graph-level RMSNorm over rows of `row` elements. Shape-preserving. Weight slot
/// `weight` `[row]`, except for [`RmsScale::Unweighted`].
pub struct RmsNormOp<D: FloatBytes + Send + Sync + 'static> {
    /// Elements per normalised row.
    pub row: usize,
    /// How the rows are scaled.
    pub scale: RmsScale,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RmsNormOp<D> {
    /// A norm over rows of `row` elements, scaled as `scale` says.
    pub fn new(row: usize, scale: RmsScale) -> Self {
        Self {
            row,
            scale,
            _phantom: PhantomData,
        }
    }

    fn block(&self) -> i32 {
        self.row.next_power_of_two() as i32
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for RmsNormOp<D> {
    fn name(&self) -> &str {
        match self.scale {
            RmsScale::Unweighted => "llm.unweighted_rmsnorm",
            _ => "llm.rmsnorm",
        }
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        input_shapes[0].clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let (entry, source) = match self.scale.offset() {
            Some(_) => (
                "rmsnorm_forward",
                RmsnormForward::<D>::new(self.block()).source,
            ),
            None => (
                "unweighted_rmsnorm_forward",
                UnweightedRmsnormForward::<D>::new(self.block()).source,
            ),
        };
        Some((
            entry.to_string(),
            source,
            "entry_point".to_string(),
            Arc::new(RmsNormRuntimeOp::<D> {
                row: self.row,
                offset: self.scale.offset(),
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`RmsNormOp`].
pub struct RmsNormRuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    row: usize,
    /// The weighted kernel's offset; `None` for the unweighted kernel.
    offset: Option<f32>,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for RmsNormRuntimeOp<D> {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        match self.offset {
            Some(_) => vec![vec![self.row]],
            None => Vec::new(),
        }
    }

    fn param_names(&self) -> &'static [&'static str] {
        match self.offset {
            Some(_) => &["weight"],
            None => &[],
        }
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
        visitor.visit_ptr(inputs[0].0);
        if self.offset.is_some() {
            visitor.visit_ptr(params[0]);
        }
        visitor.visit_ptr(output);
        visitor.visit_i32(self.row as i32);
        if let Some(offset) = self.offset {
            visitor.visit_f32(offset);
        }
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        let n: usize = output_shape.iter().product();
        assert!(
            n.is_multiple_of(self.row),
            "rmsnorm: {n} elements are not whole rows of {}",
            self.row
        );
        [(n / self.row) as u32, 1, 1]
    }
}
