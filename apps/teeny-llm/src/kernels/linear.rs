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

//! Bias-free `nn.Linear`: `y[m, n] = sum_k x[m, k] * w[n, k]`, with PyTorch's weight
//! layout `[N, K]`.
//!
//! A portable kernel for both backends (teeny's `LinearForward` uses CUDA tensor
//! descriptors). Each program computes four consecutive outputs of one row, so every
//! load of `x` feeds four accumulators. Lanes run along `K` (contiguous in both `x` and
//! `w`), and each accumulator is reduced across lanes at the end.
//!
//! Grid: `M * N / 4` (`N` must be a multiple of 4).

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// The linear layer above.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn linear4_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let groups = N / 4;
    let m = pid / groups;
    let n = (pid % groups) * 4;

    let offs = T::arange(0, BLOCK);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let mut a0 = T::zeros::<D>(&[BLOCK]);
    let mut a1 = T::zeros::<D>(&[BLOCK]);
    let mut a2 = T::zeros::<D>(&[BLOCK]);
    let mut a3 = T::zeros::<D>(&[BLOCK]);
    let n_chunks = (K + BLOCK - 1) / BLOCK;
    for i in 0..n_chunks {
        let k = offs + i * BLOCK;
        let km = k.lt(K);
        let x = T::load(
            x_ptr.add_offsets(k + m * K),
            Some(km),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let w0 = T::load(
            w_ptr.add_offsets(k + n * K),
            Some(km),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        a0 = a0 + x * w0;
        let w1 = T::load(
            w_ptr.add_offsets(k + (n + 1) * K),
            Some(km),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        a1 = a1 + x * w1;
        let w2 = T::load(
            w_ptr.add_offsets(k + (n + 2) * K),
            Some(km),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        a2 = a2 + x * w2;
        let w3 = T::load(
            w_ptr.add_offsets(k + (n + 3) * K),
            Some(km),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        a3 = a3 + x * w3;
    }
    // Each sum is a one-element tensor; store it through a one-lane mask.
    let one = offs.lt(1);
    let base = m * N + n;
    T::store(
        y_ptr.add_offsets(offs + base),
        T::sum(a0, Some(0), true) + zeros,
        Some(one),
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(offs + (base + 1)),
        T::sum(a1, Some(0), true) + zeros,
        Some(one),
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(offs + (base + 2)),
        T::sum(a2, Some(0), true) + zeros,
        Some(one),
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(offs + (base + 3)),
        T::sum(a3, Some(0), true) + zeros,
        Some(one),
        &[],
        None,
        None,
    );
}

/// [`linear4_forward`] reading bf16 weights, two to a 32-bit word.
///
/// Word `j` of a row holds element `j` in its low half and element `j + K / 2` in
/// its high half, so both halves pair with a contiguous run of `x`. A bf16 is the
/// top half of an f32, so each half becomes its f32 exactly with a shift or a mask
/// and a bitcast: half the bytes of [`linear4_forward`] for the same arithmetic.
///
/// Program ids run down the rows, as [`linear4_rows_forward`]'s do: consecutive ids
/// compute the same four outputs for consecutive rows, and the launcher hands each
/// thread a run of consecutive ids, so a batch of rows reads those outputs' weights
/// from memory once and from cache for the rest. With one row it is the same order.
///
/// Grid: `M * N / 4`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn linear4_bf16_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    M: i32,
    N: i32,
    K: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let m = pid % M;
    let n = (pid / M) * 4;
    let half_k = K / 2;

    let offs = T::arange(0, BLOCK);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let mut a0 = T::zeros::<D>(&[BLOCK]);
    let mut a1 = T::zeros::<D>(&[BLOCK]);
    let mut a2 = T::zeros::<D>(&[BLOCK]);
    let mut a3 = T::zeros::<D>(&[BLOCK]);
    let n_chunks = (half_k + BLOCK - 1) / BLOCK;
    for i in 0..n_chunks {
        let j = offs + i * BLOCK;
        let jm = j.lt(half_k);
        let xlo = T::load(
            x_ptr.add_offsets(j + m * K),
            Some(jm),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let xhi = T::load(
            x_ptr.add_offsets(j + (m * K + half_k)),
            Some(jm),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let w0 = T::cast::<D, i32>(
            T::load(
                w_ptr.add_offsets(j + n * half_k),
                Some(jm),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            ),
            None,
            true,
        );
        a0 = a0
            + xlo * T::cast::<i32, D>(w0 << 16, None, true)
            + xhi * T::cast::<i32, D>(w0 & -65536, None, true);
        let w1 = T::cast::<D, i32>(
            T::load(
                w_ptr.add_offsets(j + (n + 1) * half_k),
                Some(jm),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            ),
            None,
            true,
        );
        a1 = a1
            + xlo * T::cast::<i32, D>(w1 << 16, None, true)
            + xhi * T::cast::<i32, D>(w1 & -65536, None, true);
        let w2 = T::cast::<D, i32>(
            T::load(
                w_ptr.add_offsets(j + (n + 2) * half_k),
                Some(jm),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            ),
            None,
            true,
        );
        a2 = a2
            + xlo * T::cast::<i32, D>(w2 << 16, None, true)
            + xhi * T::cast::<i32, D>(w2 & -65536, None, true);
        let w3 = T::cast::<D, i32>(
            T::load(
                w_ptr.add_offsets(j + (n + 3) * half_k),
                Some(jm),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            ),
            None,
            true,
        );
        a3 = a3
            + xlo * T::cast::<i32, D>(w3 << 16, None, true)
            + xhi * T::cast::<i32, D>(w3 & -65536, None, true);
    }
    let one = offs.lt(1);
    let base = m * N + n;
    T::store(
        y_ptr.add_offsets(offs + base),
        T::sum(a0, Some(0), true) + zeros,
        Some(one),
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(offs + (base + 1)),
        T::sum(a1, Some(0), true) + zeros,
        Some(one),
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(offs + (base + 2)),
        T::sum(a2, Some(0), true) + zeros,
        Some(one),
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(offs + (base + 3)),
        T::sum(a3, Some(0), true) + zeros,
        Some(one),
        &[],
        None,
        None,
    );
}

/// [`linear4_forward`] with program ids numbered down the rows: consecutive ids compute
/// the same four outputs for consecutive rows. The launcher hands each thread a run of
/// consecutive ids, so a thread reuses those outputs' weights (`4 * K` values) from
/// cache across rows instead of reading them from memory once per row.
///
/// Grid: `M * N / 4`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn linear4_rows_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    M: i32,
    N: i32,
    K: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let m = pid % M;
    let n = (pid / M) * 4;

    let offs = T::arange(0, BLOCK);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let mut a0 = T::zeros::<D>(&[BLOCK]);
    let mut a1 = T::zeros::<D>(&[BLOCK]);
    let mut a2 = T::zeros::<D>(&[BLOCK]);
    let mut a3 = T::zeros::<D>(&[BLOCK]);
    let n_chunks = (K + BLOCK - 1) / BLOCK;
    for i in 0..n_chunks {
        let k = offs + i * BLOCK;
        let km = k.lt(K);
        let x = T::load(
            x_ptr.add_offsets(k + m * K),
            Some(km),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let w0 = T::load(
            w_ptr.add_offsets(k + n * K),
            Some(km),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        a0 = a0 + x * w0;
        let w1 = T::load(
            w_ptr.add_offsets(k + (n + 1) * K),
            Some(km),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        a1 = a1 + x * w1;
        let w2 = T::load(
            w_ptr.add_offsets(k + (n + 2) * K),
            Some(km),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        a2 = a2 + x * w2;
        let w3 = T::load(
            w_ptr.add_offsets(k + (n + 3) * K),
            Some(km),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        a3 = a3 + x * w3;
    }
    // Each sum is a one-element tensor; store it through a one-lane mask.
    let one = offs.lt(1);
    let base = m * N + n;
    T::store(
        y_ptr.add_offsets(offs + base),
        T::sum(a0, Some(0), true) + zeros,
        Some(one),
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(offs + (base + 1)),
        T::sum(a1, Some(0), true) + zeros,
        Some(one),
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(offs + (base + 2)),
        T::sum(a2, Some(0), true) + zeros,
        Some(one),
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(offs + (base + 3)),
        T::sum(a3, Some(0), true) + zeros,
        Some(one),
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

/// Graph-level bias-free linear layer, `[M, K]` to `[M, N]`. Weight slot `weight`
/// `[N, K]`.
pub struct Linear4Op<D: FloatBytes + Send + Sync + 'static> {
    /// Input features `K`.
    pub k: usize,
    /// Output features `N` (a multiple of 4).
    pub n: usize,
    /// Lanes along `K`.
    pub block: i32,
    /// Number program ids down the rows ([`linear4_rows_forward`]) rather than along
    /// them, so weights are reused from cache across rows.
    pub weight_reuse: bool,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> Linear4Op<D> {
    /// The op with [`Self::weight_reuse`] set.
    pub fn with_weight_reuse(mut self) -> Self {
        self.weight_reuse = true;
        self
    }

    /// Creates the op.
    pub fn new(k: usize, n: usize, block: i32) -> Self {
        assert!(
            n.is_multiple_of(4),
            "linear4: out features must be a multiple of 4"
        );
        Self {
            k,
            n,
            block,
            weight_reuse: false,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for Linear4Op<D> {
    fn name(&self) -> &str {
        "llm.linear4"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.n)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let (name, source) = if self.weight_reuse {
            (
                "linear4_rows_forward",
                Linear4RowsForward::<D>::new(self.block).source,
            )
        } else {
            (
                "linear4_forward",
                Linear4Forward::<D>::new(self.block).source,
            )
        };
        Some((
            name.to_string(),
            source,
            "entry_point".to_string(),
            Arc::new(Linear4RuntimeOp::<D> {
                k: self.k,
                n: self.n,
                weight_reuse: self.weight_reuse,
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`Linear4Op`].
pub struct Linear4RuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    k: usize,
    n: usize,
    weight_reuse: bool,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for Linear4RuntimeOp<D> {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.n, self.k]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight"]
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
        assert_eq!(inputs[0].1[1], self.k, "linear4: input features");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(output);
        if self.weight_reuse {
            visitor.visit_i32(output_shape[0] as i32);
        }
        visitor.visit_i32(self.n as i32);
        visitor.visit_i32(self.k as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [(output_shape[0] * self.n / 4) as u32, 1, 1]
    }
}

/// Packs a row-major `[rows, cols]` matrix of bf16-valued f32s into the
/// `[rows, cols / 2]` words [`linear4_bf16_forward`] reads: word `j` holds element
/// `j` in its low half and element `j + cols / 2` in its high half.
///
/// Fails if a value is not exactly a bf16, so a weight that was really f32 is
/// never silently rounded.
pub fn pack_bf16_halves(values: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    if cols % 2 != 0 || values.len() != rows * cols {
        return Err(format!(
            "bf16 packing: {} values are not {rows} rows of an even {cols}",
            values.len()
        ));
    }
    let half = cols / 2;
    let mut out = Vec::with_capacity(rows * half);
    for (r, row) in values.chunks(cols).enumerate() {
        for j in 0..half {
            let (lo, hi) = (row[j].to_bits(), row[j + half].to_bits());
            for (bits, col) in [(lo, j), (hi, j + half)] {
                if bits & 0xFFFF != 0 {
                    return Err(format!(
                        "bf16 packing: row {r} column {col} is {}, which is not a bf16",
                        f32::from_bits(bits)
                    ));
                }
            }
            out.push(f32::from_bits((lo >> 16) | (hi & 0xFFFF_0000)));
        }
    }
    Ok(out)
}

/// [`Linear4Op`] with its weight stored as bf16, two to a word, for
/// [`linear4_bf16_forward`]. Weight slot `weight_bf16`, `[N, K / 2]` words, filled by
/// [`pack_bf16_halves`].
pub struct Linear4Bf16Op<D: FloatBytes + Send + Sync + 'static> {
    /// Input features `K` (even).
    pub k: usize,
    /// Output features `N` (a multiple of 4).
    pub n: usize,
    /// Lanes along `K / 2`.
    pub block: i32,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> Linear4Bf16Op<D> {
    /// Creates the op.
    pub fn new(k: usize, n: usize, block: i32) -> Self {
        assert!(
            n.is_multiple_of(4),
            "linear4 bf16: out features must be a multiple of 4"
        );
        assert!(
            k.is_multiple_of(2),
            "linear4 bf16: in features must be even"
        );
        Self {
            k,
            n,
            block,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for Linear4Bf16Op<D> {
    fn name(&self) -> &str {
        "linear4_bf16"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.n)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = Linear4Bf16Forward::<D>::new(self.block);
        Some((
            "linear4_bf16_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(Linear4Bf16RuntimeOp::<D> {
                k: self.k,
                n: self.n,
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`Linear4Bf16Op`].
pub struct Linear4Bf16RuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    k: usize,
    n: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for Linear4Bf16RuntimeOp<D> {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.n, self.k / 2]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight_bf16"]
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
        assert_eq!(inputs[0].1[1], self.k, "linear4 bf16: input features");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(output);
        visitor.visit_i32(output_shape[0] as i32);
        visitor.visit_i32(self.n as i32);
        visitor.visit_i32(self.k as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [(output_shape[0] * self.n / 4) as u32, 1, 1]
    }
}

#[cfg(test)]
mod bf16_tests {
    use super::pack_bf16_halves;

    #[test]
    fn packing_puts_the_two_halves_in_one_word_exactly() {
        let a = f32::from_bits(0x3F80_0000); // 1.0
        let b = f32::from_bits(0xC040_0000); // -3.0
        let packed = pack_bf16_halves(&[a, 0.0, b, 0.0], 1, 4).unwrap();
        let w0 = packed[0].to_bits();
        assert_eq!(f32::from_bits(w0 << 16), a);
        assert_eq!(f32::from_bits(w0 & 0xFFFF_0000), b);
    }

    #[test]
    fn packing_refuses_a_value_that_is_not_a_bf16() {
        assert!(pack_bf16_halves(&[1.0, 1.0 + f32::EPSILON], 1, 2).is_err());
    }
}

// ---------------------------------------------------------------------------
// Output features as lanes
// ---------------------------------------------------------------------------

/// Output features per program of [`linear_lanes_bf16_forward`]: one f32 vector at
/// LMUL 2 on a VLEN=256 core, so four row accumulators fit with room to spare.
pub const LANES: usize = 16;

/// Rows a program of [`linear_lanes_bf16_forward`] computes at once.
pub const ROW_TILE: usize = 4;

/// [`linear4_bf16_forward`] with output features as lanes, for batches of rows.
///
/// The reduction runs down `K` with one input value per step broadcast across
/// [`LANES`] outputs, so a weight word is loaded and unpacked once and feeds up to
/// [`ROW_TILE`] rows' accumulators, with no horizontal sum. The lanes-along-`K`
/// kernel unpacks every word again for every row, which made a four-row step cost
/// twice a one-row step for the same weight bytes.
///
/// Weights are [`pack_bf16_halves`] words interleaved by blocks of [`LANES`]
/// outputs ([`interleave_lanes`]): `[N / LANES][K / 2][LANES]`. A tile with one
/// row left takes a one-accumulator loop, so a single token pays nothing for the
/// tiling; a partial tile of two or three rows repeats its last row.
///
/// Grid: `(N / LANES, ceil(M / ROW_TILE))`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn linear_lanes_bf16_forward<T: Triton, D: Float, const LANES: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    M: i32,
    N: i32,
    K: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let nb = T::program_id(Axis::X);
    let rt = T::program_id(Axis::Y);
    let half_k = K / 2;
    let lanes = T::arange(0, LANES);
    let splat = T::zeros::<i32>(&[LANES]);
    let wbase = nb * half_k * LANES;
    let r0 = rt * 4;
    let col = nb * LANES;

    if M - r0 == 1 {
        let x0 = r0 * K;
        let mut a0 = T::zeros::<D>(&[LANES]);
        for j in 0..half_k {
            let w = T::cast::<D, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (wbase + j * LANES)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                ),
                None,
                true,
            );
            let lo = T::cast::<i32, D>(w << 16, None, true);
            let hi = T::cast::<i32, D>(w & -65536, None, true);
            let xl = T::load(
                x_ptr.add_offsets(splat + (x0 + j)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            );
            let xh = T::load(
                x_ptr.add_offsets(splat + (x0 + half_k + j)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            );
            a0 = a0 + lo * xl + hi * xh;
        }
        T::store(
            y_ptr.add_offsets(lanes + (r0 * N + col)),
            a0,
            None,
            &[],
            None,
            None,
        );
    } else {
        // Rows past the end repeat the last one: they store the same values to the
        // same place, which costs a little arithmetic and no masks.
        let last = M - 1;
        let r1 = if r0 + 1 < M { r0 + 1 } else { last };
        let r2 = if r0 + 2 < M { r0 + 2 } else { last };
        let r3 = if r0 + 3 < M { r0 + 3 } else { last };
        let x0 = r0 * K;
        let x1 = r1 * K;
        let x2 = r2 * K;
        let x3 = r3 * K;
        let mut a0 = T::zeros::<D>(&[LANES]);
        let mut a1 = T::zeros::<D>(&[LANES]);
        let mut a2 = T::zeros::<D>(&[LANES]);
        let mut a3 = T::zeros::<D>(&[LANES]);
        for j in 0..half_k {
            let w = T::cast::<D, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (wbase + j * LANES)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                ),
                None,
                true,
            );
            let lo = T::cast::<i32, D>(w << 16, None, true);
            let hi = T::cast::<i32, D>(w & -65536, None, true);
            let h = half_k + j;
            a0 = a0
                + lo * T::load(
                    x_ptr.add_offsets(splat + (x0 + j)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                )
                + hi * T::load(
                    x_ptr.add_offsets(splat + (x0 + h)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
            a1 = a1
                + lo * T::load(
                    x_ptr.add_offsets(splat + (x1 + j)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                )
                + hi * T::load(
                    x_ptr.add_offsets(splat + (x1 + h)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
            a2 = a2
                + lo * T::load(
                    x_ptr.add_offsets(splat + (x2 + j)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                )
                + hi * T::load(
                    x_ptr.add_offsets(splat + (x2 + h)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
            a3 = a3
                + lo * T::load(
                    x_ptr.add_offsets(splat + (x3 + j)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                )
                + hi * T::load(
                    x_ptr.add_offsets(splat + (x3 + h)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
        }
        T::store(
            y_ptr.add_offsets(lanes + (r0 * N + col)),
            a0,
            None,
            &[],
            None,
            None,
        );
        T::store(
            y_ptr.add_offsets(lanes + (r1 * N + col)),
            a1,
            None,
            &[],
            None,
            None,
        );
        T::store(
            y_ptr.add_offsets(lanes + (r2 * N + col)),
            a2,
            None,
            &[],
            None,
            None,
        );
        T::store(
            y_ptr.add_offsets(lanes + (r3 * N + col)),
            a3,
            None,
            &[],
            None,
            None,
        );
    }
}

/// Reorders [`pack_bf16_halves`] words `[n, words]` into the `[n / LANES][words][LANES]`
/// blocks [`linear_lanes_bf16_forward`] reads, so a step down `K` is one contiguous
/// load.
pub fn interleave_lanes(packed: &[f32], n: usize, words: usize) -> Result<Vec<f32>, String> {
    if n % LANES != 0 || packed.len() != n * words {
        return Err(format!(
            "lanes interleave: {} words are not {n} rows (a multiple of {LANES}) of {words}",
            packed.len()
        ));
    }
    let mut out = vec![0.0f32; packed.len()];
    for (r, row) in packed.chunks_exact(words).enumerate() {
        let (block, lane) = (r / LANES, r % LANES);
        for (j, &v) in row.iter().enumerate() {
            out[(block * words + j) * LANES + lane] = v;
        }
    }
    Ok(out)
}

/// A bias-free linear on bf16 weights with output features as lanes, for
/// [`linear_lanes_bf16_forward`]. Weight slot `weight_lanes`, `[N, K / 2]` words in
/// the order [`interleave_lanes`] gives.
pub struct LinearLanesBf16Op<D: FloatBytes + Send + Sync + 'static> {
    /// Input features `K` (even).
    pub k: usize,
    /// Output features `N` (a multiple of [`LANES`]).
    pub n: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> LinearLanesBf16Op<D> {
    /// Creates the op.
    pub fn new(k: usize, n: usize) -> Self {
        assert!(
            n.is_multiple_of(LANES),
            "linear lanes: {n} outputs are not a multiple of {LANES}"
        );
        assert!(
            k.is_multiple_of(2),
            "linear lanes: in features must be even"
        );
        Self {
            k,
            n,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for LinearLanesBf16Op<D> {
    fn name(&self) -> &str {
        "linear_lanes_bf16"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.n)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = LinearLanesBf16Forward::<D>::new(LANES as i32);
        Some((
            "linear_lanes_bf16_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(LinearLanesBf16RuntimeOp::<D> {
                k: self.k,
                n: self.n,
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`LinearLanesBf16Op`].
pub struct LinearLanesBf16RuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    k: usize,
    n: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for LinearLanesBf16RuntimeOp<D> {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.n, self.k / 2]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight_lanes"]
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
        assert_eq!(inputs[0].1[1], self.k, "linear lanes: input features");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(output);
        visitor.visit_i32(output_shape[0] as i32);
        visitor.visit_i32(self.n as i32);
        visitor.visit_i32(self.k as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [
            (self.n / LANES) as u32,
            output_shape[0].div_ceil(ROW_TILE) as u32,
            1,
        ]
    }
}

// ---------------------------------------------------------------------------
// Int8 weights, output features as lanes
// ---------------------------------------------------------------------------

/// Output features per program of [`linear_lanes_i8_forward`]. Twice [`LANES`]: a
/// step down `K` is then one 32-byte load, a widen and two multiply-adds per row for
/// 32 outputs, where 16 lanes spent the same instructions on half the bytes and left
/// the kernel short of memory bandwidth.
pub const I8_LANES: usize = 32;

/// The name a converted checkpoint stores a linear's int8 buffer under, beside its
/// weight. The lane width is in the name because it is in the byte order.
/// Whether the int8 linears read signed weight bytes ([`linear_lanes_i8_signed_forward`]):
/// on x86, unless `INKLING2_SIGNED_I8=0`. The loader flips the bytes to match.
pub fn signed_i8_linears() -> bool {
    cfg!(feature = "x86") && std::env::var("INKLING2_SIGNED_I8").map_or(true, |v| v != "0")
}

/// Turns [`quantize_lanes_i8`]'s `q + 128` weight bytes into signed `q` in place (XOR
/// 0x80 on each byte), leaving the `n` f32 scales after them untouched.
pub fn flip_lanes_i8(buf: &mut [f32], n: usize, k: usize) {
    let weight_words = n * k / 4;
    for w in &mut buf[..weight_words] {
        *w = f32::from_bits(w.to_bits() ^ 0x8080_8080);
    }
}

pub fn int8_name(weight: &str) -> String {
    format!("{weight}.i8x{I8_LANES}")
}

/// [`linear_lanes_i8_forward`] shaped for a GPU: the same weights and result, one
/// program per `LANES` outputs of one row, reading `KB` rows of `K` at once.
///
/// The CPU kernel walks `K` one element at a time, a load of `LANES` bytes each, which
/// a CPU's caches and prefetchers turn into a stream but which leaves a GPU waiting on
/// every load in turn: a 3072 x 2304 projection took 220 us on an RTX 5070 Ti, whose
/// memory reads its 7 MB in 8. Here `KB` consecutive `K` rows of a lane block are one
/// contiguous run of `KB * LANES` bytes, loaded at once and summed over `K` with a
/// reshape, so a program makes `K / KB` trips rather than `K`.
///
/// `K` must be a multiple of `KB`. Grid: `(N / LANES, M)`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn linear_lanes_i8_tiled_forward<T: Triton, D: Float, const LANES: i32, const KB: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    s_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    M: i32,
    N: i32,
    K: i32,
    KS: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Div<i32, Output = T::I32Tensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let nb = T::program_id(Axis::X);
    let m = T::program_id(Axis::Y);
    // This program's share of K's trips, of KS: one token's projection is too few
    // programs to keep the memory busy, so several share each lane block and add
    // their sums into the (zeroed) output.
    let z = T::program_id(Axis::Z);
    let trips = K / KB;
    let per = (trips + KS - 1) / KS;
    let t0 = z * per;
    let t1 = if t0 + per < trips { t0 + per } else { trips };
    let lanes = T::arange(0, LANES);
    let idx = T::arange(0, KB * LANES);
    // The K row each element of a tile belongs to.
    let kk = idx / LANES;
    let wbase = nb * K * LANES;
    let col = nb * LANES;
    let scale = T::load(
        s_ptr.add_offsets(lanes + (N * K / 4 + col)),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let mut acc = T::zeros::<D>(&[LANES]);
    for kt in t0..t1 {
        let k0 = kt * KB;
        let q = T::cast::<i32, D>(
            T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(idx + (wbase + k0 * LANES)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                ),
                None,
                false,
            ) - 128,
            None,
            false,
        );
        let xv = T::load(
            x_ptr.add_offsets(kk + (m * K + k0)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        );
        acc = acc + T::sum(T::reshape(q * xv, &[KB, LANES], false), Some(0), false);
    }
    if KS == 1 {
        T::store(
            y_ptr.add_offsets(lanes + (m * N + col)),
            acc * scale,
            None,
            &[],
            None,
            None,
        );
    } else {
        T::atomic_add(y_ptr.add_offsets(lanes + (m * N + col)), acc * scale, None, None, None);
    }
}

/// How many programs [`linear_lanes_i8_tiled_forward`] splits each lane block's `K`
/// over, for `rows` rows of `n` outputs: enough for about 512 programs, which fills
/// two consumer GPUs, and 1 when the rows already give that many (a prompt chunk).
/// `INKLING2_CUDA_SPLITK=0` keeps 1 everywhere, for a sum in a fixed order.
pub fn i8_k_splits(rows: usize, n: usize, trips: usize) -> usize {
    if std::env::var("INKLING2_CUDA_SPLITK").is_ok_and(|v| v == "0") {
        return 1;
    }
    let programs = (n / I8_LANES) * rows;
    (512 / programs.max(1)).clamp(1, 8).min(trips.max(1))
}

/// Whether [`LinearLanesI8Op`] runs [`linear_lanes_i8_tiled_forward`]: on CUDA, unless
/// `INKLING2_CUDA_TILED=0`.
pub fn cuda_tiled_linears() -> bool {
    cfg!(feature = "cuda") && std::env::var("INKLING2_CUDA_TILED").map_or(true, |v| v != "0")
}

/// The `K` rows [`linear_lanes_i8_tiled_forward`] reads at once for `k` inputs: the
/// largest power of two up to 64 that divides `k`.
pub fn i8_tile_rows(k: usize) -> usize {
    (0..=8).rev().map(|p| 1usize << p).find(|kb| k.is_multiple_of(*kb)).unwrap_or(1)
}

/// [`linear_lanes_bf16_forward`] on int8 weights with one f32 scale per output.
///
/// Decode reads every linear weight once per token and runs at memory bandwidth,
/// so a byte per weight instead of two is the speedup. A weight is stored as
/// `q + 128` in a byte (`q` in -127..=127) and becomes `q` with a widen and a
/// subtract; the row's scale multiplies the sum once at the end.
///
/// The buffer is `[N / I8_LANES][K][I8_LANES]` bytes, then `N` f32 scales; `w_ptr` and
/// `s_ptr` are the same buffer, read as bytes and as f32.
///
/// Grid: `(N / I8_LANES, ceil(M / ROW_TILE))`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn linear_lanes_i8_forward<T: Triton, D: Float, const LANES: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    s_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    M: i32,
    N: i32,
    K: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<i32, Output = T::I32Tensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let nb = T::program_id(Axis::X);
    let rt = T::program_id(Axis::Y);
    let lanes = T::arange(0, LANES);
    let splat = T::zeros::<i32>(&[LANES]);
    let wbase = nb * K * LANES;
    let r0 = rt * 4;
    let col = nb * LANES;
    let scale = T::load(
        s_ptr.add_offsets(lanes + (N * K / 4 + col)),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );

    if M - r0 == 1 {
        let x0 = r0 * K;
        let mut a0 = T::zeros::<D>(&[LANES]);
        for k in 0..K {
            let q = T::cast::<i32, D>(
                T::cast::<u8, i32>(
                    T::load(
                        w_ptr.add_offsets(lanes + (wbase + k * LANES)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    ),
                    None,
                    false,
                ) - 128,
                None,
                false,
            );
            a0 = a0
                + q * T::load(
                    x_ptr.add_offsets(splat + (x0 + k)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
        }
        T::store(
            y_ptr.add_offsets(lanes + (r0 * N + col)),
            a0 * scale,
            None,
            &[],
            None,
            None,
        );
    } else {
        let last = M - 1;
        let r1 = if r0 + 1 < M { r0 + 1 } else { last };
        let r2 = if r0 + 2 < M { r0 + 2 } else { last };
        let r3 = if r0 + 3 < M { r0 + 3 } else { last };
        let x0 = r0 * K;
        let x1 = r1 * K;
        let x2 = r2 * K;
        let x3 = r3 * K;
        let mut a0 = T::zeros::<D>(&[LANES]);
        let mut a1 = T::zeros::<D>(&[LANES]);
        let mut a2 = T::zeros::<D>(&[LANES]);
        let mut a3 = T::zeros::<D>(&[LANES]);
        for k in 0..K {
            let q = T::cast::<i32, D>(
                T::cast::<u8, i32>(
                    T::load(
                        w_ptr.add_offsets(lanes + (wbase + k * LANES)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    ),
                    None,
                    false,
                ) - 128,
                None,
                false,
            );
            a0 = a0
                + q * T::load(
                    x_ptr.add_offsets(splat + (x0 + k)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
            a1 = a1
                + q * T::load(
                    x_ptr.add_offsets(splat + (x1 + k)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
            a2 = a2
                + q * T::load(
                    x_ptr.add_offsets(splat + (x2 + k)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
            a3 = a3
                + q * T::load(
                    x_ptr.add_offsets(splat + (x3 + k)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
        }
        T::store(
            y_ptr.add_offsets(lanes + (r0 * N + col)),
            a0 * scale,
            None,
            &[],
            None,
            None,
        );
        T::store(
            y_ptr.add_offsets(lanes + (r1 * N + col)),
            a1 * scale,
            None,
            &[],
            None,
            None,
        );
        T::store(
            y_ptr.add_offsets(lanes + (r2 * N + col)),
            a2 * scale,
            None,
            &[],
            None,
            None,
        );
        T::store(
            y_ptr.add_offsets(lanes + (r3 * N + col)),
            a3 * scale,
            None,
            &[],
            None,
            None,
        );
    }
}

/// [`linear_lanes_i8_forward`] on weights stored as `q` in a signed byte instead of
/// `q + 128`: a sign-extend replaces the widen and the subtract, a quarter of the
/// inner loop's instructions on x86, with identical arithmetic. The loader flips the
/// stored bytes (`q + 128` XOR 0x80 is `q`) where [`signed_i8_linears`] holds.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn linear_lanes_i8_signed_forward<T: Triton, D: Float, const LANES: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    s_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    M: i32,
    N: i32,
    K: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<i32, Output = T::I32Tensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let nb = T::program_id(Axis::X);
    let rt = T::program_id(Axis::Y);
    let lanes = T::arange(0, LANES);
    let splat = T::zeros::<i32>(&[LANES]);
    let wbase = nb * K * LANES;
    let r0 = rt * 4;
    let col = nb * LANES;
    let scale = T::load(
        s_ptr.add_offsets(lanes + (N * K / 4 + col)),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );

    if M - r0 == 1 {
        let x0 = r0 * K;
        let mut a0 = T::zeros::<D>(&[LANES]);
        for k in 0..K {
            let q = T::cast::<i32, D>(
                T::cast::<i8, i32>(T::cast::<u8, i8>(T::load(
                        w_ptr.add_offsets(lanes + (wbase + k * LANES)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    ), None, true), None, false),
                None,
                false,
            );
            a0 = a0
                + q * T::load(
                    x_ptr.add_offsets(splat + (x0 + k)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
        }
        T::store(
            y_ptr.add_offsets(lanes + (r0 * N + col)),
            a0 * scale,
            None,
            &[],
            None,
            None,
        );
    } else {
        let last = M - 1;
        let r1 = if r0 + 1 < M { r0 + 1 } else { last };
        let r2 = if r0 + 2 < M { r0 + 2 } else { last };
        let r3 = if r0 + 3 < M { r0 + 3 } else { last };
        let x0 = r0 * K;
        let x1 = r1 * K;
        let x2 = r2 * K;
        let x3 = r3 * K;
        let mut a0 = T::zeros::<D>(&[LANES]);
        let mut a1 = T::zeros::<D>(&[LANES]);
        let mut a2 = T::zeros::<D>(&[LANES]);
        let mut a3 = T::zeros::<D>(&[LANES]);
        for k in 0..K {
            let q = T::cast::<i32, D>(
                T::cast::<i8, i32>(T::cast::<u8, i8>(T::load(
                        w_ptr.add_offsets(lanes + (wbase + k * LANES)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    ), None, true), None, false),
                None,
                false,
            );
            a0 = a0
                + q * T::load(
                    x_ptr.add_offsets(splat + (x0 + k)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
            a1 = a1
                + q * T::load(
                    x_ptr.add_offsets(splat + (x1 + k)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
            a2 = a2
                + q * T::load(
                    x_ptr.add_offsets(splat + (x2 + k)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
            a3 = a3
                + q * T::load(
                    x_ptr.add_offsets(splat + (x3 + k)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
        }
        T::store(
            y_ptr.add_offsets(lanes + (r0 * N + col)),
            a0 * scale,
            None,
            &[],
            None,
            None,
        );
        T::store(
            y_ptr.add_offsets(lanes + (r1 * N + col)),
            a1 * scale,
            None,
            &[],
            None,
            None,
        );
        T::store(
            y_ptr.add_offsets(lanes + (r2 * N + col)),
            a2 * scale,
            None,
            &[],
            None,
            None,
        );
        T::store(
            y_ptr.add_offsets(lanes + (r3 * N + col)),
            a3 * scale,
            None,
            &[],
            None,
            None,
        );
    }
}

/// Whether the int8 linears take int8 activations and run as VNNI dots
/// ([`linear_lanes_i8_vnni_forward`]): on x86 with `INKLING2_VNNI_LINEARS=1`.
///
/// Off by default. It reads prompts about 15% faster and decodes about 7% faster on a
/// Core Ultra X9 388H, but quantising the activations moves near-tied logits: over
/// two 100-token replies it matched the transformers reference's argmax at 194 of 200
/// teacher-forced positions, against 196 for the f32-activation kernel.
/// The weights keep [`quantize_lanes_i8`]'s `q + 128` bytes, relaid by [`vnni_lanes_i8`].
pub fn vnni_i8_linears() -> bool {
    cfg!(feature = "x86") && std::env::var("INKLING2_VNNI_LINEARS").is_ok_and(|v| v == "1")
}

/// Whether the int8 linears' weights take [`vnni_lanes_i8`]'s layout: for the x86 VNNI
/// kernel ([`vnni_i8_linears`]), and on the Intel GPU, whose SYCL int8 linear reads 4
/// consecutive elements of a column as one word (teeny-xpu's `sycl/linear_lanes_i8.cpp`).
pub fn vnni_lanes_layout() -> bool {
    vnni_i8_linears() || xpu_sycl_linears()
}

/// Whether the int8 linears run teeny-xpu's SYCL kernel: on the Intel GPU, unless
/// `INKLING2_XPU_SYCL=0`.
pub fn xpu_sycl_linears() -> bool {
    cfg!(all(feature = "xpu", not(feature = "x86"))) && std::env::var("INKLING2_XPU_SYCL").map_or(true, |v| v != "0")
}

/// Re-lays [`quantize_lanes_i8`]'s `[n / I8_LANES][k][I8_LANES]` bytes for
/// [`linear_lanes_i8_vnni_forward`]: per lane block and 16-element block `b`,
/// `[4][I8_LANES][4]` bytes where byte `(g, lane, i)` is element `16 b + 4 g + i` of
/// that lane's row. The `n` scales after the bytes stay where they are.
pub fn vnni_lanes_i8(buf: &mut [f32], n: usize, k: usize) {
    assert_eq!(k % 16, 0, "vnni lanes: {k} is not a multiple of 16");
    let words = n * k / 4;
    let src: Vec<u8> = buf[..words].iter().flat_map(|w| w.to_bits().to_le_bytes()).collect();
    let mut dst = vec![0u8; src.len()];
    let block = k * I8_LANES;
    for (d, s) in dst.chunks_exact_mut(block).zip(src.chunks_exact(block)) {
        for c in 0..k {
            let (b, g, i) = (c / 16, (c % 16) / 4, c % 4);
            for lane in 0..I8_LANES {
                d[b * 16 * I8_LANES + (g * I8_LANES + lane) * 4 + i] = s[c * I8_LANES + lane];
            }
        }
    }
    for (w, c) in buf[..words].iter_mut().zip(dst.chunks_exact(4)) {
        *w = f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
}

/// [`linear_lanes_i8_signed_forward`] with int8 activations: each 16-element block is
/// one `T::dot` of int8, which teenyc lowers to VNNI (`vpdpbusd`) on x86, summed
/// exactly in i32 and scaled once by the block's activation scale.
///
/// `xq_ptr` is [`QuantRowsQ8Op`](crate::models::inkling2::kernels::expert_gemv_nvfp4::QuantRowsQ8Op)'s
/// `[M, K + K / 16]`: the quantised activations, exact integers in f32, then the block
/// scales. The weights are [`vnni_lanes_i8`]'s `q + 128` bytes: XOR 0x80 makes them
/// `q`, and cancels against the XOR that lowering the signed dot to `vpdpbusd`
/// (unsigned times signed) puts on the same operand. Quantising the activations is the one
/// approximation, as in the expert projections. Grid: `(N / I8_LANES, ceil(M / ROW_TILE))`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn linear_lanes_i8_vnni_forward<T: Triton, D: Float, const LANES: i32>(
    xq_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    s_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    M: i32,
    N: i32,
    K: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<i32, Output = T::I32Tensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
    T::Tensor<u8>: core::ops::BitXor<u8, Output = T::Tensor<u8>>,
{
    let nb = T::program_id(Axis::X);
    let rt = T::program_id(Axis::Y);
    let lanes = T::arange(0, LANES);
    let splat = T::zeros::<i32>(&[LANES]);
    let bytes = T::arange(0, LANES * 16);
    let k16 = T::arange(0, 16);
    let blocks = K / 16;
    let block_bytes = LANES * 16;
    let wbase = nb * K * LANES;
    let xstride = K + blocks;
    let r0 = rt * 4;
    let col = nb * LANES;
    let scale = T::load(
        s_ptr.add_offsets(lanes + (N * K / 4 + col)),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );

    if M - r0 == 1 {
        let x0 = r0 * xstride;
        let mut a0 = T::zeros::<D>(&[LANES]);
        for b in 0..blocks {
                    let wb = T::cast::<u8, i8>(
                        T::load(
                            w_ptr.add_offsets(bytes + (wbase + b * block_bytes)),
                            None,
                            None,
                            &[],
                            None,
                            None,
                            None,
                            false,
                        ) ^ 0x80u8,
                        None,
                        true,
                    );
                    // [g][lane][i] holds element 4g + i: as [g][i][lane], the dot's
                    // [16, LANES] operand. The transpose folds away in the lowering.
                    let w = T::reshape(
                        T::trans(T::reshape(wb, &[4, LANES, 4], false), &[0, 2, 1]),
                        &[16, LANES],
                        false,
                    );

                    let d0 = T::dot::<i8, i32>(
                        T::reshape(
                            T::cast::<i32, i8>(
                                T::cast::<f32, i32>(
                                    T::load(
                                        xq_ptr.add_offsets(k16 + (x0 + b * 16)),
                                        None,
                                        None,
                                        &[],
                                        None,
                                        None,
                                        None,
                                        false,
                                    ),
                                    None,
                                    false,
                                ),
                                None,
                                false,
                            ),
                            &[1, 16],
                            false,
                        ),
                        w,
                        Some(T::zeros::<i32>(&[1, LANES])),
                        InputPrecision::IEEE,
                        None,
                    );
                    let s0 = T::load(
                        xq_ptr.add_offsets(splat + (x0 + K + b)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    a0 = a0
                        + T::cast::<i32, D>(T::reshape(d0, &[LANES], false), None, false)
                            * T::cast::<f32, D>(s0, None, false);
        }
                T::store(
                    y_ptr.add_offsets(lanes + (r0 * N + col)),
                    a0 * scale,
                    None,
                    &[],
                    None,
                    None,
                );
    } else {
        let last = M - 1;
        let r1 = if r0 + 1 < M { r0 + 1 } else { last };
        let r2 = if r0 + 2 < M { r0 + 2 } else { last };
        let r3 = if r0 + 3 < M { r0 + 3 } else { last };
        let x0 = r0 * xstride;
        let x1 = r1 * xstride;
        let x2 = r2 * xstride;
        let x3 = r3 * xstride;
        let mut a0 = T::zeros::<D>(&[LANES]);
        let mut a1 = T::zeros::<D>(&[LANES]);
        let mut a2 = T::zeros::<D>(&[LANES]);
        let mut a3 = T::zeros::<D>(&[LANES]);
        for b in 0..blocks {
                    let wb = T::cast::<u8, i8>(
                        T::load(
                            w_ptr.add_offsets(bytes + (wbase + b * block_bytes)),
                            None,
                            None,
                            &[],
                            None,
                            None,
                            None,
                            false,
                        ) ^ 0x80u8,
                        None,
                        true,
                    );
                    // [g][lane][i] holds element 4g + i: as [g][i][lane], the dot's
                    // [16, LANES] operand. The transpose folds away in the lowering.
                    let w = T::reshape(
                        T::trans(T::reshape(wb, &[4, LANES, 4], false), &[0, 2, 1]),
                        &[16, LANES],
                        false,
                    );

                    let d0 = T::dot::<i8, i32>(
                        T::reshape(
                            T::cast::<i32, i8>(
                                T::cast::<f32, i32>(
                                    T::load(
                                        xq_ptr.add_offsets(k16 + (x0 + b * 16)),
                                        None,
                                        None,
                                        &[],
                                        None,
                                        None,
                                        None,
                                        false,
                                    ),
                                    None,
                                    false,
                                ),
                                None,
                                false,
                            ),
                            &[1, 16],
                            false,
                        ),
                        w,
                        Some(T::zeros::<i32>(&[1, LANES])),
                        InputPrecision::IEEE,
                        None,
                    );
                    let s0 = T::load(
                        xq_ptr.add_offsets(splat + (x0 + K + b)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    a0 = a0
                        + T::cast::<i32, D>(T::reshape(d0, &[LANES], false), None, false)
                            * T::cast::<f32, D>(s0, None, false);

                    let d1 = T::dot::<i8, i32>(
                        T::reshape(
                            T::cast::<i32, i8>(
                                T::cast::<f32, i32>(
                                    T::load(
                                        xq_ptr.add_offsets(k16 + (x1 + b * 16)),
                                        None,
                                        None,
                                        &[],
                                        None,
                                        None,
                                        None,
                                        false,
                                    ),
                                    None,
                                    false,
                                ),
                                None,
                                false,
                            ),
                            &[1, 16],
                            false,
                        ),
                        w,
                        Some(T::zeros::<i32>(&[1, LANES])),
                        InputPrecision::IEEE,
                        None,
                    );
                    let s1 = T::load(
                        xq_ptr.add_offsets(splat + (x1 + K + b)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    a1 = a1
                        + T::cast::<i32, D>(T::reshape(d1, &[LANES], false), None, false)
                            * T::cast::<f32, D>(s1, None, false);

                    let d2 = T::dot::<i8, i32>(
                        T::reshape(
                            T::cast::<i32, i8>(
                                T::cast::<f32, i32>(
                                    T::load(
                                        xq_ptr.add_offsets(k16 + (x2 + b * 16)),
                                        None,
                                        None,
                                        &[],
                                        None,
                                        None,
                                        None,
                                        false,
                                    ),
                                    None,
                                    false,
                                ),
                                None,
                                false,
                            ),
                            &[1, 16],
                            false,
                        ),
                        w,
                        Some(T::zeros::<i32>(&[1, LANES])),
                        InputPrecision::IEEE,
                        None,
                    );
                    let s2 = T::load(
                        xq_ptr.add_offsets(splat + (x2 + K + b)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    a2 = a2
                        + T::cast::<i32, D>(T::reshape(d2, &[LANES], false), None, false)
                            * T::cast::<f32, D>(s2, None, false);

                    let d3 = T::dot::<i8, i32>(
                        T::reshape(
                            T::cast::<i32, i8>(
                                T::cast::<f32, i32>(
                                    T::load(
                                        xq_ptr.add_offsets(k16 + (x3 + b * 16)),
                                        None,
                                        None,
                                        &[],
                                        None,
                                        None,
                                        None,
                                        false,
                                    ),
                                    None,
                                    false,
                                ),
                                None,
                                false,
                            ),
                            &[1, 16],
                            false,
                        ),
                        w,
                        Some(T::zeros::<i32>(&[1, LANES])),
                        InputPrecision::IEEE,
                        None,
                    );
                    let s3 = T::load(
                        xq_ptr.add_offsets(splat + (x3 + K + b)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    a3 = a3
                        + T::cast::<i32, D>(T::reshape(d3, &[LANES], false), None, false)
                            * T::cast::<f32, D>(s3, None, false);
        }
                T::store(
                    y_ptr.add_offsets(lanes + (r0 * N + col)),
                    a0 * scale,
                    None,
                    &[],
                    None,
                    None,
                );

                T::store(
                    y_ptr.add_offsets(lanes + (r1 * N + col)),
                    a1 * scale,
                    None,
                    &[],
                    None,
                    None,
                );

                T::store(
                    y_ptr.add_offsets(lanes + (r2 * N + col)),
                    a2 * scale,
                    None,
                    &[],
                    None,
                    None,
                );

                T::store(
                    y_ptr.add_offsets(lanes + (r3 * N + col)),
                    a3 * scale,
                    None,
                    &[],
                    None,
                    None,
                );
    }
}

/// [`LinearLanesI8Op`] on [`QuantRowsQ8Op`](crate::models::inkling2::kernels::expert_gemv_nvfp4::QuantRowsQ8Op)'s
/// int8 activations, for [`linear_lanes_i8_vnni_forward`]. Same weight slot.
pub struct LinearLanesI8VnniOp<D: FloatBytes + Send + Sync + 'static> {
    /// Input features `K` (a multiple of 16).
    pub k: usize,
    /// Output features `N` (a multiple of [`I8_LANES`]).
    pub n: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> LinearLanesI8VnniOp<D> {
    /// Creates the op.
    pub fn new(k: usize, n: usize) -> Self {
        assert!(n.is_multiple_of(I8_LANES), "int8 vnni: {n} outputs");
        assert!(k.is_multiple_of(16), "int8 vnni: {k} in features");
        Self {
            k,
            n,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for LinearLanesI8VnniOp<D> {
    fn name(&self) -> &str {
        "linear_lanes_i8"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.n)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        Some((
            "linear_lanes_i8_vnni_forward".to_string(),
            LinearLanesI8VnniForward::<D>::new(I8_LANES as i32).source,
            "entry_point".to_string(),
            Arc::new(LinearLanesI8VnniRuntimeOp::<D> {
                k: self.k,
                n: self.n,
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`LinearLanesI8VnniOp`].
pub struct LinearLanesI8VnniRuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    k: usize,
    n: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for LinearLanesI8VnniRuntimeOp<D> {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.n, self.k / 4 + 1]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight_i8"]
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
        assert_eq!(inputs[0].1[1], self.k + self.k / 16, "int8 vnni: input width");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(output);
        visitor.visit_i32(output_shape[0] as i32);
        visitor.visit_i32(self.n as i32);
        visitor.visit_i32(self.k as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [
            (self.n / I8_LANES) as u32,
            output_shape[0].div_ceil(ROW_TILE) as u32,
            1,
        ]
    }
}

/// Quantises a row-major `[n, k]` matrix to the buffer [`linear_lanes_i8_forward`]
/// reads: symmetric int8 per output row (`scale = max |w| / 127`), stored as
/// `q + 128` in the `[n / I8_LANES][k][I8_LANES]` byte order, four bytes to a word, then
/// the `n` scales.
pub fn quantize_lanes_i8(values: &[f32], n: usize, k: usize) -> Result<Vec<f32>, String> {
    if n % I8_LANES != 0 || k % 4 != 0 || values.len() != n * k {
        return Err(format!(
            "int8 lanes: {} values are not {n} rows (a multiple of {I8_LANES}) of {k} (a multiple of 4)",
            values.len()
        ));
    }
    let mut bytes = vec![0u8; n * k];
    let mut scales = Vec::with_capacity(n);
    for (r, row) in values.chunks_exact(k).enumerate() {
        let max = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
        let (block, lane) = (r / I8_LANES, r % I8_LANES);
        for (c, &v) in row.iter().enumerate() {
            let q = (v / scale).round().clamp(-127.0, 127.0) as i32;
            bytes[(block * k + c) * I8_LANES + lane] = (q + 128) as u8;
        }
        scales.push(scale);
    }
    let mut out: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
        .collect();
    out.extend(scales);
    Ok(out)
}

/// A bias-free linear on int8 weights with output features as lanes, for
/// [`linear_lanes_i8_forward`]. Weight slot `weight_i8`: [`quantize_lanes_i8`]'s
/// buffer, declared `[N, K / 4 + 1]` words.
pub struct LinearLanesI8Op<D: FloatBytes + Send + Sync + 'static> {
    /// Input features `K` (a multiple of 4).
    pub k: usize,
    /// Output features `N` (a multiple of [`I8_LANES`]).
    pub n: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> LinearLanesI8Op<D> {
    /// Creates the op.
    pub fn new(k: usize, n: usize) -> Self {
        assert!(
            n.is_multiple_of(I8_LANES),
            "int8 lanes: {n} outputs are not a multiple of {I8_LANES}"
        );
        assert!(
            k.is_multiple_of(4),
            "int8 lanes: in features must be a multiple of 4"
        );
        Self {
            k,
            n,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for LinearLanesI8Op<D> {
    fn name(&self) -> &str {
        "linear_lanes_i8"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.n)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let tiled = cuda_tiled_linears().then(|| i8_tile_rows(self.k));
        let (name, source) = if let Some(kb) = tiled {
            (
                "linear_lanes_i8_tiled_forward",
                LinearLanesI8TiledForward::<D>::new(I8_LANES as i32, kb as i32).source,
            )
        } else if signed_i8_linears() {
            (
                "linear_lanes_i8_signed_forward",
                LinearLanesI8SignedForward::<D>::new(I8_LANES as i32).source,
            )
        } else {
            (
                "linear_lanes_i8_forward",
                LinearLanesI8Forward::<D>::new(I8_LANES as i32).source,
            )
        };
        Some((
            name.to_string(),
            source,
            "entry_point".to_string(),
            Arc::new(LinearLanesI8RuntimeOp::<D> {
                k: self.k,
                n: self.n,
                tiled: tiled.is_some(),
                gemm: tiled.is_some() && native_linear_gemm(self.n, self.k),
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`LinearLanesI8Op`].
pub struct LinearLanesI8RuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    k: usize,
    n: usize,
    /// Whether the kernel is [`linear_lanes_i8_tiled_forward`], a program per row.
    tiled: bool,
    /// Whether a prompt chunk runs teeny-cuda's tensor-core GEMM
    /// (`native/linear_gemm_i8.cu`) instead: see [`native_linear_gemm`].
    gemm: bool,
    _phantom: PhantomData<D>,
}

/// Rows a step may have and still split `K` as one row does: a speculative step's.
const SAME_SPLIT_ROWS: usize = 8;

/// Rows above which an int8 linear is a prompt chunk, for the GEMM, rather than a
/// decoded token or a speculative step's few.
const LINEAR_GEMM_MIN_ROWS: usize = 8;
/// The GEMM's tiles: outputs and rows a program, and elements of `K` a trip.
const LINEAR_GEMM_N: usize = 64;
const LINEAR_GEMM_M: usize = 64;
const LINEAR_GEMM_K: usize = 64;
/// Blocks the GEMM aims for, splitting `K` to get them: two per SM of a 5070 Ti.
const LINEAR_GEMM_BLOCKS: usize = 140;
/// Output tiles times splits the kernel's buffer of partial sums holds.
const LINEAR_GEMM_MAX_PARTS: usize = (1 << 20) / (LINEAR_GEMM_N * LINEAR_GEMM_M);

/// How many ways the GEMM splits `k` for `rows` rows of `n` outputs: enough blocks to
/// fill the GPU, dividing `k`'s trips evenly, within the partial-sum buffer.
fn linear_gemm_splits(rows: usize, n: usize, k: usize) -> usize {
    let tiles = (n / LINEAR_GEMM_N) * rows.div_ceil(LINEAR_GEMM_M);
    let trips = k / LINEAR_GEMM_K;
    let want = LINEAR_GEMM_BLOCKS.div_ceil(tiles).min(8);
    (1..=want)
        .rev()
        .find(|&d| trips.is_multiple_of(d) && tiles * d <= LINEAR_GEMM_MAX_PARTS)
        .unwrap_or(1)
}

/// Whether an int8 linear of `n` outputs over `k` runs teeny-cuda's GEMM for prompt
/// chunks: on CUDA, for whole tiles, with the kernel built. It reads a tile of weights
/// once for 64 rows, where the decode kernel reads every weight once a row, and
/// keeps f32 accuracy by splitting each activation into two bf16 halves.
/// `INKLING2_CUDA_NATIVE=0` keeps Triton's.
fn native_linear_gemm(n: usize, k: usize) -> bool {
    if !cfg!(feature = "cuda")
        || std::env::var("INKLING2_CUDA_NATIVE").is_ok_and(|v| v == "0")
        || !n.is_multiple_of(LINEAR_GEMM_N)
        || !k.is_multiple_of(LINEAR_GEMM_K)
    {
        return false;
    }
    #[cfg(feature = "cuda")]
    {
        teeny_cuda::native::kernel("linear_gemm_i8").is_ok()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

impl<D: FloatBytes + Send + Sync + 'static> LinearLanesI8RuntimeOp<D> {
    /// [`i8_k_splits`] for this projection.
    /// A step of up to [`SAME_SPLIT_ROWS`] rows splits each row's `K` as one row
    /// alone does, so each row's sum is the same as a single token's: a speculative
    /// step then checks its drafts against exactly what decoding one token at a time
    /// computes, and its greedy output matches that decoding's. Splitting by the row
    /// count changed the order of the sums and flipped near ties.
    fn splits(&self, rows: usize) -> usize {
        let as_rows = if rows <= SAME_SPLIT_ROWS { 1 } else { rows };
        i8_k_splits(as_rows, self.n, self.k / i8_tile_rows(self.k))
    }
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for LinearLanesI8RuntimeOp<D> {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.n, self.k / 4 + 1]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight_i8"]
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
        assert_eq!(inputs[0].1[1], self.k, "int8 lanes: input features");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(output);
        visitor.visit_i32(output_shape[0] as i32);
        visitor.visit_i32(self.n as i32);
        visitor.visit_i32(self.k as i32);
        if self.prefer_alternate(output_shape) {
            visitor.visit_i32(linear_gemm_splits(output_shape[0], self.n, self.k) as i32);
        } else if self.tiled {
            visitor.visit_i32(self.splits(output_shape[0]) as i32);
        }
    }

    /// On CUDA, teeny-cuda's hand-written kernel (`native/linear_lanes_i8.cu`): the tiled
    /// kernel's arguments and grid, eight threads to a k row of a lane block, sixteen
    /// rows at a time. `INKLING2_CUDA_NATIVE=0` keeps Triton's.
    #[cfg(feature = "cuda")]
    fn native_library(&self) -> Option<std::path::PathBuf> {
        if !self.tiled || std::env::var("INKLING2_CUDA_NATIVE").is_ok_and(|v| v == "0") {
            return None;
        }
        match teeny_cuda::native::kernel("linear_lanes_i8") {
            Ok(path) => Some(path),
            Err(e) => {
                eprintln!("linear_lanes_i8: {e:#}; using Triton's");
                None
            }
        }
    }

    /// The native kernel stores every output once, combining a split launch's partial
    /// sums itself rather than adding them into the output, so it needs no zeroing.
    #[cfg(feature = "cuda")]
    fn writes_whole_output(&self) -> bool {
        self.native_library().is_some()
    }

    /// A prompt chunk's rows: the GEMM, when it applies.
    fn prefer_alternate(&self, output_shape: &[usize]) -> bool {
        self.gemm && output_shape[0] > LINEAR_GEMM_MIN_ROWS
    }

    #[cfg(feature = "cuda")]
    fn alternate_native_library(&self) -> Option<std::path::PathBuf> {
        if !self.gemm {
            return None;
        }
        teeny_cuda::native::kernel("linear_gemm_i8").ok()
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        if self.prefer_alternate(output_shape) {
            let rows = output_shape[0];
            let splits = linear_gemm_splits(rows, self.n, self.k);
            return [(self.n / LINEAR_GEMM_N) as u32, rows.div_ceil(LINEAR_GEMM_M) as u32, splits as u32];
        }
        if self.tiled {
            let rows = output_shape[0];
            let splits = self.splits(rows);
            // The native kernel's partial-sum buffer holds 4096 programs' worth.
            debug_assert!(splits == 1 || (self.n / I8_LANES) * rows * splits <= 4096);
            return [(self.n / I8_LANES) as u32, rows as u32, splits as u32];
        }
        [(self.n / I8_LANES) as u32, output_shape[0].div_ceil(ROW_TILE) as u32, 1]
    }

    /// On an Intel GPU, teeny-xpu's SYCL int8 linear: the same parameters and grid, on
    /// weights the loader relays to [`vnni_lanes_i8`]'s layout.
    /// The SYCL kernel writes every output element, so the buffer needs no zeroing.
    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn writes_whole_output(&self) -> bool {
        self.native_library().is_some()
    }

    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn native_library(&self) -> Option<std::path::PathBuf> {
        if !xpu_sycl_linears() || !self.k.is_multiple_of(16) {
            return None;
        }
        match teeny_xpu::native::kernel("linear_lanes_i8") {
            Ok(dir) => Some(dir),
            Err(e) => panic!("linear_lanes_i8: the SYCL kernel is needed for the relaid weights: {e:#}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Grouped int8 linears
// ---------------------------------------------------------------------------

/// Whether [`LinearI8GroupOp`] can stand in for [`LinearLanesI8Op`]s of `ns`
/// outputs over `k`: on CUDA with teeny-cuda's grouped decode kernel and its prompt
/// GEMM, for whole GEMM tiles, unless `INKLING2_GROUP_LINEARS=0`.
pub fn group_i8_linears(k: usize, ns: &[usize]) -> bool {
    if !cuda_tiled_linears()
        || std::env::var("INKLING2_GROUP_LINEARS").is_ok_and(|v| v == "0")
        || !ns.iter().all(|&n| native_linear_gemm(n, k))
    {
        return false;
    }
    #[cfg(feature = "cuda")]
    {
        teeny_cuda::native::kernel("linear_lanes_i8_group").is_ok()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// The most projections a [`LinearI8GroupOp`] takes: the kernel's arguments.
pub const GROUP_MAX: usize = 5;

/// Two to five bias-free int8 linears over the same `K`, each of its own input, as one
/// op: decode launches them as one kernel (`native/linear_lanes_i8_group.cu`) rather
/// than one each, each paying a few microseconds of fixed cost. A prompt chunk still runs the
/// GEMM, once a projection.
///
/// The output is planar, not `[M, N0 + N1 + N2]` rows: projection `p`'s `[M, Np]`
/// starts at element `M * (N0 + .. + Np-1)`, so a [`ColumnsViewOp`] can hand each one
/// on as an ordinary contiguous tensor. Weight slots are `names`, each
/// [`quantize_lanes_i8`]'s buffer as [`LinearLanesI8Op`]'s `weight_i8` is; recorded in
/// the scope the linears would have shared, `"wq_du.weight_i8"` names the same
/// checkpoint slot `wq_du`'s own linear did.
pub struct LinearI8GroupOp<D: FloatBytes + Send + Sync + 'static> {
    /// Input features `K`.
    pub k: usize,
    /// Output features of each projection.
    pub ns: Vec<usize>,
    /// The weight slots, in projection order.
    pub names: &'static [&'static str],
    /// Which activation input each projection reads: the executor merges repeated
    /// inputs into one, so two projections of one tensor name the same index.
    pub reads: Vec<usize>,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> LinearI8GroupOp<D> {
    /// Creates the op.
    pub fn new(
        k: usize,
        ns: Vec<usize>,
        names: &'static [&'static str],
        reads: Vec<usize>,
    ) -> Self {
        assert_eq!(reads.len(), ns.len(), "int8 group: an input a projection");
        assert_eq!(
            names.len(),
            ns.len(),
            "int8 group: a weight slot a projection"
        );
        assert!(
            (2..=GROUP_MAX).contains(&ns.len()),
            "int8 group: {} projections",
            ns.len()
        );
        assert!(
            ns.iter().all(|n| n.is_multiple_of(I8_LANES)),
            "int8 group: {ns:?} outputs"
        );
        Self {
            k,
            ns,
            names,
            reads,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for LinearI8GroupOp<D> {
    fn name(&self) -> &str {
        "linear_i8_group"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.ns.iter().sum())]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        // The native kernels replace it; the source only has to be one.
        let kb = i8_tile_rows(self.k);
        Some((
            "linear_lanes_i8_tiled_forward".to_string(),
            LinearLanesI8TiledForward::<D>::new(I8_LANES as i32, kb as i32).source,
            "entry_point".to_string(),
            Arc::new(LinearI8GroupRuntimeOp {
                k: self.k,
                ns: self.ns.clone(),
                names: self.names,
                reads: self.reads.clone(),
            }),
        ))
    }
}

/// Runtime dispatch for [`LinearI8GroupOp`].
pub struct LinearI8GroupRuntimeOp {
    k: usize,
    ns: Vec<usize>,
    names: &'static [&'static str],
    reads: Vec<usize>,
}

impl LinearI8GroupRuntimeOp {
    /// Projection `p`'s split of `K` for `rows` rows: [`LinearLanesI8RuntimeOp::splits`]'s.
    fn splits(&self, p: usize, rows: usize) -> usize {
        let as_rows = if rows <= SAME_SPLIT_ROWS { 1 } else { rows };
        i8_k_splits(as_rows, self.ns[p], self.k / i8_tile_rows(self.k))
    }

    /// Where projection `p`'s output starts, in elements, for `rows` rows.
    fn start(&self, p: usize, rows: usize) -> usize {
        rows * self.ns[..p].iter().sum::<usize>()
    }
}

impl RuntimeOp for LinearI8GroupRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        self.reads.iter().max().map_or(0, |m| m + 1)
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        self.ns.iter().map(|&n| vec![n, self.k / 4 + 1]).collect()
    }

    fn param_names(&self) -> &'static [&'static str] {
        self.names
    }

    fn n_launches(&self) -> usize {
        self.ns.len()
    }

    fn pack_args(
        &self,
        inputs: &[(RawPtr, &[usize])],
        params: &[RawPtr],
        output: RawPtr,
        output_shape: &[usize],
        output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        self.pack_args_for_launch(
            0,
            inputs,
            params,
            output,
            output_shape,
            output_row_stride,
            visitor,
        );
    }

    fn pack_args_for_launch(
        &self,
        launch_idx: usize,
        inputs: &[(RawPtr, &[usize])],
        params: &[RawPtr],
        output: RawPtr,
        output_shape: &[usize],
        _output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        for (_, shape) in inputs {
            assert_eq!(shape[1], self.k, "int8 group: input features");
        }
        let rows = output_shape[0];
        if self.prefer_alternate(output_shape) {
            // The GEMM, one projection a launch: linear_lanes_i8's arguments.
            let p = launch_idx;
            visitor.visit_ptr(inputs[self.reads[p]].0);
            visitor.visit_ptr(params[p]);
            visitor.visit_ptr(params[p]);
            // Safety: the output holds every projection's rows (`infer_output_shape`).
            visitor.visit_ptr(unsafe { (output as *mut f32).add(self.start(p, rows)) } as RawPtr);
            visitor.visit_i32(rows as i32);
            visitor.visit_i32(self.ns[p] as i32);
            visitor.visit_i32(self.k as i32);
            visitor.visit_i32(linear_gemm_splits(rows, self.ns[p], self.k) as i32);
            return;
        }
        // One launch does them all; the others have empty grids and are skipped. The
        // kernel takes GROUP_MAX of each argument, an absent projection having N = 0.
        let slot = |p: usize| p < self.ns.len();
        for p in 0..GROUP_MAX {
            visitor.visit_ptr(inputs[if slot(p) { self.reads[p] } else { 0 }].0);
        }
        for p in 0..GROUP_MAX {
            visitor.visit_ptr(if slot(p) { params[p] } else { params[0] });
        }
        visitor.visit_ptr(output);
        visitor.visit_i32(rows as i32);
        visitor.visit_i32(self.k as i32);
        for p in 0..GROUP_MAX {
            visitor.visit_i32(if slot(p) { self.ns[p] as i32 } else { 0 });
        }
        for p in 0..GROUP_MAX {
            visitor.visit_i32(if slot(p) {
                self.splits(p, rows) as i32
            } else {
                1
            });
        }
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        self.grid_for_launch(0, &[], output_shape)
    }

    fn grid_for_launch(
        &self,
        launch_idx: usize,
        _input_shapes: &[&[usize]],
        output_shape: &[usize],
    ) -> [u32; 3] {
        let rows = output_shape[0];
        if self.prefer_alternate(output_shape) {
            let n = self.ns[launch_idx];
            let splits = linear_gemm_splits(rows, n, self.k);
            return [
                (n / LINEAR_GEMM_N) as u32,
                rows.div_ceil(LINEAR_GEMM_M) as u32,
                splits as u32,
            ];
        }
        if launch_idx > 0 {
            return [0, 0, 0];
        }
        let blocks: usize = self.ns.iter().map(|n| n / I8_LANES).sum();
        let splits = (0..self.ns.len())
            .map(|p| self.splits(p, rows))
            .max()
            .unwrap_or(1);
        debug_assert!(blocks * rows <= 4096 && splits <= 8);
        [blocks as u32, rows as u32, splits as u32]
    }

    #[cfg(feature = "cuda")]
    fn native_library(&self) -> Option<std::path::PathBuf> {
        teeny_cuda::native::kernel("linear_lanes_i8_group").ok()
    }

    fn writes_whole_output(&self) -> bool {
        true
    }

    fn prefer_alternate(&self, output_shape: &[usize]) -> bool {
        output_shape[0] > LINEAR_GEMM_MIN_ROWS
    }

    #[cfg(feature = "cuda")]
    fn alternate_native_library(&self) -> Option<std::path::PathBuf> {
        teeny_cuda::native::kernel("linear_gemm_i8").ok()
    }
}

/// Columns `offset .. offset + width` of a [`LinearI8GroupOp`]'s planar output, as a
/// `[M, width]` tensor: a view, so the executor launches nothing and copies nothing
/// ([`RuntimeOp::view_offset`]).
pub struct ColumnsViewOp<D: FloatBytes + Send + Sync + 'static> {
    /// Where the columns start: the widths of the projections before them.
    pub offset: usize,
    /// How many there are.
    pub width: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> ColumnsViewOp<D> {
    /// Creates the op.
    pub fn new(offset: usize, width: usize) -> Self {
        Self {
            offset,
            width,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for ColumnsViewOp<D> {
    fn name(&self) -> &str {
        "columns_view"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.width)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        Some((
            "linear_lanes_i8_tiled_forward".to_string(),
            LinearLanesI8TiledForward::<D>::new(I8_LANES as i32, 64).source,
            "entry_point".to_string(),
            Arc::new(ColumnsViewRuntimeOp {
                offset: self.offset,
            }),
        ))
    }
}

/// Runtime side of [`ColumnsViewOp`]: never launched.
pub struct ColumnsViewRuntimeOp {
    offset: usize,
}

impl RuntimeOp for ColumnsViewRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
    }

    fn view_offset(&self, input_shapes: &[&[usize]]) -> Option<usize> {
        Some(input_shapes[0][0] * self.offset)
    }

    fn pack_args(
        &self,
        _inputs: &[(RawPtr, &[usize])],
        _params: &[RawPtr],
        _output: RawPtr,
        _output_shape: &[usize],
        _output_row_stride: i32,
        _visitor: &mut dyn ArgVisitor,
    ) {
        unreachable!("columns view: a view is never launched");
    }

    fn grid(&self, _output_shape: &[usize]) -> [u32; 3] {
        [0, 0, 0]
    }

    /// A loaded library stands in for a program the view never launches, so nothing
    /// is compiled for it.
    #[cfg(feature = "cuda")]
    fn native_library(&self) -> Option<std::path::PathBuf> {
        teeny_cuda::native::kernel("linear_lanes_i8_group").ok()
    }

    fn writes_whole_output(&self) -> bool {
        true
    }
}
