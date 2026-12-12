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

//! A linear on int8 weights and int8 activations (W8A8).
//!
//! ```text
//! y[m, n] = sum(k) q[m, k] * w[n, k] * qs[m] * ws[n] + b[n]
//! ```
//!
//! The activations come from a [`QuantTokenI8Op`](super::quant_token::QuantTokenI8Op) node.
//! Both operands are stored as the 8x16 tiles that SpacemiT's IME2 multiplies with one
//! instruction (`smt.vmadot` on 1024-bit vectors), so a K3's A100 cores load a tile with one
//! load and no rearranging. The X100 cores (IME1) multiply 4x8 tiles, which they pick out of
//! the same bytes with a table lookup, so both core groups read one copy of the weights.
//! The reverse, an A100 reading 4x8 tiles, took 2.3 times as long.

use core::marker::PhantomData;
use std::any::Any;
use std::sync::Arc;

use teeny_core::device::program::ArgVisitor;
use teeny_core::dtype::{AddOffsets, Comparison, Float, FloatBytes, Tensor};
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};
use teeny_macros::kernel;
use teeny_triton::triton::*;

use super::quant_token::quant_token_words;

/// Rows (tokens, or output features) in a tile of int8 values.
pub const TILE_ROWS: usize = 8;
/// Consecutive input features in each row of a tile.
pub const TILE_COLS: usize = 16;

/// Multiplies tiles of int8 activations and weights, and scales the sums to `D`.
///
/// `q_ptr` is the quantised activations in [`QuantTokenI8Op`](super::quant_token::QuantTokenI8Op)'s
/// layout and `w_ptr` the weights in [`pack_w8a8_weights`]'; `qs_ptr` and `ws_ptr` are the same
/// buffers read as `D`, for the scales after the int8 values. With `BIAS` 1, `N` biases
/// follow the weights' scales.
///
/// Grid: `(N / 8, ceil(M / 8))`.
// `kernel_feature` is set by the kernel compiler's driver, from the target.
#[allow(clippy::multiple_bound_locations, unexpected_cfgs)]
#[kernel]
pub fn linear_w8a8_forward<T: Triton, D: Float, const BIAS: i32>(
    q_ptr: InPtr<T::Pointer<i8>>,
    qs_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<i8>>,
    ws_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    M: i32,
    N: i32,
    K: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Div<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<i8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<i8>>>,
{
    let m0 = T::program_id(Axis::Y) * 8;
    let n0 = T::program_id(Axis::X) * 8;
    // The last tile of activations has only the rows there are.
    let left = M - m0;
    let rows = if left < 8 { left } else { 8 };
    let qbase = m0 * K;
    let wbase = n0 * K;

    // One 8x16 tile at a time: an A100's matrix tile, and how a GPU multiplies them.
    #[cfg(any(
        kernel_feature = "xsmtvdotii",
        not(any(target_arch = "riscv64", target_arch = "x86_64"))
    ))]
    {
        let tile = T::arange(0, 128);
        let zeros = T::zeros::<i8>(&[128]);
        let in_rows = tile.lt(rows * 16);
        // Carried as one vector: as a matrix, each step would take it apart into rows.
        let mut sums = T::zeros::<i32>(&[64]);
        for i in 0..K / 16 {
            let q = T::load(
                q_ptr.add_offsets(tile + (qbase + i * (rows * 16))),
                Some(in_rows),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            );
            let w = T::load(
                w_ptr.add_offsets(tile + (wbase + i * 128)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            );
            let q = T::reshape(q, &[8, 16], false);
            let w = T::permute(T::reshape(w, &[8, 16], false), &[1, 0]);
            let acc = T::reshape(sums, &[8, 8], false);
            let acc = T::dot::<i8, i32>(q, w, Some(acc), InputPrecision::IEEE, None);
            sums = T::reshape(acc, &[64], false);
        }
        let ms = T::arange(0, 8) + m0;
        let ns = T::arange(0, 8) + n0;
        let zero = T::zeros::<D>(&[8]);
        let qs = T::load(
            qs_ptr.add_offsets(ms + M * (K / 4)),
            Some(ms.lt(M)),
            Some(zero),
            &[],
            None,
            None,
            None,
            false,
        );
        let ws = T::load(
            ws_ptr.add_offsets(ns + N * (K / 4)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        );
        let mut y = T::cast::<i32, D>(T::reshape(sums, &[8, 8], false), None, false)
            * T::broadcast_to(T::expand_dims(ws, 0), &[8, 8])
            * T::broadcast_to(T::expand_dims(qs, 1), &[8, 8]);
        if BIAS == 1 {
            let b = T::load(
                ws_ptr.add_offsets(ns + (N * (K / 4) + N)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            );
            y = y + T::broadcast_to(T::expand_dims(b, 0), &[8, 8]);
        }
        let y_desc =
            T::make_tensor_descriptor(y_ptr, &[M, N], &[N, 1], &[8, 8], Some(PaddingOption::Zero));
        T::store_tensor_descriptor(y_desc, &[m0, n0], y);
    }

    // Four rows by four columns at a time, in steps of 4x8: an X100's matrix tile.
    #[cfg(kernel_feature = "xsmtvdot")]
    {
        let quarter = T::arange(0, 64);
        let zeros = T::zeros::<i8>(&[64]);
        let zero = T::zeros::<D>(&[4]);
        let half = T::arange(0, 32);
        // The first and the last 8 of each row's 16 values.
        let lo = half + (half / 8) * 8;
        let hi = lo + 8;
        for r in 0..(rows + 3) / 4 {
            let in_rows = quarter.lt((rows - r * 4) * 16);
            let ms = T::arange(0, 4) + (m0 + r * 4);
            let qs = T::load(
                qs_ptr.add_offsets(ms + M * (K / 4)),
                Some(ms.lt(M)),
                Some(zero),
                &[],
                None,
                None,
                None,
                false,
            );
            for c in 0..2 {
                let mut sums = T::zeros::<i32>(&[16]);
                for i in 0..K / 16 {
                    let q = T::load(
                        q_ptr.add_offsets(quarter + (qbase + i * (rows * 16) + r * 64)),
                        Some(in_rows),
                        Some(zeros),
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let w = T::load(
                        w_ptr.add_offsets(quarter + (wbase + i * 128 + c * 64)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let acc = T::reshape(sums, &[4, 4], false);
                    let q0 = T::reshape(T::gather(q, lo, 0), &[4, 8], false);
                    let w0 = T::reshape(T::gather(w, lo, 0), &[4, 8], false);
                    let w0 = T::permute(w0, &[1, 0]);
                    let acc = T::dot::<i8, i32>(q0, w0, Some(acc), InputPrecision::IEEE, None);
                    let q1 = T::reshape(T::gather(q, hi, 0), &[4, 8], false);
                    let w1 = T::reshape(T::gather(w, hi, 0), &[4, 8], false);
                    let w1 = T::permute(w1, &[1, 0]);
                    let acc = T::dot::<i8, i32>(q1, w1, Some(acc), InputPrecision::IEEE, None);
                    sums = T::reshape(acc, &[16], false);
                }
                let ns = T::arange(0, 4) + (n0 + c * 4);
                let ws = T::load(
                    ws_ptr.add_offsets(ns + N * (K / 4)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
                let mut y = T::cast::<i32, D>(T::reshape(sums, &[4, 4], false), None, false)
                    * T::broadcast_to(T::expand_dims(ws, 0), &[4, 4])
                    * T::broadcast_to(T::expand_dims(qs, 1), &[4, 4]);
                if BIAS == 1 {
                    let b = T::load(
                        ws_ptr.add_offsets(ns + (N * (K / 4) + N)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    y = y + T::broadcast_to(T::expand_dims(b, 0), &[4, 4]);
                }
                let y_desc = T::make_tensor_descriptor(
                    y_ptr,
                    &[M, N],
                    &[N, 1],
                    &[4, 4],
                    Some(PaddingOption::Zero),
                );
                T::store_tensor_descriptor(y_desc, &[m0 + r * 4, n0 + c * 4], y);
            }
        }
    }

    // CPUs without a matrix extension: one row of activations at a time, against four of
    // weights, the products widened into a sum for each of the 64 weights.
    #[cfg(all(
        any(target_arch = "riscv64", target_arch = "x86_64"),
        not(any(kernel_feature = "xsmtvdot", kernel_feature = "xsmtvdotii"))
    ))]
    {
        let cols = T::arange(0, 16);
        let quarter = T::arange(0, 64);
        // The 16 activations, once for each of the four rows.
        let repeat = quarter + (quarter / 16) * (-16);
        for r in 0..rows {
            let qs = T::load(
                qs_ptr.add_offsets(T::zeros::<i32>(&[4]) + (M * (K / 4) + m0 + r)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            );
            for c in 0..2 {
                let mut sums = T::zeros::<i32>(&[64]);
                for i in 0..K / 16 {
                    let q = T::load(
                        q_ptr.add_offsets(cols + (qbase + (i * rows + r) * 16)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let w = T::load(
                        w_ptr.add_offsets(quarter + (wbase + i * 128 + c * 64)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let q = T::cast::<i8, i16>(T::gather(q, repeat, 0), None, false);
                    let p = q * T::cast::<i8, i16>(w, None, false);
                    sums = sums + T::cast::<i16, i32>(p, None, false);
                }
                let ns = T::arange(0, 4) + (n0 + c * 4);
                let ws = T::load(
                    ws_ptr.add_offsets(ns + N * (K / 4)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
                let sums = T::sum(T::reshape(sums, &[4, 16], false), Some(1), false);
                let mut y = T::cast::<i32, D>(sums, None, false) * ws * qs;
                if BIAS == 1 {
                    y = y + T::load(
                        ws_ptr.add_offsets(ns + (N * (K / 4) + N)),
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
                    y_ptr.add_offsets(ns + (m0 + r) * N),
                    y,
                    None,
                    &[],
                    None,
                    None,
                );
            }
        }
    }
}

/// Whether a [`LinearW8a8Op`] adds a bias to each output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bias {
    /// `y = x w`.
    Without,
    /// `y = x w + b`, the biases after the weights' scales.
    With,
}

impl Bias {
    fn words(self) -> usize {
        match self {
            Self::Without => 0,
            Self::With => 1,
        }
    }
}

/// Packs `[n, k]` row-major int8 weights, a scale an output and, optionally, a bias an
/// output into [`LinearW8a8Op`]'s parameter: the weights as 8x16 tiles, all of eight outputs'
/// before the next eight's, then the `n` scales, then the `n` biases.
///
/// # Panics
///
/// Panics if `n` is not a multiple of 8 or `k` of 16, or a slice's length doesn't match.
pub fn pack_w8a8_weights(
    weights: &[i8],
    scales: &[f32],
    bias: Option<&[f32]>,
    n: usize,
    k: usize,
) -> Vec<u8> {
    check_tiles(k, n);
    assert_eq!(weights.len(), n * k, "W8A8 weights: [{n}, {k}] values");
    assert_eq!(scales.len(), n, "W8A8 weights: a scale for each output");
    let mut out = Vec::with_capacity(n * k + 4 * n * (1 + usize::from(bias.is_some())));
    for block in weights.chunks_exact(TILE_ROWS * k) {
        for col in (0..k).step_by(TILE_COLS) {
            for row in block.chunks_exact(k) {
                out.extend(row[col..col + TILE_COLS].iter().map(|&w| w as u8));
            }
        }
    }
    out.extend(scales.iter().flat_map(|s| s.to_le_bytes()));
    if let Some(bias) = bias {
        assert_eq!(bias.len(), n, "W8A8 weights: a bias for each output");
        out.extend(bias.iter().flat_map(|b| b.to_le_bytes()));
    }
    out
}

fn check_tiles(k: usize, n: usize) {
    assert!(
        n > 0 && n.is_multiple_of(TILE_ROWS),
        "a W8A8 linear needs a multiple of {TILE_ROWS} outputs, not {n}"
    );
    assert!(
        k > 0 && k.is_multiple_of(TILE_COLS),
        "a W8A8 linear needs a multiple of {TILE_COLS} inputs, not {k}"
    );
}

/// A linear on int8 weights, over activations a
/// [`QuantTokenI8Op`](super::quant_token::QuantTokenI8Op) quantised: `[M, k / 4 + 1]` words to
/// `[M, n]`. Its one parameter, `weight_w8a8`, is [`pack_w8a8_weights`]' bytes.
pub struct LinearW8a8Op<D: FloatBytes + Send + Sync + 'static> {
    /// Input features, a multiple of 16.
    pub k: usize,
    /// Output features, a multiple of 8.
    pub n: usize,
    /// Whether the parameter ends with biases.
    pub bias: Bias,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> LinearW8a8Op<D> {
    /// A linear from `k` input features to `n`.
    ///
    /// # Panics
    ///
    /// Panics if `k` is not a multiple of 16 or `n` of 8: neither is padded.
    pub fn new(k: usize, n: usize, bias: Bias) -> Self {
        check_tiles(k, n);
        Self {
            k,
            n,
            bias,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for LinearW8a8Op<D> {
    fn name(&self) -> &str {
        "linear_w8a8"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.n)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = LinearW8a8Forward::<D>::new(self.bias.words() as i32);
        Some((
            "linear_w8a8_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(LinearW8a8RuntimeOp {
                k: self.k,
                n: self.n,
                bias: self.bias,
            }),
        ))
    }
}

/// Runtime dispatch for [`LinearW8a8Op`].
struct LinearW8a8RuntimeOp {
    k: usize,
    n: usize,
    bias: Bias,
}

impl RuntimeOp for LinearW8a8RuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.n, self.k / 4 + 1 + self.bias.words()]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight_w8a8"]
    }

    // Both operands are read as bytes, four to a word.
    fn check_shapes(
        &self,
        input_shapes: &[&[usize]],
        param_shapes: &[Vec<usize>],
        output_shape: &[usize],
    ) -> Result<(), teeny_core::model::index_range::IndexRangeError> {
        use teeny_core::model::index_range::{check_launch, check_tensor};
        check_launch(input_shapes, param_shapes, output_shape, 1)?;
        check_tensor("the int8 weights", &[self.n, self.k], 1)?;
        check_tensor("the int8 activations", &[output_shape[0], self.k], 1)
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
        assert_eq!(
            inputs[0].1[1],
            quant_token_words(self.k),
            "linear_w8a8: the words in a quantised token of {} features",
            self.k
        );
        visitor.visit_ptr(inputs[0].0);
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
            (self.n / TILE_ROWS) as u32,
            output_shape[0].div_ceil(TILE_ROWS) as u32,
            1,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::pack_w8a8_weights;

    #[test]
    fn test_weights_are_packed_in_8x16_tiles_then_scales_then_bias() {
        let (n, k) = (16, 32);
        let weights: Vec<i8> = (0..n * k).map(|i| (i % 251) as u8 as i8).collect();
        let scales: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let bias = vec![0.5; n];
        let packed = pack_w8a8_weights(&weights, &scales, Some(&bias), n, k);
        assert_eq!(packed.len(), n * k + 8 * n);
        for row in 0..n {
            for col in 0..k {
                let at = (row / 8 * k * 8) + (col / 16 * 128) + (row % 8 * 16) + col % 16;
                assert_eq!(packed[at] as i8, weights[row * k + col], "[{row}, {col}]");
            }
        }
        assert_eq!(packed[n * k + 4 * 3..][..4], 3.0f32.to_le_bytes());
        assert_eq!(packed[n * k + 4 * n..][..4], 0.5f32.to_le_bytes());
    }

    #[test]
    #[should_panic(expected = "a multiple of 16 inputs, not 24")]
    fn test_inputs_that_do_not_fill_tiles_are_refused() {
        pack_w8a8_weights(&[0; 8 * 24], &[1.0; 8], None, 8, 24);
    }
}
