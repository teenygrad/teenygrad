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

//! Piper's 1-D convolutions, time-major (`[T, C]`, one row per frame or sample).
//!
//! [`conv1d_forward`] is a stride-1 convolution padded to keep the length, with any width
//! and dilation, as VITS uses everywhere (HiFi-GAN's resblocks, WaveNet, the encoders):
//!
//! ```text
//! pad          = DIL * (K - 1) / 2
//! y[t, co]     = bias[co] + sum(ci, k) w[k, ci, co] * pre(x[t + k * DIL - pad, ci])
//!              (+ r[t, co])                      residual, if asked
//! y            = tanh(y)                         if asked
//! pre(v)       = v, or leaky_relu(v, SLOPE)
//! ```
//!
//! [`conv_transpose1d_forward`] is HiFi-GAN's upsampling: stride `S`, width `K`, padding `P`,
//! `T_out = T_in * S` (Piper's `K = 2 * S`, `P = S / 2`), also with an optional leaky ReLU
//! on its input:
//!
//! ```text
//! y[t, co] = bias[co] + sum(ci, k : (t + P - k) % S == 0) w[k, ci, co] * pre(x[(t + P - k) / S, ci])
//! ```
//!
//! Weights are stored `[K, C_in, C_out]` so a program's block of output channels reads one
//! contiguous row per tap and input channel; the loader transposes PyTorch's layouts
//! (`[C_out, C_in, K]` for a conv, `[C_in, C_out, K]` for a transposed conv) into it.
//!
//! Grid: one program per frame and block of `BLOCK` output channels, flattened to one axis
//! (`pid = t * blocks + block`), since a few seconds of audio is well past 65,535 rows.
//! Lengths and channel counts are arguments, so one compiled kernel serves every sentence.

#![allow(non_snake_case)]

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// `POST` bit: add `bias`.
pub const POST_BIAS: i32 = 1;
/// `POST` bit: add the residual input `r`.
pub const POST_RESIDUAL: i32 = 2;
/// `POST` bit: finish with `tanh`.
pub const POST_TANH: i32 = 4;

/// The same-length dilated convolution above.
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn conv1d_forward<
    T: Triton,
    D: Float,
    const BLOCK: i32,
    const K: i32,
    const DIL: i32,
    const PRE: i32,
    const POST: i32,
>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    b_ptr: InPtr<T::Pointer<D>>,
    r_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    LEN: i32,
    C_IN: i32,
    C_OUT: i32,
    SLOPE: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let blocks = T::cdiv(C_OUT, BLOCK);
    let t = pid / blocks;
    let co = T::arange(0, BLOCK) + (pid % blocks) * BLOCK;
    let m = co.lt(C_OUT);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let one = T::arange(0, 1);
    let pad = DIL * (K - 1) / 2;

    let mut acc = T::zeros::<D>(&[BLOCK]);
    for k in 0..K {
        let src = t + k * DIL - pad;
        if src >= 0 && src < LEN {
            for ci in 0..C_IN {
                let x1 = T::load(
                    x_ptr.add_offsets(one + (src * C_IN + ci)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
                let mut x = T::broadcast_to(x1, &[BLOCK]);
                if PRE == 1 {
                    x = T::maximum(x, x * T::full(&[BLOCK], D::from_f64(SLOPE as f64)));
                }
                let w = T::load(
                    w_ptr.add_offsets(co + (k * C_IN + ci) * C_OUT),
                    Some(m),
                    Some(zeros),
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
                acc = acc + x * w;
            }
        }
    }
    if POST % 2 == 1 {
        let b = T::load(b_ptr.add_offsets(co), Some(m), Some(zeros), &[], None, None, None, false);
        acc = acc + b;
    }
    if (POST / 2) % 2 == 1 {
        let r = T::load(
            r_ptr.add_offsets(co + t * C_OUT),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        acc = acc + r;
    }
    if POST >= 4 {
        // tanh(v) = 2 * sigmoid(2v) - 1; the kernel environment has no tanh.
        let two = T::full(&[BLOCK], D::from_f64(2.0));
        acc = two * T::sigmoid(acc * two) - T::full(&[BLOCK], D::from_f64(1.0));
    }
    T::store(y_ptr.add_offsets(co + t * C_OUT), acc, Some(m), &[], None, None);
}

/// HiFi-GAN's transposed convolution above (stride `S`, width `K`, padding `P`).
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn conv_transpose1d_forward<
    T: Triton,
    D: Float,
    const BLOCK: i32,
    const K: i32,
    const S: i32,
    const P: i32,
    const PRE: i32,
>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    b_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    LEN_IN: i32,
    C_IN: i32,
    C_OUT: i32,
    SLOPE: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let blocks = T::cdiv(C_OUT, BLOCK);
    let t = pid / blocks;
    let co = T::arange(0, BLOCK) + (pid % blocks) * BLOCK;
    let m = co.lt(C_OUT);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let one = T::arange(0, 1);

    // The taps that land on output t are k = r, r + S, r + 2S, ... with r = (t + P) % S,
    // reading input frame (t + P - k) / S.
    let r = (t + P) % S;
    let base = (t + P - r) / S;
    let mut acc = T::load(b_ptr.add_offsets(co), Some(m), Some(zeros), &[], None, None, None, false);
    for j in 0..K / S {
        let k = r + j * S;
        let src = base - j;
        if src >= 0 && src < LEN_IN {
            for ci in 0..C_IN {
                let x1 = T::load(
                    x_ptr.add_offsets(one + (src * C_IN + ci)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
                let mut x = T::broadcast_to(x1, &[BLOCK]);
                if PRE == 1 {
                    x = T::maximum(x, x * T::full(&[BLOCK], D::from_f64(SLOPE as f64)));
                }
                let w = T::load(
                    w_ptr.add_offsets(co + (k * C_IN + ci) * C_OUT),
                    Some(m),
                    Some(zeros),
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
                acc = acc + x * w;
            }
        }
    }
    T::store(y_ptr.add_offsets(co + t * C_OUT), acc, Some(m), &[], None, None);
}

/// `y = (a + b + c) / 3`: HiFi-GAN averages its three resblocks per stage.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn mean3_forward<T: Triton, D: Float, const BLOCK: i32>(
    a_ptr: InPtr<T::Pointer<D>>,
    b_ptr: InPtr<T::Pointer<D>>,
    c_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let offs = T::arange(0, BLOCK) + T::program_id(Axis::X) * BLOCK;
    let m = offs.lt(N);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let a = T::load(a_ptr.add_offsets(offs), Some(m), Some(zeros), &[], None, None, None, false);
    let b = T::load(b_ptr.add_offsets(offs), Some(m), Some(zeros), &[], None, None, None, false);
    let c = T::load(c_ptr.add_offsets(offs), Some(m), Some(zeros), &[], None, None, None, false);
    let third = T::full(&[BLOCK], D::from_f64(1.0 / 3.0));
    T::store(y_ptr.add_offsets(offs), (a + b + c) * third, Some(m), &[], None, None);
}
