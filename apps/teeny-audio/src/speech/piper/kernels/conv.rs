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
//! pre(v)       = v, leaky_relu(v, SLOPE), gelu(v) (exact, with erf), or silu(v)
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
                } else if PRE == 2 {
                    x = x
                        * T::full(&[BLOCK], D::from_f64(0.5))
                        * (T::full(&[BLOCK], D::from_f64(1.0))
                            + T::erf(x * T::full(&[BLOCK], D::from_f64(0.7071067811865476))));
                } else if PRE == 3 {
                    x = x * T::sigmoid(x);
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
        let b = T::load(
            b_ptr.add_offsets(co),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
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
    T::store(
        y_ptr.add_offsets(co + t * C_OUT),
        acc,
        Some(m),
        &[],
        None,
        None,
    );
}

/// [`conv1d_forward`] as tiles for matrix units: a program computes a `BT` x `BCO` tile of
/// `y` with `dot` over `BCI`-channel chunks of the input, for each tap. `PREC` picks the
/// dot's precision (0: IEEE fp32, 1: TF32, 2: TF32x3).
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn conv1d_tiled_forward<
    T: Triton,
    D: Float,
    const BT: i32,
    const BCO: i32,
    const BCI: i32,
    const K: i32,
    const DIL: i32,
    const PRE: i32,
    const POST: i32,
    const PREC: i32,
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
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::BoolTensor: core::ops::BitAnd<Output = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let nco = T::cdiv(C_OUT, BCO);
    let t = T::arange(0, BT) + (pid / nco) * BT;
    let co = T::arange(0, BCO) + (pid % nco) * BCO;
    let co_ok = co.lt(C_OUT);
    let pad = DIL * (K - 1) / 2;
    let x_zeros = T::zeros::<D>(&[BT, BCI]);
    let w_zeros = T::zeros::<D>(&[BCI, BCO]);
    let w_col = T::broadcast_to(T::expand_dims(co, 0), &[BCI, BCO]);
    let w_col_ok = w_col.lt(C_OUT);

    let mut acc = T::zeros::<D>(&[BT, BCO]);
    for k in 0..K {
        let src = t + (k * DIL - pad);
        let src2 = T::broadcast_to(T::expand_dims(src, 1), &[BT, BCI]);
        let x_row = src2 * C_IN;
        let mut c0: i32 = 0;
        while c0 < C_IN {
            let ci = T::arange(0, BCI) + c0;
            let x_col = T::broadcast_to(T::expand_dims(ci, 0), &[BT, BCI]);
            let x_ok = src2.ge(0) & src2.lt(LEN) & x_col.lt(C_IN);
            let mut xt = T::load(
                x_ptr.add_offsets(x_row + x_col),
                Some(x_ok),
                Some(x_zeros),
                &[],
                None,
                None,
                None,
                false,
            );
            if PRE == 1 {
                xt = T::maximum(xt, xt * T::full(&[BT, BCI], D::from_f64(SLOPE as f64)));
            } else if PRE == 2 {
                xt = xt
                    * T::full(&[BT, BCI], D::from_f64(0.5))
                    * (T::full(&[BT, BCI], D::from_f64(1.0))
                        + T::erf(xt * T::full(&[BT, BCI], D::from_f64(0.7071067811865476))));
            } else if PRE == 3 {
                xt = xt * T::sigmoid(xt);
            }
            let ci2 = T::broadcast_to(T::expand_dims(ci, 1), &[BCI, BCO]);
            let w_row = (ci2 + k * C_IN) * C_OUT;
            let wt = T::load(
                w_ptr.add_offsets(w_row + w_col),
                Some(ci2.lt(C_IN) & w_col_ok),
                Some(w_zeros),
                &[],
                None,
                None,
                None,
                false,
            );
            if PREC == 1 {
                acc = T::dot::<D, D>(xt, wt, Some(acc), InputPrecision::TF32, None);
            } else if PREC == 2 {
                acc = T::dot::<D, D>(xt, wt, Some(acc), InputPrecision::TF32x3, None);
            } else {
                acc = T::dot::<D, D>(xt, wt, Some(acc), InputPrecision::IEEE, None);
            }
            c0 += BCI;
        }
    }

    let t2 = T::broadcast_to(T::expand_dims(t, 1), &[BT, BCO]);
    let co2 = T::broadcast_to(T::expand_dims(co, 0), &[BT, BCO]);
    let y_off = t2 * C_OUT + co2;
    let y_ok = t2.lt(LEN) & co2.lt(C_OUT);
    let y_zeros = T::zeros::<D>(&[BT, BCO]);
    if POST % 2 == 1 {
        let b = T::load(
            b_ptr.add_offsets(co),
            Some(co_ok),
            Some(T::zeros::<D>(&[BCO])),
            &[],
            None,
            None,
            None,
            false,
        );
        acc = acc + T::broadcast_to(T::expand_dims(b, 0), &[BT, BCO]);
    }
    if (POST / 2) % 2 == 1 {
        acc = acc
            + T::load(
                r_ptr.add_offsets(y_off),
                Some(y_ok),
                Some(y_zeros),
                &[],
                None,
                None,
                None,
                false,
            );
    }
    if POST >= 4 {
        let two = T::full(&[BT, BCO], D::from_f64(2.0));
        acc = two * T::sigmoid(acc * two) - T::full(&[BT, BCO], D::from_f64(1.0));
    }
    T::store(y_ptr.add_offsets(y_off), acc, Some(y_ok), &[], None, None);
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
    let mut acc = T::load(
        b_ptr.add_offsets(co),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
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
                } else if PRE == 2 {
                    x = x
                        * T::full(&[BLOCK], D::from_f64(0.5))
                        * (T::full(&[BLOCK], D::from_f64(1.0))
                            + T::erf(x * T::full(&[BLOCK], D::from_f64(0.7071067811865476))));
                } else if PRE == 3 {
                    x = x * T::sigmoid(x);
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
    T::store(
        y_ptr.add_offsets(co + t * C_OUT),
        acc,
        Some(m),
        &[],
        None,
        None,
    );
}

/// [`conv_transpose1d_forward`] as tiles for matrix units. Output frames `t = m * S + r - P`
/// of one phase `r` use taps `k = r + j * S` on input frames `m - j`, so each phase is a plain
/// tiled `dot`; the grid is phases x frame tiles x channel tiles.
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn conv_transpose1d_tiled_forward<
    T: Triton,
    D: Float,
    const BT: i32,
    const BCO: i32,
    const BCI: i32,
    const K: i32,
    const S: i32,
    const P: i32,
    const PRE: i32,
    const PREC: i32,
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
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::BoolTensor: core::ops::BitAnd<Output = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let nco = T::cdiv(C_OUT, BCO);
    let nm = T::cdiv(LEN_IN + 1, BT);
    let r = pid / (nm * nco);
    let rest = pid % (nm * nco);
    let m = T::arange(0, BT) + (rest / nco) * BT;
    let co = T::arange(0, BCO) + (rest % nco) * BCO;
    let x_zeros = T::zeros::<D>(&[BT, BCI]);
    let w_zeros = T::zeros::<D>(&[BCI, BCO]);
    let w_col = T::broadcast_to(T::expand_dims(co, 0), &[BCI, BCO]);

    let mut acc = T::zeros::<D>(&[BT, BCO]);
    for j in 0..K / S {
        let k = r + j * S;
        let src2 = T::broadcast_to(T::expand_dims(m + (0 - j), 1), &[BT, BCI]);
        let mut c0: i32 = 0;
        while c0 < C_IN {
            let ci = T::arange(0, BCI) + c0;
            let x_col = T::broadcast_to(T::expand_dims(ci, 0), &[BT, BCI]);
            let x_ok = src2.ge(0) & src2.lt(LEN_IN) & x_col.lt(C_IN);
            let mut xt = T::load(
                x_ptr.add_offsets(src2 * C_IN + x_col),
                Some(x_ok),
                Some(x_zeros),
                &[],
                None,
                None,
                None,
                false,
            );
            if PRE == 1 {
                xt = T::maximum(xt, xt * T::full(&[BT, BCI], D::from_f64(SLOPE as f64)));
            } else if PRE == 2 {
                xt = xt
                    * T::full(&[BT, BCI], D::from_f64(0.5))
                    * (T::full(&[BT, BCI], D::from_f64(1.0))
                        + T::erf(xt * T::full(&[BT, BCI], D::from_f64(0.7071067811865476))));
            } else if PRE == 3 {
                xt = xt * T::sigmoid(xt);
            }
            let ci2 = T::broadcast_to(T::expand_dims(ci, 1), &[BCI, BCO]);
            let wt = T::load(
                w_ptr.add_offsets((ci2 + k * C_IN) * C_OUT + w_col),
                Some(ci2.lt(C_IN) & w_col.lt(C_OUT)),
                Some(w_zeros),
                &[],
                None,
                None,
                None,
                false,
            );
            if PREC == 1 {
                acc = T::dot::<D, D>(xt, wt, Some(acc), InputPrecision::TF32, None);
            } else if PREC == 2 {
                acc = T::dot::<D, D>(xt, wt, Some(acc), InputPrecision::TF32x3, None);
            } else {
                acc = T::dot::<D, D>(xt, wt, Some(acc), InputPrecision::IEEE, None);
            }
            c0 += BCI;
        }
    }
    let b = T::load(
        b_ptr.add_offsets(co),
        Some(co.lt(C_OUT)),
        Some(T::zeros::<D>(&[BCO])),
        &[],
        None,
        None,
        None,
        false,
    );
    acc = acc + T::broadcast_to(T::expand_dims(b, 0), &[BT, BCO]);
    let t2 = T::broadcast_to(T::expand_dims(m * S + (r - P), 1), &[BT, BCO]);
    let co2 = T::broadcast_to(T::expand_dims(co, 0), &[BT, BCO]);
    let y_ok = t2.ge(0) & t2.lt(LEN_IN * S) & co2.lt(C_OUT);
    T::store(
        y_ptr.add_offsets(t2 * C_OUT + co2),
        acc,
        Some(y_ok),
        &[],
        None,
        None,
    );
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
    let a = T::load(
        a_ptr.add_offsets(offs),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let b = T::load(
        b_ptr.add_offsets(offs),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let c = T::load(
        c_ptr.add_offsets(offs),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let third = T::full(&[BLOCK], D::from_f64(1.0 / 3.0));
    T::store(
        y_ptr.add_offsets(offs),
        (a + b + c) * third,
        Some(m),
        &[],
        None,
        None,
    );
}
