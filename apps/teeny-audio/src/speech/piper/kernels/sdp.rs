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

//! The stochastic duration predictor's kernels, time-major (`[T, C]`).
//!
//! ```text
//! dwconv:    y[t, c] = b[c] + sum(k) w[k, c] * x[t + k * DIL - pad, c]        depthwise, same length
//! norm_gelu: y[t, :] = gelu(layer_norm(x[t, :])) (+ r[t, :])                  exact (erf) GELU
//! spline:    VITS's ConvFlow, inverse: z [T, 2], h [T, 3 * NB - 1] (the flow's projection)
//!            z'[t, P0] = z[t, P0]
//!            z'[t, P1] = rational-quadratic spline⁻¹(z[t, P1]; h[t]), identity outside ±TAIL
//! ```
//!
//! The spline runs one program per frame with scalar steps over its `NB` bins: widths and
//! heights are softmaxes of `h[:NB]` and `h[NB:2NB]` (scaled by `WSCALE`), knot derivatives
//! `0.001 + softplus(h[2NB:])` with 1 at both ends, as in `transforms.py`.

#![allow(non_snake_case)]

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// A depthwise, same-length convolution; weight `[K, C]`, bias `[C]`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn dwconv_forward<T: Triton, D: Float, const BLOCK: i32, const K: i32, const DIL: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    b_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    LEN: i32,
    C: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let blocks = T::cdiv(C, BLOCK);
    let t = pid / blocks;
    let c = T::arange(0, BLOCK) + (pid % blocks) * BLOCK;
    let m = c.lt(C);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let pad = DIL * (K - 1) / 2;
    let mut acc = T::load(
        b_ptr.add_offsets(c),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    for k in 0..K {
        let src = t + k * DIL - pad;
        if src >= 0 && src < LEN {
            let x = T::load(
                x_ptr.add_offsets(c + src * C),
                Some(m),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            );
            let w = T::load(
                w_ptr.add_offsets(c + k * C),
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
    T::store(y_ptr.add_offsets(c + t * C), acc, Some(m), &[], None, None);
}

/// Layer norm over each row's `C <= BLOCK` channels, then exact GELU, then (if `RES == 1`) `+ r`.
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn norm_gelu_forward<T: Triton, D: Float, const BLOCK: i32, const RES: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    g_ptr: InPtr<T::Pointer<D>>,
    b_ptr: InPtr<T::Pointer<D>>,
    r_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    C: i32,
    EPS: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let t = T::program_id(Axis::X);
    let c = T::arange(0, BLOCK);
    let m = c.lt(C);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let x = T::load(
        x_ptr.add_offsets(c + t * C),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let n_inv = T::full(&[1], D::from_f64(1.0 / (C as f64)));
    let mean = T::broadcast_to(T::sum(x, None, true) * n_inv, &[BLOCK]);
    let diff = T::where_::<D>(m, x - mean, zeros);
    let var = T::sum(diff * diff, None, true) * n_inv;
    let rstd = T::broadcast_to(
        T::rsqrt(var + T::full(&[1], D::from_f64(EPS as f64))),
        &[BLOCK],
    );
    let g = T::load(
        g_ptr.add_offsets(c),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let b = T::load(
        b_ptr.add_offsets(c),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let v = diff * rstd * g + b;
    let half = T::full(&[BLOCK], D::from_f64(0.5));
    let mut y = half
        * v
        * (T::full(&[BLOCK], D::from_f64(1.0))
            + T::erf(v * T::full(&[BLOCK], D::from_f64(0.7071067811865476))));
    if RES == 1 {
        y = y + T::load(
            r_ptr.add_offsets(c + t * C),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
    }
    T::store(y_ptr.add_offsets(c + t * C), y, Some(m), &[], None, None);
}

/// ConvFlow's inverse rational-quadratic spline on channel `P1` of `z` (`[T, 2]`), copying
/// channel `1 - P1`; `h` is `[T, 3 * NB - 1]`.
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn spline_inverse_forward<T: Triton, D: Float, const NB: i32>(
    z_ptr: InPtr<T::Pointer<D>>,
    h_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    P1: i32,
    TAIL: f32,
    WSCALE: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Tensor<D>: Comparison<T::Tensor<D>, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let t = T::program_id(Axis::X);
    let one = T::arange(0, 1);
    let row = t * (3 * NB - 1);
    let x0 = T::load(
        z_ptr.add_offsets(one + (t * 2 + 1 - P1)),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let x = T::load(
        z_ptr.add_offsets(one + (t * 2 + P1)),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let ws = T::full(&[1], D::from_f64(WSCALE as f64));
    let unit = T::full(&[1], D::from_f64(1.0));
    let two = T::full(&[1], D::from_f64(2.0));
    let min = T::full(&[1], D::from_f64(1e-3));
    let spread = T::full(&[1], D::from_f64(1.0 - 1e-3 * (NB as f64)));
    let lo = T::full(&[1], D::from_f64(-(TAIL as f64)));
    let span = T::full(&[1], D::from_f64(2.0 * TAIL as f64));

    // Softmax denominators for the widths and the heights.
    let mut mw = T::full(&[1], D::from_f64(-1.0e30));
    let mut mh = T::full(&[1], D::from_f64(-1.0e30));
    for k in 0..NB {
        let uw = T::load(
            h_ptr.add_offsets(one + (row + k)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        ) * ws;
        let uh = T::load(
            h_ptr.add_offsets(one + (row + NB + k)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        ) * ws;
        mw = T::maximum(mw, uw);
        mh = T::maximum(mh, uh);
    }
    let mut sw = T::zeros::<D>(&[1]);
    let mut sh = T::zeros::<D>(&[1]);
    for k in 0..NB {
        let uw = T::load(
            h_ptr.add_offsets(one + (row + k)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        ) * ws;
        let uh = T::load(
            h_ptr.add_offsets(one + (row + NB + k)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        ) * ws;
        sw = sw + T::exp(uw - mw);
        sh = sh + T::exp(uh - mh);
    }

    // Walk the bins; keep the last whose bottom edge is at or below x.
    let mut cw = T::zeros::<D>(&[1]); // cumulative widths and heights, in [0, 1]
    let mut ch = T::zeros::<D>(&[1]);
    let mut d_lo = unit; // the knot derivative at the bin's left edge
    let mut s_cw = lo;
    let mut s_bw = unit;
    let mut s_ch = lo;
    let mut s_bh = unit;
    let mut s_d = unit;
    let mut s_d1 = unit;
    for k in 0..NB {
        let uw = T::load(
            h_ptr.add_offsets(one + (row + k)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        ) * ws;
        let uh = T::load(
            h_ptr.add_offsets(one + (row + NB + k)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        ) * ws;
        let w = min + spread * T::exp(uw - mw) / sw;
        let hh = min + spread * T::exp(uh - mh) / sh;
        let left = lo + span * cw;
        let bottom = lo + span * ch;
        cw = cw + w;
        ch = ch + hh;
        let mut right = lo + span * cw;
        let mut top = lo + span * ch;
        let mut d_hi = unit;
        if k == NB - 1 {
            right = T::full(&[1], D::from_f64(TAIL as f64));
            top = T::full(&[1], D::from_f64(TAIL as f64));
        } else {
            let ud = T::load(
                h_ptr.add_offsets(one + (row + 2 * NB + k)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            );
            d_hi = min + T::log(unit + T::exp(ud));
        }
        let sel = x.ge(bottom);
        s_cw = T::where_::<D>(sel, left, s_cw);
        s_bw = T::where_::<D>(sel, right - left, s_bw);
        s_ch = T::where_::<D>(sel, bottom, s_ch);
        s_bh = T::where_::<D>(sel, top - bottom, s_bh);
        s_d = T::where_::<D>(sel, d_lo, s_d);
        s_d1 = T::where_::<D>(sel, d_hi, s_d1);
        d_lo = d_hi;
    }

    let delta = s_bh / s_bw;
    let xi = x - s_ch;
    let s = s_d + s_d1 - two * delta;
    let a = xi * s + s_bh * (delta - s_d);
    let b = s_bh * s_d - xi * s;
    let c = T::zeros::<D>(&[1]) - delta * xi;
    let disc = b * b - T::full(&[1], D::from_f64(4.0)) * a * c;
    let root = two * c / (T::zeros::<D>(&[1]) - b - T::sqrt(disc));
    let inside = root * s_bw + s_cw;
    let hi = T::full(&[1], D::from_f64(TAIL as f64));
    let out = T::where_::<D>(x.ge(lo), T::where_::<D>(x.le(hi), inside, x), x);
    T::store(
        y_ptr.add_offsets(one + (t * 2 + P1)),
        out,
        None,
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(one + (t * 2 + 1 - P1)),
        x0,
        None,
        &[],
        None,
        None,
    );
}
