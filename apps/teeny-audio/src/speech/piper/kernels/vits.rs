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

//! VITS's other kernels, time-major (`[T, C]`): the text encoder's embedding, layer norm and
//! relative-position attention, and WaveNet's gate.
//!
//! ```text
//! embed:     y[t, c] = table[id[t], c] * SCALE           (ids arrive as floats)
//! gate:      y[t, c] = tanh(x[t, c]) * sigmoid(x[t, c + H])
//! layernorm: y[t, :] = (x[t, :] - mean) / sqrt(var + EPS) * gamma + beta
//! attention, per query i and head h (d = head width, W = window):
//!     s[j]   = q_i . (k_j + rel_k[j - i + W]) / sqrt(d)  rel_k is zero outside |j - i| <= W
//!     p      = softmax(s)
//!     y_i    = sum_j p[j] * (v_j + rel_v[j - i + W])
//! ```
//!
//! The attention reads `q`, `k` and `v` from one `[T, 3C]` tensor (one fused projection), runs
//! one program per query and head, and keeps an online softmax so any length fits.

#![allow(non_snake_case)]

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// WaveNet's gate: `[T, 2H]` to `[T, H]`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn gate_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    H: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let blocks = T::cdiv(H, BLOCK);
    let t = pid / blocks;
    let c = T::arange(0, BLOCK) + (pid % blocks) * BLOCK;
    let m = c.lt(H);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let a = T::load(
        x_ptr.add_offsets(c + t * 2 * H),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let b = T::load(
        x_ptr.add_offsets(c + (t * 2 * H + H)),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let two = T::full(&[BLOCK], D::from_f64(2.0));
    let tanh = two * T::sigmoid(a * two) - T::full(&[BLOCK], D::from_f64(1.0));
    T::store(
        y_ptr.add_offsets(c + t * H),
        tanh * T::sigmoid(b),
        Some(m),
        &[],
        None,
        None,
    );
}

/// Layer norm over each row's `C` channels (`C <= BLOCK`).
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn row_norm_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    g_ptr: InPtr<T::Pointer<D>>,
    b_ptr: InPtr<T::Pointer<D>>,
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
    T::store(
        y_ptr.add_offsets(c + t * C),
        diff * rstd * g + b,
        Some(m),
        &[],
        None,
        None,
    );
}

/// VITS's windowed relative-position attention, heads sharing `rel_k` and `rel_v`
/// (`[2W + 1, d]` each). `qkv` is `[T, 3C]` with `C = HEADS * d`, `d <= BLOCK`; `y` is `[T, C]`.
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn rel_attention_forward<T: Triton, D: Float, const BLOCK: i32, const W: i32>(
    qkv_ptr: InPtr<T::Pointer<D>>,
    rk_ptr: InPtr<T::Pointer<D>>,
    rv_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    LEN: i32,
    HEADS: i32,
    DH: i32,
    SCALE: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let i = pid / HEADS;
    let h = pid % HEADS;
    let c = T::arange(0, BLOCK);
    let m = c.lt(DH);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let width = HEADS * DH;
    let row = 3 * width;
    let q = T::load(
        qkv_ptr.add_offsets(c + (i * row + h * DH)),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    ) * T::full(&[BLOCK], D::from_f64(SCALE as f64));

    let mut best = T::full(&[1], D::from_f64(-1.0e30));
    let mut total = T::zeros::<D>(&[1]);
    let mut acc = T::zeros::<D>(&[BLOCK]);
    for j in 0..LEN {
        let mut k = T::load(
            qkv_ptr.add_offsets(c + (j * row + width + h * DH)),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let mut v = T::load(
            qkv_ptr.add_offsets(c + (j * row + 2 * width + h * DH)),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let rel = j - i;
        if rel >= -W && rel <= W {
            let r = (rel + W) * DH;
            k = k + T::load(
                rk_ptr.add_offsets(c + r),
                Some(m),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            );
            v = v + T::load(
                rv_ptr.add_offsets(c + r),
                Some(m),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            );
        }
        let s = T::sum(q * k, None, true);
        let new_best = T::maximum(best, s);
        let alpha = T::exp(best - new_best);
        let p = T::exp(s - new_best);
        total = total * alpha + p;
        acc = acc * T::broadcast_to(alpha, &[BLOCK]) + T::broadcast_to(p, &[BLOCK]) * v;
        best = new_best;
    }
    let out = acc / T::broadcast_to(total, &[BLOCK]);
    T::store(
        y_ptr.add_offsets(c + (i * width + h * DH)),
        out,
        Some(m),
        &[],
        None,
        None,
    );
}

/// An embedding lookup: `ids` in column 0 of `[T, STRIDE]` (whole numbers, as floats) to `[T, C]`, scaled.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn embed_forward<T: Triton, D: Float, const BLOCK: i32>(
    ids_ptr: InPtr<T::Pointer<D>>,
    table_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    C: i32,
    STRIDE: i32,
    SCALE: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let blocks = T::cdiv(C, BLOCK);
    let t = pid / blocks;
    let c = T::arange(0, BLOCK) + (pid % blocks) * BLOCK;
    let m = c.lt(C);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let id = T::load(
        ids_ptr.add_offsets(T::arange(0, 1) + t * STRIDE),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let id = T::broadcast_to(T::cast::<D, i32>(id, None, false), &[BLOCK]);
    let e = T::load(
        table_ptr.add_offsets(c + id * C),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    T::store(
        y_ptr.add_offsets(c + t * C),
        e * T::full(&[BLOCK], D::from_f64(SCALE as f64)),
        Some(m),
        &[],
        None,
        None,
    );
}

/// Rotary position embedding on the first `R` channels of each `q` and `k` head of a fused
/// `[T, 3C]` projection (`C = HEADS * DH`, `DH <= BLOCK`); `v` and the other channels are copied.
/// `cos` and `sin` are `[T_max, R]` tables (each frequency twice, as `cat(freqs, freqs)`).
///
/// ```text
/// y[c] = x[c] * cos[t, c] + rot[c] * sin[t, c]    rot = (-x[R/2..R], x[0..R/2])
/// ```
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn rope_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    cos_ptr: InPtr<T::Pointer<D>>,
    sin_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    HEADS: i32,
    DH: i32,
    R: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let t = pid / (3 * HEADS);
    let part = (pid / HEADS) % 3;
    let h = pid % HEADS;
    let width = HEADS * DH;
    let base = t * 3 * width + part * width + h * DH;
    let c = T::arange(0, BLOCK);
    let m = c.lt(DH);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let x = T::load(
        x_ptr.add_offsets(c + base),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let mut y = x;
    if part < 2 {
        let half = R / 2;
        let lo = c.lt(half);
        let hi = c.ge(half) & c.lt(R);
        let a = T::load(
            x_ptr.add_offsets(c + (base + half)),
            Some(lo),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let b = T::load(
            x_ptr.add_offsets(c + base - half),
            Some(hi),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let in_r = c.lt(R);
        let ones = T::full(&[BLOCK], D::from_f64(1.0));
        let cos = T::load(
            cos_ptr.add_offsets(c + t * R),
            Some(in_r),
            Some(ones),
            &[],
            None,
            None,
            None,
            false,
        );
        let sin = T::load(
            sin_ptr.add_offsets(c + t * R),
            Some(in_r),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        y = x * cos + (b - a) * sin;
    }
    T::store(y_ptr.add_offsets(c + base), y, Some(m), &[], None, None);
}

/// A per-channel affine map (FiLM): `y[t, c] = x[t, c] * scale[c] + shift[c]` over `[T, C]`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn affine_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    s_ptr: InPtr<T::Pointer<D>>,
    b_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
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
    let s = T::load(
        s_ptr.add_offsets(c),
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
    T::store(
        y_ptr.add_offsets(c + t * C),
        x * s + b,
        Some(m),
        &[],
        None,
        None,
    );
}

/// Vocos's head, from `[T, 2N]` (log magnitude, then phase) to the complex spectrum `[T, 2N]`
/// (real, then imaginary): `mag = min(exp(x[j]), MAX)`, `re = mag cos(x[j + N])`, `im = mag sin(x[j + N])`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn spectrum_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    MAX: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let blocks = T::cdiv(N, BLOCK);
    let t = pid / blocks;
    let j = T::arange(0, BLOCK) + (pid % blocks) * BLOCK;
    let m = j.lt(N);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let row = t * 2 * N;
    let logmag = T::load(
        x_ptr.add_offsets(j + row),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let phase = T::load(
        x_ptr.add_offsets(j + (row + N)),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let mag = T::minimum(T::exp(logmag), T::full(&[BLOCK], D::from_f64(MAX as f64)));
    T::store(
        y_ptr.add_offsets(j + row),
        mag * T::cos(phase),
        Some(m),
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(j + (row + N)),
        mag * T::sin(phase),
        Some(m),
        &[],
        None,
        None,
    );
}
