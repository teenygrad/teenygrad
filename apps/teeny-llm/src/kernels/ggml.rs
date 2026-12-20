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

//! Projections that read weights in GGML's block quantisations, decoded in the kernel:
//!
//! ```text
//! y[r, n] = sum(k) x[token(r), k] * W[expert(r), n, k]
//! ```
//!
//! Dense (one weight matrix, `r` a token) or routed (`r` a token's slot among its `top_k`
//! experts, `expert(r)` read from an ids input), for [`Kind::Q8_0`], [`Kind::Q4K`],
//! [`Kind::Q5K`], [`Kind::Q6K`], [`Kind::IQ3XXS`], [`Kind::IQ3S`] and [`Kind::IQ4XS`]:
//! what Qwen4's GGUFs store their projections in.
//!
//! - **Weights keep their GGML bytes.** A tensor takes the memory its GGUF does: nothing is
//!   re-quantised or widened. [`ggml_rows`] only regroups them at load time, so that the
//!   [`ROWS`] rows a program computes have their `j`th bytes adjacent
//!   (`[expert, n / ROWS, row_bytes, ROWS]`): each byte column is one contiguous load.
//! - **Lanes are output rows.** The reduction runs down `k` with one activation per step
//!   broadcast across the rows, as in Inkling-2's expert projections, with no horizontal
//!   reduction. Sums are f32: activations are not quantised.
//! - **Scales are decoded in the kernel**, f16 by its bits (the DSL has no f16 type), and
//!   applied once per sub-block: each sub-block's products are summed first.
//!
//! [`ggml_rows`] decodes nothing, and [`crate::gguf::quants::decode`] is the reference
//! each kernel is tested against.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// Output rows per program, and the interleave width of [`ggml_rows`].
pub const ROWS: usize = 32;

/// `y = x * W^T` for Q8_0 weights: blocks of 32, an f16 scale `d` then 32 int8 values.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn ggml_q8_0_forward<T: Triton, D: Float, const ROWS: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    SLOT_INPUTS: i32,
    X_STRIDE: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitOr<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let rb = T::program_id(Axis::X);
    let r = T::program_id(Axis::Y);
    // Dense: a row is a token of the one matrix. Routed: a token's slot, and its expert.
    let mut token = r;
    let mut expert = 0;
    if TOP_K > 0 {
        token = r / TOP_K;
        expert = T::load_scalar_f32_as_i32(
            ids_ptr,
            token * IDS_STRIDE + IDS_OFFSET + (r - token * TOP_K),
        );
    }
    let lanes = T::arange(0, ROWS);
    let izeros = T::zeros::<i32>(&[ROWS]);
    let blocks = K / 32;
    let row_bytes = blocks * 34;
    let wbase = (expert * (N / ROWS) + rb) * row_bytes * ROWS;
    // A slot's own input row, or its token's.
    let xbase = (token + (r - token) * SLOT_INPUTS) * X_STRIDE;

    let mut acc = T::zeros::<D>(&[ROWS]);
    for b in 0..blocks {
        let at = wbase + b * 34 * ROWS;
        let lo = T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + at),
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
        );
        let hi = T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + ROWS)),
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
        );
        // f16 to f32 by its bits: sign, exponent rebiased from 15 to 127, mantissa moved
        // up; exponent 0 is `m * 2^-24`. GGML's scales are never infinite or NaN.
        let h = lo | (hi << 8);
        let e = (h >> 10) & 31;
        let m = h & 1023;
        let sign = (h >> 15) << 31;
        let normal = T::cast::<i32, D>(sign | ((e + 112) << 23) | (m << 13), None, true);
        let signed = T::cast::<i32, D>((izeros + 1) - ((h >> 15) & 1) * 2, None, false);
        let tiny = T::cast::<i32, D>(m, None, false)
            * T::full(&[ROWS], D::from_f64(5.960_464_477_539_063e-8))
            * signed;
        let d = T::where_(e.eq(0), tiny, normal);

        let mut sum = T::zeros::<D>(&[ROWS]);
        for l in 0..32 {
            let q = T::cast::<u8, i8>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (2 + l) * ROWS)),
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
            let xv = T::load(
                x_ptr.add_offsets(izeros + (xbase + b * 32 + l)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            );
            sum = sum + T::cast::<i8, D>(q, None, false) * xv;
        }
        acc = acc + d * sum;
    }
    T::store(
        y_ptr.add_offsets(lanes + (r * N + rb * ROWS)),
        acc,
        None,
        &[],
        None,
        None,
    );
}

/// `y = x * W^T` for Q4_K weights: super-blocks of 256, an f16 `d` and `dmin`, twelve
/// bytes of eight six-bit scales and mins, then 128 bytes of nibbles. Sub-block `j` of 32
/// is `d * sc[j] * q - dmin * m[j]`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn ggml_q4_k_forward<T: Triton, D: Float, const ROWS: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    SLOT_INPUTS: i32,
    X_STRIDE: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitOr<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let rb = T::program_id(Axis::X);
    let r = T::program_id(Axis::Y);
    let mut token = r;
    let mut expert = 0;
    if TOP_K > 0 {
        token = r / TOP_K;
        expert = T::load_scalar_f32_as_i32(
            ids_ptr,
            token * IDS_STRIDE + IDS_OFFSET + (r - token * TOP_K),
        );
    }
    let lanes = T::arange(0, ROWS);
    let izeros = T::zeros::<i32>(&[ROWS]);
    let blocks = K / 256;
    let row_bytes = blocks * 144;
    let wbase = (expert * (N / ROWS) + rb) * row_bytes * ROWS;
    // A slot's own input row, or its token's.
    let xbase = (token + (r - token) * SLOT_INPUTS) * X_STRIDE;
    let tiny_unit = T::full(&[ROWS], D::from_f64(5.960_464_477_539_063e-8));

    let mut acc = T::zeros::<D>(&[ROWS]);
    for b in 0..blocks {
        let at = wbase + b * 144 * ROWS;
        // d and dmin, f16 by their bits as in the Q8_0 kernel.
        let h0 = T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + at),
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
        ) | (T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + ROWS)),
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
        ) << 8);
        let e0 = (h0 >> 10) & 31;
        let m0 = h0 & 1023;
        let d = T::where_(
            e0.eq(0),
            T::cast::<i32, D>(m0, None, false)
                * tiny_unit
                * T::cast::<i32, D>((izeros + 1) - ((h0 >> 15) & 1) * 2, None, false),
            T::cast::<i32, D>(
                ((h0 >> 15) << 31) | ((e0 + 112) << 23) | (m0 << 13),
                None,
                true,
            ),
        );
        let h1 = T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + 2 * ROWS)),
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
        ) | (T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + 3 * ROWS)),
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
        ) << 8);
        let e1 = (h1 >> 10) & 31;
        let m1 = h1 & 1023;
        let dmin = T::where_(
            e1.eq(0),
            T::cast::<i32, D>(m1, None, false)
                * tiny_unit
                * T::cast::<i32, D>((izeros + 1) - ((h1 >> 15) & 1) * 2, None, false),
            T::cast::<i32, D>(
                ((h1 >> 15) << 31) | ((e1 + 112) << 23) | (m1 << 13),
                None,
                true,
            ),
        );

        for n in 0..4 {
            // Sub-blocks 2n (low nibbles) and 2n + 1 (high nibbles) share 32 bytes.
            let mut s_lo = T::zeros::<D>(&[ROWS]);
            let mut s_hi = T::zeros::<D>(&[ROWS]);
            let mut x_lo = T::zeros::<D>(&[ROWS]);
            let mut x_hi = T::zeros::<D>(&[ROWS]);
            for l in 0..32 {
                let q = T::cast::<u8, i32>(
                    T::load(
                        w_ptr.add_offsets(lanes + (at + (16 + 32 * n + l) * ROWS)),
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
                );
                let xa = T::load(
                    x_ptr.add_offsets(izeros + (xbase + b * 256 + 64 * n + l)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
                let xb = T::load(
                    x_ptr.add_offsets(izeros + (xbase + b * 256 + 64 * n + 32 + l)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
                s_lo = s_lo + T::cast::<i32, D>(q & 15, None, false) * xa;
                s_hi = s_hi + T::cast::<i32, D>(q >> 4, None, false) * xb;
                x_lo = x_lo + xa;
                x_hi = x_hi + xb;
            }
            // GGML's get_scale_min_k4 for j = 2n and 2n + 1. With A = q[j], B = q[j + 4]
            // and C = q[(j + 4) % 8]: j < 4 is (A & 63, B & 63), else
            // ((B & 15) | (C >> 6) << 4, (B >> 4) | (A >> 6) << 4).
            let low = (izeros + n).lt(2);
            let j0 = 2 * n;
            let j1 = 2 * n + 1;
            let a0 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (4 + j0) * ROWS)),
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
            );
            let b0 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (8 + j0) * ROWS)),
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
            );
            let c0 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (4 + (j0 + 4) % 8) * ROWS)),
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
            );
            let a1 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (4 + j1) * ROWS)),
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
            );
            let b1 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (8 + j1) * ROWS)),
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
            );
            let c1 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (4 + (j1 + 4) % 8) * ROWS)),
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
            );
            let sc0 = T::cast::<i32, D>(
                T::where_(low, a0 & 63, (b0 & 15) | ((c0 >> 6) << 4)),
                None,
                false,
            );
            let mn0 = T::cast::<i32, D>(
                T::where_(low, b0 & 63, (b0 >> 4) | ((a0 >> 6) << 4)),
                None,
                false,
            );
            let sc1 = T::cast::<i32, D>(
                T::where_(low, a1 & 63, (b1 & 15) | ((c1 >> 6) << 4)),
                None,
                false,
            );
            let mn1 = T::cast::<i32, D>(
                T::where_(low, b1 & 63, (b1 >> 4) | ((a1 >> 6) << 4)),
                None,
                false,
            );
            acc = acc + d * (sc0 * s_lo + sc1 * s_hi) - dmin * (mn0 * x_lo + mn1 * x_hi);
        }
    }
    T::store(
        y_ptr.add_offsets(lanes + (r * N + rb * ROWS)),
        acc,
        None,
        &[],
        None,
        None,
    );
}

/// `y = x * W^T` for Q6_K weights: super-blocks of 256, 128 bytes of low nibbles, 64 of
/// two-bit highs, sixteen int8 scales (one per 16) and an f16 `d`. A value is
/// `d * sc * (q - 32)` with `q` six bits.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn ggml_q6_k_forward<T: Triton, D: Float, const ROWS: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    SLOT_INPUTS: i32,
    X_STRIDE: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitOr<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let rb = T::program_id(Axis::X);
    let r = T::program_id(Axis::Y);
    let mut token = r;
    let mut expert = 0;
    if TOP_K > 0 {
        token = r / TOP_K;
        expert = T::load_scalar_f32_as_i32(
            ids_ptr,
            token * IDS_STRIDE + IDS_OFFSET + (r - token * TOP_K),
        );
    }
    let lanes = T::arange(0, ROWS);
    let izeros = T::zeros::<i32>(&[ROWS]);
    let blocks = K / 256;
    let row_bytes = blocks * 210;
    let wbase = (expert * (N / ROWS) + rb) * row_bytes * ROWS;
    // A slot's own input row, or its token's.
    let xbase = (token + (r - token) * SLOT_INPUTS) * X_STRIDE;
    let tiny_unit = T::full(&[ROWS], D::from_f64(5.960_464_477_539_063e-8));

    let mut acc = T::zeros::<D>(&[ROWS]);
    for b in 0..blocks {
        let at = wbase + b * 210 * ROWS;
        let h0 = T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + 208 * ROWS)),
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
        ) | (T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + 209 * ROWS)),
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
        ) << 8);
        let e0 = (h0 >> 10) & 31;
        let m0 = h0 & 1023;
        let d = T::where_(
            e0.eq(0),
            T::cast::<i32, D>(m0, None, false)
                * tiny_unit
                * T::cast::<i32, D>((izeros + 1) - ((h0 >> 15) & 1) * 2, None, false),
            T::cast::<i32, D>(
                ((h0 >> 15) << 31) | ((e0 + 112) << 23) | (m0 << 13),
                None,
                true,
            ),
        );
        for n in 0..2 {
            for h in 0..2 {
                // The four 16-element runs at 128n + 16h + {0, 32, 64, 96}, each with its
                // own int8 scale, at 192 + 8n + h + {0, 2, 4, 6}.
                let mut s1 = T::zeros::<D>(&[ROWS]);
                let mut s2 = T::zeros::<D>(&[ROWS]);
                let mut s3 = T::zeros::<D>(&[ROWS]);
                let mut s4 = T::zeros::<D>(&[ROWS]);
                for l2 in 0..16 {
                    let l = 16 * h + l2;
                    let qa = T::cast::<u8, i32>(
                        T::load(
                            w_ptr.add_offsets(lanes + (at + (64 * n + l) * ROWS)),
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
                    );
                    let qb = T::cast::<u8, i32>(
                        T::load(
                            w_ptr.add_offsets(lanes + (at + (64 * n + l + 32) * ROWS)),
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
                    );
                    let qh = T::cast::<u8, i32>(
                        T::load(
                            w_ptr.add_offsets(lanes + (at + (128 + 32 * n + l) * ROWS)),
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
                    );
                    let e = xbase + b * 256 + 128 * n + l;
                    let x1 = T::load(
                        x_ptr.add_offsets(izeros + e),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let x2 = T::load(
                        x_ptr.add_offsets(izeros + (e + 32)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let x3 = T::load(
                        x_ptr.add_offsets(izeros + (e + 64)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let x4 = T::load(
                        x_ptr.add_offsets(izeros + (e + 96)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    s1 = s1
                        + T::cast::<i32, D>(((qa & 15) | ((qh & 3) << 4)) - 32, None, false) * x1;
                    s2 = s2
                        + T::cast::<i32, D>(((qb & 15) | (((qh >> 2) & 3) << 4)) - 32, None, false)
                            * x2;
                    s3 = s3
                        + T::cast::<i32, D>(((qa >> 4) | (((qh >> 4) & 3) << 4)) - 32, None, false)
                            * x3;
                    s4 = s4
                        + T::cast::<i32, D>(((qb >> 4) | (((qh >> 6) & 3) << 4)) - 32, None, false)
                            * x4;
                }
                let sc = 192 + 8 * n + h;
                let c1 = T::cast::<i8, D>(
                    T::cast::<u8, i8>(
                        T::load(
                            w_ptr.add_offsets(lanes + (at + sc * ROWS)),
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
                    ),
                    None,
                    false,
                );
                let c2 = T::cast::<i8, D>(
                    T::cast::<u8, i8>(
                        T::load(
                            w_ptr.add_offsets(lanes + (at + (sc + 2) * ROWS)),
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
                    ),
                    None,
                    false,
                );
                let c3 = T::cast::<i8, D>(
                    T::cast::<u8, i8>(
                        T::load(
                            w_ptr.add_offsets(lanes + (at + (sc + 4) * ROWS)),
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
                    ),
                    None,
                    false,
                );
                let c4 = T::cast::<i8, D>(
                    T::cast::<u8, i8>(
                        T::load(
                            w_ptr.add_offsets(lanes + (at + (sc + 6) * ROWS)),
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
                    ),
                    None,
                    false,
                );
                acc = acc + d * (c1 * s1 + c2 * s2 + c3 * s3 + c4 * s4);
            }
        }
    }
    T::store(
        y_ptr.add_offsets(lanes + (r * N + rb * ROWS)),
        acc,
        None,
        &[],
        None,
        None,
    );
}

/// `y = x * W^T` for IQ3_S weights: super-blocks of 256, an f16 `d`, 64 bytes of codebook
/// indices (low eight bits), eight of their ninth bits, 32 of signs and four of four-bit
/// scales. Each index picks four magnitudes from the 512-entry codebook `grid` (an f32
/// word per entry, its bytes the magnitudes); sub-block `ib` of 32 is scaled by
/// `d * (1 + 2 * s[ib])`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn ggml_iq3_s_forward<T: Triton, D: Float, const ROWS: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    grid_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    SLOT_INPUTS: i32,
    X_STRIDE: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitOr<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let rb = T::program_id(Axis::X);
    let r = T::program_id(Axis::Y);
    let mut token = r;
    let mut expert = 0;
    if TOP_K > 0 {
        token = r / TOP_K;
        expert = T::load_scalar_f32_as_i32(
            ids_ptr,
            token * IDS_STRIDE + IDS_OFFSET + (r - token * TOP_K),
        );
    }
    let lanes = T::arange(0, ROWS);
    let izeros = T::zeros::<i32>(&[ROWS]);
    let blocks = K / 256;
    let row_bytes = blocks * 110;
    let wbase = (expert * (N / ROWS) + rb) * row_bytes * ROWS;
    // A slot's own input row, or its token's.
    let xbase = (token + (r - token) * SLOT_INPUTS) * X_STRIDE;
    let tiny_unit = T::full(&[ROWS], D::from_f64(5.960_464_477_539_063e-8));

    let mut acc = T::zeros::<D>(&[ROWS]);
    for b in 0..blocks {
        let at = wbase + b * 110 * ROWS;
        let h0 = T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + at),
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
        ) | (T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + ROWS)),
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
        ) << 8);
        let e0 = (h0 >> 10) & 31;
        let m0 = h0 & 1023;
        let d = T::where_(
            e0.eq(0),
            T::cast::<i32, D>(m0, None, false)
                * tiny_unit
                * T::cast::<i32, D>((izeros + 1) - ((h0 >> 15) & 1) * 2, None, false),
            T::cast::<i32, D>(
                ((h0 >> 15) << 31) | ((e0 + 112) << 23) | (m0 << 13),
                None,
                true,
            ),
        );
        for ib in 0..8 {
            let sbyte = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (106 + ib / 2) * ROWS)),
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
            );
            let s = (sbyte >> (4 * (ib % 2))) & 15;
            let db = d * T::cast::<i32, D>(s * 2 + 1, None, false);
            let qh = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (66 + ib) * ROWS)),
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
            );
            let mut sum = T::zeros::<D>(&[ROWS]);
            for l in 0..4 {
                let q0 = T::cast::<u8, i32>(
                    T::load(
                        w_ptr.add_offsets(lanes + (at + (2 + 8 * ib + 2 * l) * ROWS)),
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
                );
                let q1 = T::cast::<u8, i32>(
                    T::load(
                        w_ptr.add_offsets(lanes + (at + (3 + 8 * ib + 2 * l) * ROWS)),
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
                );
                let g1 = T::cast::<f32, i32>(
                    T::load(
                        grid_ptr.add_offsets(q0 | ((qh << (8 - 2 * l)) & 256)),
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
                let g2 = T::cast::<f32, i32>(
                    T::load(
                        grid_ptr.add_offsets(q1 | ((qh << (7 - 2 * l)) & 256)),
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
                let bits = T::cast::<u8, i32>(
                    T::load(
                        w_ptr.add_offsets(lanes + (at + (74 + 4 * ib + l) * ROWS)),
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
                );
                for j in 0..4 {
                    let e = xbase + b * 256 + 32 * ib + 8 * l + j;
                    let x1 = T::load(
                        x_ptr.add_offsets(izeros + e),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let x2 = T::load(
                        x_ptr.add_offsets(izeros + (e + 4)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    // A set sign bit negates: 1 - 2 * bit.
                    let v1 = ((g1 >> (8 * j)) & 255) * ((izeros + 1) - ((bits >> j) & 1) * 2);
                    let v2 = ((g2 >> (8 * j)) & 255) * ((izeros + 1) - ((bits >> (j + 4)) & 1) * 2);
                    sum = sum
                        + T::cast::<i32, D>(v1, None, false) * x1
                        + T::cast::<i32, D>(v2, None, false) * x2;
                }
            }
            acc = acc + db * sum;
        }
    }
    T::store(
        y_ptr.add_offsets(lanes + (r * N + rb * ROWS)),
        acc,
        None,
        &[],
        None,
        None,
    );
}

/// `y = x * W^T` for Q5_K weights: Q4_K's super-block (f16 `d` and `dmin`, twelve bytes
/// of six-bit scales and mins) with 32 bytes of fifth bits before the 128 of nibbles. Bit
/// `j` of `qh[l]` is the fifth bit of element `l` of sub-block `j`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn ggml_q5_k_forward<T: Triton, D: Float, const ROWS: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    SLOT_INPUTS: i32,
    X_STRIDE: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitOr<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let rb = T::program_id(Axis::X);
    let r = T::program_id(Axis::Y);
    let mut token = r;
    let mut expert = 0;
    if TOP_K > 0 {
        token = r / TOP_K;
        expert = T::load_scalar_f32_as_i32(
            ids_ptr,
            token * IDS_STRIDE + IDS_OFFSET + (r - token * TOP_K),
        );
    }
    let lanes = T::arange(0, ROWS);
    let izeros = T::zeros::<i32>(&[ROWS]);
    let blocks = K / 256;
    let row_bytes = blocks * 176;
    let wbase = (expert * (N / ROWS) + rb) * row_bytes * ROWS;
    // A slot's own input row, or its token's.
    let xbase = (token + (r - token) * SLOT_INPUTS) * X_STRIDE;
    let tiny_unit = T::full(&[ROWS], D::from_f64(5.960_464_477_539_063e-8));

    let mut acc = T::zeros::<D>(&[ROWS]);
    for b in 0..blocks {
        let at = wbase + b * 176 * ROWS;
        let h_d = T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at)),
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
        ) | (T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + ROWS)),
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
        ) << 8);
        let e_d = (h_d >> 10) & 31;
        let m_d = h_d & 1023;
        let d = T::where_(
            e_d.eq(0),
            T::cast::<i32, D>(m_d, None, false)
                * tiny_unit
                * T::cast::<i32, D>((izeros + 1) - ((h_d >> 15) & 1) * 2, None, false),
            T::cast::<i32, D>(
                ((h_d >> 15) << 31) | ((e_d + 112) << 23) | (m_d << 13),
                None,
                true,
            ),
        );
        let h_dmin = T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + 2 * ROWS)),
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
        ) | (T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + 3 * ROWS)),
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
        ) << 8);
        let e_dmin = (h_dmin >> 10) & 31;
        let m_dmin = h_dmin & 1023;
        let dmin = T::where_(
            e_dmin.eq(0),
            T::cast::<i32, D>(m_dmin, None, false)
                * tiny_unit
                * T::cast::<i32, D>((izeros + 1) - ((h_dmin >> 15) & 1) * 2, None, false),
            T::cast::<i32, D>(
                ((h_dmin >> 15) << 31) | ((e_dmin + 112) << 23) | (m_dmin << 13),
                None,
                true,
            ),
        );

        for n in 0..4 {
            // Sub-blocks 2n (low nibbles) and 2n + 1 (high nibbles) share 32 bytes.
            let mut s_lo = T::zeros::<D>(&[ROWS]);
            let mut s_hi = T::zeros::<D>(&[ROWS]);
            let mut x_lo = T::zeros::<D>(&[ROWS]);
            let mut x_hi = T::zeros::<D>(&[ROWS]);
            for l in 0..32 {
                let q = T::cast::<u8, i32>(
                    T::load(
                        w_ptr.add_offsets(lanes + (at + (48 + 32 * n + l) * ROWS)),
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
                );
                let qh = T::cast::<u8, i32>(
                    T::load(
                        w_ptr.add_offsets(lanes + (at + (16 + l) * ROWS)),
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
                );
                let xa = T::load(
                    x_ptr.add_offsets(izeros + (xbase + b * 256 + 64 * n + l)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
                let xb = T::load(
                    x_ptr.add_offsets(izeros + (xbase + b * 256 + 64 * n + 32 + l)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
                let lo = (q & 15) | (((qh >> (2 * n)) & 1) << 4);
                let hi = (q >> 4) | (((qh >> (2 * n + 1)) & 1) << 4);
                s_lo = s_lo + T::cast::<i32, D>(lo, None, false) * xa;
                s_hi = s_hi + T::cast::<i32, D>(hi, None, false) * xb;
                x_lo = x_lo + xa;
                x_hi = x_hi + xb;
            }
            // The scales and mins as in the Q4_K kernel (GGML's get_scale_min_k4).
            let low = (izeros + n).lt(2);
            let j0 = 2 * n;
            let j1 = 2 * n + 1;
            let a0 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (4 + j0) * ROWS)),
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
            );
            let b0 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (8 + j0) * ROWS)),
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
            );
            let c0 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (4 + (j0 + 4) % 8) * ROWS)),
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
            );
            let a1 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (4 + j1) * ROWS)),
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
            );
            let b1 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (8 + j1) * ROWS)),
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
            );
            let c1 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (4 + (j1 + 4) % 8) * ROWS)),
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
            );
            let sc0 = T::cast::<i32, D>(
                T::where_(low, a0 & 63, (b0 & 15) | ((c0 >> 6) << 4)),
                None,
                false,
            );
            let mn0 = T::cast::<i32, D>(
                T::where_(low, b0 & 63, (b0 >> 4) | ((a0 >> 6) << 4)),
                None,
                false,
            );
            let sc1 = T::cast::<i32, D>(
                T::where_(low, a1 & 63, (b1 & 15) | ((c1 >> 6) << 4)),
                None,
                false,
            );
            let mn1 = T::cast::<i32, D>(
                T::where_(low, b1 & 63, (b1 >> 4) | ((a1 >> 6) << 4)),
                None,
                false,
            );
            acc = acc + d * (sc0 * s_lo + sc1 * s_hi) - dmin * (mn0 * x_lo + mn1 * x_hi);
        }
    }
    T::store(
        y_ptr.add_offsets(lanes + (r * N + rb * ROWS)),
        acc,
        None,
        &[],
        None,
        None,
    );
}

/// `y = x * W^T` for IQ4_XS weights: super-blocks of 256, an f16 `d`, a u16 of the six-bit
/// scales' high bits, four bytes of their low nibbles, then 128 bytes of four-bit indices
/// into IQ4's non-linear codebook `grid` (16 f32 values). Sub-block `ib` of 32 is scaled
/// by `d * (ls - 32)`; its first 16 elements are the low nibbles, the next 16 the high.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn ggml_iq4_xs_forward<T: Triton, D: Float, const ROWS: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    grid_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    SLOT_INPUTS: i32,
    X_STRIDE: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitOr<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let rb = T::program_id(Axis::X);
    let r = T::program_id(Axis::Y);
    let mut token = r;
    let mut expert = 0;
    if TOP_K > 0 {
        token = r / TOP_K;
        expert = T::load_scalar_f32_as_i32(
            ids_ptr,
            token * IDS_STRIDE + IDS_OFFSET + (r - token * TOP_K),
        );
    }
    let lanes = T::arange(0, ROWS);
    let izeros = T::zeros::<i32>(&[ROWS]);
    let blocks = K / 256;
    let row_bytes = blocks * 136;
    let wbase = (expert * (N / ROWS) + rb) * row_bytes * ROWS;
    // A slot's own input row, or its token's.
    let xbase = (token + (r - token) * SLOT_INPUTS) * X_STRIDE;
    let tiny_unit = T::full(&[ROWS], D::from_f64(5.960_464_477_539_063e-8));

    let mut acc = T::zeros::<D>(&[ROWS]);
    for b in 0..blocks {
        let at = wbase + b * 136 * ROWS;
        let h_d = T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at)),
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
        ) | (T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + ROWS)),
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
        ) << 8);
        let e_d = (h_d >> 10) & 31;
        let m_d = h_d & 1023;
        let d = T::where_(
            e_d.eq(0),
            T::cast::<i32, D>(m_d, None, false)
                * tiny_unit
                * T::cast::<i32, D>((izeros + 1) - ((h_d >> 15) & 1) * 2, None, false),
            T::cast::<i32, D>(
                ((h_d >> 15) << 31) | ((e_d + 112) << 23) | (m_d << 13),
                None,
                true,
            ),
        );
        let sh = T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + 2 * ROWS)),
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
        ) | (T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + 3 * ROWS)),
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
        ) << 8);
        for ib in 0..8 {
            let sl = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (4 + ib / 2) * ROWS)),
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
            );
            let ls = ((sl >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            let dl = d * T::cast::<i32, D>(ls + (-32), None, false);
            let mut sum = T::zeros::<D>(&[ROWS]);
            for j in 0..16 {
                let q = T::cast::<u8, i32>(
                    T::load(
                        w_ptr.add_offsets(lanes + (at + (8 + 16 * ib + j) * ROWS)),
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
                );
                let v_lo = T::cast::<f32, D>(
                    T::load(
                        grid_ptr.add_offsets(q & 15),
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
                );
                let v_hi = T::cast::<f32, D>(
                    T::load(
                        grid_ptr.add_offsets(q >> 4),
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
                );
                let x_lo = T::load(
                    x_ptr.add_offsets(izeros + (xbase + b * 256 + 32 * ib + j)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
                let x_hi = T::load(
                    x_ptr.add_offsets(izeros + (xbase + b * 256 + 32 * ib + 16 + j)),
                    None,
                    None,
                    &[],
                    None,
                    None,
                    None,
                    false,
                );
                sum = sum + v_lo * x_lo + v_hi * x_hi;
            }
            acc = acc + dl * sum;
        }
    }
    T::store(
        y_ptr.add_offsets(lanes + (r * N + rb * ROWS)),
        acc,
        None,
        &[],
        None,
        None,
    );
}

/// `y = x * W^T` for IQ3_XXS weights: super-blocks of 256, an f16 `d`, 64 bytes of indices
/// into the 256-entry codebook `grid` (an f32 word per entry, its bytes four magnitudes),
/// then a u32 per sub-block of 32: four seven-bit sign indices and a four-bit scale `s`,
/// for `d * (0.5 + s) / 2`. A sign index's eighth bit is its seven bits' parity, as
/// GGML's `ksigns_iq2xs` table has it.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn ggml_iq3_xxs_forward<T: Triton, D: Float, const ROWS: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    grid_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    SLOT_INPUTS: i32,
    X_STRIDE: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitOr<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let rb = T::program_id(Axis::X);
    let r = T::program_id(Axis::Y);
    let mut token = r;
    let mut expert = 0;
    if TOP_K > 0 {
        token = r / TOP_K;
        expert = T::load_scalar_f32_as_i32(
            ids_ptr,
            token * IDS_STRIDE + IDS_OFFSET + (r - token * TOP_K),
        );
    }
    let lanes = T::arange(0, ROWS);
    let izeros = T::zeros::<i32>(&[ROWS]);
    let blocks = K / 256;
    let row_bytes = blocks * 98;
    let wbase = (expert * (N / ROWS) + rb) * row_bytes * ROWS;
    // A slot's own input row, or its token's.
    let xbase = (token + (r - token) * SLOT_INPUTS) * X_STRIDE;
    let tiny_unit = T::full(&[ROWS], D::from_f64(5.960_464_477_539_063e-8));

    let mut acc = T::zeros::<D>(&[ROWS]);
    for b in 0..blocks {
        let at = wbase + b * 98 * ROWS;
        let h_d = T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at)),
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
        ) | (T::cast::<u8, i32>(
            T::load(
                w_ptr.add_offsets(lanes + (at + ROWS)),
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
        ) << 8);
        let e_d = (h_d >> 10) & 31;
        let m_d = h_d & 1023;
        let d = T::where_(
            e_d.eq(0),
            T::cast::<i32, D>(m_d, None, false)
                * tiny_unit
                * T::cast::<i32, D>((izeros + 1) - ((h_d >> 15) & 1) * 2, None, false),
            T::cast::<i32, D>(
                ((h_d >> 15) << 31) | ((e_d + 112) << 23) | (m_d << 13),
                None,
                true,
            ),
        );
        for ib in 0..8 {
            // The u32 of signs and scale, little-endian from byte 66 + 4 * ib.
            let a0 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (66 + 4 * ib) * ROWS)),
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
            );
            let a1 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (67 + 4 * ib) * ROWS)),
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
            );
            let a2 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (68 + 4 * ib) * ROWS)),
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
            );
            let a3 = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(lanes + (at + (69 + 4 * ib) * ROWS)),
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
            );
            let lo = a0 | (a1 << 8) | (a2 << 16);
            let db = d
                * (T::cast::<i32, D>(a3 >> 4, None, false) + T::full(&[ROWS], D::from_f64(0.5)))
                * T::full(&[ROWS], D::from_f64(0.5));
            let aux = lo | ((a3 & 15) << 24);
            let mut sum = T::zeros::<D>(&[ROWS]);
            for l in 0..4 {
                let q0 = T::cast::<u8, i32>(
                    T::load(
                        w_ptr.add_offsets(lanes + (at + (2 + 8 * ib + 2 * l) * ROWS)),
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
                );
                let q1 = T::cast::<u8, i32>(
                    T::load(
                        w_ptr.add_offsets(lanes + (at + (3 + 8 * ib + 2 * l) * ROWS)),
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
                );
                let g1 = T::cast::<f32, i32>(
                    T::load(
                        grid_ptr.add_offsets(q0),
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
                let g2 = T::cast::<f32, i32>(
                    T::load(
                        grid_ptr.add_offsets(q1),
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
                let s7 = (aux >> (7 * l)) & 127;
                let parity = ((s7 & 1)
                    + ((s7 >> 1) & 1)
                    + ((s7 >> 2) & 1)
                    + ((s7 >> 3) & 1)
                    + ((s7 >> 4) & 1)
                    + ((s7 >> 5) & 1)
                    + ((s7 >> 6) & 1))
                    & 1;
                let bits = s7 | (parity << 7);
                for j in 0..4 {
                    let e = xbase + b * 256 + 32 * ib + 8 * l + j;
                    let x1 = T::load(
                        x_ptr.add_offsets(izeros + (e)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let x2 = T::load(
                        x_ptr.add_offsets(izeros + (e + 4)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    // A set sign bit negates: 1 - 2 * bit.
                    let v1 = ((g1 >> (8 * j)) & 255) * ((izeros + 1) - ((bits >> j) & 1) * 2);
                    let v2 = ((g2 >> (8 * j)) & 255) * ((izeros + 1) - ((bits >> (j + 4)) & 1) * 2);
                    sum = sum
                        + T::cast::<i32, D>(v1, None, false) * x1
                        + T::cast::<i32, D>(v2, None, false) * x2;
                }
            }
            acc = acc + db * sum;
        }
    }
    T::store(
        y_ptr.add_offsets(lanes + (r * N + rb * ROWS)),
        acc,
        None,
        &[],
        None,
        None,
    );
}

// ---------------------------------------------------------------------------
// Load-time layout
// ---------------------------------------------------------------------------

use crate::gguf::quants::Kind;

/// The kinds these kernels read.
pub const KINDS: [Kind; 7] = [
    Kind::Q8_0,
    Kind::Q4K,
    Kind::Q5K,
    Kind::Q6K,
    Kind::IQ3XXS,
    Kind::IQ3S,
    Kind::IQ4XS,
];

/// The codebook a kind's kernel reads, as the op's `grid` parameter: f32 words, the
/// IQ3 grids' entries by their bits and IQ4's values as numbers.
fn codebook(kind: Kind) -> Option<Vec<f32>> {
    use crate::gguf::quants;
    match kind {
        Kind::IQ3S => Some(
            quants::iq3s_grid()
                .iter()
                .map(|&e| f32::from_bits(e))
                .collect(),
        ),
        Kind::IQ3XXS => Some(
            quants::iq3xxs_grid()
                .iter()
                .map(|&e| f32::from_bits(e))
                .collect(),
        ),
        Kind::IQ4XS => Some(
            quants::iq4nl_values()
                .iter()
                .map(|&v| f32::from(v))
                .collect(),
        ),
        _ => None,
    }
}

/// Bytes in one row of `k` elements of `kind`.
///
/// # Panics
/// If `k` does not fill whole blocks of `kind`.
pub fn row_bytes(kind: Kind, k: usize) -> usize {
    let (elems, bytes) = kind.block();
    assert!(
        k.is_multiple_of(elems),
        "a row of {k} elements does not fill {kind:?} blocks of {elems}"
    );
    k / elems * bytes
}

/// f32 words holding [`ggml_rows`]' output for `experts` matrices of `[n, k]`.
pub fn row_words(kind: Kind, experts: usize, n: usize, k: usize) -> usize {
    (experts * n * row_bytes(kind, k)).div_ceil(4)
}

/// Regroups the GGML bytes of `experts` matrices of `[n, k]` (as a GGUF stores them:
/// row after row, each `row_bytes(kind, k)` long) into the layout the kernels read:
/// blocks of [`ROWS`] rows with each byte column's [`ROWS`] bytes adjacent, four bytes to
/// an f32 word (zero-padded to a whole word).
///
/// # Errors
/// If `raw` is not `experts * n` rows long, or `n` is not a multiple of [`ROWS`].
pub fn ggml_rows(
    kind: Kind,
    raw: &[u8],
    experts: usize,
    n: usize,
    k: usize,
) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(
        KINDS.contains(&kind),
        "GGML projections read {KINDS:?}, not {kind:?}"
    );
    let row = row_bytes(kind, k);
    anyhow::ensure!(
        raw.len() == experts * n * row,
        "{kind:?} weights of {experts} x [{n}, {k}] are {} bytes, not {}",
        experts * n * row,
        raw.len()
    );
    anyhow::ensure!(
        n.is_multiple_of(ROWS),
        "{n} rows do not split into blocks of {ROWS}"
    );
    let mut out = vec![0u8; row_words(kind, experts, n, k) * 4];
    for (block, (src, dst)) in raw
        .chunks_exact(row * ROWS)
        .zip(out.chunks_mut(row * ROWS))
        .enumerate()
    {
        let _ = block;
        for (r, bytes) in src.chunks_exact(row).enumerate() {
            for (j, &v) in bytes.iter().enumerate() {
                dst[j * ROWS + r] = v;
            }
        }
    }
    Ok(out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_bits(u32::from_le_bytes(c)))
        .collect())
}

// ---------------------------------------------------------------------------
// Graph-level op
// ---------------------------------------------------------------------------

use std::any::Any;
use std::sync::Arc;

use teeny_core::device::program::ArgVisitor;
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{InputDist, RawPtr, RuntimeOp};

/// Which rows a [`GgmlLinearOp`] computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Routing {
    /// One `[n, k]` matrix; a row of output per row of input.
    Dense,
    /// `experts` matrices, and `top_k` of them per token, named by an ids input
    /// (`[T, >= top_k]`, the expert ids as f32 in the last `top_k` of each row, as a
    /// router's `[weights | ids]` row has them). The output has a row per (token, slot):
    /// `[T * top_k, n]`.
    Experts {
        /// Matrices the weight parameter holds.
        experts: usize,
        /// Experts per token.
        top_k: usize,
        /// Whether a slot reads its token's input row or its own.
        inputs: ExpertInputs,
    },
}

/// The input rows of a routed [`GgmlLinearOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertInputs {
    /// `[T, k]`: every slot of a token reads the token's row (an expert's gate and up
    /// projections).
    PerToken,
    /// `[T * top_k, k]`: each slot reads its own row (an expert's down projection, on
    /// what its gate and up made).
    PerSlot,
}

/// A bias-free projection with GGML-quantised weights. Its input is `[T, k]`, plus the
/// ids for [`Routing::Experts`]; its parameter is [`ggml_rows`]' output (`weight`).
pub struct GgmlLinearOp {
    /// The weights' block quantisation, one of [`KINDS`].
    pub kind: Kind,
    /// Outputs per row.
    pub n: usize,
    /// Reduction width.
    pub k: usize,
    /// Dense or routed.
    pub routing: Routing,
}

impl GgmlLinearOp {
    /// A projection from `k` to `n` over weights of `kind`.
    ///
    /// # Panics
    /// If `kind` is not one of [`KINDS`], `n` is not a multiple of [`ROWS`], `k` does not
    /// fill whole blocks of `kind`, or `top_k` is not in `1..=experts`.
    pub fn new(kind: Kind, n: usize, k: usize, routing: Routing) -> Self {
        assert!(
            KINDS.contains(&kind),
            "GGML projections read {KINDS:?}, not {kind:?}"
        );
        assert!(
            n.is_multiple_of(ROWS),
            "{n} outputs are not a multiple of {ROWS}"
        );
        let _ = row_bytes(kind, k);
        if let Routing::Experts { experts, top_k, .. } = routing {
            assert!(
                top_k > 0 && top_k <= experts,
                "top_k {top_k} is not in 1..={experts}"
            );
        }
        Self {
            kind,
            n,
            k,
            routing,
        }
    }

    fn experts(&self) -> usize {
        match self.routing {
            Routing::Dense => 1,
            Routing::Experts { experts, .. } => experts,
        }
    }

    fn top_k(&self) -> usize {
        match self.routing {
            Routing::Dense => 1,
            Routing::Experts { top_k, .. } => top_k,
        }
    }

    fn per_slot(&self) -> bool {
        matches!(
            self.routing,
            Routing::Experts {
                inputs: ExpertInputs::PerSlot,
                ..
            }
        )
    }
}

impl CustomOp for GgmlLinearOp {
    fn name(&self) -> &str {
        "llm.ggml_linear"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        let rows = if self.per_slot() {
            input_shapes[0][0]
        } else {
            input_shapes[0][0].map(|t| t * self.top_k())
        };
        vec![rows, Some(self.n)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let rows = ROWS as i32;
        let (name, source) = match self.kind {
            Kind::Q8_0 => ("ggml_q8_0_forward", GgmlQ80Forward::<f32>::new(rows).source),
            Kind::Q4K => ("ggml_q4_k_forward", GgmlQ4KForward::<f32>::new(rows).source),
            Kind::Q5K => ("ggml_q5_k_forward", GgmlQ5KForward::<f32>::new(rows).source),
            Kind::Q6K => ("ggml_q6_k_forward", GgmlQ6KForward::<f32>::new(rows).source),
            Kind::IQ3XXS => (
                "ggml_iq3_xxs_forward",
                GgmlIq3XxsForward::<f32>::new(rows).source,
            ),
            Kind::IQ4XS => (
                "ggml_iq4_xs_forward",
                GgmlIq4XsForward::<f32>::new(rows).source,
            ),
            Kind::IQ3S => (
                "ggml_iq3_s_forward",
                GgmlIq3SForward::<f32>::new(rows).source,
            ),
            other => unreachable!("{other:?} is checked in new"),
        };
        Some((
            name.to_string(),
            source,
            "entry_point".to_string(),
            Arc::new(GgmlLinearRuntimeOp {
                kind: self.kind,
                n: self.n,
                k: self.k,
                experts: self.experts(),
                top_k: match self.routing {
                    Routing::Dense => 0,
                    Routing::Experts { top_k, .. } => top_k,
                },
                per_slot: self.per_slot(),
            }),
        ))
    }
}

/// Runtime dispatch for [`GgmlLinearOp`].
pub struct GgmlLinearRuntimeOp {
    kind: Kind,
    n: usize,
    k: usize,
    experts: usize,
    /// 0 for a dense projection.
    top_k: usize,
    /// Each slot reads its own input row.
    per_slot: bool,
}

impl RuntimeOp for GgmlLinearRuntimeOp {
    fn bench_input(&self, slot: usize) -> InputDist {
        match (self.top_k, slot) {
            (0, 1) | (_, 2) => InputDist::Bytes,
            (_, 1) => InputDist::Routing {
                experts: self.experts,
                top_k: self.top_k,
            },
            _ => InputDist::Uniform,
        }
    }

    fn index_slots(&self) -> &'static [usize] {
        if self.top_k > 0 { &[1] } else { &[] }
    }

    fn n_activation_inputs(&self) -> usize {
        if self.top_k > 0 { 2 } else { 1 }
    }

    fn compute_concrete_output_shape(
        &self,
        input_shapes: &[&[usize]],
        _resolved: &[usize],
    ) -> Vec<usize> {
        let rows = if self.per_slot {
            input_shapes[0][0]
        } else {
            input_shapes[0][0] * self.top_k.max(1)
        };
        vec![rows, self.n]
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        let weight = vec![row_words(self.kind, self.experts, self.n, self.k)];
        match codebook(self.kind) {
            Some(grid) => vec![weight, vec![grid.len()]],
            None => vec![weight],
        }
    }

    fn param_names(&self) -> &'static [&'static str] {
        if codebook(self.kind).is_some() {
            &["weight", "grid"]
        } else {
            &["weight"]
        }
    }

    /// The codebook, which the op fills itself: a model loads only the weights.
    fn param_init_data(&self, param_idx: usize) -> Option<Vec<u8>> {
        if param_idx != 1 {
            return None;
        }
        codebook(self.kind).map(|grid| grid.iter().flat_map(|v| v.to_le_bytes()).collect())
    }

    // The weights are read as bytes, four to an element.
    fn check_shapes(
        &self,
        input_shapes: &[&[usize]],
        param_shapes: &[Vec<usize>],
        output_shape: &[usize],
    ) -> Result<(), teeny_core::model::index_range::IndexRangeError> {
        teeny_core::model::index_range::check_launch(input_shapes, param_shapes, output_shape, 4)
    }

    fn overwrites_output(&self) -> bool {
        true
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
        assert_eq!(inputs[0].1[1], self.k, "GGML projection: input width");
        visitor.visit_ptr(inputs[0].0);
        let ids_stride = if self.top_k > 0 {
            let stride = inputs[1].1[1];
            assert!(
                stride >= self.top_k,
                "GGML projection: an ids row of {stride} cannot hold {} ids",
                self.top_k
            );
            visitor.visit_ptr(inputs[1].0);
            stride
        } else {
            // Unread: a dense projection has no ids.
            visitor.visit_ptr(inputs[0].0);
            0
        };
        visitor.visit_ptr(params[0]);
        if codebook(self.kind).is_some() {
            visitor.visit_ptr(params[1]);
        }
        visitor.visit_ptr(output);
        visitor.visit_i32(self.n as i32);
        visitor.visit_i32(self.k as i32);
        visitor.visit_i32(self.top_k as i32);
        visitor.visit_i32(ids_stride as i32);
        // The ids are the last `top_k` of each row.
        visitor.visit_i32(ids_stride.saturating_sub(self.top_k) as i32);
        visitor.visit_i32(i32::from(self.per_slot));
        visitor.visit_i32(self.k as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [(self.n / ROWS) as u32, output_shape[0] as u32, 1]
    }
}

/// A dense projection of `x` (`[T, k]`) to `[T, n]` over weights stored as `kind`: f32
/// through [`crate::models::graph::linear`] (its `weight` is `[n, k]` f32), and any
/// of [`KINDS`] through [`GgmlLinearOp`]. GGUF files keep small tensors (gates, norms'
/// neighbours) in f32 next to quantised ones, so a block takes each tensor's kind.
#[cfg(feature = "qwen4")]
pub fn project(
    x: &teeny_core::graph::SymTensor,
    kind: Kind,
    n: usize,
    k: usize,
) -> teeny_core::graph::SymTensor {
    use crate::models::naming::RecordNamed as _;
    if kind == Kind::F32 {
        crate::models::graph::linear::<f32>(x, k, n)
    } else {
        x.record_named(
            teeny_core::graph::CustomData::new(GgmlLinearOp::new(kind, n, k, Routing::Dense)),
            &[],
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{Kind, ROWS, ggml_rows, row_bytes};

    #[test]
    fn test_rows_put_each_byte_column_of_a_row_block_together() {
        // Two experts of 32 rows of one Q8_0 block (34 bytes): byte j of row r is r + j.
        let row = row_bytes(Kind::Q8_0, 32);
        let raw: Vec<u8> = (0..2 * ROWS)
            .flat_map(|r| (0..row).map(move |j| (r + j) as u8))
            .collect();
        let words = ggml_rows(Kind::Q8_0, &raw, 2, ROWS, 32).unwrap();
        let bytes: Vec<u8> = words
            .iter()
            .flat_map(|w| w.to_bits().to_le_bytes())
            .collect();
        // Byte column 0 of the first block is rows 0..32's first bytes, then column 1.
        assert_eq!(&bytes[..3], &[0, 1, 2]);
        assert_eq!(bytes[ROWS], 1);
        // The second expert's block starts after the first's 32 rows.
        assert_eq!(bytes[row * ROWS], ROWS as u8);
    }

    #[test]
    fn test_rows_refuse_a_ragged_row_count_by_name() {
        let raw = vec![0u8; 16 * row_bytes(Kind::Q8_0, 32)];
        let err = ggml_rows(Kind::Q8_0, &raw, 1, 16, 32)
            .unwrap_err()
            .to_string();
        assert!(err.contains("16 rows"), "{err}");
    }
}
