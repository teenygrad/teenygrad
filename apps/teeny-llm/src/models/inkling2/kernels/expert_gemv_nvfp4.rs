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

//! The NVFP4 expert projection in integer arithmetic.
//!
//! ```text
//! y[s, n] = sum(k) x[token(s), k] * W[expert(s), n, k]
//! ```
//!
//! as [`super::expert_gather_nvfp4`] computes it, but with neither operand in f32
//! inside the reduction:
//!
//! - **Weights are exact int8.** An E2M1 value times two is an integer --
//!   0, ±1, ±2, ±3, ±4, ±6, ±8, ±12 -- so a nibble becomes its weight through a
//!   16-entry integer table, one `vrgather.vv` on RVV, and the half goes into the
//!   block scale at load time. Nothing about the weights is approximated.
//! - **Activations are int8 per 16-element block**, from [`QuantRowsQ8Op`]:
//!   `q = round(x * 127 / amax)` with the block's `amax / 127` kept beside them.
//!   This is the one approximation, at most half a step of 1/127 of the block's
//!   largest value.
//!
//! A 16-element block's products are summed as integers, and the block's two scales
//! are applied once, in f32: the weight block scale (a vector over rows) times the
//! activation block scale (a scalar). With `|w| <= 12` and `|q| <= 127` a block sums
//! to at most 24384, so the integer sum is exact.
//!
//! **Lanes are output rows, not reduction elements.** A program computes [`ROWS`]
//! rows of one expert, and the reduction runs down `k` with one activation per step
//! broadcast across the rows -- a vector-times-scalar multiply-accumulate, with no
//! horizontal reduction anywhere. That needs the weights of [`ROWS`] rows at the
//! same `k` to be adjacent, which [`interleave_row_bytes`] arranges at load time.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// Output rows per program, and the interleave width of the repacked weights.
///
/// The kernel works a byte at a time, in 8-bit lanes for the weights and 16-bit
/// lanes for the sums: 32 rows are one vector register of bytes and two of sums at
/// VLEN=256.
pub const ROWS: usize = 32;

/// Elements per activation block, and per weight scale.
pub const QBLOCK: usize = 16;

/// Quantises each row of `x` to int8 per 16-element block.
///
/// Writes `[q | scales]` per row: the K quantised values, as exact integers in f32
/// elements, then the K/16 block scales `amax / 127`. A block of zeros has scale 0
/// and quantises to zeros.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn quant_rows_q8_forward<T: Triton, D: Float, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    K: i32,
    OUT_STRIDE: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let b = T::program_id(Axis::X);
    let token = T::program_id(Axis::Y);
    let offs = T::arange(0, BLOCK);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let x = T::load(
        x_ptr.add_offsets(offs + (token * K + b * BLOCK)),
        None,
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let amax = T::broadcast_to(T::max(T::abs(x), Some(0), true), &[BLOCK]);
    let one = T::full(&[BLOCK], D::from_f64(1.0));
    let half = T::full(&[BLOCK], D::from_f64(0.5));
    let c127 = T::full(&[BLOCK], D::from_f64(127.0));
    let nonzero = T::gt(amax, zeros);
    let safe = T::where_(nonzero, amax, one);
    let v = x * c127 / safe;
    // Half away from zero: the cast truncates towards zero.
    let r = T::where_(T::lt(v, zeros), v - half, v + half);
    let q = T::cast::<i32, D>(T::cast::<D, i32>(r, None, false), None, false);
    T::store(
        y_ptr.add_offsets(offs + (token * OUT_STRIDE + b * BLOCK)),
        q,
        None,
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(T::zeros::<i32>(&[BLOCK]) + (token * OUT_STRIDE + K + b)),
        T::where_(nonzero, amax / c127, zeros),
        Some(offs.lt(1)),
        &[],
        None,
        None,
    );
}

/// The projection above, over [`ROWS`] rows of one routed expert per program.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn expert_gemv_nvfp4_forward<T: Triton, D: Float, const ROWS: i32>(
    xq_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    s_ptr: InPtr<T::Pointer<u8>>,
    es_ptr: InPtr<T::Pointer<D>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    X_STRIDE: i32,
    SLOTS: i32,
    ES_OFFSET: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
    T::Tensor<u8>: core::ops::BitAnd<u8, Output = T::Tensor<u8>>,
    T::Tensor<u8>: core::ops::Shr<u8, Output = T::Tensor<u8>>,
    T::Tensor<i16>: core::ops::Add<T::Tensor<i16>, Output = T::Tensor<i16>>,
    T::Tensor<i16>: core::ops::Mul<i16, Output = T::Tensor<i16>>,
{
    let rb = T::program_id(Axis::X);
    let slot = T::program_id(Axis::Y);
    let token = slot / TOP_K;
    let which = slot - token * TOP_K;
    let expert = T::load_scalar_f32_as_i32(ids_ptr, token * IDS_STRIDE + IDS_OFFSET + which);

    // The first slot routed to an expert computes every slot routed to it, one after
    // another, so a batch reads that expert's weights from memory once and from cache
    // for the rest; a later slot with the same expert has nothing left to do. With
    // one token the router's choices are distinct and every slot is first.
    let mut first = 1;
    for earlier in 0..slot {
        let t = earlier / TOP_K;
        let id =
            T::load_scalar_f32_as_i32(ids_ptr, t * IDS_STRIDE + IDS_OFFSET + (earlier - t * TOP_K));
        if id == expert {
            first = 0;
        }
    }

    if first == 1 {
        let lanes = T::arange(0, ROWS);
        // The expert's outer scale, with E2M1's half folded in, after the block
        // scale bytes in the same buffer.
        let es = T::load(
            es_ptr.add_offsets(T::zeros::<i32>(&[ROWS]) + (ES_OFFSET + expert)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        );
        // E4M3 block scales: a normal byte's f32 bits are `((b & 0x7F) + 960) << 20`
        // (exponent rebiased from 7 to 127, mantissa moved up); exponent 0 is
        // `m * 2^-9`. Scales are never negative.
        let sub9 = T::full(&[ROWS], D::from_f64(0.001_953_125));

        // E2M1 times two, by code: sign (c >> 3), exponent e and mantissa m in the low
        // three bits. e == 0 is m; otherwise (2 + m) << (e - 1).
        let code = T::arange(0, 16);
        let rest = code & 7;
        let e = rest >> 1;
        let m = rest & 1;
        let normal = m + 2;
        let mag = T::where_(
            e.eq(0),
            m,
            T::where_(e.eq(1), normal, T::where_(e.eq(2), normal * 2, normal * 4)),
        );
        let lut = T::cast::<i32, i8>(
            T::where_((code >> 3).eq(1), T::zeros::<i32>(&[16]) - mag, mag),
            None,
            false,
        );

        // The rows' bytes for byte j are adjacent: [expert][row block][byte][row]. A
        // byte holds a row's elements 2j (low nibble) and 2j + 1 (high nibble).
        let bytes_per_row = K / 2;
        let blocks = K / 16;
        let row_block = expert * (N / ROWS) + rb;
        let wbase = row_block * bytes_per_row * ROWS;
        let sbase = row_block * blocks * ROWS;
        for s in slot..SLOTS {
            let st = s / TOP_K;
            let sid =
                T::load_scalar_f32_as_i32(ids_ptr, st * IDS_STRIDE + IDS_OFFSET + (s - st * TOP_K));
            if sid == expert {
                let xbase = st * X_STRIDE;

                let mut acc = T::zeros::<D>(&[ROWS]);
                for b in 0..blocks {
                    // A block sums to at most 16 * 12 * 127 = 24384, so 16 bits hold it exactly.
                    let mut iacc = T::zeros::<i16>(&[ROWS]);
                    for t in 0..8 {
                        let j = b * 8 + t;
                        let byte = T::load(
                            w_ptr.add_offsets(lanes + (wbase + j * ROWS)),
                            None,
                            None,
                            &[],
                            None,
                            None,
                            None,
                            false,
                        );
                        let lo = T::cast::<u8, i32>(byte & 15u8, None, false);
                        let hi = T::cast::<u8, i32>(byte >> 4u8, None, false);
                        let wl = T::cast::<i8, i16>(T::gather(lut, lo, 0), None, false);
                        let wh = T::cast::<i8, i16>(T::gather(lut, hi, 0), None, false);
                        // Through i8 so the compiler can see both factors are 8-bit and use one
                        // widening multiply-accumulate (vwmacc) instead of extending each weight.
                        let x0 = T::load_scalar_f32_as_i32(xq_ptr, xbase + j * 2) as i8 as i16;
                        let x1 = T::load_scalar_f32_as_i32(xq_ptr, xbase + j * 2 + 1) as i8 as i16;
                        iacc = iacc + wl * x0 + wh * x1;
                    }
                    let sb = T::cast::<u8, i32>(
                        T::load(
                            s_ptr.add_offsets(lanes + (sbase + b * ROWS)),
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
                    ) & 0x7F;
                    let ws = T::where_(
                        sb.lt(8),
                        T::cast::<i32, D>(sb, None, false) * sub9,
                        T::cast::<i32, D>((sb + 960) << 20, None, true),
                    ) * es;
                    let xs = T::load(
                        xq_ptr.add_offsets(T::zeros::<i32>(&[ROWS]) + (xbase + K + b)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    acc = acc
                        + T::cast::<i16, D>(iacc, None, false)
                            * ws
                            * T::cast::<f32, D>(xs, None, false);
                }
                T::store(
                    y_ptr.add_offsets(lanes + (s * N + rb * ROWS)),
                    acc,
                    None,
                    &[],
                    None,
                    None,
                );
            }
        }
    }
}

/// [`expert_gemv_nvfp4_forward`] shaped for a GPU: the same arguments, layout and
/// grid, reading `BB` scale blocks of every row at once.
///
/// The CPU kernel takes a row block's weights a byte column at a time with two scalar
/// activation loads each, which a GPU spends waiting on loads in turn (about 200 us a
/// projection on an RTX 5070 Ti). In the `[byte][row]` layout `BB` blocks of 8 bytes
/// for all [`ROWS`] rows are one contiguous run, so they load together; the E2M1
/// codes decode arithmetically rather than through a table, and each block's integer
/// dot product is summed exactly (small integers in f32) before its scales multiply
/// it, as in the CPU kernel. Only the order the blocks are added in differs.
///
/// `K / 16` must be a multiple of `BB`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn expert_gemv_nvfp4_tiled_forward<T: Triton, D: Float, const ROWS: i32, const BB: i32>(
    xq_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    s_ptr: InPtr<T::Pointer<u8>>,
    es_ptr: InPtr<T::Pointer<D>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    X_STRIDE: i32,
    SLOTS: i32,
    ES_OFFSET: i32,
    lists_ptr: InPtr<T::Pointer<f32>>,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Div<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let rb = T::program_id(Axis::X);
    let slot = T::program_id(Axis::Y);
    let token = slot / TOP_K;
    let which = slot - token * TOP_K;
    let expert = T::load_scalar_f32_as_i32(ids_ptr, token * IDS_STRIDE + IDS_OFFSET + which);

    // As in the CPU kernel: the first slot routed to an expert computes every slot
    // routed to it, so a batch reads the expert's weights once.
    let mut first = 1;
    for earlier in 0..slot {
        let t = earlier / TOP_K;
        let id =
            T::load_scalar_f32_as_i32(ids_ptr, t * IDS_STRIDE + IDS_OFFSET + (earlier - t * TOP_K));
        if id == expert {
            first = 0;
        }
    }

    if first == 1 {
        let lanes = T::arange(0, ROWS);
        let es = T::load(
            es_ptr.add_offsets(T::zeros::<i32>(&[ROWS]) + (ES_OFFSET + expert)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        );
        let es2 = T::broadcast_to(T::expand_dims(es, 0), &[BB, ROWS]);
        // A tile: BB blocks of 8 bytes for every row, byte-major. Element i is byte
        // i / ROWS of the tile, of row i % ROWS.
        let idx = T::arange(0, BB * 8 * ROWS);
        let jt = idx / ROWS;
        // The scales of a tile: block-major, one per (block, row).
        let sidx = T::arange(0, BB * ROWS);
        let bt = sidx / ROWS;
        let sub9 = T::full(&[BB * ROWS], D::from_f64(0.001_953_125));
        let fzero = T::zeros::<f32>(&[BB * 8 * ROWS]);

        let bytes_per_row = K / 2;
        let blocks = K / 16;
        let row_block = expert * (N / ROWS) + rb;
        let wbase = row_block * bytes_per_row * ROWS;
        let sbase = row_block * blocks * ROWS;
        for s in slot..SLOTS {
            let st = s / TOP_K;
            let sid =
                T::load_scalar_f32_as_i32(ids_ptr, st * IDS_STRIDE + IDS_OFFSET + (s - st * TOP_K));
            if sid == expert {
                let xbase = st * X_STRIDE;
                let mut acc = T::zeros::<D>(&[ROWS]);
                for bk in 0..(blocks / BB) {
                    let b0 = bk * BB;
                    let byte = T::cast::<u8, i32>(
                        T::load(
                            w_ptr.add_offsets(idx + (wbase + b0 * 8 * ROWS)),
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
                    // E2M1 times two, by code: codes 0 and 1 are themselves; a code r
                    // of 2..7 is the f32 with bits (r + 254) << 22, which puts r >> 1
                    // in the exponent above 2^1 and r & 1 in the top mantissa bit
                    // (2, 3, 4, 6, 8, 12); bit 3 is the sign. Ten operations a code
                    // where the exponent-by-cases form took seventeen, and the decode
                    // is what bounds this kernel.
                    let lo = byte & 15;
                    let lr = lo & 7;
                    let lmag = T::where_(
                        lr.lt(2),
                        T::cast::<i32, f32>(lr, None, false),
                        T::cast::<i32, f32>((lr + 254) << 22, None, true),
                    );
                    let wl = T::where_(lo.gt(7), fzero - lmag, lmag);
                    let hi = byte >> 4;
                    let hr = hi & 7;
                    let hmag = T::where_(
                        hr.lt(2),
                        T::cast::<i32, f32>(hr, None, false),
                        T::cast::<i32, f32>((hr + 254) << 22, None, true),
                    );
                    let wh = T::where_(hi.gt(7), fzero - hmag, hmag);
                    // Byte j holds elements 2j (low nibble) and 2j + 1 (high nibble).
                    let x0 = T::load(
                        xq_ptr.add_offsets(jt * 2 + (xbase + b0 * 16)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let x1 = T::load(
                        xq_ptr.add_offsets(jt * 2 + (xbase + b0 * 16 + 1)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let prod = wl * x0 + wh * x1;
                    // Each block's dot product, exact: at most 16 * 12 * 127 in size.
                    let dots = T::cast::<f32, D>(
                        T::sum(T::reshape(prod, &[BB, 8, ROWS], false), Some(1), false),
                        None,
                        false,
                    );
                    let sb = T::cast::<u8, i32>(
                        T::load(
                            s_ptr.add_offsets(sidx + (sbase + b0 * ROWS)),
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
                    ) & 0x7F;
                    let ws = T::where_(
                        sb.lt(8),
                        T::cast::<i32, D>(sb, None, false) * sub9,
                        T::cast::<i32, D>((sb + 960) << 20, None, true),
                    );
                    let xs = T::load(
                        xq_ptr.add_offsets(bt + (xbase + K + b0)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let scaled = dots
                        * (T::reshape(ws, &[BB, ROWS], false) * es2)
                        * T::reshape(T::cast::<f32, D>(xs, None, false), &[BB, ROWS], false);
                    acc = acc + T::sum(scaled, Some(0), false);
                }
                T::store(
                    y_ptr.add_offsets(lanes + (s * N + rb * ROWS)),
                    acc,
                    None,
                    &[],
                    None,
                    None,
                );
            }
        }
    }
}

/// [`expert_gemv_nvfp4_tiled_forward`] for a chunk of prompt: the same arguments and
/// result to f32 rounding, with each expert's weights decoded once for all of its
/// slots. Grid: `(N / ROWS, experts)`, against the GEMV's `(N / ROWS, slots)`.
///
/// A chunk of 64 tokens routes about four slots to each expert, and the GEMV decoded
/// the expert's weights again for every one, after a scan of the slots before it:
/// 4 ms a projection, 60% of reading a prompt. Here a program lists its expert's slots
/// (at most [`GEMM_LIST`]: a chunk routes no expert more than one slot a token), and
/// takes them [`GEMM_SLOTS`] at a time. Each trip decodes `BB` scale blocks of every
/// row once, folds the blocks' scales into them, and takes two f32 dots against the
/// slots' activations, scaled by theirs: one for the low nibbles (even elements),
/// one for the high (odd). The sum is the GEMV's in another order.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn expert_gemm_nvfp4_forward<
    T: Triton,
    D: Float,
    const ROWS: i32,
    const MS: i32,
    const LIST: i32,
    const BB: i32,
    const TF32: bool,
>(
    xq_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    s_ptr: InPtr<T::Pointer<u8>>,
    es_ptr: InPtr<T::Pointer<D>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    X_STRIDE: i32,
    SLOTS: i32,
    ES_OFFSET: i32,
    lists_ptr: InPtr<T::Pointer<f32>>,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Div<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
{
    let rb = T::program_id(Axis::X);
    let expert = T::program_id(Axis::Y);

    // The expert's slots, in order, and how many: listed by `route_list` (a scan of
    // the slots here cost 1.1 ms a projection).
    let row = expert * (LIST + 1);
    let c = T::load_scalar_f32_as_i32(lists_ptr, row);
    let lpos = T::arange(0, LIST);
    let list = T::cast::<f32, i32>(
        T::load(
            lists_ptr.add_offsets(lpos + (row + 1)),
            Some(lpos.lt(c)),
            Some(T::zeros::<f32>(&[LIST])),
            &[],
            None,
            None,
            None,
            false,
        ),
        None,
        false,
    );

    let lanes = T::arange(0, ROWS);
    let es = T::load(
        es_ptr.add_offsets(T::zeros::<i32>(&[ROWS]) + (ES_OFFSET + expert)),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    // A tile of weights, byte-major: element i is byte i / ROWS of the tile, of row
    // i % ROWS; its scales, block-major.
    let idx = T::arange(0, BB * 8 * ROWS);
    let fzero = T::zeros::<f32>(&[BB * 8 * ROWS]);
    let sidx = T::arange(0, BB * ROWS);
    let sub9 = T::full(&[BB * ROWS], D::from_f64(0.001_953_125));
    // A tile of activations, `[MS, BB * 8]` flat: slot e / (BB * 8), byte q of the
    // tile, in block q / 8.
    let e = T::arange(0, MS * BB * 8);
    let si = e / (BB * 8);
    let q = e - si * (BB * 8);
    let qb = q / 8;
    let mpos = T::arange(0, MS);
    let xz = T::zeros::<f32>(&[MS * BB * 8]);
    let o = T::arange(0, MS * ROWS);
    let oi = o / ROWS;

    let blocks = K / 16;
    let row_block = expert * (N / ROWS) + rb;
    let wbase = row_block * (K / 2) * ROWS;
    let sbase = row_block * blocks * ROWS;
    for g in 0..((c + MS - 1) / MS) {
        let slots = T::gather(list, mpos + g * MS, 0);
        let xrow = T::gather(slots, si, 0) / TOP_K * X_STRIDE;
        let xused = (si + g * MS).lt(c);
        let mut acc = T::zeros::<D>(&[MS, ROWS]);
        for bk in 0..(blocks / BB) {
            let b0 = bk * BB;
            let byte = T::cast::<u8, i32>(
                T::load(
                    w_ptr.add_offsets(idx + (wbase + b0 * 8 * ROWS)),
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
            // E2M1 times two as f32 bits; see the GEMV.
            let lo = byte & 15;
            let lr = lo & 7;
            let lmag = T::where_(
                lr.lt(2),
                T::cast::<i32, f32>(lr, None, false),
                T::cast::<i32, f32>((lr + 254) << 22, None, true),
            );
            let wl = T::where_(lo.gt(7), fzero - lmag, lmag);
            let hi = byte >> 4;
            let hr = hi & 7;
            let hmag = T::where_(
                hr.lt(2),
                T::cast::<i32, f32>(hr, None, false),
                T::cast::<i32, f32>((hr + 254) << 22, None, true),
            );
            let wh = T::where_(hi.gt(7), fzero - hmag, hmag);
            // The blocks' scales, folded into their weights.
            let sb = T::cast::<u8, i32>(
                T::load(
                    s_ptr.add_offsets(sidx + (sbase + b0 * ROWS)),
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
            ) & 0x7F;
            let ws = T::where_(
                sb.lt(8),
                T::cast::<i32, D>(sb, None, false) * sub9,
                T::cast::<i32, D>((sb + 960) << 20, None, true),
            );
            // The block scale alone: an E2M1 code times an E4M3 scale has at most seven
            // significant bits, so the folded weights stay exact in TF32. The expert's
            // scale, any f32, multiplies the sums instead.
            let ws3 = T::broadcast_to(T::expand_dims(T::reshape(ws, &[BB, ROWS], false), 1), &[BB, 8, ROWS]);
            let wl2 = T::reshape(T::reshape(T::cast::<f32, D>(wl, None, false), &[BB, 8, ROWS], false) * ws3, &[BB * 8, ROWS], false);
            let wh2 = T::reshape(T::reshape(T::cast::<f32, D>(wh, None, false), &[BB, 8, ROWS], false) * ws3, &[BB * 8, ROWS], false);
            // The slots' activations for the even and odd elements, each times its
            // block's scale.
            let xoff = xrow + (q - qb * 8) * 2 + qb * 16 + b0 * 16;
            let xs = T::load(
                xq_ptr.add_offsets(xrow + qb + (K + b0)),
                Some(xused),
                Some(xz),
                &[],
                None,
                None,
                None,
                false,
            );
            let x0 = T::load(xq_ptr.add_offsets(xoff), Some(xused), Some(xz), &[], None, None, None, false) * xs;
            let x1 = T::load(xq_ptr.add_offsets(xoff + 1), Some(xused), Some(xz), &[], None, None, None, false) * xs;
            let xt0 = T::reshape(T::cast::<f32, D>(x0, None, false), &[MS, BB * 8], false);
            let xt1 = T::reshape(T::cast::<f32, D>(x1, None, false), &[MS, BB * 8], false);
            // TF32 on tensor cores rounds only the activations times their block
            // scales (relative 2^-11, below the bf16 KV cache's own rounding); IEEE is
            // exact to f32 rounding order, and half again as slow.
            if TF32 {
                acc = T::dot::<D, D>(xt0, wl2, Some(acc), InputPrecision::TF32, None);
                acc = T::dot::<D, D>(xt1, wh2, Some(acc), InputPrecision::TF32, None);
            } else {
                acc = T::dot::<D, D>(xt0, wl2, Some(acc), InputPrecision::IEEE, None);
                acc = T::dot::<D, D>(xt1, wh2, Some(acc), InputPrecision::IEEE, None);
            }
        }
        acc = acc * T::broadcast_to(T::expand_dims(es, 0), &[MS, ROWS]);
        let orow = T::gather(slots, oi, 0);
        T::store(
            y_ptr.add_offsets(orow * N + (o - oi * ROWS) + rb * ROWS),
            T::reshape(acc, &[MS * ROWS], false),
            Some((oi + g * MS).lt(c)),
            &[],
            None,
            None,
        );
    }
}

/// Slots [`expert_gemm_nvfp4_forward`] takes at a time, the dots' rows.
pub const GEMM_SLOTS: usize = 16;

/// The most routed slots a launch runs the per-slot kernel for: eight tokens' eight,
/// a speculative step's most.
pub const GEMV_MAX_SLOTS: usize = 64;

/// The most slots [`expert_gemm_nvfp4_forward`] takes for one expert, as
/// [`super::route_list`] lists them.
pub const GEMM_LIST: usize = super::route_list::ROUTE_LIST;

/// Whether [`expert_gemm_nvfp4_forward`] takes its dots in TF32 on tensor cores:
/// `INKLING2_CUDA_GEMM_TF32=1`. Off, the dots are IEEE f32, equal to the GEMV up to the
/// order of the sums. TF32 reads a prompt a third faster (197 tokens a second against
/// 151 on an RTX 5070 Ti + RTX 5060) but rounds the activations to eleven bits, which
/// changed a greedy reply after about 40 tokens.
pub fn gemm_tf32() -> bool {
    std::env::var("INKLING2_CUDA_GEMM_TF32").is_ok_and(|v| v == "1")
}

/// Whether the NVFP4 expert projection takes a third input, each expert's slots as
/// [`super::route_list::RouteListOp`] lists them: on CUDA, where both its kernels
/// read it ([`expert_gemm_nvfp4_forward`] for prompt chunks).
pub fn expert_lists() -> bool {
    !vnni_experts() && crate::kernels::linear::cuda_tiled_linears()
}

/// The scale blocks [`expert_gemv_nvfp4_tiled_forward`] reads at once for `k` inputs:
/// the largest power of two up to 8 that divides `k / 16`.
pub fn nvfp4_tile_blocks(k: usize) -> usize {
    let blocks = k / QBLOCK;
    [8, 4, 2, 1].into_iter().find(|bb| blocks.is_multiple_of(*bb)).unwrap_or(1)
}

/// [`expert_gemv_nvfp4_forward`] with each 16-element block as one int8 `T::dot`,
/// for targets whose teenyc lowers that to VNNI (`vpdpbusd`).
///
/// Same arguments and the same exact integer arithmetic; only the weights' layout
/// differs ([`vnni_interleave`]). vpdpbusd multiplies four bytes per 32-bit lane, so
/// a lane must hold four elements of one row. A block of [`ROWS`] rows and 16
/// elements is stored as `[2][ROWS][4]` bytes whose low nibbles are elements 0-3 and
/// 8-11 of each row and whose high nibbles are 4-7 and 12-15: `byte & 15` and
/// `byte >> 4` are each two packed chunks with no interleaving; concatenated, the
/// block is one K = 16 dot against its activations reordered the same way in
/// registers. The transpose and reshape that make the weights the dot's
/// `[16, ROWS]` operand fold away in the lowering.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn expert_gemv_nvfp4_vnni_forward<T: Triton, D: Float, const ROWS: i32>(
    xq_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<u8>>,
    s_ptr: InPtr<T::Pointer<u8>>,
    es_ptr: InPtr<T::Pointer<D>>,
    ids_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    N: i32,
    K: i32,
    TOP_K: i32,
    IDS_STRIDE: i32,
    IDS_OFFSET: i32,
    X_STRIDE: i32,
    SLOTS: i32,
    ES_OFFSET: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
    T::Pointer<u8>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<u8>>>,
    T::Tensor<u8>: core::ops::BitAnd<u8, Output = T::Tensor<u8>>,
    T::Tensor<u8>: core::ops::Shr<u8, Output = T::Tensor<u8>>,
{
    let rb = T::program_id(Axis::X);
    let slot = T::program_id(Axis::Y);
    let token = slot / TOP_K;
    let which = slot - token * TOP_K;
    let expert = T::load_scalar_f32_as_i32(ids_ptr, token * IDS_STRIDE + IDS_OFFSET + which);

    // As in expert_gemv_nvfp4_forward: the first slot routed to an expert computes
    // every slot routed to it.
    let mut first = 1;
    for earlier in 0..slot {
        let t = earlier / TOP_K;
        let id =
            T::load_scalar_f32_as_i32(ids_ptr, t * IDS_STRIDE + IDS_OFFSET + (earlier - t * TOP_K));
        if id == expert {
            first = 0;
        }
    }

    if first == 1 {
        let lanes = T::arange(0, ROWS);
        let es = T::load(
            es_ptr.add_offsets(T::zeros::<i32>(&[ROWS]) + (ES_OFFSET + expert)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        );
        // An E4M3 byte's low seven bits shifted to bit 20 are an f32 exactly 2^-120 times
        // its value, subnormals included (both keep the same mantissa and the exponent
        // bias differs by 120). The factor goes into the expert scale once; powers of
        // two multiply exactly, so `ws` is bit for bit what the select below gave.
        let es120 = es * T::full(&[ROWS], D::from_f64(1.329_227_995_784_916e36));

        // E2M1 times two, by code, as an int8 table (see expert_gemv_nvfp4_forward).
        let code = T::arange(0, 16);
        let rest = code & 7;
        let e = rest >> 1;
        let m = rest & 1;
        let normal = m + 2;
        let mag = T::where_(
            e.eq(0),
            m,
            T::where_(e.eq(1), normal, T::where_(e.eq(2), normal * 2, normal * 4)),
        );
        let lut = T::cast::<i32, i8>(
            T::where_((code >> 3).eq(1), T::zeros::<i32>(&[16]) - mag, mag),
            None,
            false,
        );

        // A block of ROWS rows and 16 elements is ROWS * 8 bytes.
        let block_bytes = ROWS * 8;
        let bytes = T::arange(0, ROWS * 8);
        let k16 = T::arange(0, 16);
        let blocks = K / 16;
        let row_block = expert * (N / ROWS) + rb;
        let wbase = row_block * blocks * block_bytes;
        let sbase = row_block * blocks * ROWS;
        for s in slot..SLOTS {
            let st = s / TOP_K;
            let sid =
                T::load_scalar_f32_as_i32(ids_ptr, st * IDS_STRIDE + IDS_OFFSET + (s - st * TOP_K));
            if sid == expert {
                let xbase = st * X_STRIDE;
                let mut acc = T::zeros::<D>(&[ROWS]);
                for b in 0..blocks {
                    // [2][row][4] bytes: low nibbles are elements {0-3, 8-11} of each
                    // row, high nibbles {4-7, 12-15}.
                    let wb = T::load(
                        w_ptr.add_offsets(bytes + (wbase + b * block_bytes)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let wlo = T::gather(lut, T::cast::<u8, i32>(wb & 15u8, None, false), 0);
                    let whi = T::gather(lut, T::cast::<u8, i32>(wb >> 4u8, None, false), 0);
                    // Chunks in the order {0-3, 8-11} (low nibbles) then {4-7, 12-15}
                    // (high), as [4][row][4], then the dot's [16, ROWS].
                    // Concatenated flat: teenyc's front end mis-shapes a cat of 3-D
                    // tensors.
                    let w = T::reshape(T::cat(wlo, whi, false), &[4, ROWS, 4], false);
                    let w = T::reshape(T::trans(w, &[0, 2, 1]), &[16, ROWS], false);

                    // The block's 16 quantised activations (exact integers in f32), one
                    // contiguous load, reordered in registers to match: [g][h][i] to
                    // [h][g][i].
                    let xq = T::load(
                        xq_ptr.add_offsets(k16 + (xbase + b * 16)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    let xi = T::cast::<i32, i8>(T::cast::<f32, i32>(xq, None, false), None, false);
                    let x = T::reshape(
                        T::trans(T::reshape(xi, &[2, 2, 4], false), &[1, 0, 2]),
                        &[1, 16],
                        false,
                    );

                    // An explicit i32 accumulator: without one the dot accumulates in its
                    // input type.
                    let dot = T::dot::<i8, i32>(
                        x,
                        w,
                        Some(T::zeros::<i32>(&[1, ROWS])),
                        InputPrecision::IEEE,
                        None,
                    );
                    let iacc = T::reshape(dot, &[ROWS], false);

                    let sb = T::cast::<u8, i32>(
                        T::load(
                            s_ptr.add_offsets(lanes + (sbase + b * ROWS)),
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
                    ) & 0x7F;
                    let ws = T::cast::<i32, D>(sb << 20, None, true) * es120;
                    let xs = T::load(
                        xq_ptr.add_offsets(T::zeros::<i32>(&[ROWS]) + (xbase + K + b)),
                        None,
                        None,
                        &[],
                        None,
                        None,
                        None,
                        false,
                    );
                    acc = acc
                        + T::cast::<i32, D>(iacc, None, false)
                            * ws
                            * T::cast::<f32, D>(xs, None, false);
                }
                T::store(
                    y_ptr.add_offsets(lanes + (s * N + rb * ROWS)),
                    acc,
                    None,
                    &[],
                    None,
                    None,
                );
            }
        }
    }
}

/// Re-lays [`interleave_row_bytes`]'s NVFP4 weights (`[experts, n / ROWS, k / 2,
/// ROWS]` bytes, four to a word; byte `j` of a row holds elements `2j` low and
/// `2j + 1` high) for [`expert_gemv_nvfp4_vnni_forward`]: per row block and 16-element
/// block `kb`, `[2][ROWS][4]` bytes where byte `(g, r, i)` holds element
/// `16 kb + 8 g + i` of row `r` in its low nibble and element `16 kb + 8 g + 4 + i`
/// in its high one.
pub fn vnni_interleave(words: &[f32], experts: usize, n: usize, k: usize) -> Vec<f32> {
    let row_bytes = k / 2;
    assert_eq!(k % QBLOCK, 0, "vnni interleave: {k} is not a multiple of {QBLOCK}");
    assert_eq!(n % ROWS, 0, "vnni interleave: {n} rows are not a multiple of {ROWS}");
    assert_eq!(words.len() * 4, experts * n * row_bytes, "vnni interleave: size");
    let src: Vec<u8> = words.iter().flat_map(|w| w.to_bits().to_le_bytes()).collect();
    let mut out = vec![0u8; src.len()];
    let block = ROWS * row_bytes; // one row block of format 2
    // Element `e` of row `r` in a format-2 row block.
    let code = |src: &[u8], r: usize, e: usize| {
        let byte = src[(e / 2) * ROWS + r];
        if e % 2 == 0 { byte & 15 } else { byte >> 4 }
    };
    for (dst, src) in out.chunks_exact_mut(block).zip(src.chunks_exact(block)) {
        for kb in 0..k / QBLOCK {
            for g in 0..2 {
                for r in 0..ROWS {
                    for i in 0..4 {
                        let e = 16 * kb + 8 * g + i;
                        dst[kb * ROWS * 8 + (g * ROWS + r) * 4 + i] =
                            code(src, r, e) | (code(src, r, e + 4) << 4);
                    }
                }
            }
        }
    }
    out.chunks_exact(4)
        .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect()
}

/// Whether the NVFP4 expert projection is [`expert_gemv_nvfp4_vnni_forward`] rather
/// than [`expert_gemv_nvfp4_forward`]: on x86, whose teenyc lowers its int8 dot to
/// VNNI, unless `INKLING2_VNNI_EXPERTS=0`.
///
/// Both are exact and give identical output. On a Core Ultra X9 388H the VNNI one is
/// about 13% faster reading a prompt and 5% faster generating. On an x86 CPU
/// without VNNI the dot falls back to generic vector code, still exact.
///
/// On an Intel GPU the layout suits teeny-xpu's SYCL kernel too, whose lanes then read a
/// word each rather than a byte; there it follows the SYCL switch.
pub fn vnni_experts() -> bool {
    if cfg!(all(feature = "xpu", not(feature = "x86"))) {
        return crate::kernels::linear::xpu_sycl_linears()
            && std::env::var("INKLING2_VNNI_EXPERTS").map_or(true, |v| v != "0");
    }
    cfg!(feature = "x86") && std::env::var("INKLING2_VNNI_EXPERTS").map_or(true, |v| v != "0")
}

/// Words in [`byte_scale_rows`]'s buffer: the block scale bytes four to a word, then
/// one f32 per expert.
pub fn byte_scale_words(experts: usize, n: usize, k: usize) -> usize {
    experts * n * (k / QBLOCK) / 4 + experts
}

/// The scale buffer [`expert_gemv_nvfp4_forward`] reads: the E4M3 block scale bytes
/// (`[experts, n, k / 16]`, one value per byte) interleaved by blocks of [`ROWS`]
/// rows as the weights are, four to a word, then each expert's outer scale times
/// E2M1's half (`scale2[e] * 0.5`).
///
/// A byte a block instead of the folded f32's four: a third of every NVFP4 expert's
/// bytes, read once a token in decode and once at every load.
pub fn byte_scale_rows(
    bytes: &[f32],
    scale2: &[f32],
    experts: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let blocks = k / QBLOCK;
    assert_eq!(bytes.len(), experts * n * blocks, "byte scales: size");
    assert_eq!(
        scale2.len(),
        experts,
        "byte scales: one outer scale per expert"
    );
    let mut out = interleave_row_bytes(
        &super::super::weights::pack_rows(bytes, blocks),
        experts,
        n,
        blocks,
        ROWS,
    );
    out.truncate(experts * n * blocks / 4);
    out.extend(scale2.iter().map(|s| s * 0.5));
    out
}

/// Interleaves the packed NVFP4 bytes of `[experts, n]` rows, `row_bytes` each and
/// stored four to an f32 word, by blocks of `rows` rows, so the `rows` bytes at each
/// byte column are adjacent: `[experts, n / rows, row_bytes, rows]` bytes, again four
/// to a word.
///
/// This is the layout [`expert_gemv_nvfp4_forward`] reads with one contiguous byte
/// load per column.
pub fn interleave_row_bytes(
    words: &[f32],
    experts: usize,
    n: usize,
    row_bytes: usize,
    rows: usize,
) -> Vec<f32> {
    let row_words = row_bytes.div_ceil(4);
    assert_eq!(
        words.len(),
        experts * n * row_words,
        "interleave bytes: size"
    );
    assert_eq!(
        n % rows,
        0,
        "interleave bytes: {n} rows do not split into blocks of {rows}"
    );
    // Every row's bytes once, so the transposition below is plain indexing. This
    // runs over the whole checkpoint at load, so it is written for speed.
    let src: Vec<u8> = words
        .iter()
        .flat_map(|w| w.to_bits().to_le_bytes())
        .collect();
    let row_stride = row_words * 4;
    let mut out = vec![0u8; (experts * n * row_bytes).div_ceil(4) * 4];
    for (block, dst) in out[..experts * n * row_bytes]
        .chunks_exact_mut(row_bytes * rows)
        .enumerate()
    {
        let first_row = block * rows;
        for r in 0..rows {
            let row = &src[(first_row + r) * row_stride..][..row_bytes];
            for (b, v) in row.iter().enumerate() {
                dst[b * rows + r] = *v;
            }
        }
    }
    out.chunks_exact(4)
        .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect()
}

/// Interleaves `rows`-row blocks of `[experts, n, width]` so the `rows` values at
/// each column are adjacent: `[experts, n / rows, width, rows]`.
///
/// Applied to the folded scales, this is the layout [`expert_gemv_nvfp4_forward`]
/// reads with one contiguous load per block; the weights take
/// [`interleave_row_bytes`].
pub fn interleave_rows(
    src: &[f32],
    experts: usize,
    n: usize,
    width: usize,
    rows: usize,
) -> Vec<f32> {
    assert_eq!(src.len(), experts * n * width, "interleave: size");
    assert_eq!(
        n % rows,
        0,
        "interleave: {n} rows do not split into blocks of {rows}"
    );
    let mut out = vec![0.0f32; src.len()];
    for e in 0..experts {
        for rb in 0..n / rows {
            for j in 0..width {
                for r in 0..rows {
                    let from = (e * n + rb * rows + r) * width + j;
                    let to = ((e * (n / rows) + rb) * width + j) * rows + r;
                    out[to] = src[from];
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Graph-level ops
// ---------------------------------------------------------------------------

use core::marker::PhantomData;
use std::any::Any;
use std::sync::Arc;
use teeny_core::device::program::ArgVisitor;
use teeny_core::dtype::FloatBytes;
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};

/// Quantises `[T, k]` to the `[T, k + k / 16]` that [`ExpertGemvNvfp4Op`] reads.
pub struct QuantRowsQ8Op<D: FloatBytes + Send + Sync + 'static> {
    /// Row width.
    pub k: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> QuantRowsQ8Op<D> {
    /// Quantises rows of `k`, which must be a multiple of 16.
    pub fn new(k: usize) -> Self {
        assert_eq!(k % QBLOCK, 0, "q8 rows: {k} is not a multiple of {QBLOCK}");
        Self {
            k,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for QuantRowsQ8Op<D> {
    fn name(&self) -> &str {
        "llm.quant_rows_q8"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.k + self.k / QBLOCK)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = QuantRowsQ8Forward::<D>::new(QBLOCK as i32);
        Some((
            "quant_rows_q8_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(QuantRowsQ8RuntimeOp::<D> {
                k: self.k,
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`QuantRowsQ8Op`].
pub struct QuantRowsQ8RuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    k: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for QuantRowsQ8RuntimeOp<D> {
    /// Every output element is stored: the grid covers the output and each program
    /// writes its whole masked range, so the buffer needs no zeroing first.
    fn writes_whole_output(&self) -> bool {
        true
    }

    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
    }

    fn pack_args(
        &self,
        inputs: &[(RawPtr, &[usize])],
        _params: &[RawPtr],
        output: RawPtr,
        _output_shape: &[usize],
        _output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        assert_eq!(inputs[0].1[1], self.k, "q8 rows: input width");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.k as i32);
        visitor.visit_i32((self.k + self.k / QBLOCK) as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [(self.k / QBLOCK) as u32, output_shape[0] as u32, 1]
    }
}

/// The integer NVFP4 expert projection. Inputs are the `[T, k + k / 16]` from
/// [`QuantRowsQ8Op`] and the router's packed `[T, >= 2 * top_k]` row; the output is
/// `[T * top_k, n]`, as [`super::expert_gather_nvfp4::ExpertGatherNvfp4Op`]'s is.
pub struct ExpertGemvNvfp4Op<D: FloatBytes + Send + Sync + 'static> {
    /// Experts the parameter holds.
    pub experts: usize,
    /// Outputs per expert row.
    pub n: usize,
    /// Reduction width.
    pub k: usize,
    /// Experts firing per token.
    pub top_k: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> ExpertGemvNvfp4Op<D> {
    /// A projection over `experts` planes of `[n, k]`, with `top_k` slots per token.
    pub fn new(experts: usize, n: usize, k: usize, top_k: usize) -> Self {
        assert!(
            top_k > 0 && top_k <= experts,
            "expert gemv: top_k out of range"
        );
        assert_eq!(
            n % ROWS,
            0,
            "expert gemv: {n} rows are not a multiple of {ROWS}"
        );
        assert_eq!(
            k % QBLOCK,
            0,
            "expert gemv: {k} is not a multiple of {QBLOCK}"
        );
        Self {
            experts,
            n,
            k,
            top_k,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for ExpertGemvNvfp4Op<D> {
    fn name(&self) -> &str {
        "llm.expert_gemv_nvfp4"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0].map(|t| t * self.top_k), Some(self.n)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let (name, source) = if vnni_experts() {
            (
                "expert_gemv_nvfp4_vnni_forward",
                ExpertGemvNvfp4VnniForward::<D>::new(ROWS as i32).source,
            )
        } else if crate::kernels::linear::cuda_tiled_linears() {
            (
                "expert_gemv_nvfp4_tiled_forward",
                ExpertGemvNvfp4TiledForward::<D>::new(ROWS as i32, nvfp4_tile_blocks(self.k) as i32)
                    .source,
            )
        } else {
            (
                "expert_gemv_nvfp4_forward",
                ExpertGemvNvfp4Forward::<D>::new(ROWS as i32).source,
            )
        };
        Some((
            name.to_string(),
            source,
            "entry_point".to_string(),
            Arc::new(ExpertGemvNvfp4RuntimeOp::<D> {
                experts: self.experts,
                n: self.n,
                k: self.k,
                top_k: self.top_k,
                // Prompt chunks batch each expert's slots on CUDA, unless
                // INKLING2_CUDA_GEMM=0.
                gemm: expert_lists() && std::env::var("INKLING2_CUDA_GEMM").map_or(true, |v| v != "0"),
                native_gemm: native_gemm(self.n),
                lists: expert_lists(),
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`ExpertGemvNvfp4Op`].
pub struct ExpertGemvNvfp4RuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    experts: usize,
    n: usize,
    k: usize,
    top_k: usize,
    /// Whether prompt chunks run [`expert_gemm_nvfp4_forward`] (on CUDA).
    gemm: bool,
    /// Whether they run it as teeny-cuda's kernel, which takes [`NATIVE_GEMM_ROWS`]
    /// rows a program rather than [`ROWS`].
    native_gemm: bool,
    /// Whether the op takes the slot lists ([`expert_lists`]).
    lists: bool,
    _phantom: PhantomData<D>,
}

/// Rows of weights a program of teeny-cuda's prompt kernel (`native/expert_gemm_nvfp4.cu`)
/// takes: four row blocks, so each slot's activations are read once for 128 rows.
pub const NATIVE_GEMM_ROWS: usize = 4 * ROWS;

/// Whether a prompt chunk's projection of `n` rows runs teeny-cuda's kernel: on CUDA,
/// with the batched kernel on, for whole programs of rows, and the kernel built.
/// `INKLING2_CUDA_NATIVE=0` keeps Triton's.
fn native_gemm(n: usize) -> bool {
    if !cfg!(feature = "cuda")
        || !expert_lists()
        || std::env::var("INKLING2_CUDA_GEMM").is_ok_and(|v| v == "0")
        || std::env::var("INKLING2_CUDA_NATIVE").is_ok_and(|v| v == "0")
        || !n.is_multiple_of(NATIVE_GEMM_ROWS)
    {
        return false;
    }
    #[cfg(feature = "cuda")]
    {
        // The kernel reads lists of 128 slots, a chunk of 128 tokens.
        GEMM_LIST == 128 && teeny_cuda::native::kernel("expert_gemm_nvfp4").is_ok()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Output rows above which a launch is a prompt chunk rather than one decoded token:
/// a token's eight routed slots, in both the gate-and-up projection and the down one.
#[cfg(all(feature = "xpu", not(feature = "x86")))]
const PROMPT_ROWS: usize = 8;

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for ExpertGemvNvfp4RuntimeOp<D> {
    /// On CUDA, teeny-cuda's hand-written kernel (`native/expert_gemv_nvfp4.cu`): the
    /// tiled kernel's arguments and grid, decoding four codes with three byte permutes
    /// and multiplying them in one dp4a. `INKLING2_CUDA_NATIVE=0` keeps Triton's.
    #[cfg(feature = "cuda")]
    fn native_library(&self) -> Option<std::path::PathBuf> {
        if !self.lists || std::env::var("INKLING2_CUDA_NATIVE").is_ok_and(|v| v == "0") {
            return None;
        }
        match teeny_cuda::native::kernel("expert_gemv_nvfp4") {
            Ok(path) => Some(path),
            Err(e) => {
                eprintln!("expert_gemv_nvfp4: {e:#}; using Triton's");
                None
            }
        }
    }

    fn alternate_kernel(&self) -> Option<(String, String)> {
        self.gemm.then(|| {
            (
                "expert_gemm_nvfp4_forward".to_string(),
                ExpertGemmNvfp4Forward::<D>::new(
                    ROWS as i32,
                    GEMM_SLOTS as i32,
                    GEMM_LIST as i32,
                    nvfp4_tile_blocks(self.k) as i32,
                    gemm_tf32(),
                ).source,
            )
        })
    }

    /// The batched kernel for a chunk of prompt: more slots than a speculative step's
    /// eight tokens route. A speculative step keeps the per-slot kernel so each of
    /// its tokens' sums is the same as decoding it alone, and its greedy output the
    /// same as that decoding's.
    fn prefer_alternate(&self, output_shape: &[usize]) -> bool {
        self.gemm && output_shape[0] > GEMV_MAX_SLOTS
    }

    /// On CUDA, teeny-cuda's `native/expert_gemm_nvfp4.cu` for a prompt chunk: the
    /// batched kernel's arguments and grid on int8 tensor cores, each 16-element block
    /// an exact integer product as in decode, where the Triton kernel took f32 (or,
    /// with `INKLING2_CUDA_GEMM_TF32=1`, TF32) dots on the CUDA cores.
    /// `INKLING2_CUDA_NATIVE=0` keeps Triton's.
    #[cfg(feature = "cuda")]
    fn alternate_native_library(&self) -> Option<std::path::PathBuf> {
        if !self.native_gemm {
            return None;
        }
        match teeny_cuda::native::kernel("expert_gemm_nvfp4") {
            Ok(path) => Some(path),
            Err(e) => {
                eprintln!("expert_gemm_nvfp4: {e:#}; using Triton's");
                None
            }
        }
    }

    fn n_activation_inputs(&self) -> usize {
        2 + usize::from(self.lists)
    }

    /// One row per (token, slot): `top_k` times the input's rows, which a graph that
    /// leaves the token count unknown cannot say until the rows are known.
    fn compute_concrete_output_shape(
        &self,
        input_shapes: &[&[usize]],
        _resolved: &[usize],
    ) -> Vec<usize> {
        vec![input_shapes[0][0] * self.top_k, self.n]
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        // The same element counts as the row-major gather's, interleaved by
        // `interleave_rows` at load time; the scales also carry E2M1's factor of 1/2.
        vec![
            vec![self.experts, self.n, self.k / 8],
            vec![byte_scale_words(self.experts, self.n, self.k)],
        ]
    }

    fn param_names(&self) -> &'static [&'static str] {
        // The VNNI kernel reads the same bytes in another order (`vnni_interleave`).
        if vnni_experts() {
            &["weight_vnni", "byte_scale_rows"]
        } else {
            &["weight_rows", "byte_scale_rows"]
        }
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
        let x_stride = self.k + self.k / QBLOCK;
        assert_eq!(
            inputs[0].1[1], x_stride,
            "expert gemv: quantised input width"
        );
        let ids_stride = inputs[1].1[1];
        assert!(
            ids_stride >= self.top_k,
            "expert gemv: router row of {ids_stride} cannot hold {} ids",
            self.top_k
        );
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        // The block scale bytes, then the per-expert scales after them.
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(inputs[1].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.n as i32);
        visitor.visit_i32(self.k as i32);
        visitor.visit_i32(self.top_k as i32);
        visitor.visit_i32(ids_stride as i32);
        // The ids sit after the weights in the router's packed row.
        visitor.visit_i32((ids_stride - self.top_k) as i32);
        visitor.visit_i32(x_stride as i32);
        visitor.visit_i32(output_shape[0] as i32);
        visitor.visit_i32((self.experts * self.n * (self.k / QBLOCK) / 4) as i32);
        if self.lists {
            visitor.visit_ptr(inputs[2].0);
        }

    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        if self.prefer_alternate(output_shape) {
            // The batched kernel: a program per row block and expert.
            assert!(
                output_shape[0] <= GEMM_LIST * 8,
                "expert gemm: {} routed slots, more than a chunk of {GEMM_LIST} tokens",
                output_shape[0]
            );
            if self.native_gemm {
                // A block per 16 slots of an expert's list, as many as a list holds.
                return [(self.n / NATIVE_GEMM_ROWS) as u32, self.experts as u32, (GEMM_LIST / 16) as u32];
            }
            return [(self.n / ROWS) as u32, self.experts as u32, 1];
        }
        [(self.n / ROWS) as u32, output_shape[0] as u32, 1]
    }

    /// On an Intel GPU, the hand-written SYCL kernel (teeny-xpu's
    /// `sycl/expert_gemv_nvfp4.cpp`): the same parameters, grid and arithmetic.
    /// `INKLING2_XPU_SYCL=0` keeps the Triton kernel.
    /// The SYCL kernel writes every output element, so the buffer needs no zeroing.
    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn writes_whole_output(&self) -> bool {
        self.native_library().is_some()
    }

    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn native_library(&self) -> Option<std::path::PathBuf> {
        if std::env::var("INKLING2_XPU_SYCL").is_ok_and(|v| v == "0") {
            return None;
        }
        let name = if vnni_experts() { "expert_gemv_nvfp4_vnni" } else { "expert_gemv_nvfp4" };
        match teeny_xpu::native::kernel(name) {
            Ok(dir) => Some(dir),
            Err(e) => {
                eprintln!("expert_gemv_nvfp4: SYCL kernel unavailable, using Triton's: {e:#}");
                None
            }
        }
    }

    /// For a prompt chunk, `sycl/expert_gemv_nvfp4_vnni_many.cpp`: it decodes each
    /// weight word once for every slot routed to the expert, where the decode kernel
    /// (tuned for one token's eight slots) decodes it once per slot.
    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn alternate_native_library(&self) -> Option<std::path::PathBuf> {
        if !vnni_experts() || self.native_library().is_none() {
            return None;
        }
        match teeny_xpu::native::kernel("expert_gemv_nvfp4_vnni_many") {
            Ok(dir) => Some(dir),
            Err(e) => {
                eprintln!("expert_gemv_nvfp4: prompt kernel unavailable: {e:#}");
                None
            }
        }
    }

    /// More rows than one token's slots: a prompt chunk.
    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn prefer_alternate(&self, output_shape: &[usize]) -> bool {
        output_shape[0] > PROMPT_ROWS
    }
}

#[cfg(test)]
mod tests {
    use super::{interleave_row_bytes, interleave_rows};

    #[test]
    fn interleave_bytes_puts_each_byte_column_of_a_row_block_together() {
        // One expert, four rows of eight bytes (two words), in blocks of two rows.
        let row = |r: u8| -> Vec<f32> {
            (0..2u8)
                .map(|w| {
                    let b: [u8; 4] = core::array::from_fn(|i| r * 16 + w * 4 + i as u8);
                    f32::from_bits(u32::from_le_bytes(b))
                })
                .collect()
        };
        let words: Vec<f32> = (0..4).flat_map(row).collect();
        let out = interleave_row_bytes(&words, 1, 4, 8, 2);
        let bytes: Vec<u8> = out.iter().flat_map(|w| w.to_bits().to_le_bytes()).collect();
        // Rows 0 and 1, byte by byte: (0, 16), (1, 17), ...
        assert_eq!(&bytes[..6], &[0, 16, 1, 17, 2, 18]);
        // Rows 2 and 3 start at byte 16: (32, 48), (33, 49), ...
        assert_eq!(&bytes[16..20], &[32, 48, 33, 49]);
    }

    #[test]
    fn interleave_puts_each_column_of_a_row_block_together() {
        // Two experts, four rows of three columns, in blocks of two rows.
        let src: Vec<f32> = (0..24).map(|v| v as f32).collect();
        let out = interleave_rows(&src, 2, 4, 3, 2);
        // Expert 0, rows 0-1: column 0 is (0, 3), column 1 is (1, 4), ...
        assert_eq!(&out[..6], &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        // Expert 1, rows 2-3 start at row 6 of the source: (18, 21), (19, 22), ...
        assert_eq!(&out[18..], &[18.0, 21.0, 19.0, 22.0, 20.0, 23.0]);
    }
}
