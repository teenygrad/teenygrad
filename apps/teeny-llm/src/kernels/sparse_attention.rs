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

//! Qwen4's full attention with QSA sparse selection (its SPEC.md 4.2 and 4.3): a light
//! indexer scores blocks of `kpool` cached tokens, and each query attends to the top
//! `top_blocks` of the blocks it can see, plus its own unfinished block (the tail).
//! With `top_blocks` or fewer finished blocks that is every earlier token, so the
//! attention is exactly causal until a sequence passes `top_blocks * kpool` tokens.
//!
//! - [`HeadNormRopeOp`]: a per-head RMS norm and partial NEOX RoPE (the first `rot`
//!   lanes, `i` paired with `i + rot / 2`) at position `P + t`: the attention's queries
//!   and keys, and the indexer's queries. Reads heads at any stride, so the queries
//!   come straight out of `attn_q`'s per-head `[q | gate]` rows.
//! - [`IndexPoolOp`]: each finished block's pooled key, the mean of its members' raw
//!   indexer keys, normed and rotated to its first member's position.
//! - [`IndexScoreOp`]: `score[t, b] = sum(h) relu(q[t, h] . K_b) / sqrt(idx_dim)` for the
//!   blocks query `t` sees, `b < (P + t + 1) / kpool`.
//! - [`IndexSelectOp`]: each query's top `top_blocks` blocks, ascending, then its tail
//!   block. Scores are non-negative, so they order as their bits: a binary search over
//!   the bits finds the threshold, and a prefix sum compacts the blocks above it (and
//!   as many of those equal to it as fit, lowest first: llama.cpp takes ties in no set
//!   order). Its rows are `[count, blocks .., tail]`, as f32.
//! - [`SparseAttentionOp`]: online-softmax attention over a query's selected blocks
//!   and tail (or every earlier key, without a selection), gated by `sigmoid(gate)`.
//!
//! Kernel bodies compile on their own, so they spell `-1e30` (a logit past which `exp`
//! is zero) where `-inf` would go, rather than naming a constant.
//!
//! The KV cache holds the attention's keys (normed and rotated) and values and, on
//! layers with an indexer, the raw indexer keys (neither normed nor rotated). Pooled
//! keys are recomputed from those each step, which costs a read of the raw keys; the
//! reference keeps them in the cache instead.

use teeny_core::dtype::{AddOffsets, Comparison, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// The norm and rotation above, one program per (token, head). `x`'s head `h` of token
/// `t` starts at `t * IN_ROW + h * IN_HEAD`; the output is `[T, HEADS * HD]`.
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn head_norm_rope_forward<T: Triton, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<f32>>,
    freq_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<f32>>,
    HEADS: i32,
    HD: i32,
    IN_HEAD: i32,
    IN_ROW: i32,
    ROT: i32,
    P: i32,
    eps: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::BoolTensor: core::ops::BitAnd<T::BoolTensor, Output = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let pid = T::program_id(Axis::X);
    let t = pid / HEADS;
    let h = pid % HEADS;
    let j = T::arange(0, BLOCK);
    let m = j.lt(HD);
    let zeros = T::zeros::<f32>(&[BLOCK]);
    let izeros = T::zeros::<i32>(&[BLOCK]);
    let base = t * IN_ROW + h * IN_HEAD;
    let x = T::load(
        x_ptr.add_offsets(j + base),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let w = T::load(
        w_ptr.add_offsets(j),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let n = T::cast::<i32, f32>(izeros + HD, None, false);
    let ms = T::broadcast_to(T::sum(x * x, Some(0), true), &[BLOCK]) / n;
    let r = T::full(&[BLOCK], 1.0f32) / T::sqrt(ms + T::full(&[BLOCK], eps));

    // Lane `j < ROT` pairs with `j +- ROT / 2`, at frequency `j % (ROT / 2)`.
    let half = ROT / 2;
    let rot = j.lt(ROT) & m;
    let lo = j.lt(half);
    let i = T::where_(lo, j, j + (-half));
    let partner = T::where_(lo, j + half, i);
    let xp = T::load(
        x_ptr.add_offsets(partner + base),
        Some(rot),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let wp = T::load(
        w_ptr.add_offsets(partner),
        Some(rot),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let f = T::load(
        freq_ptr.add_offsets(i),
        Some(rot),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let theta = f * T::cast::<i32, f32>(izeros + (P + t), None, false);
    let (c, s) = (T::cos(theta), T::sin(theta));
    let xn = x * r * w;
    let pn = xp * r * wp;
    let rotated = T::where_(lo, xn * c - pn * s, pn * s + xn * c);
    let y = T::where_(rot, rotated, xn);
    T::store(
        y_ptr.add_offsets(j + (t * HEADS + h) * HD),
        y,
        Some(m),
        &[],
        None,
        None,
    );
}

/// Block `b`'s pooled key, one program per block of the cache's capacity: zeros for a
/// block not yet finished. Raw keys `< P` are cached, the rest this step's.
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn index_pool_forward<T: Triton, const BLOCK: i32>(
    new_ptr: InPtr<T::Pointer<f32>>,
    cache_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<f32>>,
    freq_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<f32>>,
    ID: i32,
    KPOOL: i32,
    ROT: i32,
    P: i32,
    TOKENS: i32,
    eps: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::BoolTensor: core::ops::BitAnd<T::BoolTensor, Output = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let b = T::program_id(Axis::X);
    let j = T::arange(0, BLOCK);
    let m = j.lt(ID);
    let zeros = T::zeros::<f32>(&[BLOCK]);
    let izeros = T::zeros::<i32>(&[BLOCK]);
    let finished = (izeros + (b + 1) * KPOOL).le(P + TOKENS);
    let half = ROT / 2;
    let rot = j.lt(ROT) & m;
    let lo = j.lt(half);
    let i = T::where_(lo, j, j + (-half));
    let partner = T::where_(lo, j + half, i);

    let mut x = T::zeros::<f32>(&[BLOCK]);
    let mut xp = T::zeros::<f32>(&[BLOCK]);
    for k in 0..KPOOL {
        let pos = b * KPOOL + k;
        let cached = (izeros + pos).lt(P) & finished;
        let new = (izeros + pos).ge(P) & finished;
        let at_c = pos * ID;
        let at_n = (pos - P) * ID;
        x =
            x + T::load(
                cache_ptr.add_offsets(j + at_c),
                Some(m & cached),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            ) + T::load(
                new_ptr.add_offsets(j + at_n),
                Some(m & new),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            );
        xp =
            xp + T::load(
                cache_ptr.add_offsets(partner + at_c),
                Some(rot & cached),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            ) + T::load(
                new_ptr.add_offsets(partner + at_n),
                Some(rot & new),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            );
    }
    let kp = T::cast::<i32, f32>(izeros + KPOOL, None, false);
    let x = x / kp;
    let xp = xp / kp;
    let n = T::cast::<i32, f32>(izeros + ID, None, false);
    let ms = T::broadcast_to(T::sum(x * x, Some(0), true), &[BLOCK]) / n;
    let r = T::full(&[BLOCK], 1.0f32) / T::sqrt(ms + T::full(&[BLOCK], eps));
    let w = T::load(
        w_ptr.add_offsets(j),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let wp = T::load(
        w_ptr.add_offsets(partner),
        Some(rot),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let f = T::load(
        freq_ptr.add_offsets(i),
        Some(rot),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let theta = f * T::cast::<i32, f32>(izeros + b * KPOOL, None, false);
    let (c, s) = (T::cos(theta), T::sin(theta));
    let xn = x * r * w;
    let pn = xp * r * wp;
    let rotated = T::where_(lo, xn * c - pn * s, pn * s + xn * c);
    let y = T::where_(finished, T::where_(rot, rotated, xn), zeros);
    T::store(y_ptr.add_offsets(j + b * ID), y, Some(m), &[], None, None);
}

/// The indexer's scores of `BLOCK` blocks for query `t`. Grid: `[T, ceil(NB / BLOCK)]`.
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn index_score_forward<T: Triton, const BLOCK: i32>(
    q_ptr: InPtr<T::Pointer<f32>>,
    pooled_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<f32>>,
    IH: i32,
    ID: i32,
    NB: i32,
    KPOOL: i32,
    P: i32,
    scale: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let t = T::program_id(Axis::X);
    let b = T::arange(0, BLOCK) + T::program_id(Axis::Y) * BLOCK;
    let m = b.lt(NB);
    let zeros = T::zeros::<f32>(&[BLOCK]);
    let izeros = T::zeros::<i32>(&[BLOCK]);
    let mut total = T::zeros::<f32>(&[BLOCK]);
    for h in 0..IH {
        let mut acc = T::zeros::<f32>(&[BLOCK]);
        for d in 0..ID {
            let q = T::load(
                q_ptr.add_offsets(izeros + ((t * IH + h) * ID + d)),
                None,
                None,
                &[],
                None,
                None,
                None,
                false,
            );
            let k = T::load(
                pooled_ptr.add_offsets(b * ID + d),
                Some(m),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            );
            acc = acc + q * k;
        }
        total = total + T::maximum(acc, zeros);
    }
    let seen = b.lt((P + t + 1) / KPOOL);
    let score = T::where_(
        seen,
        total * T::full(&[BLOCK], scale),
        T::full(&[BLOCK], -1.0e30f32),
    );
    T::store(
        y_ptr.add_offsets(b + t * NB),
        score,
        Some(m),
        &[],
        None,
        None,
    );
}

/// Query `t`'s selection: `[count, blocks .., tail]` (as f32) of a row of `NTOP + 2`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn index_select_forward<T: Triton, const BLOCK: i32>(
    score_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<f32>>,
    NB: i32,
    NTOP: i32,
    KPOOL: i32,
    P: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shr<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::BoolTensor: core::ops::BitAnd<T::BoolTensor, Output = T::BoolTensor>,
    T::BoolTensor: core::ops::BitOr<T::BoolTensor, Output = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let t = T::program_id(Axis::X);
    let width = NTOP + 2;
    let seen = (P + t + 1) / KPOOL;
    let lane = T::arange(0, BLOCK);
    let izeros = T::zeros::<i32>(&[BLOCK]);
    let ones = izeros + 1;
    let ntop = izeros + NTOP;
    let below = T::full(&[BLOCK], -1.0f32);
    let chunks = (NB + BLOCK - 1) / BLOCK;

    // The largest `lo` with at least NTOP scores' bits >= lo (0 when fewer are seen).
    let mut lo = T::zeros::<i32>(&[BLOCK]);
    let mut hi = izeros + 2139095040; // the bits of +inf
    for _ in 0..31 {
        let mid = lo + ((hi - lo) >> 1);
        let mut count = T::zeros::<i32>(&[BLOCK]);
        for c in 0..chunks {
            let b = lane + c * BLOCK;
            let valid = b.lt(seen) & b.lt(NB);
            let s = T::load(
                score_ptr.add_offsets(b + t * NB),
                Some(valid),
                Some(below),
                &[],
                None,
                None,
                None,
                false,
            );
            let bits = T::cast::<f32, i32>(s, None, true);
            count = count + T::where_(valid & T::ge(bits, mid), ones, izeros);
        }
        let ok = T::ge(
            T::broadcast_to(T::sum(count, Some(0), true), &[BLOCK]),
            ntop,
        );
        lo = T::where_(ok, mid, lo);
        hi = T::where_(ok, hi, mid);
    }

    // Blocks above the threshold, then as many at it as fit, lowest first.
    let mut above = T::zeros::<i32>(&[BLOCK]);
    for c in 0..chunks {
        let b = lane + c * BLOCK;
        let valid = b.lt(seen) & b.lt(NB);
        let s = T::load(
            score_ptr.add_offsets(b + t * NB),
            Some(valid),
            Some(below),
            &[],
            None,
            None,
            None,
            false,
        );
        let bits = T::cast::<f32, i32>(s, None, true);
        above = above + T::where_(valid & T::gt(bits, lo), ones, izeros);
    }
    let need = ntop - T::broadcast_to(T::sum(above, Some(0), true), &[BLOCK]);
    let mut taken = T::zeros::<i32>(&[BLOCK]);
    let mut ties = T::zeros::<i32>(&[BLOCK]);
    for c in 0..chunks {
        let b = lane + c * BLOCK;
        let valid = b.lt(seen) & b.lt(NB);
        let s = T::load(
            score_ptr.add_offsets(b + t * NB),
            Some(valid),
            Some(below),
            &[],
            None,
            None,
            None,
            false,
        );
        let bits = T::cast::<f32, i32>(s, None, true);
        let tie = T::where_(valid & T::eq(bits, lo), ones, izeros);
        let rank = ties + T::cumsum(tie, 0, false) - tie;
        let take = (valid & T::gt(bits, lo)) | (T::eq(tie, ones) & T::lt(rank, need));
        let take_i = T::where_(take, ones, izeros);
        let at = taken + T::cumsum(take_i, 0, false) - take_i;
        T::store(
            y_ptr.add_offsets(at + (t * width + 1)),
            T::cast::<i32, f32>(b, None, false),
            Some(take),
            &[],
            None,
            None,
        );
        taken = taken + T::broadcast_to(T::sum(take_i, Some(0), true), &[BLOCK]);
        ties = ties + T::broadcast_to(T::sum(tie, Some(0), true), &[BLOCK]);
    }
    let first = lane.lt(1);
    T::store(
        y_ptr.add_offsets(izeros + t * width),
        T::cast::<i32, f32>(taken, None, false),
        Some(first),
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(taken + (t * width + 1)),
        T::cast::<i32, f32>(izeros + seen, None, false),
        Some(first),
        &[],
        None,
        None,
    );
}

/// The attention, one program per (token, head), lanes on the head. With `SELECT`, query
/// `t` reads the keys of its row of `sel`; without, every key up to its own.
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn sparse_attention_forward<T: Triton, const BLOCK: i32, const SELECT: bool>(
    q_ptr: InPtr<T::Pointer<f32>>,
    gate_ptr: InPtr<T::Pointer<f32>>,
    kn_ptr: InPtr<T::Pointer<f32>>,
    vn_ptr: InPtr<T::Pointer<f32>>,
    kc_ptr: InPtr<T::Pointer<f32>>,
    vc_ptr: InPtr<T::Pointer<f32>>,
    sel_ptr: InPtr<T::Pointer<f32>>,
    o_ptr: OutPtr<T::Pointer<f32>>,
    H: i32,
    KVH: i32,
    HD: i32,
    P: i32,
    KPOOL: i32,
    SEL_ROW: i32,
    scale: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::BoolTensor: core::ops::BitAnd<T::BoolTensor, Output = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let pid = T::program_id(Axis::X);
    let t = pid / H;
    let h = pid % H;
    let kvh = h / (H / KVH);
    let qpos = P + t;
    let kv_row = KVH * HD;
    let d = T::arange(0, BLOCK);
    let dm = d.lt(HD);
    let zeros = T::zeros::<f32>(&[BLOCK]);
    let izero = T::zeros::<i32>(&[BLOCK]);
    let ione = T::zeros::<i32>(&[1]);
    let q = T::load(
        q_ptr.add_offsets(d + (t * H + h) * HD),
        Some(dm),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    ) * T::full(&[BLOCK], scale);

    let mut keys = qpos + 1;
    if SELECT {
        keys = (T::load_scalar_f32_as_i32(sel_ptr, t * SEL_ROW) + 1) * KPOOL;
    }
    let mut m_run = T::full(&[1], -1.0e30f32);
    let mut l_run = T::zeros::<f32>(&[1]);
    let zero1 = T::zeros::<f32>(&[1]);
    let mut acc = T::zeros::<f32>(&[BLOCK]);
    for n in 0..keys {
        let mut j = n;
        if SELECT {
            j = T::load_scalar_f32_as_i32(sel_ptr, t * SEL_ROW + 1 + n / KPOOL) * KPOOL + n % KPOOL;
        }
        let jt = izero + j;
        // The tail block's keys past the query are masked.
        let seen = jt.le(qpos);
        let from_cache = jt.lt(P) & seen & dm;
        let from_new = jt.ge(P) & seen & dm;
        let jc = T::minimum(jt, izero + (P - 1));
        let jn = T::maximum(jt + (-P), izero);
        let k = T::load(
            kc_ptr.add_offsets(d + jc * kv_row + kvh * HD),
            Some(from_cache),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        ) + T::load(
            kn_ptr.add_offsets(d + jn * kv_row + kvh * HD),
            Some(from_new),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let v = T::load(
            vc_ptr.add_offsets(d + jc * kv_row + kvh * HD),
            Some(from_cache),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        ) + T::load(
            vn_ptr.add_offsets(d + jn * kv_row + kvh * HD),
            Some(from_new),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let seen1 = (ione + j).le(qpos);
        let s = T::where_(
            seen1,
            T::sum(q * k, Some(0), true),
            T::full(&[1], -1.0e30f32),
        );
        let m_new = T::maximum(m_run, s);
        let alpha = T::exp(m_run - m_new);
        let p = T::where_(seen1, T::exp(s - m_new), zero1);
        l_run = l_run * alpha + p;
        acc = acc * T::broadcast_to(alpha, &[BLOCK]) + v * T::broadcast_to(p, &[BLOCK]);
        m_run = m_new;
    }
    let o = acc / T::broadcast_to(l_run, &[BLOCK]);
    // `attn_q`'s rows are per head `[q | gate]`.
    let gate = T::load(
        gate_ptr.add_offsets(d + ((t * H + h) * 2 * HD + HD)),
        Some(dm),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    T::store(
        o_ptr.add_offsets(d + (t * H + h) * HD),
        o * T::sigmoid(gate),
        Some(dm),
        &[],
        None,
        None,
    );
}

// ---------------------------------------------------------------------------
// Graph-level ops
// ---------------------------------------------------------------------------

use std::any::Any;
use std::sync::Arc;

use teeny_core::device::program::ArgVisitor;
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};
use teeny_kvcache::PastLen;

/// Lanes per program of the score and select kernels.
const INDEX_BLOCK: i32 = 128;

/// A partial NEOX rotation: the first `rot` lanes of a head, at `theta^(-2i / rot)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartialRope {
    /// Lanes rotated, `rope.dimension_count`.
    pub rot: usize,
    /// `rope.freq_base`.
    pub theta: f64,
}

impl PartialRope {
    /// The `rot / 2` frequencies, `theta^(-2i / rot)`.
    pub fn inv_freq(&self) -> Vec<f32> {
        (0..self.rot / 2)
            .map(|i| self.theta.powf(-2.0 * i as f64 / self.rot as f64) as f32)
            .collect()
    }

    fn init_data(&self) -> Vec<u8> {
        self.inv_freq()
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect()
    }
}

/// A per-head RMS norm and partial RoPE at position `P + t`. Input: `[T, row]` holding
/// `heads` heads of `head_dim` at a stride of `head_stride`; parameters: `weight`
/// (`[head_dim]`) and `inv_freq` (filled when the op loads). Output `[T, heads * head_dim]`.
pub struct HeadNormRopeOp {
    /// Heads.
    pub heads: usize,
    /// A head's width; a power of two at least `rope.rot`.
    pub head_dim: usize,
    /// Elements from one head to the next in the input.
    pub head_stride: usize,
    /// The rotation.
    pub rope: PartialRope,
    /// The norm's epsilon.
    pub eps: f32,
    /// Tokens before the step's first.
    pub past: PastLen,
}

impl CustomOp for HeadNormRopeOp {
    fn name(&self) -> &str {
        "llm.head_norm_rope"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.heads * self.head_dim)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        assert!(
            self.rope.rot <= self.head_dim && self.rope.rot.is_multiple_of(2),
            "head norm rope: rotating {} of {} lanes",
            self.rope.rot,
            self.head_dim
        );
        let kernel = HeadNormRopeForward::new(self.head_dim.next_power_of_two() as i32);
        Some((
            "head_norm_rope_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(HeadNormRopeRuntimeOp {
                heads: self.heads,
                head_dim: self.head_dim,
                head_stride: self.head_stride,
                rope: self.rope,
                eps: self.eps,
                past: self.past.clone(),
            }),
        ))
    }
}

/// Runtime dispatch for [`HeadNormRopeOp`].
pub struct HeadNormRopeRuntimeOp {
    heads: usize,
    head_dim: usize,
    head_stride: usize,
    rope: PartialRope,
    eps: f32,
    past: PastLen,
}

impl RuntimeOp for HeadNormRopeRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn per_step_slots(&self) -> &'static [usize] {
        &[9]
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.head_dim], vec![self.rope.rot / 2]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight", "inv_freq"]
    }

    fn param_init_data(&self, param_idx: usize) -> Option<Vec<u8>> {
        (param_idx == 1).then(|| self.rope.init_data())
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
        let row = inputs[0].1[1];
        assert!(
            (self.heads - 1) * self.head_stride + self.head_dim <= row,
            "head norm rope: {} heads of {} at a stride of {} overrun rows of {row}",
            self.heads,
            self.head_dim,
            self.head_stride
        );
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.heads as i32);
        visitor.visit_i32(self.head_dim as i32);
        visitor.visit_i32(self.head_stride as i32);
        visitor.visit_i32(row as i32);
        visitor.visit_i32(self.rope.rot as i32);
        visitor.visit_i32(self.past.get() as i32);
        visitor.visit_f32(self.eps);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [(output_shape[0] * self.heads) as u32, 1, 1]
    }
}

/// The indexer's pooled keys. Inputs: the step's raw indexer keys (`[T, idx_dim]`) and
/// the cached ones (`[S, idx_dim]`, rows `0 .. P` valid); parameters: `weight`
/// (`indexer.k_norm`) and `inv_freq`. Output: `[S / kpool, idx_dim]`, zeros for the
/// blocks not yet finished.
pub struct IndexPoolOp {
    /// The indexer's key width.
    pub idx_dim: usize,
    /// Tokens a block.
    pub kpool: usize,
    /// The rotation.
    pub rope: PartialRope,
    /// The norm's epsilon.
    pub eps: f32,
    /// Tokens before the step's first.
    pub past: PastLen,
}

impl CustomOp for IndexPoolOp {
    fn name(&self) -> &str {
        "llm.index_pool"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![
            input_shapes[1][0].map(|s| s / self.kpool),
            Some(self.idx_dim),
        ]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = IndexPoolForward::new(self.idx_dim.next_power_of_two() as i32);
        Some((
            "index_pool_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(IndexPoolRuntimeOp {
                idx_dim: self.idx_dim,
                kpool: self.kpool,
                rope: self.rope,
                eps: self.eps,
                past: self.past.clone(),
            }),
        ))
    }
}

/// Runtime dispatch for [`IndexPoolOp`].
pub struct IndexPoolRuntimeOp {
    idx_dim: usize,
    kpool: usize,
    rope: PartialRope,
    eps: f32,
    past: PastLen,
}

impl RuntimeOp for IndexPoolRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        2
    }

    fn per_step_slots(&self) -> &'static [usize] {
        &[8, 9]
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.idx_dim], vec![self.rope.rot / 2]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight", "inv_freq"]
    }

    fn param_init_data(&self, param_idx: usize) -> Option<Vec<u8>> {
        (param_idx == 1).then(|| self.rope.init_data())
    }

    fn overwrites_output(&self) -> bool {
        true
    }

    fn compute_concrete_output_shape(
        &self,
        input_shapes: &[&[usize]],
        _resolved: &[usize],
    ) -> Vec<usize> {
        vec![input_shapes[1][0] / self.kpool, self.idx_dim]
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
        let (tokens, past, rows) = (inputs[0].1[0], self.past.get(), inputs[1].1[0]);
        assert!(
            past + tokens <= rows,
            "index pool: {past} cached and {tokens} new keys overrun a {rows}-row cache"
        );
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(inputs[1].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.idx_dim as i32);
        visitor.visit_i32(self.kpool as i32);
        visitor.visit_i32(self.rope.rot as i32);
        visitor.visit_i32(past as i32);
        visitor.visit_i32(tokens as i32);
        visitor.visit_f32(self.eps);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [output_shape[0] as u32, 1, 1]
    }
}

/// The indexer's scores. Inputs: its queries (`[T, heads * idx_dim]`, normed and
/// rotated) and the pooled keys (`[NB, idx_dim]`). Output `[T, NB]`.
pub struct IndexScoreOp {
    /// The indexer's heads.
    pub heads: usize,
    /// Their width.
    pub idx_dim: usize,
    /// Tokens a block.
    pub kpool: usize,
    /// Tokens before the step's first.
    pub past: PastLen,
}

impl CustomOp for IndexScoreOp {
    fn name(&self) -> &str {
        "llm.index_score"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], input_shapes[1][0]]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = IndexScoreForward::new(INDEX_BLOCK);
        Some((
            "index_score_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(IndexScoreRuntimeOp {
                heads: self.heads,
                idx_dim: self.idx_dim,
                kpool: self.kpool,
                past: self.past.clone(),
            }),
        ))
    }
}

/// Runtime dispatch for [`IndexScoreOp`].
pub struct IndexScoreRuntimeOp {
    heads: usize,
    idx_dim: usize,
    kpool: usize,
    past: PastLen,
}

impl RuntimeOp for IndexScoreRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        2
    }

    fn per_step_slots(&self) -> &'static [usize] {
        &[7]
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
    }

    fn overwrites_output(&self) -> bool {
        true
    }

    fn compute_concrete_output_shape(
        &self,
        input_shapes: &[&[usize]],
        _resolved: &[usize],
    ) -> Vec<usize> {
        vec![input_shapes[0][0], input_shapes[1][0]]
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
        assert_eq!(
            inputs[0].1[1],
            self.heads * self.idx_dim,
            "index score: query width"
        );
        assert_eq!(
            inputs[1].1[1], self.idx_dim,
            "index score: pooled key width"
        );
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(inputs[1].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.heads as i32);
        visitor.visit_i32(self.idx_dim as i32);
        visitor.visit_i32(inputs[1].1[0] as i32);
        visitor.visit_i32(self.kpool as i32);
        visitor.visit_i32(self.past.get() as i32);
        visitor.visit_f32(1.0 / (self.idx_dim as f32).sqrt());
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [
            output_shape[0] as u32,
            output_shape[1].div_ceil(INDEX_BLOCK as usize) as u32,
            1,
        ]
    }
}

/// Each query's selected blocks. Input: the scores (`[T, NB]`). Output:
/// `[T, top_blocks + 2]` rows of `[count, blocks .., tail]` as f32.
pub struct IndexSelectOp {
    /// Blocks a query keeps: `attention.indexer.top_k / kpool`.
    pub top_blocks: usize,
    /// Tokens a block.
    pub kpool: usize,
    /// Tokens before the step's first.
    pub past: PastLen,
}

impl CustomOp for IndexSelectOp {
    fn name(&self) -> &str {
        "llm.index_select"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.top_blocks + 2)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = IndexSelectForward::new(INDEX_BLOCK);
        Some((
            "index_select_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(IndexSelectRuntimeOp {
                top_blocks: self.top_blocks,
                kpool: self.kpool,
                past: self.past.clone(),
            }),
        ))
    }
}

/// Runtime dispatch for [`IndexSelectOp`].
pub struct IndexSelectRuntimeOp {
    top_blocks: usize,
    kpool: usize,
    past: PastLen,
}

impl RuntimeOp for IndexSelectRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn per_step_slots(&self) -> &'static [usize] {
        &[5]
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
    }

    fn overwrites_output(&self) -> bool {
        true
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
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(inputs[0].1[1] as i32);
        visitor.visit_i32(self.top_blocks as i32);
        visitor.visit_i32(self.kpool as i32);
        visitor.visit_i32(self.past.get() as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [output_shape[0] as u32, 1, 1]
    }
}

/// The attention's shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseAttentionSpec {
    /// Query heads.
    pub heads: usize,
    /// Key and value heads; `heads` is a multiple.
    pub kv_heads: usize,
    /// A head's width.
    pub head_dim: usize,
    /// The logits' scale, `attention.scale` or `1 / sqrt(head_dim)`.
    pub scale: f32,
}

/// The gated attention. Inputs: the queries (`[T, heads * head_dim]`, normed and
/// rotated), `attn_q`'s output (`[T, heads * 2 * head_dim]`, for its gates), the step's
/// keys and values (`[T, kv_heads * head_dim]`), the cached ones (`[S, ..]`, rows
/// `0 .. P` valid) and, with a selection, [`IndexSelectOp`]'s output. Output
/// `[T, heads * head_dim]`.
pub struct SparseAttentionOp {
    /// The shape.
    pub spec: SparseAttentionSpec,
    /// Tokens a block, with a selection input; `None` attends to every earlier key.
    pub kpool: Option<usize>,
    /// Tokens before the step's first.
    pub past: PastLen,
}

impl CustomOp for SparseAttentionOp {
    fn name(&self) -> &str {
        "llm.sparse_attention"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        input_shapes[0].clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let s = self.spec;
        assert!(
            s.kv_heads > 0 && s.heads.is_multiple_of(s.kv_heads),
            "sparse attention: {} heads are not a multiple of {} kv heads",
            s.heads,
            s.kv_heads
        );
        let kernel = SparseAttentionForward::new(
            s.head_dim.next_power_of_two() as i32,
            self.kpool.is_some(),
        );
        Some((
            "sparse_attention_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(SparseAttentionRuntimeOp {
                spec: s,
                kpool: self.kpool,
                past: self.past.clone(),
            }),
        ))
    }
}

/// Runtime dispatch for [`SparseAttentionOp`].
pub struct SparseAttentionRuntimeOp {
    spec: SparseAttentionSpec,
    kpool: Option<usize>,
    past: PastLen,
}

impl RuntimeOp for SparseAttentionRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        if self.kpool.is_some() { 7 } else { 6 }
    }

    fn per_step_slots(&self) -> &'static [usize] {
        &[11]
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
    }

    fn overwrites_output(&self) -> bool {
        true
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
        let s = self.spec;
        let (past, rows) = (self.past.get(), inputs[4].1[0]);
        assert!(
            past <= rows,
            "sparse attention: past length {past} exceeds the {rows}-row KV cache"
        );
        assert_eq!(
            inputs[1].1[1],
            2 * s.heads * s.head_dim,
            "sparse attention: attn_q's rows are [q | gate] per head"
        );
        for (ptr, _) in &inputs[..6] {
            visitor.visit_ptr(*ptr);
        }
        // Without a selection, its (unread) pointer repeats `q`'s.
        let (sel, sel_row) = match self.kpool {
            Some(_) => (inputs[6].0, inputs[6].1[1]),
            None => (inputs[0].0, 0),
        };
        visitor.visit_ptr(sel);
        visitor.visit_ptr(output);
        visitor.visit_i32(s.heads as i32);
        visitor.visit_i32(s.kv_heads as i32);
        visitor.visit_i32(s.head_dim as i32);
        visitor.visit_i32(past as i32);
        visitor.visit_i32(self.kpool.unwrap_or(1) as i32);
        visitor.visit_i32(sel_row as i32);
        visitor.visit_f32(s.scale);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [(output_shape[0] * self.spec.heads) as u32, 1, 1]
    }
}
