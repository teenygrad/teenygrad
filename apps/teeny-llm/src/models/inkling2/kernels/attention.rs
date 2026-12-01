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

//! Inkling-2's attention: grouped-query attention over a KV cache, with a relative
//! position bias added to the logits and a per-query **attention sink**.
//!
//! Same cache discipline as [`crate::kernels::attention`] (which this is derived
//! from): a step processes `T` new tokens at positions `P .. P + T`, keys `j < P` come
//! from the cache and the rest from this step. Two things differ.
//!
//! **The bias.** [`super::rel_bias`] produces `[T * H, KV]`, one trained
//! bias-vs-distance profile per query and head, already gathered onto key positions.
//! It is added to each logit before the softmax:
//!
//! ```text
//! s[t, h, j] = q[t, h] . k[j, kvh] * scale + bias[t * H + h, j]
//! ```
//!
//! **The sink.** Each (token, head) has a learned logit from `sink_proj` that takes
//! part in the softmax but carries **no value vector**, so it absorbs probability mass
//! and the attention weights deliberately sum to less than one. That is why the
//! reference cannot use SDPA or flash attention.
//!
//! The sink needs no special case in the online softmax: it is exactly a key whose
//! value is zero, so seeding the running maximum with it and the running sum with
//! `exp(sink - sink) = 1` is the whole implementation. Gemma's version starts from
//! `-1e30` and `0`, which is the same expression with no sink present.
//!
//! ```text
//! out[t, h] = sum_j softmax_j(s, including the valueless sink) v[j, kvh]
//! ```
//!
//! **Layout**: `q` `[T, H * HD]`; `k_new`, `v_new` `[T, KVH * HD]`; `k_cache`,
//! `v_cache` `[S, KVH * HD]`, key `j` in row `j % S` (a sliding-window layer keeps
//! only a ring of `S >= window + T` rows; a full layer's `S` exceeds every key);
//! `bias` `[T * H, BSTRIDE]` with key `j` in column `j - BBASE`, and zero bias for a
//! key `EXT` or more positions back (see [`super::rel_bias`]); `sinks` `[T, H]`;
//! output `[T, H * HD]`.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// The attention above.
#[allow(clippy::multiple_bound_locations)]
#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn sink_attention_forward<T: Triton, D: Float, const BLOCK: i32>(
    q_ptr: InPtr<T::Pointer<D>>,
    kn_ptr: InPtr<T::Pointer<D>>,
    vn_ptr: InPtr<T::Pointer<D>>,
    kc_ptr: InPtr<T::Pointer<D>>,
    vc_ptr: InPtr<T::Pointer<D>>,
    bias_ptr: InPtr<T::Pointer<D>>,
    sink_ptr: InPtr<T::Pointer<D>>,
    o_ptr: OutPtr<T::Pointer<D>>,
    H: i32,
    KVH: i32,
    HD: i32,
    P: i32,
    LO: i32,
    W: i32,
    BSTRIDE: i32,
    BBASE: i32,
    EXT: i32,
    RING: i32,
    QKV: i32,
    scale: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let t = pid / H;
    let h = pid % H;
    let kvh = h / (H / KVH);
    let qpos = P + t;
    let kv_row = KVH * HD;

    let d = T::arange(0, BLOCK);
    let dm = d.lt(HD);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let q = T::load(
        q_ptr.add_offsets(d + (t * H + h) * HD),
        Some(dm),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    ) * T::full(&[BLOCK], D::from_f64(scale as f64));

    // Keys this query sees: causal (j <= qpos) and inside the window (qpos - j < W).
    // `LO` (from the host) is the first key query 0 sees; later queries of a prompt
    // chunk start up to `T - 1` keys later, and those keys are masked. Keys `j < P` come
    // from the cache, the rest from this step's `k_new` / `v_new`; the other load is
    // masked off. (One loop: teenyc's RISC-V codegen mishandles two in a row here.)
    let first = qpos - W;
    let ione = T::zeros::<i32>(&[1]);
    let izero = T::zeros::<i32>(&[BLOCK]);

    // With QKV = 2 the cache holds bf16 pairs (`super::kv_pack16`): a row is
    // `kv_row / 2` words, element `e` in the high half of word `e` for the row's first
    // half and in the low half of word `e - kv_row / 2` for its second. `packed` is 1
    // then and 0 for f32, so the f32 offsets and values are unchanged.
    let packed = QKV / 2;
    let half = kv_row / 2;
    let crow = kv_row - half * packed;
    let e = d + kvh * HD;
    let upper = e.lt(half);
    let in_row = e * (1 - packed) + T::where_(upper, e, e + (-half)) * packed;
    let is_packed = (izero + packed).eq(1);

    // Online softmax with a one-element running max and sum: one exp per key, not one
    // per lane.
    // The sink is a key with a zero value vector, so it simply seeds the running
    // maximum; its own weight is exp(sink - sink) = 1 in the running sum, and it
    // contributes nothing to `acc`. Everything below is unchanged by its presence.
    let zero1 = T::zeros::<D>(&[1]);
    let sink = T::load(
        sink_ptr.add_offsets(T::zeros::<i32>(&[1]) + (t * H + h)),
        None,
        Some(zero1),
        &[],
        None,
        None,
        None,
        false,
    );
    let mut m_run = sink;
    let mut l_run = T::full(&[1], D::from_f64(1.0));
    let mut acc = T::zeros::<D>(&[BLOCK]);
    // A loop from 0: for `LO..qpos + 1`, teenyc runs `qpos + 1` iterations starting at
    // `LO`, overrunning the query's own key once `LO > 0` (past the window).
    for jj in 0..(qpos + 1 - LO) {
        let j = LO + jj;
        let jt = izero + j;
        let from_cache = jt.lt(P);
        let from_new = jt.ge(P);
        // The cache row: keys wrap around a ring of RING rows.
        let jcs = j - (j / RING) * RING;
        let jc = izero + jcs;
        let jn = T::maximum(jt + (-P), izero);
        let kraw = T::load(
            kc_ptr.add_offsets(in_row + jc * crow),
            Some(from_cache),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let kbits = T::cast::<D, i32>(kraw, None, true);
        let kwide = T::cast::<i32, D>(T::where_(upper, kbits & -65536, kbits << 16), None, true);
        let k = T::where_(is_packed, kwide, kraw)
            + T::load(
                kn_ptr.add_offsets(d + jn * kv_row + kvh * HD),
                Some(from_new),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            );
        let vraw = T::load(
            vc_ptr.add_offsets(in_row + jc * crow),
            Some(from_cache),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let vbits = T::cast::<D, i32>(vraw, None, true);
        let vwide = T::cast::<i32, D>(T::where_(upper, vbits & -65536, vbits << 16), None, true);
        let v = T::where_(is_packed, vwide, vraw)
            + T::load(
                vn_ptr.add_offsets(d + jn * kv_row + kvh * HD),
                Some(from_new),
                Some(zeros),
                &[],
                None,
                None,
                None,
                false,
            );
        // Bias column j - BBASE, zero for a key EXT or more back (whose column the
        // bias kernel did not write).
        let near = (ione + (qpos - j)).lt(EXT);
        let jb = T::maximum(ione + (j - BBASE), ione * 0);
        let bj = T::load(
            bias_ptr.add_offsets(jb + (t * H + h) * BSTRIDE),
            Some(near),
            Some(zero1),
            &[],
            None,
            None,
            None,
            false,
        );
        let s = T::sum(q * k, Some(0), true) + bj;
        let seen = (ione + j).gt(first);
        let m_new = T::maximum(m_run, T::where_(seen, s, m_run));
        let p = T::where_(seen, T::exp(s - m_new), T::zeros::<D>(&[1]));
        let alpha = T::exp(m_run - m_new);
        l_run = l_run * alpha + p;
        acc = acc * (alpha + zeros) + (p + zeros) * v;
        m_run = m_new;
    }
    T::store(
        o_ptr.add_offsets(d + (t * H + h) * HD),
        acc / (l_run + zeros),
        Some(dm),
        &[],
        None,
        None,
    );
}

/// [`sink_attention_forward`] shaped for a GPU: the same arguments, grid and result,
/// taking `KB` keys per trip of the loop rather than one.
///
/// The one-key loop serialises a long context: a full-attention head at 4K keys made
/// 4K dependent trips, and decode slowed from 25 to 13 tokens a second on an RTX 5070
/// Ti. Here a trip loads `KB` keys' rows as one `[KB, BLOCK]` tile, takes their scores
/// with a reshape and a sum over the head dimension, and folds the block into the
/// online softmax at once. Keys a query does not see (after it, or outside its window)
/// score -1e30 and so take no weight; their row indices are clamped so every load stays
/// in bounds. `BLOCK` must equal `HD` (a power of two).
#[allow(clippy::multiple_bound_locations)]
#[allow(clippy::too_many_arguments)]
#[kernel]
pub fn sink_attention_tiled_forward<T: Triton, D: Float, const BLOCK: i32, const KB: i32>(
    q_ptr: InPtr<T::Pointer<D>>,
    kn_ptr: InPtr<T::Pointer<D>>,
    vn_ptr: InPtr<T::Pointer<D>>,
    kc_ptr: InPtr<T::Pointer<D>>,
    vc_ptr: InPtr<T::Pointer<D>>,
    bias_ptr: InPtr<T::Pointer<D>>,
    sink_ptr: InPtr<T::Pointer<D>>,
    o_ptr: OutPtr<T::Pointer<D>>,
    H: i32,
    KVH: i32,
    HD: i32,
    P: i32,
    LO: i32,
    W: i32,
    BSTRIDE: i32,
    BBASE: i32,
    EXT: i32,
    RING: i32,
    QKV: i32,
    scale: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Div<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Sub<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let pid = T::program_id(Axis::X);
    let t = pid / H;
    let h = pid % H;
    let kvh = h / (H / KVH);
    let qpos = P + t;
    let kv_row = KVH * HD;
    let first = qpos - W;

    // The query, and the same broadcast over a tile's KB keys.
    let d = T::arange(0, BLOCK);
    let q = T::load(
        q_ptr.add_offsets(d + (t * H + h) * HD),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    ) * T::full(&[BLOCK], D::from_f64(scale as f64));
    let q2 = T::broadcast_to(T::expand_dims(q, 0), &[KB, BLOCK]);

    // A tile's elements: key kj = e / BLOCK of the tile, dimension dd of it.
    let e = T::arange(0, KB * BLOCK);
    let kj = e / BLOCK;
    let dd = e - kj * BLOCK;
    let kk = T::arange(0, KB);
    let ezero = T::zeros::<i32>(&[KB * BLOCK]);
    let kzero = T::zeros::<i32>(&[KB]);
    let tile_zeros = T::zeros::<D>(&[KB * BLOCK]);

    // Cached rows as f32 or bf16 pairs; see `sink_attention_forward`.
    let packed = QKV / 2;
    let half = kv_row / 2;
    let crow = kv_row - half * packed;
    let er = dd + kvh * HD;
    let upper = er.lt(half);
    let in_row = er * (1 - packed) + T::where_(upper, er, er + (-half)) * packed;
    let is_packed = (ezero + packed).eq(1);

    let sink = T::load(
        sink_ptr.add_offsets(T::zeros::<i32>(&[1]) + (t * H + h)),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let mut m_run = sink;
    let mut l_run = T::full(&[1], D::from_f64(1.0));
    let mut acc = T::zeros::<D>(&[BLOCK]);
    let unseen = T::full(&[KB], D::from_f64(-1.0e30));
    let bzero = T::zeros::<D>(&[KB]);

    for bk in 0..((qpos + 1 - LO + KB - 1) / KB) {
        let j0 = LO + bk * KB;
        // Per element of the tile: its key, where that key's row is.
        let j = kj + j0;
        let from_cache = j.lt(P);
        let from_new = j.ge(P);
        let jc = j - (j / RING) * RING;
        // A key after the query reads the step's last row instead; it is masked below.
        let jn = T::minimum(T::maximum(j + (-P), ezero), ezero + t);
        let kc = T::load(
            kc_ptr.add_offsets(in_row + jc * crow),
            Some(from_cache),
            Some(tile_zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let kcb = T::cast::<D, i32>(kc, None, true);
        let kcw = T::cast::<i32, D>(T::where_(upper, kcb & -65536, kcb << 16), None, true);
        let k = T::where_(is_packed, kcw, kc)
            + T::load(
                kn_ptr.add_offsets(dd + jn * kv_row + kvh * HD),
                Some(from_new),
                Some(tile_zeros),
                &[],
                None,
                None,
                None,
                false,
            );
        let vc = T::load(
            vc_ptr.add_offsets(in_row + jc * crow),
            Some(from_cache),
            Some(tile_zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let vcb = T::cast::<D, i32>(vc, None, true);
        let vcw = T::cast::<i32, D>(T::where_(upper, vcb & -65536, vcb << 16), None, true);
        let v = T::where_(is_packed, vcw, vc)
            + T::load(
                vn_ptr.add_offsets(dd + jn * kv_row + kvh * HD),
                Some(from_new),
                Some(tile_zeros),
                &[],
                None,
                None,
                None,
                false,
            );

        // Per key of the tile: its bias (zero `EXT` or more back) and whether it counts.
        let jk = kk + j0;
        let near = jk.gt(qpos - EXT);
        let jb = T::minimum(T::maximum(jk + (-BBASE), kzero), kzero + (qpos - BBASE));
        let bias = T::load(
            bias_ptr.add_offsets(jb + (t * H + h) * BSTRIDE),
            Some(near),
            Some(bzero),
            &[],
            None,
            None,
            None,
            false,
        );
        let s = T::sum(T::reshape(k, &[KB, BLOCK], false) * q2, Some(1), false) + bias;
        let s = T::where_(jk.gt(first), T::where_(jk.le(qpos), s, unseen), unseen);
        let m_new = T::maximum(m_run, T::max(s, Some(0), true));
        let p = T::exp(s - m_new);
        let alpha = T::exp(m_run - m_new);
        l_run = l_run * alpha + T::sum(p, Some(0), true);
        let pv = T::broadcast_to(T::expand_dims(p, 1), &[KB, BLOCK])
            * T::reshape(v, &[KB, BLOCK], false);
        acc = acc * T::broadcast_to(alpha, &[BLOCK]) + T::sum(pv, Some(0), false);
        m_run = m_new;
    }
    T::store(
        o_ptr.add_offsets(d + (t * H + h) * HD),
        acc / T::broadcast_to(l_run, &[BLOCK]),
        None,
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

/// Keys [`sink_attention_tiled_forward`] takes per trip.
pub const ATTENTION_TILE_KEYS: i32 = 16;

// The geometry and the shared past-length cell come from the common kernel: only
// the bias and the sink differ here.
pub use crate::kernels::attention::{AttentionSpec, PastLen};

/// Graph-level attention: inputs `q`, `k_new`, `v_new`, `k_cache`, `v_cache`,
/// `bias`, `sinks` (see the module docs); output shaped as `q`. No weights.
pub struct SinkAttentionOp<D: FloatBytes + Send + Sync + 'static> {
    spec: AttentionSpec,
    past: PastLen,
    rel_extent: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> SinkAttentionOp<D> {
    /// Creates the op, reading the past length from `past` at each launch. The bias
    /// is [`super::rel_bias::RelBiasFusedOp`]'s, reaching `rel_extent` keys back.
    pub fn new(spec: AttentionSpec, past: PastLen, rel_extent: usize) -> Self {
        assert!(
            spec.heads.is_multiple_of(spec.kv_heads),
            "attention: {} heads not a multiple of {} kv heads",
            spec.heads,
            spec.kv_heads
        );
        Self {
            spec,
            past,
            rel_extent,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for SinkAttentionOp<D> {
    fn name(&self) -> &str {
        "llm.sink_attention"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        input_shapes[0].clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let block = self.spec.head_dim.next_power_of_two() as i32;
        // The tiled kernel on CUDA, when the head fills its lanes exactly.
        let tiled =
            crate::kernels::linear::cuda_tiled_linears() && self.spec.head_dim.is_power_of_two();
        let (name, source) = if tiled {
            (
                "sink_attention_tiled_forward",
                SinkAttentionTiledForward::<D>::new(block, ATTENTION_TILE_KEYS).source,
            )
        } else {
            (
                "sink_attention_forward",
                SinkAttentionForward::<D>::new(block).source,
            )
        };
        Some((
            name.to_string(),
            source,
            "entry_point".to_string(),
            Arc::new(SinkAttentionRuntimeOp::<D> {
                spec: self.spec,
                past: self.past.clone(),
                rel_extent: self.rel_extent,
                native: tiled && native_attention(&self.spec),
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`SinkAttentionOp`].
pub struct SinkAttentionRuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    spec: AttentionSpec,
    past: PastLen,
    rel_extent: usize,
    /// Whether teeny-cuda's kernel runs in place of Triton's, which changes the grid.
    native: bool,
    _phantom: PhantomData<D>,
}

/// teeny-cuda's sink attention (`native/sink_attention.cu`) handles 128-wide heads
/// with at most this many query heads to a kv head.
const NATIVE_HEAD_DIM: usize = 128;
const NATIVE_MAX_GROUP: usize = 8;
/// The partial softmaxes and counters its buffers hold, as `(token, kv head, split)`
/// and `(token, kv head)`: a launch that would need more runs unsplit.
const NATIVE_MAX_PARTS: usize = 2048;

/// Splits of a decode token's keys for sliding-window and full-attention layers:
/// `INKLING2_ATTN_SPLITS=<window>,<full>`, else 16 and 64.
fn attn_splits() -> (usize, usize) {
    std::env::var("INKLING2_ATTN_SPLITS")
        .ok()
        .and_then(|v| {
            let (a, b) = v.split_once(',')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        })
        .unwrap_or((16, 64))
}
const NATIVE_MAX_COUNTERS: usize = 1024;
/// teeny-cuda's chunk kernel (`native/sink_attention_chunk.cu`): tokens a block, the
/// fewest a launch takes it for, and the most query heads to a kv head it holds.
const NATIVE_CHUNK_TOKENS: usize = 16;
const NATIVE_CHUNK_MIN_ROWS: usize = 16;
const NATIVE_CHUNK_MAX_GROUP: usize = 3;
/// Keys a split of the chunk kernel aims for, and the partials and counters its
/// buffers hold, as `(token block, kv head, split)` and `(token block, kv head)`.
const NATIVE_CHUNK_SPLIT_KEYS: usize = 256;
const NATIVE_CHUNK_MAX_PARTS: usize = 512;
const NATIVE_CHUNK_MAX_COUNTERS: usize = 256;

/// Whether teeny-cuda's sink attention applies: on CUDA, for its head shape, unless
/// `INKLING2_CUDA_NATIVE=0` asks for Triton's.
fn native_attention(spec: &AttentionSpec) -> bool {
    cfg!(feature = "cuda")
        && std::env::var("INKLING2_CUDA_NATIVE").map_or(true, |v| v != "0")
        && spec.head_dim == NATIVE_HEAD_DIM
        && spec.heads / spec.kv_heads <= NATIVE_MAX_GROUP
        && native_kernel_built()
}

/// Whether the build made the native kernel; without nvcc it did not, and the op
/// keeps Triton's kernel and grid.
#[cfg(feature = "cuda")]
fn native_kernel_built() -> bool {
    teeny_cuda::native::kernel("sink_attention").is_ok()
}

#[cfg(not(feature = "cuda"))]
fn native_kernel_built() -> bool {
    false
}

impl<D: FloatBytes + Send + Sync + 'static> SinkAttentionRuntimeOp<D> {
    /// How many blocks share one token's keys in the native kernel. Fixed per layer
    /// rather than per step, so a CUDA graph's launch keeps its shape as the context
    /// grows: a sliding layer sees at most its window, a full layer the whole
    /// context. A prompt chunk has blocks enough without splitting.
    /// How many ways the chunk kernel splits a chunk of `tokens` tokens' keys: one
    /// per [`NATIVE_CHUNK_SPLIT_KEYS`] of the widest key range, within its buffers.
    fn chunk_splits(&self, tokens: usize) -> usize {
        let past = self.past.get();
        let keys = match self.spec.window {
            Some(w) => (w + tokens).min(past + tokens),
            None => past + tokens,
        };
        let pairs = tokens.div_ceil(NATIVE_CHUNK_TOKENS) * self.spec.kv_heads;
        if pairs > NATIVE_CHUNK_MAX_COUNTERS {
            return 1;
        }
        keys.div_ceil(NATIVE_CHUNK_SPLIT_KEYS)
            .clamp(1, NATIVE_CHUNK_MAX_PARTS / pairs)
    }

    fn native_splits(&self, tokens: usize) -> usize {
        let pairs = tokens * self.spec.kv_heads;
        // A warp's keys are a serial chain of loads and exponentials, so a decode
        // step spreads each (token, kv head) over several blocks; past 16 and 64 the
        // cost of combining the splits outweighs the parallelism gained.
        let (window, full) = attn_splits();
        let splits = if self.spec.window.is_some() {
            window
        } else {
            full
        };
        if pairs > NATIVE_MAX_COUNTERS {
            1
        } else {
            splits.clamp(1, NATIVE_MAX_PARTS / pairs)
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for SinkAttentionRuntimeOp<D> {
    fn n_activation_inputs(&self) -> usize {
        7
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        Vec::new()
    }

    fn pack_args(
        &self,
        inputs: &[(RawPtr, &[usize])],
        _params: &[RawPtr],
        output: RawPtr,
        output_shape: &[usize],
        _output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        let s = &self.spec;
        let past = self.past.get();
        let cache_rows = inputs[3].1[0];
        let t = output_shape[0];
        // A cache shorter than the sequence is a ring: it must hold every key the
        // window can see plus this step's.
        assert!(
            past <= cache_rows || s.window.is_some_and(|w| w + t <= cache_rows),
            "attention: past length {past} exceeds the {cache_rows}-row KV cache"
        );
        // The bias covers keys from `base` on: the ones within its extent of some
        // query of this step (see the rel bias op, which shifts the same way).
        let base = super::rel_bias::bias_base(past, self.rel_extent);
        let bias_stride = inputs[5].1[1];
        let kv = past + t;
        assert!(
            bias_stride >= kv - base,
            "attention: a bias of {bias_stride} keys per row cannot cover keys {base}..{kv}"
        );
        for (ptr, _) in &inputs[..7] {
            visitor.visit_ptr(*ptr);
        }
        visitor.visit_ptr(output);
        visitor.visit_i32(s.heads as i32);
        visitor.visit_i32(s.kv_heads as i32);
        visitor.visit_i32(s.head_dim as i32);
        visitor.visit_i32(past as i32);
        let window = s.window.map_or(i32::MAX / 2, |w| w as i32);
        assert!(
            output_shape[0] <= window as usize,
            "attention: a {}-token step is longer than the {window}-token window",
            output_shape[0]
        );
        // The first key query 0 (position `past`) sees.
        visitor.visit_i32((past as i64 - window as i64 + 1).max(0) as i32);
        visitor.visit_i32(window);
        visitor.visit_i32(bias_stride as i32);
        visitor.visit_i32(base as i32);
        visitor.visit_i32(self.rel_extent as i32);
        visitor.visit_i32(cache_rows as i32);
        // A cache narrower than a row of keys holds packed rows: bf16 pairs
        // (`super::kv_pack16`, 2), which this kernel reads, or int8 rows
        // (`super::kv_quant`, 1), which only the SYCL kernel reads.
        let row = s.kv_heads * s.head_dim;
        let width = inputs[3].1[1];
        let qkv = if width == row {
            0
        } else if width == super::kv_pack16::kv_pack16_words(s.kv_heads, s.head_dim) {
            2
        } else {
            1
        };
        visitor.visit_i32(qkv);
        visitor.visit_f32(s.scale);
        // The chunk kernel takes sixteen tokens a block, so it needs their count.
        if self.prefer_alternate(output_shape) {
            visitor.visit_i32(t as i32);
        }
    }

    /// A prompt chunk: teeny-cuda's chunk kernel, which reads each key tile once for
    /// sixteen tokens where the decode kernel reads it once a token.
    fn prefer_alternate(&self, output_shape: &[usize]) -> bool {
        self.native
            && output_shape[0] >= NATIVE_CHUNK_MIN_ROWS
            && self.spec.heads / self.spec.kv_heads <= NATIVE_CHUNK_MAX_GROUP
    }

    #[cfg(feature = "cuda")]
    fn alternate_native_library(&self) -> Option<std::path::PathBuf> {
        if !self.native || self.spec.heads / self.spec.kv_heads > NATIVE_CHUNK_MAX_GROUP {
            return None;
        }
        teeny_cuda::native::kernel("sink_attention_chunk").ok()
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        let t = output_shape[0];
        if self.prefer_alternate(output_shape) {
            // Sixteen tokens and one kv head a block.
            return [
                t.div_ceil(NATIVE_CHUNK_TOKENS) as u32,
                self.spec.kv_heads as u32,
                self.chunk_splits(t) as u32,
            ];
        }
        if self.native {
            // A (token, kv head) a block, each token's keys split across blocks.
            return [
                (t * self.spec.kv_heads) as u32,
                self.native_splits(t) as u32,
                1,
            ];
        }
        [(t * self.spec.heads) as u32, 1, 1]
    }

    /// On CUDA, teeny-cuda's hand-written kernel: the same arguments and output on the
    /// grid above, each block reading a kv head's keys once for all its query heads.
    #[cfg(feature = "cuda")]
    fn native_library(&self) -> Option<std::path::PathBuf> {
        if !self.native {
            return None;
        }
        match teeny_cuda::native::kernel("sink_attention") {
            Ok(path) => Some(path),
            Err(e) => {
                eprintln!("sink_attention: {e:#}; using Triton's");
                None
            }
        }
    }

    /// The SYCL kernel writes every output element, so the buffer needs no zeroing.
    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn writes_whole_output(&self) -> bool {
        self.native_library().is_some()
    }

    /// On an Intel GPU, teeny-xpu's SYCL kernel `sink_attention`: the same parameters
    /// and grid, with the keys split across sub-groups. `INKLING2_XPU_SYCL=0` keeps
    /// Triton's.
    #[cfg(all(feature = "xpu", not(feature = "x86")))]
    fn native_library(&self) -> Option<std::path::PathBuf> {
        if !crate::kernels::linear::xpu_sycl_linears() {
            return None;
        }
        match teeny_xpu::native::kernel("sink_attention") {
            Ok(dir) => Some(dir),
            Err(e) => {
                eprintln!("sink_attention: SYCL kernel unavailable, using Triton's: {e:#}");
                None
            }
        }
    }
}
