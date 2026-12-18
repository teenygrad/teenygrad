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

//! Token embedding: `y[t, :] = w[ids[t], :] * scale`.
//!
//! Models differ in the scale and in how the table is stored:
//!
//! - **Scale.** Gemma (`Gemma3TextScaledWordEmbedding`) multiplies by `sqrt(hidden)`;
//!   most models don't scale at all ([`EmbedOp::scaled`] is 1 by default), and some
//!   follow the lookup with a norm instead (Inkling-2's `embed_norm`). Multiplying by 1 is
//!   exact, so an unscaled embedding loses nothing to the shared kernel.
//! - **Storage.** [`EmbedWeights::F32`] keeps the table as it is; [`EmbedWeights::Bf16Pairs`]
//!   keeps a bf16 checkpoint's table two to a word, half the bytes, which for a
//!   201024-token vocabulary is 0.9 GB less to load.
//!
//! Token ids arrive as an `f32` activation `[T]`, exact for ids below 2^24. Grid:
//! `T * ceil(H / BLOCK)` (`H / 2` for bf16 pairs).

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// `y[t, :] = w[ids[t], :] * scale`, on f32 weights.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn embed_forward<T: Triton, D: Float, const BLOCK: i32>(
    ids_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    H: i32,
    scale: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let tiles = (H + BLOCK - 1) / BLOCK;
    let pid = T::program_id(Axis::X);
    let t = pid / tiles;
    let tile = pid % tiles;
    let izero = T::zeros::<i32>(&[BLOCK]);
    let h = T::arange(0, BLOCK) + tile * BLOCK;
    let m = h.lt(H);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let id = T::load(
        ids_ptr.add_offsets(izero + t),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let row = T::cast::<D, i32>(id, None, false);
    let w = T::load(
        w_ptr.add_offsets(h + row * H),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    T::store(
        y_ptr.add_offsets(h + t * H),
        w * T::full(&[BLOCK], D::from_f64(scale as f64)),
        Some(m),
        &[],
        None,
        None,
    );
}

/// The scaled lookup, on bf16 weights two to a word: word `j` of a row
/// holds column `j` in its low half and column `j + H / 2` in its high half
/// ([`crate::kernels::linear::pack_bf16_halves`]), and a bf16 is the top half of its
/// f32, so each half becomes the exact f32 with a shift or a mask. Half the bytes of
/// an f32 table, which for a 201024-token vocabulary is 0.9 GB less to load.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn embed_bf16_forward<T: Triton, D: Float, const BLOCK: i32>(
    ids_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    H: i32,
    scale: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::BitAnd<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Shl<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Add<T::I32Tensor, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let half = H / 2;
    let tiles = (half + BLOCK - 1) / BLOCK;
    let pid = T::program_id(Axis::X);
    let t = pid / tiles;
    let tile = pid % tiles;
    let izero = T::zeros::<i32>(&[BLOCK]);
    let j = T::arange(0, BLOCK) + tile * BLOCK;
    let m = j.lt(half);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let id = T::load(
        ids_ptr.add_offsets(izero + t),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let row = T::cast::<D, i32>(id, None, false);
    let word = T::cast::<D, i32>(
        T::load(
            w_ptr.add_offsets(j + row * half),
            Some(m),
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
    let sc = T::full(&[BLOCK], D::from_f64(scale as f64));
    let lo = T::cast::<i32, D>(word << 16, None, true);
    let hi = T::cast::<i32, D>(word & -65536, None, true);
    T::store(
        y_ptr.add_offsets(j + t * H),
        lo * sc,
        Some(m),
        &[],
        None,
        None,
    );
    T::store(
        y_ptr.add_offsets(j + (t * H + half)),
        hi * sc,
        Some(m),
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
use teeny_core::model::{IndexWords, InputDist, RawPtr, RuntimeOp};

/// How an [`EmbedOp`]'s table is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedWeights {
    /// Slot `weight`, `[vocab, hidden]` f32s.
    F32,
    /// Slot `weight_bf16`, `[vocab, hidden / 2]` words: word `j` of a row holds column
    /// `j` in its low half and column `j + hidden / 2` in its high half
    /// ([`crate::kernels::linear::pack_bf16_halves`]).
    Bf16Pairs,
}

/// Graph-level embedding: ids `[T]` to `[T, hidden]`.
pub struct EmbedOp<D: FloatBytes + Send + Sync + 'static> {
    /// Vocabulary size.
    pub vocab: usize,
    /// Hidden size.
    pub hidden: usize,
    /// How the table is stored.
    pub weights: EmbedWeights,
    /// What every row is multiplied by.
    pub scale: f32,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> EmbedOp<D> {
    /// An unscaled lookup in a `vocab` x `hidden` table stored as `weights`.
    pub fn new(vocab: usize, hidden: usize, weights: EmbedWeights) -> Self {
        assert!(
            weights == EmbedWeights::F32 || hidden.is_multiple_of(2),
            "embed: a hidden size of {hidden} can't be stored as bf16 pairs; it must be even"
        );
        Self {
            vocab,
            hidden,
            weights,
            scale: 1.0,
            _phantom: PhantomData,
        }
    }

    /// The lookup with every row multiplied by `scale`.
    pub fn scaled(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// Lanes per program, along the row (along each half, for bf16 pairs).
    const BLOCK: i32 = 128;

    /// Table columns per program's lanes: whole rows for f32, half rows for bf16 pairs.
    fn width(&self) -> usize {
        match self.weights {
            EmbedWeights::F32 => self.hidden,
            EmbedWeights::Bf16Pairs => self.hidden / 2,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for EmbedOp<D> {
    fn name(&self) -> &str {
        "llm.embed"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.hidden)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let (entry, source) = match self.weights {
            EmbedWeights::F32 => ("embed_forward", EmbedForward::<D>::new(Self::BLOCK).source),
            EmbedWeights::Bf16Pairs => (
                "embed_bf16_forward",
                EmbedBf16Forward::<D>::new(Self::BLOCK).source,
            ),
        };
        Some((
            entry.to_string(),
            source,
            "entry_point".to_string(),
            Arc::new(EmbedRuntimeOp::<D> {
                vocab: self.vocab,
                hidden: self.hidden,
                width: self.width(),
                weights: self.weights,
                scale: self.scale,
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`EmbedOp`].
pub struct EmbedRuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    vocab: usize,
    hidden: usize,
    width: usize,
    weights: EmbedWeights,
    scale: f32,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for EmbedRuntimeOp<D> {
    /// Token ids, whole floats below the vocabulary size.
    fn bench_input(&self, slot: usize) -> InputDist {
        match slot {
            0 => InputDist::Bounded {
                max: self.vocab,
                words: IndexWords::F32,
            },
            _ => InputDist::Uniform,
        }
    }

    fn index_slots(&self) -> &'static [usize] {
        &[0]
    }

    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.vocab, self.width]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        match self.weights {
            EmbedWeights::F32 => &["weight"],
            EmbedWeights::Bf16Pairs => &["weight_bf16"],
        }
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
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.hidden as i32);
        visitor.visit_f32(self.scale);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        let tiles = self.width.div_ceil(EmbedOp::<D>::BLOCK as usize);
        [(output_shape[0] * tiles) as u32, 1, 1]
    }
}

// teeny-runtime comes with a model, not with the kernels alone.
#[cfg(all(test, any(feature = "functiongemma3", feature = "inkling2")))]
mod bench_input_tests {
    use super::*;
    use teeny_runtime::tune::{Rng, bench_slots};

    #[test]
    fn test_embedding_ids_stay_in_range() {
        for weights in [EmbedWeights::F32, EmbedWeights::Bf16Pairs] {
            let op = EmbedRuntimeOp::<f32> {
                vocab: 50,
                hidden: 8,
                width: EmbedOp::<f32>::new(50, 8, weights).width(),
                weights,
                scale: 1.0,
                _phantom: PhantomData,
            };
            let slots = bench_slots(&op, "embed", 1, &[256, 400], &[], &mut Rng::new(7)).unwrap();
            assert!(
                slots[0]
                    .iter()
                    .all(|&id| (0.0..50.0).contains(&id) && id.fract() == 0.0),
                "{weights:?}: {:?}",
                &slots[0][..8]
            );
            assert_eq!(slots[1].len(), 400, "{weights:?}");
        }
    }
}
