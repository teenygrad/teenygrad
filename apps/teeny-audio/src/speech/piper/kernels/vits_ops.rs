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

//! Graph ops over [`super::vits`]'s kernels.

use core::marker::PhantomData;
use std::any::Any;
use std::sync::Arc;

use teeny_core::device::program::ArgVisitor;
use teeny_core::dtype::FloatBytes;
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};

use super::vits::{
    AffineForward, EmbedForward, GateForward, RelAttentionForward, RopeForward, RowNormForward,
    SpectrumForward,
};

/// Channels per program for the row-wise kernels.
const BLOCK: i32 = 64;
/// A whole row, for layer norm: at least this wide (VITS's encoders are 192 wide, BERT's 768).
const ROW: i32 = 256;
/// The widest row layer norm takes in one program.
const MAX_ROW: usize = 4096;
/// A whole attention head (96 for Piper).
const HEAD: i32 = 128;

/// Declares a parameter-free or parametrised op's boilerplate: `CustomOp` plus its `RuntimeOp`.
macro_rules! custom_op {
    ($op:ident, $name:literal) => {
        impl<D: FloatBytes + Send + Sync + 'static> CustomOp for $op<D> {
            fn name(&self) -> &str {
                $name
            }

            fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
                self.output_shape(input_shapes[0])
            }

            fn as_any(&self) -> &dyn Any {
                self
            }

            fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
                let (kernel, source) = self.kernel();
                Some((
                    kernel.to_string(),
                    source,
                    "entry_point".to_string(),
                    Arc::new(self.runtime()),
                ))
            }
        }
    };
}

/// WaveNet's gate: `[T, 2H]` to `[T, H]`, `tanh(first half) * sigmoid(second half)`.
pub struct GateOp<D> {
    pub hidden: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> GateOp<D> {
    pub fn new(hidden: usize) -> Self {
        Self {
            hidden,
            _phantom: PhantomData,
        }
    }
    fn output_shape(&self, input: &Shape) -> Shape {
        vec![input[0], Some(self.hidden)]
    }
    fn kernel(&self) -> (&'static str, String) {
        ("gate_forward", GateForward::<D>::new(BLOCK).source)
    }
    fn runtime(&self) -> GateRuntimeOp {
        GateRuntimeOp {
            hidden: self.hidden,
        }
    }
}
custom_op!(GateOp, "piper.gate");

pub struct GateRuntimeOp {
    hidden: usize,
}

impl RuntimeOp for GateRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }
    fn param_shapes(&self, _: &[&[usize]], _: &[usize]) -> Vec<Vec<usize>> {
        vec![]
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
        assert_eq!(inputs[0].1[1], 2 * self.hidden, "gate: input channels");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.hidden as i32);
    }
    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [
            (output_shape[0] * self.hidden.div_ceil(BLOCK as usize)) as u32,
            1,
            1,
        ]
    }
}

/// Layer norm over channels, parameters `gamma` and `beta` (`[C]` each).
pub struct RowNormOp<D> {
    pub channels: usize,
    pub eps: f32,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RowNormOp<D> {
    pub fn new(channels: usize, eps: f32) -> Self {
        assert!(
            channels <= MAX_ROW,
            "layer norm: {channels} channels is past one block"
        );
        Self {
            channels,
            eps,
            _phantom: PhantomData,
        }
    }
    fn output_shape(&self, input: &Shape) -> Shape {
        input.clone()
    }
    fn kernel(&self) -> (&'static str, String) {
        let row = (ROW as usize).max(self.channels.next_power_of_two());
        (
            "row_norm_forward",
            RowNormForward::<D>::new(row as i32).source,
        )
    }
    fn runtime(&self) -> RowNormRuntimeOp {
        RowNormRuntimeOp {
            channels: self.channels,
            eps: self.eps,
        }
    }
}
custom_op!(RowNormOp, "piper.layer_norm");

pub struct RowNormRuntimeOp {
    channels: usize,
    eps: f32,
}

impl RuntimeOp for RowNormRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }
    fn param_shapes(&self, _: &[&[usize]], _: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.channels], vec![self.channels]]
    }
    fn param_names(&self) -> &'static [&'static str] {
        &["gamma", "beta"]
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
        assert_eq!(inputs[0].1[1], self.channels, "layer norm: channels");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.channels as i32);
        visitor.visit_f32(self.eps);
    }
    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [output_shape[0] as u32, 1, 1]
    }
}

/// VITS's relative-position self-attention over a fused `[T, 3C]` projection, to `[T, C]`;
/// parameters `emb_rel_k` and `emb_rel_v` (`[2W + 1, d]`, shared by the heads).
pub struct RelAttentionOp<D> {
    pub heads: usize,
    pub head_dim: usize,
    pub window: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RelAttentionOp<D> {
    pub fn new(heads: usize, head_dim: usize, window: usize) -> Self {
        assert!(
            head_dim <= HEAD as usize,
            "attention: head width {head_dim} is past one block"
        );
        Self {
            heads,
            head_dim,
            window,
            _phantom: PhantomData,
        }
    }
    fn output_shape(&self, input: &Shape) -> Shape {
        vec![input[0], Some(self.heads * self.head_dim)]
    }
    fn kernel(&self) -> (&'static str, String) {
        (
            "rel_attention_forward",
            RelAttentionForward::<D>::new(HEAD, self.window as i32).source,
        )
    }
    fn runtime(&self) -> RelAttentionRuntimeOp {
        RelAttentionRuntimeOp {
            heads: self.heads,
            head_dim: self.head_dim,
            window: self.window,
        }
    }
}
custom_op!(RelAttentionOp, "piper.rel_attention");

pub struct RelAttentionRuntimeOp {
    heads: usize,
    head_dim: usize,
    window: usize,
}

impl RuntimeOp for RelAttentionRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }
    fn param_shapes(&self, _: &[&[usize]], _: &[usize]) -> Vec<Vec<usize>> {
        let rel = vec![2 * self.window + 1, self.head_dim];
        vec![rel.clone(), rel]
    }
    fn param_names(&self) -> &'static [&'static str] {
        &["emb_rel_k", "emb_rel_v"]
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
        assert_eq!(
            inputs[0].1[1],
            3 * self.heads * self.head_dim,
            "attention: fused q, k, v"
        );
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(output);
        visitor.visit_i32(inputs[0].1[0] as i32);
        visitor.visit_i32(self.heads as i32);
        visitor.visit_i32(self.head_dim as i32);
        visitor.visit_f32(1.0 / (self.head_dim as f32).sqrt());
    }
    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [(output_shape[0] * self.heads) as u32, 1, 1]
    }
}

/// An embedding lookup, `[T, 1]` ids to `[T, C]` times `scale`; parameter `weight` `[vocab, C]`.
pub struct EmbedOp<D> {
    pub vocab: usize,
    pub channels: usize,
    pub scale: f32,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> EmbedOp<D> {
    pub fn new(vocab: usize, channels: usize, scale: f32) -> Self {
        Self {
            vocab,
            channels,
            scale,
            _phantom: PhantomData,
        }
    }
    fn output_shape(&self, input: &Shape) -> Shape {
        vec![input[0], Some(self.channels)]
    }
    fn kernel(&self) -> (&'static str, String) {
        ("embed_forward", EmbedForward::<D>::new(BLOCK).source)
    }
    fn runtime(&self) -> EmbedRuntimeOp {
        EmbedRuntimeOp {
            vocab: self.vocab,
            channels: self.channels,
            scale: self.scale,
        }
    }
}
custom_op!(EmbedOp, "piper.embed");

pub struct EmbedRuntimeOp {
    vocab: usize,
    channels: usize,
    scale: f32,
}

impl RuntimeOp for EmbedRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }
    fn param_shapes(&self, _: &[&[usize]], _: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.vocab, self.channels]]
    }
    fn param_names(&self) -> &'static [&'static str] {
        &["weight"]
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
        visitor.visit_i32(self.channels as i32);
        visitor.visit_i32(inputs[0].1[1] as i32);
        visitor.visit_f32(self.scale);
    }
    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [
            (output_shape[0] * self.channels.div_ceil(BLOCK as usize)) as u32,
            1,
            1,
        ]
    }
}

/// Rotary position embedding on a fused `[T, 3C]` q/k/v projection (see [`super::vits`]'s
/// `rope_forward`); parameters `cos` and `sin`, `[max_len, rotary]` each.
pub struct RopeOp<D> {
    pub heads: usize,
    pub head_dim: usize,
    pub rotary: usize,
    pub max_len: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RopeOp<D> {
    pub fn new(heads: usize, head_dim: usize, rotary: usize, max_len: usize) -> Self {
        assert!(
            head_dim <= BLOCK as usize,
            "rope: head width {head_dim} is past one block"
        );
        assert!(
            rotary <= head_dim && rotary.is_multiple_of(2),
            "rope: {rotary} rotary channels of {head_dim}"
        );
        Self {
            heads,
            head_dim,
            rotary,
            max_len,
            _phantom: PhantomData,
        }
    }
    fn output_shape(&self, input: &Shape) -> Shape {
        input.clone()
    }
    fn kernel(&self) -> (&'static str, String) {
        ("rope_forward", RopeForward::<D>::new(BLOCK).source)
    }
    fn runtime(&self) -> RopeRuntimeOp {
        RopeRuntimeOp {
            heads: self.heads,
            head_dim: self.head_dim,
            rotary: self.rotary,
            max_len: self.max_len,
        }
    }
}
custom_op!(RopeOp, "vosk.rope");

pub struct RopeRuntimeOp {
    heads: usize,
    head_dim: usize,
    rotary: usize,
    max_len: usize,
}

impl RuntimeOp for RopeRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }
    fn param_shapes(&self, _: &[&[usize]], _: &[usize]) -> Vec<Vec<usize>> {
        vec![
            vec![self.max_len, self.rotary],
            vec![self.max_len, self.rotary],
        ]
    }
    fn param_names(&self) -> &'static [&'static str] {
        &["cos", "sin"]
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
        assert_eq!(
            inputs[0].1[1],
            3 * self.heads * self.head_dim,
            "rope: fused q, k, v"
        );
        assert!(
            inputs[0].1[0] <= self.max_len,
            "rope: {} rows past the table's {}",
            inputs[0].1[0],
            self.max_len
        );
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.heads as i32);
        visitor.visit_i32(self.head_dim as i32);
        visitor.visit_i32(self.rotary as i32);
    }
    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [(output_shape[0] * 3 * self.heads) as u32, 1, 1]
    }
}

/// A per-channel affine map (FiLM) over `[T, C]`; parameters `scale` and `shift` (`[C]` each).
pub struct AffineOp<D> {
    pub channels: usize,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> AffineOp<D> {
    pub fn new(channels: usize) -> Self {
        Self {
            channels,
            _phantom: PhantomData,
        }
    }
    fn output_shape(&self, input: &Shape) -> Shape {
        input.clone()
    }
    fn kernel(&self) -> (&'static str, String) {
        ("affine_forward", AffineForward::<D>::new(BLOCK).source)
    }
    fn runtime(&self) -> AffineRuntimeOp {
        AffineRuntimeOp {
            channels: self.channels,
        }
    }
}
custom_op!(AffineOp, "vosk.affine");

pub struct AffineRuntimeOp {
    channels: usize,
}

impl RuntimeOp for AffineRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }
    fn param_shapes(&self, _: &[&[usize]], _: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.channels], vec![self.channels]]
    }
    fn param_names(&self) -> &'static [&'static str] {
        &["scale", "shift"]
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
        assert_eq!(inputs[0].1[1], self.channels, "affine: channels");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.channels as i32);
    }
    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [
            (output_shape[0] * self.channels.div_ceil(BLOCK as usize)) as u32,
            1,
            1,
        ]
    }
}

/// Vocos's head: `[T, 2N]` log magnitude and phase to `[T, 2N]` real and imaginary parts, the
/// magnitude clipped at `max`.
pub struct SpectrumOp<D> {
    pub bins: usize,
    pub max: f32,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> SpectrumOp<D> {
    pub fn new(bins: usize, max: f32) -> Self {
        Self {
            bins,
            max,
            _phantom: PhantomData,
        }
    }
    fn output_shape(&self, input: &Shape) -> Shape {
        input.clone()
    }
    fn kernel(&self) -> (&'static str, String) {
        ("spectrum_forward", SpectrumForward::<D>::new(BLOCK).source)
    }
    fn runtime(&self) -> SpectrumRuntimeOp {
        SpectrumRuntimeOp {
            bins: self.bins,
            max: self.max,
        }
    }
}
custom_op!(SpectrumOp, "vosk.spectrum");

pub struct SpectrumRuntimeOp {
    bins: usize,
    max: f32,
}

impl RuntimeOp for SpectrumRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }
    fn param_shapes(&self, _: &[&[usize]], _: &[usize]) -> Vec<Vec<usize>> {
        vec![]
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
        assert_eq!(inputs[0].1[1], 2 * self.bins, "spectrum: channels");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.bins as i32);
        visitor.visit_f32(self.max);
    }
    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [
            (output_shape[0] * self.bins.div_ceil(BLOCK as usize)) as u32,
            1,
            1,
        ]
    }
}
