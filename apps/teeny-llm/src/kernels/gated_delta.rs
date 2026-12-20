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

//! Gated DeltaNet, the linear attention of Qwen4's recurrent layers (its SPEC.md 4.1,
//! llama.cpp's `build_delta_net` and ggml's `gated_delta_net`). Three kernels:
//!
//! - [`GdnConvOp`]: the causal depthwise convolution of `qkv` over the tokens, then
//!   SiLU, reading the layer's last `width - 1` input rows as history:
//!   `xc[t, c] = silu(sum(k) w[c, k] * X[t + k, c])`, `X = [hist; x]`. With a
//!   dilation `d` it reads `X[t + k * d]` over `(width - 1) * d` rows of history, the
//!   form Qwen4's n-gram embedding mixes its streams with.
//! - [`GdnScanOp`]: the gated delta rule over the step's tokens, from the state the
//!   layer ended the last step in. For each value head `hv` (its query and key head is
//!   `hv % key_heads`, tiled) and token:
//!
//!   ```text
//!   beta = sigmoid(b);  g = softplus(a + dt_bias) * A       (A = -exp(A_log), so g <= 0)
//!   q, k = l2norm(q), l2norm(k)                             (x / sqrt(sum(x^2) + eps))
//!   S    = exp(g) * S                                       S: [dk, dv]
//!   S   += k (beta * (v - S^T k))^T
//!   o    = S^T q / sqrt(dv)
//!   ```
//!
//!   Each program carries one column of one head's state, `S[:, j]`, through the
//!   tokens: the columns of `S` never meet, so a step needs no communication between
//!   programs, and a prompt runs in the same kernel as a decode step.
//! - [`GdnOutNormOp`]: each head's output RMS-normed, scaled by `ssm_norm`, and gated
//!   by `sigmoid(z)` (a sigmoid, where Qwen3.5 has SiLU).
//!
//! **State.** The state is `[dk, value_dim]`, `S_hv[i][j]` at row `i`, column
//! `hv * dv + j`. The scan's output stacks the step's outputs, `[T, value_dim]`, over
//! the states after each of its last `keep` tokens, `[keep * dk, value_dim]`:
//! `keep = 1` for a prompt or a decode step, and `draft + 1` for a speculative
//! verification, so rejecting the last `n` tokens takes the state after token
//! `T - 1 - n` with no recomputation.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// The convolution above. Grid: `[T, ceil(C / BLOCK)]`; `W` is the filter width and
/// `DIL` its dilation.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn gdn_conv_forward<T: Triton, D: Float, const BLOCK: i32, const W: i32>(
    x_ptr: InPtr<T::Pointer<D>>,
    hist_ptr: InPtr<T::Pointer<D>>,
    w_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    C: i32,
    DIL: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::BoolTensor: core::ops::BitAnd<T::BoolTensor, Output = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let t = T::program_id(Axis::X);
    let c = T::arange(0, BLOCK) + T::program_id(Axis::Y) * BLOCK;
    let m = c.lt(C);
    let izeros = T::zeros::<i32>(&[BLOCK]);
    let zeros = T::zeros::<D>(&[BLOCK]);
    let mut acc = T::zeros::<D>(&[BLOCK]);
    let hist_rows = (W - 1) * DIL;
    for k in 0..W {
        // Row `t + k * DIL` of `[hist; x]`: history for the first `(W - 1) * DIL`.
        let src = t + k * DIL;
        let in_hist = (izeros + src).lt(hist_rows);
        let in_x = (izeros + src).ge(hist_rows);
        let h = T::load(
            hist_ptr.add_offsets(c + src * C),
            Some(m & in_hist),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let x = T::load(
            x_ptr.add_offsets(c + (src - hist_rows) * C),
            Some(m & in_x),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let w = T::load(
            w_ptr.add_offsets(c * W + k),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        acc = acc + w * (h + x);
    }
    T::store(
        y_ptr.add_offsets(c + t * C),
        acc * T::sigmoid(acc),
        Some(m),
        &[],
        None,
        None,
    );
}

/// The scan above, one program per state column `col = hv * DV + j`. `DK` (a power of
/// two) is the key head width, and `EPS_BITS` the L2 norm's epsilon as f32 bits.
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn gdn_scan_forward<T: Triton, const DK: i32, const DV: i32, const EPS_BITS: i32>(
    xc_ptr: InPtr<T::Pointer<f32>>,
    b_ptr: InPtr<T::Pointer<f32>>,
    a_ptr: InPtr<T::Pointer<f32>>,
    state_ptr: InPtr<T::Pointer<f32>>,
    dt_ptr: InPtr<T::Pointer<f32>>,
    decay_ptr: InPtr<T::Pointer<f32>>,
    out_ptr: OutPtr<T::Pointer<f32>>,
    TOKENS: i32,
    KEEP: i32,
    HK: i32,
    HV: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::BoolTensor: core::ops::BitAnd<T::BoolTensor, Output = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let col = T::program_id(Axis::X);
    let hv = col / DV;
    let kh = hv % HK;
    let value_dim = HV * DV;
    let key_dim = HK * DK;
    let conv_dim = 2 * key_dim + value_dim;

    let i = T::arange(0, DK);
    let izeros = T::zeros::<i32>(&[DK]);
    let first = i.lt(1);
    let eps = T::cast::<i32, f32>(T::full(&[DK], EPS_BITS), None, true);
    let one = T::full(&[DK], 1.0f32);
    let inv_sqrt_dv = one / T::sqrt(T::cast::<i32, f32>(izeros + DV, None, false));
    let dt = T::load(
        dt_ptr.add_offsets(izeros + (hv)),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let decay = T::load(
        decay_ptr.add_offsets(izeros + (hv)),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );

    let mut s = T::load(
        state_ptr.add_offsets(i * value_dim + col),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    for t in 0..TOKENS {
        let row = t * conv_dim;
        let q = T::load(
            xc_ptr.add_offsets(i + (row + kh * DK)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        );
        let k = T::load(
            xc_ptr.add_offsets(i + (row + key_dim + kh * DK)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        );
        let v = T::load(
            xc_ptr.add_offsets(izeros + (row + 2 * key_dim + col)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        );
        let beta = T::sigmoid(T::load(
            b_ptr.add_offsets(izeros + (t * HV + hv)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        ));
        let x = T::load(
            a_ptr.add_offsets(izeros + (t * HV + hv)),
            None,
            None,
            &[],
            None,
            None,
            None,
            false,
        ) + dt;
        // softplus, which is x itself past 20 (where exp would only round to it).
        let softplus = T::where_(T::gt_scalar(x, 20.0f32), x, T::log(one + T::exp(x)));
        let g = softplus * decay;

        let q = q / T::sqrt(T::broadcast_to(T::sum(q * q, Some(0), true), &[DK]) + eps);
        let k = k / T::sqrt(T::broadcast_to(T::sum(k * k, Some(0), true), &[DK]) + eps);

        s = s * T::exp(g);
        let sk = T::broadcast_to(T::sum(s * k, Some(0), true), &[DK]);
        s = s + k * (beta * (v - sk));
        let o = T::broadcast_to(T::sum(s * q, Some(0), true), &[DK]) * inv_sqrt_dv;
        T::store(
            out_ptr.add_offsets(izeros + (t * value_dim + col)),
            o,
            Some(first),
            &[],
            None,
            None,
        );

        // The state after each of the last `KEEP` tokens.
        let slot = t - (TOKENS - KEEP);
        let kept = (izeros + slot).ge(0);
        T::store(
            out_ptr.add_offsets(i * value_dim + ((TOKENS + slot * DK) * value_dim + col)),
            s,
            Some(kept & i.ge(0)),
            &[],
            None,
            None,
        );
    }
}

/// `y[t, hv * DV + j] = rmsnorm(o[t, hv, :])[j] * w[j] * sigmoid(z[t, hv * DV + j])`,
/// one program per (token, head). `o` is read from the top `T` rows of the scan's
/// output.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn gdn_out_norm_forward<T: Triton, const BLOCK: i32, const EPS_BITS: i32>(
    z_ptr: InPtr<T::Pointer<f32>>,
    o_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<f32>>,
    DV: i32,
    HV: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let t = T::program_id(Axis::X);
    let hv = T::program_id(Axis::Y);
    let j = T::arange(0, BLOCK);
    let m = j.lt(DV);
    let zeros = T::zeros::<f32>(&[BLOCK]);
    let at = j + (t * HV * DV + hv * DV);
    let o = T::load(
        o_ptr.add_offsets(at),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let z = T::load(
        z_ptr.add_offsets(at),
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
    let eps = T::cast::<i32, f32>(T::full(&[BLOCK], EPS_BITS), None, true);
    let n = T::cast::<i32, f32>(T::zeros::<i32>(&[BLOCK]) + DV, None, false);
    let ms = T::broadcast_to(T::sum(o * o, Some(0), true), &[BLOCK]) / n;
    let y = o / T::sqrt(ms + eps) * w * T::sigmoid(z);
    T::store(y_ptr.add_offsets(at), y, Some(m), &[], None, None);
}

// ---------------------------------------------------------------------------
// Graph-level ops
// ---------------------------------------------------------------------------

use std::any::Any;
use std::sync::Arc;

use teeny_core::device::program::ArgVisitor;
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};

/// Lanes per program of [`GdnConvOp`].
const CONV_BLOCK: i32 = 256;

/// The convolution and SiLU. Inputs: `x` (`[T, channels]`) and `hist`
/// (`[(width - 1) * dilation, channels]`, zeros at a sequence's start); parameter:
/// `weight` (`[channels, width]`, GGUF's `ssm_conv1d.weight`).
pub struct GdnConvOp {
    /// Channels, `2 * key_dim + value_dim`.
    pub channels: usize,
    /// Filter width, `ssm.conv_kernel`.
    pub width: usize,
    /// Rows from one tap to the next: 1 for Gated DeltaNet.
    pub dilation: usize,
}

impl CustomOp for GdnConvOp {
    fn name(&self) -> &str {
        "llm.gdn_conv"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        input_shapes[0].clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        assert!(
            self.width >= 2,
            "GDN conv: a width of {} keeps no history",
            self.width
        );
        let kernel = GdnConvForward::<f32>::new(CONV_BLOCK, self.width as i32);
        Some((
            "gdn_conv_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(GdnConvRuntimeOp {
                channels: self.channels,
                width: self.width,
                dilation: self.dilation,
            }),
        ))
    }
}

/// Runtime dispatch for [`GdnConvOp`].
pub struct GdnConvRuntimeOp {
    channels: usize,
    width: usize,
    dilation: usize,
}

impl RuntimeOp for GdnConvRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        2
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.channels, self.width]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight"]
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
        assert_eq!(inputs[0].1[1], self.channels, "GDN conv: input width");
        assert_eq!(
            inputs[1].1,
            [(self.width - 1) * self.dilation, self.channels],
            "GDN conv: history shape"
        );
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(inputs[1].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.channels as i32);
        visitor.visit_i32(self.dilation as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [
            output_shape[0] as u32,
            self.channels.div_ceil(CONV_BLOCK as usize) as u32,
            1,
        ]
    }
}

/// A Gated DeltaNet layer's shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdnDims {
    /// Query and key heads, `ssm.group_count`.
    pub key_heads: usize,
    /// Value heads, `ssm.time_step_rank`; a multiple of `key_heads`.
    pub value_heads: usize,
    /// A head's width, `ssm.state_size`, for keys and values alike.
    pub head_dim: usize,
    /// The L2 and RMS norms' epsilon.
    pub eps: f32,
}

impl GdnDims {
    /// `key_heads * head_dim`.
    pub fn key_dim(&self) -> usize {
        self.key_heads * self.head_dim
    }

    /// `value_heads * head_dim`.
    pub fn value_dim(&self) -> usize {
        self.value_heads * self.head_dim
    }

    /// The convolution's channels, `[q | k | v]`.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// The scan. Inputs: the convolution's output `[T, conv_dim]`, the beta and alpha
/// logits (`[T, value_heads]` each) and the state (`[head_dim, value_dim]`); parameters:
/// `dt_bias` and `a` (`[value_heads]` each, `a` storing `-exp(A_log)`). Output: the
/// step's outputs over the states after its last `keep` tokens,
/// `[T + keep * head_dim, value_dim]`.
pub struct GdnScanOp {
    /// The layer's shape.
    pub dims: GdnDims,
    /// States to keep: the last `keep` tokens'.
    pub keep: usize,
}

impl GdnScanOp {
    /// A scan keeping the states after the last `keep` tokens.
    ///
    /// # Panics
    /// If the head width is not a power of two, the value heads are not a multiple of
    /// the key heads, or `keep` is 0.
    pub fn new(dims: GdnDims, keep: usize) -> Self {
        assert!(
            dims.head_dim.is_power_of_two(),
            "GDN scan: head width {} is not a power of two",
            dims.head_dim
        );
        assert!(
            dims.key_heads > 0 && dims.value_heads.is_multiple_of(dims.key_heads),
            "GDN scan: {} value heads do not tile {} key heads",
            dims.value_heads,
            dims.key_heads
        );
        assert!(keep > 0, "GDN scan: keep at least the last token's state");
        Self { dims, keep }
    }
}

impl CustomOp for GdnScanOp {
    fn name(&self) -> &str {
        "llm.gdn_scan"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        let rows = input_shapes[0][0].map(|t| t + self.keep * self.dims.head_dim);
        vec![rows, Some(self.dims.value_dim())]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let d = self.dims;
        let kernel =
            GdnScanForward::new(d.head_dim as i32, d.head_dim as i32, d.eps.to_bits() as i32);
        Some((
            "gdn_scan_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(GdnScanRuntimeOp {
                dims: d,
                keep: self.keep,
            }),
        ))
    }
}

/// Runtime dispatch for [`GdnScanOp`].
pub struct GdnScanRuntimeOp {
    dims: GdnDims,
    keep: usize,
}

impl RuntimeOp for GdnScanRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        4
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.dims.value_heads], vec![self.dims.value_heads]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["dt_bias", "a"]
    }

    fn overwrites_output(&self) -> bool {
        true
    }

    fn compute_concrete_output_shape(
        &self,
        input_shapes: &[&[usize]],
        _resolved: &[usize],
    ) -> Vec<usize> {
        vec![
            input_shapes[0][0] + self.keep * self.dims.head_dim,
            self.dims.value_dim(),
        ]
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
        let d = self.dims;
        let t = inputs[0].1[0];
        assert_eq!(inputs[0].1[1], d.conv_dim(), "GDN scan: conv output width");
        assert_eq!(inputs[1].1, [t, d.value_heads], "GDN scan: beta logits");
        assert_eq!(inputs[2].1, [t, d.value_heads], "GDN scan: alpha logits");
        assert_eq!(inputs[3].1, [d.head_dim, d.value_dim()], "GDN scan: state");
        assert!(
            t >= self.keep,
            "GDN scan: keeping {} states needs as many tokens, not {t}",
            self.keep
        );
        for (ptr, _) in &inputs[..4] {
            visitor.visit_ptr(*ptr);
        }
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(output);
        visitor.visit_i32(t as i32);
        visitor.visit_i32(self.keep as i32);
        visitor.visit_i32(d.key_heads as i32);
        visitor.visit_i32(d.value_heads as i32);
    }

    fn grid(&self, _output_shape: &[usize]) -> [u32; 3] {
        [self.dims.value_dim() as u32, 1, 1]
    }
}

/// The output norm and gate. Inputs: `z` (`[T, value_dim]`) and the scan's output
/// (only its top `T` rows are read); parameter: `weight` (`[head_dim]`, `ssm_norm`).
pub struct GdnOutNormOp {
    /// The layer's shape.
    pub dims: GdnDims,
}

impl CustomOp for GdnOutNormOp {
    fn name(&self) -> &str {
        "llm.gdn_out_norm"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        input_shapes[0].clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let d = self.dims;
        let kernel = GdnOutNormForward::new(
            d.head_dim.next_power_of_two() as i32,
            d.eps.to_bits() as i32,
        );
        Some((
            "gdn_out_norm_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(GdnOutNormRuntimeOp { dims: d }),
        ))
    }
}

/// Runtime dispatch for [`GdnOutNormOp`].
pub struct GdnOutNormRuntimeOp {
    dims: GdnDims,
}

impl RuntimeOp for GdnOutNormRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        2
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.dims.head_dim]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight"]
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
        let d = self.dims;
        assert_eq!(inputs[0].1[1], d.value_dim(), "GDN out norm: gate width");
        assert!(
            inputs[1].1[0] >= inputs[0].1[0],
            "GDN out norm: the scan's {} rows hold no output for {} tokens",
            inputs[1].1[0],
            inputs[0].1[0]
        );
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(inputs[1].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(output);
        visitor.visit_i32(d.head_dim as i32);
        visitor.visit_i32(d.value_heads as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [output_shape[0] as u32, self.dims.value_heads as u32, 1]
    }
}

// ---------------------------------------------------------------------------
// The state between steps, on the host
// ---------------------------------------------------------------------------

/// The convolution's history after a step: the last `width - 1` rows of
/// `[hist; x]`, where `x` is the step's `[T, channels]` convolution input (its first
/// `tokens` rows, for a step whose later tokens were rejected).
pub fn next_history(
    hist: &[f32],
    x: &[f32],
    channels: usize,
    width: usize,
    tokens: usize,
) -> Vec<f32> {
    last_rows(hist, x, channels, width - 1, tokens)
}

/// The last `rows` rows of `[hist; x[..tokens]]`, both `channels` wide, `hist` being
/// `rows` rows: a causal convolution's history after a step, for any dilation.
pub fn last_rows(hist: &[f32], x: &[f32], channels: usize, rows: usize, tokens: usize) -> Vec<f32> {
    assert_eq!(
        hist.len(),
        rows * channels,
        "conv history: {} values, not {rows} rows of {channels}",
        hist.len()
    );
    assert!(
        x.len() >= tokens * channels,
        "conv history: {tokens} tokens of {channels} channels need {} values, not {}",
        tokens * channels,
        x.len()
    );
    let stacked: Vec<f32> = hist
        .iter()
        .chain(&x[..tokens * channels])
        .copied()
        .collect();
    stacked[stacked.len() - rows * channels..].to_vec()
}

/// The state after token `token` of a step of `tokens`, from a scan's output that kept
/// the last `keep` states: the next step's state, when that step resumes after `token`.
///
/// # Errors
/// If `token` is not one of the last `keep`.
pub fn state_after(
    scan: &[f32],
    dims: GdnDims,
    tokens: usize,
    keep: usize,
    token: usize,
) -> anyhow::Result<&[f32]> {
    anyhow::ensure!(
        token < tokens && token + keep >= tokens,
        "GDN state: the scan kept the states after tokens {}..{tokens}, not after token {token}",
        tokens - keep
    );
    let size = dims.head_dim * dims.value_dim();
    let at = tokens * dims.value_dim() + (token + keep - tokens) * size;
    anyhow::ensure!(
        scan.len() >= at + size,
        "GDN state: a scan output of {} values is too short for {tokens} tokens keeping {keep}",
        scan.len()
    );
    Ok(&scan[at..at + size])
}
