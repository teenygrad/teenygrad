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

//! Graph ops over [`super::sdp`]'s kernels.

use core::marker::PhantomData;
use std::any::Any;
use std::sync::Arc;

use teeny_core::device::program::ArgVisitor;
use teeny_core::dtype::FloatBytes;
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};

use super::sdp::{DwconvForward, NormGeluForward, SplineInverseForward};

/// Channels per program for the depthwise convolution.
const BLOCK: i32 = 64;
/// A whole row, for the norm (192 wide).
const ROW: i32 = 256;

fn lowered(
    kernel: &str,
    source: String,
    rt: impl RuntimeOp + 'static,
) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
    Some((
        kernel.to_string(),
        source,
        "entry_point".to_string(),
        Arc::new(rt),
    ))
}

/// A depthwise same-length convolution `[T, C]` to `[T, C]`; `weight` `[K, C]`, `bias` `[C]`.
pub struct DwConvOp<D> {
    pub channels: usize,
    pub width: usize,
    pub dilation: usize,
    _phantom: PhantomData<D>,
}

impl<D> DwConvOp<D> {
    pub fn new(channels: usize, width: usize, dilation: usize) -> Self {
        assert!(
            width % 2 == 1,
            "depthwise conv: same-length padding needs an odd width"
        );
        Self {
            channels,
            width,
            dilation,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for DwConvOp<D> {
    fn name(&self) -> &str {
        "piper.dwconv"
    }
    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        input_shapes[0].clone()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let k = DwconvForward::<D>::new(BLOCK, self.width as i32, self.dilation as i32);
        lowered(
            "dwconv_forward",
            k.source,
            DwConvRuntimeOp {
                channels: self.channels,
                width: self.width,
            },
        )
    }
}

pub struct DwConvRuntimeOp {
    channels: usize,
    width: usize,
}

impl RuntimeOp for DwConvRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }
    fn param_shapes(&self, _: &[&[usize]], _: &[usize]) -> Vec<Vec<usize>> {
        vec![vec![self.width, self.channels], vec![self.channels]]
    }
    fn param_names(&self) -> &'static [&'static str] {
        &["weight", "bias"]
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
        assert_eq!(inputs[0].1[1], self.channels, "depthwise conv: channels");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(output);
        visitor.visit_i32(inputs[0].1[0] as i32);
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

/// `gelu(layer_norm(x))`, plus a second input if `residual`; `gamma`, `beta` `[C]`.
pub struct NormGeluOp<D> {
    pub channels: usize,
    pub eps: f32,
    pub residual: bool,
    _phantom: PhantomData<D>,
}

impl<D> NormGeluOp<D> {
    pub fn new(channels: usize, eps: f32, residual: bool) -> Self {
        assert!(
            channels <= ROW as usize,
            "norm: {channels} channels is past one block"
        );
        Self {
            channels,
            eps,
            residual,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for NormGeluOp<D> {
    fn name(&self) -> &str {
        "piper.norm_gelu"
    }
    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        input_shapes[0].clone()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let k = NormGeluForward::<D>::new(ROW, self.residual as i32);
        lowered(
            "norm_gelu_forward",
            k.source,
            NormGeluRuntimeOp {
                channels: self.channels,
                eps: self.eps,
                residual: self.residual,
            },
        )
    }
}

pub struct NormGeluRuntimeOp {
    channels: usize,
    eps: f32,
    residual: bool,
}

impl RuntimeOp for NormGeluRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        if self.residual { 2 } else { 1 }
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
        output_shape: &[usize],
        _output_row_stride: i32,
        visitor: &mut dyn ArgVisitor,
    ) {
        assert_eq!(inputs[0].1[1], self.channels, "norm: channels");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(if self.residual {
            assert_eq!(inputs[1].1, output_shape, "norm: residual shape");
            inputs[1].0
        } else {
            inputs[0].0
        });
        visitor.visit_ptr(output);
        visitor.visit_i32(self.channels as i32);
        visitor.visit_f32(self.eps);
    }
    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [output_shape[0] as u32, 1, 1]
    }
}

/// ConvFlow's inverse spline: `z` `[T, 2]` and, as the second input, its projection
/// `[T, 3 * bins - 1]`; transforms channel `p1`, copies the other.
pub struct SplineOp<D> {
    pub bins: usize,
    pub p1: usize,
    pub tail: f32,
    pub wscale: f32,
    _phantom: PhantomData<D>,
}

impl<D> SplineOp<D> {
    pub fn new(bins: usize, p1: usize, tail: f32, wscale: f32) -> Self {
        assert!(p1 < 2, "spline: z has two channels");
        Self {
            bins,
            p1,
            tail,
            wscale,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for SplineOp<D> {
    fn name(&self) -> &str {
        "piper.spline_inverse"
    }
    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        input_shapes[0].clone()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let k = SplineInverseForward::<D>::new(self.bins as i32);
        lowered(
            "spline_inverse_forward",
            k.source,
            SplineRuntimeOp {
                bins: self.bins,
                p1: self.p1,
                tail: self.tail,
                wscale: self.wscale,
            },
        )
    }
}

pub struct SplineRuntimeOp {
    bins: usize,
    p1: usize,
    tail: f32,
    wscale: f32,
}

impl RuntimeOp for SplineRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        2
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
        assert_eq!(inputs[0].1[1], 2, "spline: z channels");
        assert_eq!(
            inputs[1].1[1],
            3 * self.bins - 1,
            "spline: projection channels"
        );
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(inputs[1].0);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.p1 as i32);
        visitor.visit_f32(self.tail);
        visitor.visit_f32(self.wscale);
    }
    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        [output_shape[0] as u32, 1, 1]
    }
}
