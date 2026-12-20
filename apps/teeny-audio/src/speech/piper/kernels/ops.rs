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

//! Graph ops over [`super::conv`]'s kernels: what a model records, and how each launches.

use core::marker::PhantomData;
use std::any::Any;
use std::sync::Arc;

use teeny_core::device::program::ArgVisitor;
use teeny_core::dtype::FloatBytes;
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};

use super::conv::{
    Conv1dTiledForward, ConvTranspose1dTiledForward, Mean3Forward, POST_BIAS, POST_RESIDUAL,
    POST_TANH,
};

/// Elements per program for elementwise kernels.
const ELEMENTS: i32 = 1024;
/// A tiled convolution's tile: frames, output channels, input channels per `dot`.
const TILE_T: i32 = 32;
const TILE_CO: i32 = 32;
const TILE_CI: i32 = 32;

/// The convolutions' `dot` precision: TF32x3 by default (three TF32 products on matrix units:
/// fp32 accuracy, and on the Arc GPU 5x faster than IEEE); `PIPER_DOT=ieee` or `PIPER_DOT=tf32`
/// (about 1e-3 relative error) to compare.
fn dot_precision() -> i32 {
    match std::env::var("PIPER_DOT")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "ieee" => 0,
        "tf32" => 1,
        _ => 2,
    }
}

/// What a convolution adds after its bias.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Residual {
    None,
    /// The convolution's own input.
    Input,
    /// A second input.
    Other,
}

/// What a convolution does to its input before multiplying.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pre {
    None,
    /// `leaky_relu(x, slope)`.
    LeakyRelu(f32),
    /// Exact GELU, `v * (1 + erf(v / sqrt(2))) / 2` (BERT's).
    Gelu,
    /// SiLU, `v * sigmoid(v)`.
    Silu,
}

impl Pre {
    fn code(self) -> i32 {
        match self {
            Pre::None => 0,
            Pre::LeakyRelu(_) => 1,
            Pre::Gelu => 2,
            Pre::Silu => 3,
        }
    }

    fn slope(self) -> f32 {
        match self {
            Pre::None | Pre::Gelu | Pre::Silu => 0.0,
            Pre::LeakyRelu(s) => s,
        }
    }
}

/// A same-length 1-D convolution over `[T, C_in]` to `[T, C_out]`: weight `[K, C_in, C_out]`,
/// optional bias `[C_out]`, and an optional residual added after it ([`Residual`]).
#[derive(Clone, Debug)]
pub struct Conv1d {
    pub c_in: usize,
    pub c_out: usize,
    pub width: usize,
    pub dilation: usize,
    pub pre: Pre,
    pub bias: bool,
    pub residual: Residual,
    pub tanh: bool,
}

impl Conv1d {
    /// A plain convolution with bias.
    pub fn new(c_in: usize, c_out: usize, width: usize, dilation: usize) -> Self {
        assert!(
            width % 2 == 1,
            "conv1d: same-length padding needs an odd width, not {width}"
        );
        Self {
            c_in,
            c_out,
            width,
            dilation,
            pre: Pre::None,
            bias: true,
            residual: Residual::None,
            tanh: false,
        }
    }

    pub fn pre(mut self, pre: Pre) -> Self {
        self.pre = pre;
        self
    }

    pub fn no_bias(mut self) -> Self {
        self.bias = false;
        self
    }

    /// Adds the input itself (`C_in == C_out`), as HiFi-GAN's resblocks do.
    pub fn residual(mut self) -> Self {
        self.residual = Residual::Input;
        self
    }

    /// Adds a second input `[T, C_out]`, recorded as the op's other input.
    pub fn add(mut self) -> Self {
        self.residual = Residual::Other;
        self
    }

    pub fn tanh(mut self) -> Self {
        self.tanh = true;
        self
    }

    fn post(&self) -> i32 {
        (if self.bias { POST_BIAS } else { 0 })
            | (if self.residual != Residual::None {
                POST_RESIDUAL
            } else {
                0
            })
            | (if self.tanh { POST_TANH } else { 0 })
    }
}

/// [`Conv1d`] as a graph op.
pub struct Conv1dOp<D: FloatBytes + Send + Sync + 'static> {
    pub conv: Conv1d,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> Conv1dOp<D> {
    pub fn new(conv: Conv1d) -> Self {
        Self {
            conv,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for Conv1dOp<D> {
    fn name(&self) -> &str {
        "piper.conv1d"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![input_shapes[0][0], Some(self.conv.c_out)]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let c = &self.conv;
        let kernel = Conv1dTiledForward::<D>::new(
            TILE_T,
            TILE_CO,
            TILE_CI,
            c.width as i32,
            c.dilation as i32,
            c.pre.code(),
            c.post(),
            dot_precision(),
        );
        Some((
            "conv1d_tiled_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(Conv1dRuntimeOp { conv: c.clone() }),
        ))
    }
}

/// Runtime dispatch for [`Conv1dOp`].
pub struct Conv1dRuntimeOp {
    conv: Conv1d,
}

impl RuntimeOp for Conv1dRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        if self.conv.residual == Residual::Other {
            2
        } else {
            1
        }
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        let c = &self.conv;
        let mut shapes = vec![vec![c.width, c.c_in, c.c_out]];
        if c.bias {
            shapes.push(vec![c.c_out]);
        }
        shapes
    }

    fn param_names(&self) -> &'static [&'static str] {
        if self.conv.bias {
            &["weight", "bias"]
        } else {
            &["weight"]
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
        let c = &self.conv;
        assert_eq!(inputs[0].1[1], c.c_in, "conv1d: input channels");
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        // Unused pointers are passed as any valid pointer, never read.
        visitor.visit_ptr(if c.bias { params[1] } else { params[0] });
        visitor.visit_ptr(match c.residual {
            Residual::None => inputs[0].0,
            Residual::Input => {
                assert_eq!(
                    c.c_in, c.c_out,
                    "conv1d: a residual input needs C_in == C_out"
                );
                inputs[0].0
            }
            Residual::Other => {
                assert_eq!(inputs[1].1, output_shape, "conv1d: residual shape");
                inputs[1].0
            }
        });
        visitor.visit_ptr(output);
        visitor.visit_i32(inputs[0].1[0] as i32);
        visitor.visit_i32(c.c_in as i32);
        visitor.visit_i32(c.c_out as i32);
        visitor.visit_f32(c.pre.slope());
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        let tiles =
            output_shape[0].div_ceil(TILE_T as usize) * self.conv.c_out.div_ceil(TILE_CO as usize);
        [tiles as u32, 1, 1]
    }
}

/// HiFi-GAN's upsampling: `[T, C_in]` to `[T * stride, C_out]`, weight `[K, C_in, C_out]`,
/// bias `[C_out]`, padding `(K - stride) / 2`.
#[derive(Clone, Debug)]
pub struct ConvTranspose1d {
    pub c_in: usize,
    pub c_out: usize,
    pub width: usize,
    pub stride: usize,
    pub pre: Pre,
}

impl ConvTranspose1d {
    pub fn new(c_in: usize, c_out: usize, width: usize, stride: usize, pre: Pre) -> Self {
        assert!(
            width.is_multiple_of(stride) && (width - stride).is_multiple_of(2),
            "conv_transpose1d: width {width} must be a multiple of stride {stride}, with even padding"
        );
        Self {
            c_in,
            c_out,
            width,
            stride,
            pre,
        }
    }

    fn padding(&self) -> usize {
        (self.width - self.stride) / 2
    }
}

/// [`ConvTranspose1d`] as a graph op.
pub struct ConvTranspose1dOp<D: FloatBytes + Send + Sync + 'static> {
    pub conv: ConvTranspose1d,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> ConvTranspose1dOp<D> {
    pub fn new(conv: ConvTranspose1d) -> Self {
        Self {
            conv,
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for ConvTranspose1dOp<D> {
    fn name(&self) -> &str {
        "piper.conv_transpose1d"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        vec![
            input_shapes[0][0].map(|t| t * self.conv.stride),
            Some(self.conv.c_out),
        ]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let c = &self.conv;
        let kernel = ConvTranspose1dTiledForward::<D>::new(
            TILE_T,
            TILE_CO,
            TILE_CI,
            c.width as i32,
            c.stride as i32,
            c.padding() as i32,
            c.pre.code(),
            dot_precision(),
        );
        Some((
            "conv_transpose1d_tiled_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(ConvTranspose1dRuntimeOp { conv: c.clone() }),
        ))
    }
}

/// Runtime dispatch for [`ConvTranspose1dOp`].
pub struct ConvTranspose1dRuntimeOp {
    conv: ConvTranspose1d,
}

impl RuntimeOp for ConvTranspose1dRuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        1
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        let c = &self.conv;
        vec![vec![c.width, c.c_in, c.c_out], vec![c.c_out]]
    }

    fn param_names(&self) -> &'static [&'static str] {
        &["weight", "bias"]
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
        let c = &self.conv;
        assert_eq!(inputs[0].1[1], c.c_in, "conv_transpose1d: input channels");
        assert_eq!(
            output_shape[0],
            inputs[0].1[0] * c.stride,
            "conv_transpose1d: output length"
        );
        visitor.visit_ptr(inputs[0].0);
        visitor.visit_ptr(params[0]);
        visitor.visit_ptr(params[1]);
        visitor.visit_ptr(output);
        visitor.visit_i32(inputs[0].1[0] as i32);
        visitor.visit_i32(c.c_in as i32);
        visitor.visit_i32(c.c_out as i32);
        visitor.visit_f32(c.pre.slope());
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        // Phases x frame tiles (over the input's length, plus one) x channel tiles.
        let c = &self.conv;
        let len_in = output_shape[0] / c.stride;
        let tiles =
            c.stride * (len_in + 1).div_ceil(TILE_T as usize) * c.c_out.div_ceil(TILE_CO as usize);
        [tiles as u32, 1, 1]
    }
}

/// `(a + b + c) / 3` over three same-shaped inputs.
pub struct Mean3Op<D: FloatBytes + Send + Sync + 'static> {
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> Default for Mean3Op<D> {
    fn default() -> Self {
        Self {
            _phantom: PhantomData,
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for Mean3Op<D> {
    fn name(&self) -> &str {
        "piper.mean3"
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        input_shapes[0].clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        Some((
            "mean3_forward".to_string(),
            Mean3Forward::<D>::new(ELEMENTS).source,
            "entry_point".to_string(),
            Arc::new(Mean3RuntimeOp),
        ))
    }
}

/// Runtime dispatch for [`Mean3Op`].
pub struct Mean3RuntimeOp;

impl RuntimeOp for Mean3RuntimeOp {
    fn n_activation_inputs(&self) -> usize {
        3
    }

    fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
        vec![]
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
        for input in &inputs[..3] {
            assert_eq!(input.1, output_shape, "mean3: input shapes");
            visitor.visit_ptr(input.0);
        }
        visitor.visit_ptr(output);
        visitor.visit_i32(output_shape.iter().product::<usize>() as i32);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        let n: usize = output_shape.iter().product();
        [n.div_ceil(ELEMENTS as usize) as u32, 1, 1]
    }
}
