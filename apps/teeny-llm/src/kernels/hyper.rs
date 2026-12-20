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

//! Hyper-connections (Qwen4's SPEC.md 3): the residual is `HC` streams of `E`, a row
//! of `[T, HC * E]` stream-major (stream `s` at `s * E`), which every block reads
//! through a mix and writes back through a combine.
//!
//! ```text
//! xn   = gnorm(R)                                  each stream RMS-normed, times its gamma
//! lo   = silu(down(xn)[.. LR] / HC)                (hc_act)
//! h    = sum(s) xn[s] * sigmoid(up(lo)[s]) / HC    (hc_collapse)
//! R[s] += 2 * sigmoid(down(xn)[LR + s] / HC) * y   (hc_combine; `y` the block's output)
//! ```
//!
//! `down` is the merged `[down | inject]` projection (`LR + HC` outputs), or `down`
//! alone (`LR`) for the head's mix, which has no combine.
//!
//! The ops here, each one program per (token, stream) or (token, chunk of lanes):
//! [`GroupNormOp`], [`HcActOp`], [`HcCollapseOp`], [`HcCombineOp`], [`HcExpandOp`] (the
//! residual's start: `HC` copies of the embedding) and [`PleGateOp`], the per-stream
//! gate of the n-gram embedding (SPEC.md 2.3).

use teeny_core::dtype::{AddOffsets, Comparison, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// Each `E`-wide stream of a row RMS-normed and scaled by its stream's gamma, one
/// program per (token, stream).
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn group_norm_forward<T: Triton, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<f32>>,
    w_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<f32>>,
    E: i32,
    HC: i32,
    eps: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let pid = T::program_id(Axis::X);
    let t = pid / HC;
    let s = pid % HC;
    let base = t * HC * E + s * E;
    let j = T::arange(0, BLOCK);
    let zeros = T::zeros::<f32>(&[BLOCK]);
    let chunks = (E + BLOCK - 1) / BLOCK;
    let mut ss = T::zeros::<f32>(&[BLOCK]);
    for c in 0..chunks {
        let i = j + c * BLOCK;
        let m = i.lt(E);
        let x = T::load(
            x_ptr.add_offsets(i + base),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        ss = ss + x * x;
    }
    let n = T::cast::<i32, f32>(T::zeros::<i32>(&[BLOCK]) + E, None, false);
    let ms = T::broadcast_to(T::sum(ss, Some(0), true), &[BLOCK]) / n;
    let r = T::full(&[BLOCK], 1.0f32) / T::sqrt(ms + T::full(&[BLOCK], eps));
    for c in 0..chunks {
        let i = j + c * BLOCK;
        let m = i.lt(E);
        let x = T::load(
            x_ptr.add_offsets(i + base),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let w = T::load(
            w_ptr.add_offsets(i + s * E),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        T::store(
            y_ptr.add_offsets(i + base),
            x * r * w,
            Some(m),
            &[],
            None,
            None,
        );
    }
}

/// `y[t, i] = silu(x[t, i] / HC)` for the first `LR` of each row of `IN`. Grid:
/// `[T, ceil(LR / BLOCK)]`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn hc_act_forward<T: Triton, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<f32>>,
    LR: i32,
    IN: i32,
    HC: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let t = T::program_id(Axis::X);
    let i = T::arange(0, BLOCK) + T::program_id(Axis::Y) * BLOCK;
    let m = i.lt(LR);
    let zeros = T::zeros::<f32>(&[BLOCK]);
    let hc = T::cast::<i32, f32>(T::zeros::<i32>(&[BLOCK]) + HC, None, false);
    let x = T::load(
        x_ptr.add_offsets(i + t * IN),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    ) / hc;
    T::store(
        y_ptr.add_offsets(i + t * LR),
        x * T::sigmoid(x),
        Some(m),
        &[],
        None,
        None,
    );
}

/// `h[t, e] = sum(s) xn[t, s, e] * sigmoid(gate[t, s, e]) / HC`. Grid:
/// `[T, ceil(E / BLOCK)]`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn hc_collapse_forward<T: Triton, const BLOCK: i32>(
    xn_ptr: InPtr<T::Pointer<f32>>,
    gate_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<f32>>,
    E: i32,
    HC: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let t = T::program_id(Axis::X);
    let e = T::arange(0, BLOCK) + T::program_id(Axis::Y) * BLOCK;
    let m = e.lt(E);
    let zeros = T::zeros::<f32>(&[BLOCK]);
    let mut h = T::zeros::<f32>(&[BLOCK]);
    for s in 0..HC {
        let at = e + (t * HC * E + s * E);
        let x = T::load(
            xn_ptr.add_offsets(at),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let g = T::load(
            gate_ptr.add_offsets(at),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        h = h + x * T::sigmoid(g);
    }
    let hc = T::cast::<i32, f32>(T::zeros::<i32>(&[BLOCK]) + HC, None, false);
    T::store(
        y_ptr.add_offsets(e + t * E),
        h / hc,
        Some(m),
        &[],
        None,
        None,
    );
}

/// `R'[t, s, e] = R[t, s, e] + 2 * sigmoid(inj[t, LR + s] / HC) * y[t, e]`, `inj` rows
/// of `IN`. Grid: `[T * HC, ceil(E / BLOCK)]`.
#[allow(clippy::multiple_bound_locations, clippy::too_many_arguments)]
#[kernel]
pub fn hc_combine_forward<T: Triton, const BLOCK: i32>(
    r_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: InPtr<T::Pointer<f32>>,
    inj_ptr: InPtr<T::Pointer<f32>>,
    out_ptr: OutPtr<T::Pointer<f32>>,
    E: i32,
    HC: i32,
    LR: i32,
    IN: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let pid = T::program_id(Axis::X);
    let t = pid / HC;
    let s = pid % HC;
    let e = T::arange(0, BLOCK) + T::program_id(Axis::Y) * BLOCK;
    let m = e.lt(E);
    let zeros = T::zeros::<f32>(&[BLOCK]);
    let izeros = T::zeros::<i32>(&[BLOCK]);
    let hc = T::cast::<i32, f32>(izeros + HC, None, false);
    let inj = T::load(
        inj_ptr.add_offsets(izeros + (t * IN + LR + s)),
        None,
        None,
        &[],
        None,
        None,
        None,
        false,
    );
    let w = T::full(&[BLOCK], 2.0f32) * T::sigmoid(inj / hc);
    let at = e + (t * HC * E + s * E);
    let r = T::load(
        r_ptr.add_offsets(at),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let y = T::load(
        y_ptr.add_offsets(e + t * E),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    T::store(out_ptr.add_offsets(at), r + w * y, Some(m), &[], None, None);
}

/// `R[t, s, e] = x[t, e]` for every stream. Grid: `[T * HC, ceil(E / BLOCK)]`.
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn hc_expand_forward<T: Triton, const BLOCK: i32>(
    x_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<f32>>,
    E: i32,
    HC: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let pid = T::program_id(Axis::X);
    let t = pid / HC;
    let s = pid % HC;
    let e = T::arange(0, BLOCK) + T::program_id(Axis::Y) * BLOCK;
    let m = e.lt(E);
    let zeros = T::zeros::<f32>(&[BLOCK]);
    let x = T::load(
        x_ptr.add_offsets(e + t * E),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    T::store(
        y_ptr.add_offsets(e + (t * HC * E + s * E)),
        x,
        Some(m),
        &[],
        None,
        None,
    );
}

/// The n-gram embedding's gate: for stream `s`, `g = dot(key[s], query[s]) / sqrt(E)`
/// and `gated[s] = value * sigmoid(sign(g) * sqrt(max(|g|, 1e-6)))` (0.5 at `g = 0`).
/// One program per (token, stream).
#[allow(clippy::multiple_bound_locations)]
#[kernel]
pub fn ple_gate_forward<T: Triton, const BLOCK: i32>(
    key_ptr: InPtr<T::Pointer<f32>>,
    query_ptr: InPtr<T::Pointer<f32>>,
    value_ptr: InPtr<T::Pointer<f32>>,
    y_ptr: OutPtr<T::Pointer<f32>>,
    E: i32,
    HC: i32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<f32>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<f32>>>,
{
    let pid = T::program_id(Axis::X);
    let t = pid / HC;
    let s = pid % HC;
    let base = t * HC * E + s * E;
    let j = T::arange(0, BLOCK);
    let zeros = T::zeros::<f32>(&[BLOCK]);
    let chunks = (E + BLOCK - 1) / BLOCK;
    let mut acc = T::zeros::<f32>(&[BLOCK]);
    for c in 0..chunks {
        let i = j + c * BLOCK;
        let m = i.lt(E);
        let k = T::load(
            key_ptr.add_offsets(i + base),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        let q = T::load(
            query_ptr.add_offsets(i + base),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        acc = acc + k * q;
    }
    let n = T::cast::<i32, f32>(T::zeros::<i32>(&[BLOCK]) + E, None, false);
    let g = T::broadcast_to(T::sum(acc, Some(0), true), &[BLOCK]) / T::sqrt(n);
    let root = T::sqrt(T::maximum(T::abs(g), T::full(&[BLOCK], 1.0e-6f32)));
    let signed = T::where_(
        T::gt_scalar(g, 0.0f32),
        root,
        T::where_(T::lt_scalar(g, 0.0f32), zeros - root, zeros),
    );
    let gate = T::sigmoid(signed);
    for c in 0..chunks {
        let i = j + c * BLOCK;
        let m = i.lt(E);
        let v = T::load(
            value_ptr.add_offsets(i + t * E),
            Some(m),
            Some(zeros),
            &[],
            None,
            None,
            None,
            false,
        );
        T::store(
            y_ptr.add_offsets(i + base),
            v * gate,
            Some(m),
            &[],
            None,
            None,
        );
    }
}

// ---------------------------------------------------------------------------
// Graph-level ops
// ---------------------------------------------------------------------------

use std::any::Any;
use std::sync::Arc;

use teeny_core::device::program::ArgVisitor;
use teeny_core::graph::{CustomOp, Shape};
use teeny_core::model::{RawPtr, RuntimeOp};

/// Lanes per program of the ops here.
const BLOCK: i32 = 256;

fn lanes(n: usize) -> u32 {
    n.div_ceil(BLOCK as usize) as u32
}

/// The residual's shape: `streams` of `width`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Streams {
    /// `E`, the model's width.
    pub width: usize,
    /// `HC`, `hyper_connection.count`.
    pub streams: usize,
}

impl Streams {
    /// `HC * E`.
    pub fn dim(&self) -> usize {
        self.width * self.streams
    }
}

/// Defines a [`CustomOp`] and its [`RuntimeOp`] for one of the kernels above, all of
/// which take f32 activations, write their whole output, and launch on the output's
/// rows.
macro_rules! hc_op {
    (
        $(#[$doc:meta])*
        $op:ident, $runtime:ident, $name:literal, $kernel:ident, $entry:literal,
        inputs: $inputs:literal,
        params: [$($param:literal),*],
        fields: { $($field:ident: $fty:ty),* $(,)? },
        shape: |$this:ident, $shapes:ident| $shape:expr,
        concrete: |$cthis:ident, $cshapes:ident| $concrete:expr,
        param_shapes: |$pthis:ident| $pshapes:expr,
        pack: |$kthis:ident, $kin:ident, $kparams:ident, $kv:ident| $pack:block,
        grid: |$gthis:ident, $gout:ident| $grid:expr $(,)?
    ) => {
        $(#[$doc])*
        pub struct $op {
            $(#[allow(missing_docs)] pub $field: $fty),*
        }

        impl CustomOp for $op {
            fn name(&self) -> &str {
                $name
            }

            fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
                let ($this, $shapes) = (self, input_shapes);
                let _ = (&$this, &$shapes);
                $shape
            }

            fn as_any(&self) -> &dyn Any {
                self
            }

            fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
                Some((
                    $entry.to_string(),
                    $kernel::new(BLOCK).source,
                    "entry_point".to_string(),
                    Arc::new($runtime { $($field: self.$field.clone()),* }),
                ))
            }
        }

        #[doc = concat!("Runtime dispatch for [`", stringify!($op), "`].")]
        pub struct $runtime {
            $($field: $fty),*
        }

        impl RuntimeOp for $runtime {
            fn n_activation_inputs(&self) -> usize {
                $inputs
            }

            fn param_shapes(&self, _input_shapes: &[&[usize]], _output_shape: &[usize]) -> Vec<Vec<usize>> {
                let $pthis = self;
                let _ = &$pthis;
                $pshapes
            }

            fn param_names(&self) -> &'static [&'static str] {
                &[$($param),*]
            }

            fn overwrites_output(&self) -> bool {
                true
            }

            fn compute_concrete_output_shape(
                &self,
                input_shapes: &[&[usize]],
                _resolved: &[usize],
            ) -> Vec<usize> {
                let ($cthis, $cshapes) = (self, input_shapes);
                let _ = (&$cthis, &$cshapes);
                $concrete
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
                let ($kthis, $kin, $kparams, $kv) = (self, inputs, params, visitor);
                let _ = &$kparams;
                for (ptr, _) in $kin {
                    $kv.visit_ptr(*ptr);
                }
                for ptr in $kparams {
                    $kv.visit_ptr(*ptr);
                }
                $kv.visit_ptr(output);
                $pack
            }

            fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
                let ($gthis, $gout) = (self, output_shape);
                let _ = (&$gthis, &$gout);
                $grid
            }
        }
    };
}

hc_op! {
    /// Each stream RMS-normed and scaled by its gamma. Input `[T, HC * E]`; parameter
    /// `weight` (`[HC * E]`, a GGUF's `{E, HC}`).
    GroupNormOp, GroupNormRuntimeOp, "llm.group_norm", GroupNormForward, "group_norm_forward",
    inputs: 1,
    params: ["weight"],
    fields: { streams: Streams, eps: f32 },
    shape: |op, s| s[0].clone(),
    concrete: |op, s| s[0].to_vec(),
    param_shapes: |op| vec![vec![op.streams.dim()]],
    pack: |op, inputs, params, v| {
        assert_eq!(inputs[0].1[1], op.streams.dim(), "group norm: row width");
        v.visit_i32(op.streams.width as i32);
        v.visit_i32(op.streams.streams as i32);
        v.visit_f32(op.eps);
    },
    grid: |op, out| [(out[0] * op.streams.streams) as u32, 1, 1],
}

hc_op! {
    /// `silu(x / HC)` of the first `low_rank` of each row: input `[T, low_rank (+ HC)]`,
    /// the `down` projection's output; output `[T, low_rank]`.
    HcActOp, HcActRuntimeOp, "llm.hc_act", HcActForward, "hc_act_forward",
    inputs: 1,
    params: [],
    fields: { streams: Streams, low_rank: usize },
    shape: |op, s| vec![s[0][0], Some(op.low_rank)],
    concrete: |op, s| vec![s[0][0], op.low_rank],
    param_shapes: |op| Vec::new(),
    pack: |op, inputs, params, v| {
        assert!(inputs[0].1[1] >= op.low_rank, "hc act: rows narrower than the rank");
        v.visit_i32(op.low_rank as i32);
        v.visit_i32(inputs[0].1[1] as i32);
        v.visit_i32(op.streams.streams as i32);
    },
    grid: |op, out| [out[0] as u32, lanes(op.low_rank), 1],
}

hc_op! {
    /// The block's input: inputs the normed residual and the `up` projection's gates
    /// (`[T, HC * E]` each); output `[T, E]`.
    HcCollapseOp, HcCollapseRuntimeOp, "llm.hc_collapse", HcCollapseForward, "hc_collapse_forward",
    inputs: 2,
    params: [],
    fields: { streams: Streams },
    shape: |op, s| vec![s[0][0], Some(op.streams.width)],
    concrete: |op, s| vec![s[0][0], op.streams.width],
    param_shapes: |op| Vec::new(),
    pack: |op, inputs, params, v| {
        for (_, shape) in inputs {
            assert_eq!(shape[1], op.streams.dim(), "hc collapse: row width");
        }
        v.visit_i32(op.streams.width as i32);
        v.visit_i32(op.streams.streams as i32);
    },
    grid: |op, out| [out[0] as u32, lanes(op.streams.width), 1],
}

hc_op! {
    /// The block's output back into the residual: inputs the residual
    /// (`[T, HC * E]`), the output (`[T, E]`) and the `down` projection's output
    /// (`[T, low_rank + HC]`, the stream weights after the rank's lanes).
    HcCombineOp, HcCombineRuntimeOp, "llm.hc_combine", HcCombineForward, "hc_combine_forward",
    inputs: 3,
    params: [],
    fields: { streams: Streams, low_rank: usize },
    shape: |op, s| s[0].clone(),
    concrete: |op, s| s[0].to_vec(),
    param_shapes: |op| Vec::new(),
    pack: |op, inputs, params, v| {
        let st = op.streams;
        assert_eq!(inputs[0].1[1], st.dim(), "hc combine: residual width");
        assert_eq!(inputs[1].1[1], st.width, "hc combine: output width");
        assert_eq!(
            inputs[2].1[1],
            op.low_rank + st.streams,
            "hc combine: the down projection has no stream weights"
        );
        v.visit_i32(st.width as i32);
        v.visit_i32(st.streams as i32);
        v.visit_i32(op.low_rank as i32);
        v.visit_i32((op.low_rank + st.streams) as i32);
    },
    grid: |op, out| [(out[0] * op.streams.streams) as u32, lanes(op.streams.width), 1],
}

hc_op! {
    /// The residual's start: `[T, E]` to `HC` copies, `[T, HC * E]`.
    HcExpandOp, HcExpandRuntimeOp, "llm.hc_expand", HcExpandForward, "hc_expand_forward",
    inputs: 1,
    params: [],
    fields: { streams: Streams },
    shape: |op, s| vec![s[0][0], Some(op.streams.dim())],
    concrete: |op, s| vec![s[0][0], op.streams.dim()],
    param_shapes: |op| Vec::new(),
    pack: |op, inputs, params, v| {
        assert_eq!(inputs[0].1[1], op.streams.width, "hc expand: input width");
        v.visit_i32(op.streams.width as i32);
        v.visit_i32(op.streams.streams as i32);
    },
    grid: |op, out| [(out[0] * op.streams.streams) as u32, lanes(op.streams.width), 1],
}

hc_op! {
    /// The n-gram embedding's per-stream gate: inputs its key, the residual's query
    /// (`[T, HC * E]` each) and its value (`[T, E]`); output `[T, HC * E]`.
    PleGateOp, PleGateRuntimeOp, "llm.ple_gate", PleGateForward, "ple_gate_forward",
    inputs: 3,
    params: [],
    fields: { streams: Streams },
    shape: |op, s| s[0].clone(),
    concrete: |op, s| s[0].to_vec(),
    param_shapes: |op| Vec::new(),
    pack: |op, inputs, params, v| {
        let st = op.streams;
        assert_eq!(inputs[0].1[1], st.dim(), "ple gate: key width");
        assert_eq!(inputs[1].1[1], st.dim(), "ple gate: query width");
        assert_eq!(inputs[2].1[1], st.width, "ple gate: value width");
        v.visit_i32(st.width as i32);
        v.visit_i32(st.streams as i32);
    },
    grid: |op, out| [(out[0] * op.streams.streams) as u32, 1, 1],
}
