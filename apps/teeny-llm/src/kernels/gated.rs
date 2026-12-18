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

//! The gated MLP activation, `y = act(gate) * up`, fused, in the forms models use:
//!
//! ```text
//! GateAct::GeluTanh:               y = gelu_tanh(gate) * up                 (Gemma's GeGLU)
//! GateAct::Silu { caps: None }:    y = gate * sigmoid(gate) * up            (SwiGLU: Llama, Qwen)
//! GateAct::Silu { caps: Some(c) }: y = softcap(gate, c.gate) * sigmoid(gate)
//!                                      * softcap(up, c.up)                  (Inkling-2)
//! ```
//!
//! with `gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))` (PyTorch's
//! `gelu(approximate='tanh')`, Gemma's `gelu_pytorch_tanh`) and
//! `softcap(x, c) = c tanh(x / c)`. The capped form is Inkling-2's
//! `Inkling2LoopSoftcappedSwiGLU`, and not the usual SwiGLU with capped inputs: the
//! sigmoid sees the **raw** gate, while the caps bound only the linear gate factor and
//! `up`. Capping the gate before the sigmoid would squash it towards 0.5 and change the
//! activation everywhere, not just in the tails. Inkling-2-Mini caps the gate at 4 and
//! `up` at 25.
//!
//! **Inputs** ([`GateInputs`]): `gate` and `up` as two `[S, I]` tensors, or one `[S, 2 * I]`
//! projection holding them **interleaved** (gate, up, gate, up, ...), as Inkling-2's
//! checkpoint stores `w13_weight` (transformers converts it with `Interleave(dim=1)`, not a
//! rename). Reading such a projection as two halves silently pairs each gate with the
//! wrong `up`, and the model still produces fluent-looking nonsense. Output `[S, I]`.
//!
//! The activation, the caps and the input layout are fixed when the kernel compiles.
//! `tanh(u)` is `2 / (1 + exp(-2u)) - 1`. GeGLU uses `T::exp`; SwiGLU computes its
//! exponentials in lane, since `T::exp` is one `expf` call per lane on RVV (the capped
//! kernel was 768 calls in 6489 lines of assembly; the reduction and its pitfalls are
//! documented in Inkling-2's `gated_mul`). Grid: `ceil(I / BLOCK)` by `S`.

use teeny_core::dtype::{AddOffsets, Comparison, Float, Tensor};
use teeny_macros::kernel;
use teeny_triton::triton::*;

/// The gated activation above.
#[allow(clippy::multiple_bound_locations)]
// The exp polynomial's constants stay literals: teenyc's no_core build cannot resolve
// `core::f64::consts`, and they keep the digits they were fitted with.
#[allow(clippy::approx_constant, clippy::excessive_precision)]
// `y` is assigned in both branches of a compile-time `if`, the form teenyc compiles.
#[allow(unused_assignments)]
#[kernel]
pub fn gated_forward<
    T: Triton,
    D: Float,
    const BLOCK: i32,
    const SILU: bool,
    const CAPPED: bool,
    const INTERLEAVED: bool,
>(
    g_ptr: InPtr<T::Pointer<D>>,
    u_ptr: InPtr<T::Pointer<D>>,
    y_ptr: OutPtr<T::Pointer<D>>,
    I: i32,
    GATE_CAP: f32,
    UP_CAP: f32,
) where
    T: Triton<I32Tensor = <T as Triton>::Tensor<i32>>,
    T::I32Tensor: Tensor<i32, 1>,
    T::I32Tensor: core::ops::Add<i32, Output = T::I32Tensor>,
    T::I32Tensor: core::ops::Mul<i32, Output = T::I32Tensor>,
    T::I32Tensor: Comparison<i32, BoolTensor = T::BoolTensor>,
    T::Pointer<D>: AddOffsets<i32, 1, T::I32Tensor, Output = T::Tensor<T::Pointer<D>>>,
{
    let bid = T::program_id(Axis::X);
    let row = T::program_id(Axis::Y);
    let offs = T::arange(0, BLOCK) + bid * BLOCK;
    let m = offs.lt(I);
    let zeros = T::zeros::<D>(&[BLOCK]);

    // Interleaved, lane `i` of a row is gate `2i` and up `2i + 1` of one tensor.
    let step = if INTERLEAVED { 2 } else { 1 };
    let up_at = if INTERLEAVED { 1 } else { 0 };
    let gate = T::load(
        g_ptr.add_offsets(offs * step + row * step * I),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );
    let up = T::load(
        u_ptr.add_offsets(offs * step + up_at + row * step * I),
        Some(m),
        Some(zeros),
        &[],
        None,
        None,
        None,
        false,
    );

    let one = T::full(&[BLOCK], D::from_f64(1.0));
    let two = T::full(&[BLOCK], D::from_f64(2.0));
    let mut y = zeros;

    if SILU {
        // exp(x) = 2^n * p(f), with x * log2(e) = n + f, n rounded with the 1.5 * 2^23
        // trick and p a degree-6 fit on [-0.5, 0.5]; x is clamped so 2^n stays normal.
        // Written out at each use because `#[kernel]` compiles a function body with no
        // access to the rest of the crate, so there is no helper to call.
        let lo = T::full(&[BLOCK], D::from_f64(-87.0));
        let hi = T::full(&[BLOCK], D::from_f64(88.0));
        let log2e = T::full(&[BLOCK], D::from_f64(1.442_695_040_888_963_4));
        let magic = T::full(&[BLOCK], D::from_f64(12_582_912.0)); // 1.5 * 2^23
        let k6 = T::full(&[BLOCK], D::from_f64(0.000_154_035_303_933_816_09));
        let k5 = T::full(&[BLOCK], D::from_f64(0.001_333_355_814_642_844_3));
        let k4 = T::full(&[BLOCK], D::from_f64(0.009_618_129_107_628_477));
        let k3 = T::full(&[BLOCK], D::from_f64(0.055_504_108_664_821_58));
        let k2 = T::full(&[BLOCK], D::from_f64(0.240_226_506_959_100_7));
        let k1 = T::full(&[BLOCK], D::from_f64(0.693_147_180_559_945_3));

        let mut gate_lin = gate;
        let mut up_lin = up;
        if CAPPED {
            let gcap = T::full(&[BLOCK], D::from_f64(GATE_CAP as f64));
            let ucap = T::full(&[BLOCK], D::from_f64(UP_CAP as f64));

            // exp(-2 * gate / gcap)
            let a = zeros - two * (gate / gcap);
            let a = T::where_(T::lt(a, lo), lo, a);
            let a = T::where_(T::gt(a, hi), hi, a);
            let ya = a * log2e;
            let ra = (ya + magic) - magic;
            let fa = ya - ra;
            let pa = k6 * fa + k5;
            let pa = pa * fa + k4;
            let pa = pa * fa + k3;
            let pa = pa * fa + k2;
            let pa = pa * fa + k1;
            let pa = pa * fa + one;
            let na = T::cast::<D, i32>(ra, None, false);
            let ea = pa * T::cast::<i32, D>((na + 127) * 8_388_608, None, true);

            // exp(-2 * up / ucap)
            let b = zeros - two * (up / ucap);
            let b = T::where_(T::lt(b, lo), lo, b);
            let b = T::where_(T::gt(b, hi), hi, b);
            let yb = b * log2e;
            let rb = (yb + magic) - magic;
            let fb = yb - rb;
            let pb = k6 * fb + k5;
            let pb = pb * fb + k4;
            let pb = pb * fb + k3;
            let pb = pb * fb + k2;
            let pb = pb * fb + k1;
            let pb = pb * fb + one;
            let nb = T::cast::<D, i32>(rb, None, false);
            let eb = pb * T::cast::<i32, D>((nb + 127) * 8_388_608, None, true);

            // softcap(x, c) = c tanh(x / c), with tanh(u) = 2 / (1 + exp(-2u)) - 1
            gate_lin = (two / (one + ea) - one) * gcap;
            up_lin = (two / (one + eb) - one) * ucap;
        }

        // exp(-gate), for the sigmoid, which sees the raw gate and not the capped one.
        let c = zeros - gate;
        let c = T::where_(T::lt(c, lo), lo, c);
        let c = T::where_(T::gt(c, hi), hi, c);
        let yc = c * log2e;
        let rc = (yc + magic) - magic;
        let fc = yc - rc;
        let pc = k6 * fc + k5;
        let pc = pc * fc + k4;
        let pc = pc * fc + k3;
        let pc = pc * fc + k2;
        let pc = pc * fc + k1;
        let pc = pc * fc + one;
        let nc = T::cast::<D, i32>(rc, None, false);
        let ec = pc * T::cast::<i32, D>((nc + 127) * 8_388_608, None, true);
        let sig = one / (one + ec);

        y = gate_lin * sig * up_lin;
    } else {
        let half = T::full(&[BLOCK], D::from_f64(0.5));
        let c = T::full(&[BLOCK], D::from_f64(0.797_884_560_802_865_4));
        let a = T::full(&[BLOCK], D::from_f64(0.044715));
        let inner = c * (gate + a * gate * gate * gate);
        let th = two / (one + T::exp(zeros - two * inner)) - one;
        y = half * gate * (one + th) * up;
    }

    T::store(
        y_ptr.add_offsets(offs + row * I),
        y,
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
use teeny_core::model::{RawPtr, RuntimeOp};

/// The activation a [`GatedActOp`] applies to the gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GateAct {
    /// `gelu_tanh(gate) * up`: GeGLU, as Gemma uses it.
    GeluTanh,
    /// `gate * sigmoid(gate) * up`: SwiGLU, with the linear gate factor and `up`
    /// optionally softcapped.
    Silu {
        /// The softcaps, or `None` for plain SwiGLU.
        caps: Option<SoftCaps>,
    },
}

/// The softcaps of a capped SwiGLU: `softcap(x, c) = c tanh(x / c)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftCaps {
    /// On the gate's linear factor. 4.0 in Inkling-2-Mini.
    pub gate: f32,
    /// On `up`. 25.0 in Inkling-2-Mini.
    pub up: f32,
}

/// How the gate and `up` reach a [`GatedActOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateInputs {
    /// Two inputs, `gate` and `up`, each `[S, I]` (or any shape whose rows are `I` wide).
    Separate,
    /// One input `[S, 2 * I]`, gate and `up` interleaved along each row.
    Interleaved,
}

/// Graph-level gated activation, to `[S, I]`: see the module docs.
pub struct GatedActOp<D: FloatBytes + Send + Sync + 'static> {
    /// Output lanes per row: the MLP's intermediate size.
    pub intermediate: usize,
    /// The activation.
    pub act: GateAct,
    /// The input layout.
    pub inputs: GateInputs,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> GatedActOp<D> {
    /// A gated activation over `intermediate` lanes.
    pub fn new(intermediate: usize, act: GateAct, inputs: GateInputs) -> Self {
        if let GateAct::Silu { caps: Some(c) } = act {
            assert!(
                c.gate > 0.0 && c.up > 0.0,
                "gated activation: softcaps {} (gate) and {} (up) must be positive",
                c.gate,
                c.up
            );
        }
        Self {
            intermediate,
            act,
            inputs,
            _phantom: PhantomData,
        }
    }

    /// Lanes per program. The capped SwiGLU has three exponentials in flight, so the
    /// tile that fits the register file is small: on the K3, 256 spilled 153 times, 128
    /// spilled 49, 64 spilled 15 and 32 none. Plain SwiGLU has one, as Inkling-2's
    /// `gated_mul` does, where 128 is the largest tile whose spills are in the noise.
    fn block(&self) -> i32 {
        match self.act {
            GateAct::GeluTanh => 1024,
            GateAct::Silu { caps: None } => 128,
            GateAct::Silu { caps: Some(_) } => 32,
        }
    }

    fn caps(&self) -> SoftCaps {
        match self.act {
            GateAct::Silu { caps: Some(c) } => c,
            // Unread by the kernel, which compiles the caps out.
            _ => SoftCaps { gate: 1.0, up: 1.0 },
        }
    }
}

impl<D: FloatBytes + Send + Sync + 'static> CustomOp for GatedActOp<D> {
    fn name(&self) -> &str {
        match self.act {
            GateAct::GeluTanh => "llm.geglu",
            GateAct::Silu { caps: None } => "llm.swiglu",
            GateAct::Silu { caps: Some(_) } => "llm.swiglu_softcap",
        }
    }

    fn infer_output_shape(&self, input_shapes: &[&Shape]) -> Shape {
        match self.inputs {
            GateInputs::Separate => {
                assert_eq!(
                    input_shapes[0], input_shapes[1],
                    "gated activation: gate and up must have one shape"
                );
                input_shapes[0].clone()
            }
            GateInputs::Interleaved => vec![input_shapes[0][0], Some(self.intermediate)],
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lower(&self) -> Option<(String, String, String, Arc<dyn RuntimeOp>)> {
        let kernel = GatedForward::<D>::new(
            self.block(),
            matches!(self.act, GateAct::Silu { .. }),
            matches!(self.act, GateAct::Silu { caps: Some(_) }),
            self.inputs == GateInputs::Interleaved,
        );
        Some((
            "gated_forward".to_string(),
            kernel.source,
            "entry_point".to_string(),
            Arc::new(GatedActRuntimeOp::<D> {
                intermediate: self.intermediate,
                inputs: self.inputs,
                caps: self.caps(),
                block: self.block(),
                _phantom: PhantomData,
            }),
        ))
    }
}

/// Runtime dispatch for [`GatedActOp`].
pub struct GatedActRuntimeOp<D: FloatBytes + Send + Sync + 'static> {
    intermediate: usize,
    inputs: GateInputs,
    caps: SoftCaps,
    block: i32,
    _phantom: PhantomData<D>,
}

impl<D: FloatBytes + Send + Sync + 'static> RuntimeOp for GatedActRuntimeOp<D> {
    fn n_activation_inputs(&self) -> usize {
        match self.inputs {
            GateInputs::Separate => 2,
            GateInputs::Interleaved => 1,
        }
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
        let (gate, up, width) = match self.inputs {
            GateInputs::Separate => (inputs[0].0, inputs[1].0, self.intermediate),
            GateInputs::Interleaved => (inputs[0].0, inputs[0].0, 2 * self.intermediate),
        };
        let got = inputs[0].1.last().copied().unwrap_or(0);
        assert_eq!(
            got, width,
            "gated activation: rows of {got} lanes, where {} intermediate lanes as {:?} \
             need {width}",
            self.intermediate, self.inputs
        );
        visitor.visit_ptr(gate);
        visitor.visit_ptr(up);
        visitor.visit_ptr(output);
        visitor.visit_i32(self.intermediate as i32);
        visitor.visit_f32(self.caps.gate);
        visitor.visit_f32(self.caps.up);
    }

    fn grid(&self, output_shape: &[usize]) -> [u32; 3] {
        let rows: usize = output_shape.iter().product::<usize>() / self.intermediate;
        [
            self.intermediate.div_ceil(self.block as usize) as u32,
            rows as u32,
            1,
        ]
    }
}
