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

//! A mixture of experts with a gated shared expert, over GGML-quantised weights: what
//! llama.cpp's `build_moe_ffn` computes for Qwen's MoE models (Qwen4's SPEC.md, 4.4).
//!
//! ```text
//! router   = softmax(gate_inp @ h), top_k of experts, renormalised   [T, 2 * top_k]
//! gate, up = experts' gate and up projections of h, per slot         [T * top_k, ff]
//! act      = silu(gate) * up
//! down     = each slot's expert's down projection of its act         [T * top_k, hidden]
//! moe      = sum over a token's slots of weight * down               [T, hidden]
//! shared   = down_sh(silu(gate_sh h) * up_sh h)                      [T, hidden]
//! out      = moe + shared * sigmoid(dot(shared_gate, h))
//! ```
//!
//! Parameters, by scope: `router` (f32 `[experts, hidden]`), `experts.{gate,up,down}_proj`
//! and `shared_expert.{gate,up,down}_proj` ([`ggml_rows`] of their GGML bytes) and
//! `shared_expert_gate` (f32 `[hidden]`).
//!
//! [`ggml_rows`]: crate::kernels::ggml::ggml_rows

use teeny_core::graph::{CustomData, SymTensor};

use super::Mlp;
use crate::gguf::quants::Kind;
use crate::kernels::expert_combine::ExpertScatterAddOp;
use crate::kernels::gated::{GateAct, GateInputs, GatedActOp};
use crate::kernels::ggml::{ExpertInputs, GgmlLinearOp, Routing};
use crate::kernels::moe::{SharedExpertGateOp, SoftmaxRouterOp};
use crate::models::graph::linear;
use crate::models::naming::{RecordNamed as _, within};

/// The block quantisations of a [`MoeMlp`]'s projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeKinds {
    /// The experts' gate and up projections.
    pub expert_gate_up: Kind,
    /// The experts' down projections.
    pub expert_down: Kind,
    /// The shared expert's gate and up projections.
    pub shared_gate_up: Kind,
    /// The shared expert's down projection.
    pub shared_down: Kind,
}

/// The block above.
pub struct MoeMlp {
    /// Model width.
    pub hidden: usize,
    /// Routed experts.
    pub experts: usize,
    /// Experts per token.
    pub top_k: usize,
    /// An expert's intermediate width.
    pub expert_ff: usize,
    /// The shared expert's intermediate width.
    pub shared_ff: usize,
    /// The projections' quantisations.
    pub kinds: MoeKinds,
}

impl MoeMlp {
    /// A swiGLU over `[rows, k]`'s projections to `[rows, n]`, `routing` picking each
    /// projection's matrix.
    fn swiglu(
        &self,
        h: &SymTensor,
        ids: Option<&SymTensor>,
        (gate_up, down): (Kind, Kind),
        (k, ff): (usize, usize),
        per_token: Routing,
        per_slot: Routing,
    ) -> SymTensor {
        let others: Vec<&SymTensor> = ids.into_iter().collect();
        // The shared expert is dense, and may be stored in f32.
        let project = |x: &SymTensor, kind, n, k, routing| match routing {
            Routing::Dense => crate::kernels::ggml::project(x, kind, n, k),
            Routing::Experts { .. } => x.record_named(
                CustomData::new(GgmlLinearOp::new(kind, n, k, routing)),
                &others,
                None,
            ),
        };
        let gate = within("gate_proj", || project(h, gate_up, ff, k, per_token));
        let up = within("up_proj", || project(h, gate_up, ff, k, per_token));
        let act = within("act", || {
            gate.record_named(
                CustomData::new(GatedActOp::<f32>::new(
                    ff,
                    GateAct::Silu { caps: None },
                    GateInputs::Separate,
                )),
                &[&up],
                None,
            )
        });
        within("down_proj", || project(&act, down, k, ff, per_slot))
    }
}

impl Mlp for MoeMlp {
    fn build(&self, h: &SymTensor) -> SymTensor {
        let (hidden, experts, top_k) = (self.hidden, self.experts, self.top_k);
        let logits = within("router", || linear::<f32>(h, hidden, experts));
        let routed = within("route", || {
            logits.record_named(
                CustomData::new(SoftmaxRouterOp::new(experts, top_k)),
                &[],
                None,
            )
        });
        let routing = |inputs| Routing::Experts {
            experts,
            top_k,
            inputs,
        };
        let down = within("experts", || {
            self.swiglu(
                h,
                Some(&routed),
                (self.kinds.expert_gate_up, self.kinds.expert_down),
                (hidden, self.expert_ff),
                routing(ExpertInputs::PerToken),
                routing(ExpertInputs::PerSlot),
            )
        });
        let moe = within("combine", || {
            down.record_named(
                CustomData::new(ExpertScatterAddOp::<f32>::new(hidden, top_k)),
                &[&routed],
                None,
            )
        });
        let shared = within("shared_expert", || {
            self.swiglu(
                h,
                None,
                (self.kinds.shared_gate_up, self.kinds.shared_down),
                (hidden, self.shared_ff),
                Routing::Dense,
                Routing::Dense,
            )
        });
        within("shared_expert_gate", || {
            moe.record_named(
                CustomData::new(SharedExpertGateOp { n: hidden }),
                &[&shared, h],
                None,
            )
        })
    }
}
