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

use teeny_core::graph::{CustomData, SymTensor};

use super::Mlp;
use crate::kernels::gated::{GateAct, GateInputs, GatedActOp};
use crate::models::graph::linear;
use crate::models::naming::{RecordNamed as _, within};

/// A gated MLP: `down(act(gate(h)) * up(h))`, with bias-free projections.
pub struct GatedMlp {
    /// Model width.
    pub hidden: usize,
    /// The gate and up projections' width.
    pub intermediate: usize,
    /// The activation: `GateAct::GeluTanh` for Gemma, `GateAct::Silu { caps: None }`
    /// for Llama, Qwen and Mistral.
    pub act: GateAct,
}

impl Mlp for GatedMlp {
    fn build(&self, h: &SymTensor) -> SymTensor {
        let (hid, inter) = (self.hidden, self.intermediate);
        let gate = within("gate_proj", || linear::<f32>(h, hid, inter));
        let up = within("up_proj", || linear::<f32>(h, hid, inter));
        let act = within("act", || {
            gate.record_named(
                CustomData::new(GatedActOp::<f32>::new(
                    inter,
                    self.act,
                    GateInputs::Separate,
                )),
                &[&up],
                None,
            )
        });
        within("down_proj", || linear::<f32>(&act, inter, hid))
    }
}
