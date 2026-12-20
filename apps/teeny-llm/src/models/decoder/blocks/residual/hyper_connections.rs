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

//! Hyper-connections (Qwen4's SPEC.md 3) as graph pieces: the residual's start, a mix
//! into a block and the combine back out, over [`crate::kernels::hyper`]'s kernels.
//!
//! Parameters of a mix, by scope: `norm.weight` (`[HC * E]`), `down_proj.weight`
//! (`[LR + HC, HC * E]`, a GGUF's `down_inject`, or `[LR, HC * E]` for the head's
//! mix) and `up_proj.weight` (`[HC * E, LR]`).

use teeny_core::graph::{CustomData, SymTensor};

use crate::gguf::quants::Kind;
use crate::kernels::ggml::project;
use crate::kernels::hyper::{GroupNormOp, HcActOp, HcCollapseOp, HcCombineOp, HcExpandOp, Streams};
use crate::models::naming::{RecordNamed as _, within};

/// What a mix leaves for its combine.
pub struct HcMix {
    /// The block's input, `[T, E]`.
    pub h: SymTensor,
    /// The `down` projection's output, `[T, LR + HC]`: its last `HC` lanes weight the
    /// block's output into each stream.
    pub down: SymTensor,
}

/// A model's hyper-connections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HyperConnections {
    /// The residual's shape.
    pub streams: Streams,
    /// `hyper_connection.low_rank`.
    pub low_rank: usize,
    /// The norms' epsilon.
    pub eps: f32,
    /// The `down` and `up` projections' storage.
    pub kind: Kind,
}

impl HyperConnections {
    /// The residual's start: `HC` copies of the embedding `x` (`[T, E]`).
    pub fn expand(&self, x: &SymTensor) -> SymTensor {
        x.record_named(
            CustomData::new(HcExpandOp {
                streams: self.streams,
            }),
            &[],
            None,
        )
    }

    /// The groups' norm of `r`, under the current scope.
    pub fn group_norm(&self, r: &SymTensor) -> SymTensor {
        r.record_named(
            CustomData::new(GroupNormOp {
                streams: self.streams,
                eps: self.eps,
            }),
            &[],
            None,
        )
    }

    /// Mixes the residual `r` (`[T, HC * E]`) into a block's input. `inject` is false
    /// only for the head's mix, which has no combine.
    pub fn mix(&self, r: &SymTensor, inject: bool) -> HcMix {
        let st = self.streams;
        let lr = self.low_rank;
        let down_n = if inject { lr + st.streams } else { lr };
        let xn = within("norm", || self.group_norm(r));
        let down = within("down_proj", || project(&xn, self.kind, down_n, st.dim()));
        let lo = within("act", || {
            down.record_named(
                CustomData::new(HcActOp {
                    streams: st,
                    low_rank: lr,
                }),
                &[],
                None,
            )
        });
        let gate = within("up_proj", || project(&lo, self.kind, st.dim(), lr));
        let h = within("collapse", || {
            xn.record_named(
                CustomData::new(HcCollapseOp { streams: st }),
                &[&gate],
                None,
            )
        });
        HcMix { h, down }
    }

    /// Adds the block's output `y` (`[T, E]`) back into `r`, weighted per stream by
    /// the mix that fed the block.
    pub fn combine(&self, r: &SymTensor, y: &SymTensor, mix: &HcMix) -> SymTensor {
        within("combine", || {
            r.record_named(
                CustomData::new(HcCombineOp {
                    streams: self.streams,
                    low_rank: self.low_rank,
                }),
                &[y, &mix.down],
                None,
            )
        })
    }
}
