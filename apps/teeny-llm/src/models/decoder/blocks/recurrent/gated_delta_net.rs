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

//! A Gated DeltaNet layer (Qwen4's SPEC.md 4.1), from the mixed hidden state to the
//! layer's output, over [`crate::kernels::gated_delta`]'s kernels:
//!
//! ```text
//! qkv = qkv_proj(h);  z = gate_proj(h);  b = beta_proj(h);  a = alpha_proj(h)
//! xc  = conv(qkv, hist)                  silu of the causal convolution
//! o   = scan(xc, b, a, state)            and the states after the last `keep` tokens
//! y   = out_proj(norm(o, z))             rmsnorm per head, gated by sigmoid(z)
//! ```
//!
//! Parameters, by scope: `{qkv,gate,beta,alpha,out}_proj.weight` (f32 or GGML rows,
//! per [`GdnKinds`]), `conv.weight` (`[conv_dim, width]`), `scan.dt_bias`, `scan.a`
//! (`-exp(A_log)`) and `norm.weight` (`[head_dim]`). A GGUF's merged `attn_qkv_gate`
//! and `ssm_beta_alpha` are split into their halves when they load.
//!
//! The layer's state between steps is two inputs: the convolution's history (the last
//! `width - 1` rows of `qkv`, [`next_history`]) and the delta rule's state ([`state_after`]
//! of the scan's output).
//!
//! [`next_history`]: crate::kernels::gated_delta::next_history
//! [`state_after`]: crate::kernels::gated_delta::state_after

use teeny_core::graph::{CustomData, SymTensor};

use crate::gguf::quants::Kind;
use crate::kernels::gated_delta::{GdnConvOp, GdnDims, GdnOutNormOp, GdnScanOp};
use crate::kernels::ggml::project;
use crate::models::naming::{RecordNamed as _, within};

/// The storage of a [`GatedDeltaNet`]'s projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnKinds {
    /// `qkv_proj` (`attn_qkv`).
    pub qkv: Kind,
    /// `gate_proj` (`attn_gate`, the output gate's `z`).
    pub gate: Kind,
    /// `beta_proj` and `alpha_proj` (`ssm_beta`, `ssm_alpha`).
    pub beta_alpha: Kind,
    /// `out_proj` (`ssm_out`).
    pub out: Kind,
}

/// A layer's outputs.
pub struct GdnOut {
    /// `[T, hidden]`.
    pub out: SymTensor,
    /// The convolution's input, `[T, conv_dim]`, whose last rows are the next step's
    /// history.
    pub qkv: SymTensor,
    /// The scan's output, holding the states after the step's last `keep` tokens.
    pub scan: SymTensor,
}

/// The layer.
pub struct GatedDeltaNet {
    /// Model width.
    pub hidden: usize,
    /// Heads and their width.
    pub dims: GdnDims,
    /// The convolution's width, `ssm.conv_kernel`.
    pub conv_width: usize,
    /// The projections' storage.
    pub kinds: GdnKinds,
    /// States the scan keeps: 1 for prompts and decoding, `draft + 1` to verify a draft.
    pub keep: usize,
}

impl GatedDeltaNet {
    /// Records the layer on `h` (`[T, hidden]`), resuming from `hist`
    /// (`[conv_width - 1, conv_dim]`) and `state` (`[head_dim, value_dim]`).
    pub fn build(&self, h: &SymTensor, hist: &SymTensor, state: &SymTensor) -> GdnOut {
        let d = self.dims;
        let (hidden, hv) = (self.hidden, d.value_heads);
        let qkv = within("qkv_proj", || {
            project(h, self.kinds.qkv, d.conv_dim(), hidden)
        });
        let z = within("gate_proj", || {
            project(h, self.kinds.gate, d.value_dim(), hidden)
        });
        let b = within("beta_proj", || {
            project(h, self.kinds.beta_alpha, hv, hidden)
        });
        let a = within("alpha_proj", || {
            project(h, self.kinds.beta_alpha, hv, hidden)
        });
        let xc = within("conv", || {
            qkv.record_named(
                CustomData::new(GdnConvOp {
                    channels: d.conv_dim(),
                    width: self.conv_width,
                    dilation: 1,
                }),
                &[hist],
                None,
            )
        });
        let scan = within("scan", || {
            xc.record_named(
                CustomData::new(GdnScanOp::new(d, self.keep)),
                &[&b, &a, state],
                None,
            )
        });
        let o = within("norm", || {
            z.record_named(CustomData::new(GdnOutNormOp { dims: d }), &[&scan], None)
        });
        let out = within("out_proj", || {
            project(&o, self.kinds.out, hidden, d.value_dim())
        });
        GdnOut { out, qkv, scan }
    }
}
