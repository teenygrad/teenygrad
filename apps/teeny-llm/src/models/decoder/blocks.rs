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

//! The standard blocks of [`super::DecoderSpec`]: what Gemma 3, Llama, Qwen3 and Mistral
//! are built from, each with the options they differ in.

use teeny_core::graph::{CustomData, SymTensor};

use super::{Attention, AttentionOut, Embedding, LayerInputs, Mlp, Norm, Positions};
use crate::kernels::{
    attention::{AttentionSpec, GqaAttentionOp},
    embed::{EmbedOp, EmbedWeights},
    gated::{GateAct, GateInputs, GatedActOp},
    norm::{RmsNormOp, RmsScale},
    rope::{RopeOp, rope_tables},
};
use crate::models::graph::linear;
use crate::models::naming::{RecordNamed as _, within};

/// A lookup in an f32 table, optionally scaled.
pub struct TokenEmbedding {
    /// Vocabulary size.
    pub vocab: usize,
    /// Model width.
    pub hidden: usize,
    /// What each row is multiplied by: `sqrt(hidden)` for Gemma, `None` for most models.
    pub scale: Option<f32>,
}

impl Embedding for TokenEmbedding {
    fn build(&self, ids: &SymTensor) -> SymTensor {
        let op = EmbedOp::<f32>::new(self.vocab, self.hidden, EmbedWeights::F32);
        let op = match self.scale {
            Some(scale) => op.scaled(scale),
            None => op,
        };
        ids.record_named(CustomData::new(op), &[], None)
    }
}

/// RMSNorm, with its `weight` scaled as the model stores it.
pub struct RmsNorm {
    /// `RmsScale::OnePlusWeight` for Gemma, `RmsScale::Weight` for most models.
    pub scale: RmsScale,
}

impl Norm for RmsNorm {
    fn build(&self, x: &SymTensor, row: usize) -> SymTensor {
        x.record_named(
            CustomData::new(RmsNormOp::<f32>::new(row, self.scale)),
            &[],
            None,
        )
    }
}

/// Rotary position embeddings (rotate-half, as Hugging Face's models apply them), with one
/// base per kind of layer.
pub struct Rope {
    /// Lanes per head.
    pub head_dim: usize,
    /// Per base, a name for its inputs (`cos_{name}`, `sin_{name}`) and the base
    /// (`rope_theta`).
    pub bases: Vec<(String, f64)>,
    /// Per layer, the index of its base in [`Self::bases`].
    pub layer_base: Vec<usize>,
}

impl Rope {
    /// One base for every layer of `layers`.
    pub fn single(head_dim: usize, theta: f64, layers: usize) -> Self {
        Self {
            head_dim,
            bases: vec![("rope".to_string(), theta)],
            layer_base: vec![0; layers],
        }
    }
}

impl Positions for Rope {
    fn inputs(&self) -> Vec<(String, usize)> {
        self.bases
            .iter()
            .flat_map(|(name, _)| {
                [
                    (format!("cos_{name}"), self.head_dim),
                    (format!("sin_{name}"), self.head_dim),
                ]
            })
            .collect()
    }

    fn values(&self, positions: &[usize]) -> Vec<Vec<f32>> {
        self.bases
            .iter()
            .flat_map(|&(_, theta)| {
                let (cos, sin) = rope_tables(theta, self.head_dim, positions);
                [cos, sin]
            })
            .collect()
    }

    fn apply(&self, x: &SymTensor, heads: usize, layer: usize, inputs: &[SymTensor]) -> SymTensor {
        let base = self.layer_base[layer];
        x.record_named(
            CustomData::new(RopeOp::<f32>::new(heads, self.head_dim)),
            &[&inputs[2 * base], &inputs[2 * base + 1]],
            None,
        )
    }
}

/// Grouped-query attention over the KV cache, with bias-free projections.
pub struct GqaAttention {
    /// Model width.
    pub hidden: usize,
    /// Query heads.
    pub heads: usize,
    /// Key and value heads (`heads` a multiple of it).
    pub kv_heads: usize,
    /// Lanes per head.
    pub head_dim: usize,
    /// A per-head norm on the queries and keys (`q_norm`, `k_norm`), as Gemma 3 and
    /// Qwen3 have.
    pub qk_norm: Option<Box<dyn Norm>>,
    /// Per layer, its sliding window, or `None` for full attention.
    pub windows: Vec<Option<usize>>,
    /// The logit scale: `head_dim ** -0.5` for most models, `query_pre_attn_scalar **
    /// -0.5` for Gemma.
    pub scale: f32,
}

impl Attention for GqaAttention {
    fn kv_row(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    fn build(&self, h: &SymTensor, at: &LayerInputs<'_>) -> AttentionOut {
        let (hid, hd) = (self.hidden, self.head_dim);
        let (nh, nkv) = (self.heads, self.kv_heads);
        let q = within("q_proj", || linear::<f32>(h, hid, nh * hd));
        let k = within("k_proj", || linear::<f32>(h, hid, nkv * hd));
        let v = within("v_proj", || linear::<f32>(h, hid, nkv * hd));
        let (q, k) = match &self.qk_norm {
            Some(norm) => (
                within("q_norm", || norm.build(&q, hd)),
                within("k_norm", || norm.build(&k, hd)),
            ),
            None => (q, k),
        };
        let q = within("q_rope", || at.encode(&q, nh));
        let k = within("k_rope", || at.encode(&k, nkv));
        let spec = AttentionSpec {
            heads: nh,
            kv_heads: nkv,
            head_dim: hd,
            window: self.windows[at.layer],
            scale: self.scale,
        };
        let o = within("attention", || {
            q.record_named(
                CustomData::new(GqaAttentionOp::<f32>::new(spec, at.past.clone())),
                &[&k, &v, at.k_cache, at.v_cache],
                None,
            )
        });
        AttentionOut {
            out: within("o_proj", || linear::<f32>(&o, nh * hd, hid)),
            k,
            v,
        }
    }
}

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
