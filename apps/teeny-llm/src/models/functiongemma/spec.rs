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

//! Gemma 3 (`Gemma3ForCausalLM`) as a [`DecoderSpec`].
//!
//! What sets it apart from the standard decoder:
//!
//! - the embedding is scaled by `sqrt(hidden)`;
//! - its RMSNorms scale by `1 + w`, and sandwich both blocks ([`LayerNorms::SANDWICH`]);
//! - queries and keys are normed per head (`q_norm`, `k_norm`) before RoPE;
//! - layers alternate sliding-window and full attention, each kind with its own RoPE base
//!   (`rope_local_base_freq`, `rope_theta`);
//! - attention logits are scaled by `query_pre_attn_scalar ** -0.5`;
//! - its MLP is GeGLU (tanh-approximated GELU);
//! - the output head is tied to the embedding.

use super::config::GemmaConfig;
use crate::kernels::{gated::GateAct, norm::RmsScale};
use crate::models::decoder::blocks::{GatedMlp, GqaAttention, RmsNorm, Rope, TokenEmbedding};
use crate::models::decoder::{DecoderSpec, LayerNorms};

impl GemmaConfig {
    /// The model as a standard decoder.
    pub fn decoder(&self) -> DecoderSpec {
        let (hid, hd, layers) = (self.hidden_size, self.head_dim, self.num_hidden_layers);
        let norm = || RmsNorm {
            scale: RmsScale::OnePlusWeight,
        };
        DecoderSpec {
            hidden: hid,
            layers,
            vocab: self.vocab_size,
            embedding: Box::new(TokenEmbedding {
                vocab: self.vocab_size,
                hidden: hid,
                scale: Some((hid as f32).sqrt()),
            }),
            norm: Box::new(norm()),
            layer_norms: LayerNorms::SANDWICH,
            // The inputs are fed in this order: `cos_local`, `sin_local`, `cos_global`,
            // `sin_global`.
            positions: Box::new(Rope {
                head_dim: hd,
                bases: vec![
                    ("local".to_string(), self.rope_local_base_freq),
                    ("global".to_string(), self.rope_theta),
                ],
                layer_base: (0..layers)
                    .map(|l| if self.is_sliding(l) { 0 } else { 1 })
                    .collect(),
            }),
            attention: Box::new(GqaAttention {
                hidden: hid,
                heads: self.num_attention_heads,
                kv_heads: self.num_key_value_heads,
                head_dim: hd,
                qk_norm: Some(Box::new(norm())),
                windows: (0..layers)
                    .map(|l| self.is_sliding(l).then_some(self.sliding_window))
                    .collect(),
                scale: self.query_pre_attn_scalar.powf(-0.5) as f32,
            }),
            mlp: Box::new(GatedMlp {
                hidden: hid,
                intermediate: self.intermediate_size,
                act: GateAct::GeluTanh,
            }),
        }
    }
}
