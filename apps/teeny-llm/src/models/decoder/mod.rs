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

//! The standard decoder template: models built from blocks, assembled by one
//! [`build_step`].
//!
//! Most decoder-only LLMs are one shape: an embedding; layers of attention and a gated MLP,
//! each with a residual and RMS norms around it; a final norm and an output head. They
//! differ in the details, and each detail is a block here:
//!
//! | Block | Trait | Standard implementation | What models vary |
//! |---|---|---|---|
//! | Embedding | [`Embedding`] | [`blocks::TokenEmbedding`] | scaled by `sqrt(hidden)` (Gemma) or not |
//! | Norms | [`Norm`] | [`blocks::RmsNorm`] | scaled by `w` or by `1 + w` (Gemma) |
//! | Positions | [`Positions`] | [`blocks::Rope`] | RoPE bases, one per layer kind (Gemma's local and global) |
//! | Attention | [`Attention`] | [`blocks::GqaAttention`] | heads, a sliding window per layer, a norm on `q` and `k` (Gemma 3, Qwen3), the logit scale |
//! | MLP | [`Mlp`] | [`blocks::GatedMlp`] | GeGLU (Gemma) or SwiGLU (Llama, Qwen, Mistral) |
//!
//! [`LayerNorms`] says which norms a layer has and what the checkpoint calls them. A
//! [`DecoderSpec`] puts them together, and [`runner`] compiles and runs it.
//!
//! # Adding a standard decoder model
//!
//! 1. **Config.** Deserialise the model's `config.json`, rejecting what the blocks don't
//!    implement (logit softcapping, a norm epsilon other than the kernels' 1e-6, RoPE
//!    scaling).
//! 2. **Spec.** Write a function from the config to a [`DecoderSpec`], picking the blocks
//!    and their options, as `GemmaConfig::decoder` does for Gemma 3. A block no model has
//!    yet is a new implementation of its trait, whose kernels go in [`crate::kernels`].
//! 3. **Chat format.** Implement `models::serving::ChatFormat` for its prompt and
//!    reply format, with `models::template::ChatTemplate` for the Jinja template.
//! 4. **Model entry.** Add a feature and a tag in [`crate::models`], and a loader that
//!    reads the config and hands its spec and chat format to the standard decoder's worker,
//!    as `functiongemma::serve::load` does. The worker compiles the spec's steps with the
//!    `runner` and serves them through the shared generation loop.
//!
//! The spec runs only while a step graph is recorded, so its dynamic dispatch costs
//! nothing at inference time. Activations and weights are f32, as the runner loads them
//! (widening BF16 and F16 checkpoints).
//!
//! # Node names
//!
//! Nodes are named after the checkpoint's tensors in Hugging Face's layout
//! (`model.layers.3.self_attn.q_proj`), so weights load by name and split placement and
//! kernel tuning find ops by name. Llama, Qwen, Mistral and Gemma share that layout. A
//! GGUF checkpoint (`blk.3.attn_q`) maps its names onto it when loading.
//!
//! # Step graphs
//!
//! A step processes `T` new tokens against a KV cache. Its inputs, in feed order:
//!
//! | input | shape |
//! |---|---|
//! | `ids`, token ids as f32 | `[T]` |
//! | the [`Positions`] inputs (RoPE's `cos` and `sin` per base) | `[T, width]` each |
//! | `k_cache_l`, `v_cache_l` per layer | `[cache, kv_row]` |
//!
//! Outputs: `logits` `[1, vocab]` (the last token's), then `k_l`, `v_l` per layer
//! `[T, kv_row]`, the step's keys and values, which the runtime writes into the cache on
//! the device that runs the layer's attention.

use std::cell::RefCell;
use std::rc::Rc;

use teeny_core::graph::{CustomData, Graph, SymTensor};
use teeny_runtime::state::StateSlots;

use crate::kernels::attention::PastLen;
use crate::kernels::last_row::LastRowOp;
use crate::models::graph::{StepBuilder, add, linear};
use crate::models::naming::{name_scope, scoped, within};

pub mod blocks;
#[cfg(feature = "backend")]
pub mod runner;
#[cfg(feature = "backend")]
pub(crate) mod serve;

/// The token embedding: ids `[T]` to `[T, hidden]`.
pub trait Embedding: Send + Sync {
    /// Records the lookup of `ids`.
    fn build(&self, ids: &SymTensor) -> SymTensor;
}

/// A norm over rows of `row` elements, shape-preserving.
pub trait Norm: Send + Sync {
    /// Records the norm of `x`.
    fn build(&self, x: &SymTensor, row: usize) -> SymTensor;
}

/// How token positions reach attention: inputs the host feeds each step, and an op that
/// applies them to the queries and keys.
pub trait Positions: Send + Sync {
    /// The step's position inputs, as `(name, width)`: each is `[T, width]`.
    fn inputs(&self) -> Vec<(String, usize)>;

    /// The inputs' values for a step at token positions `positions`, in [`Self::inputs`]'
    /// order.
    fn values(&self, positions: &[usize]) -> Vec<Vec<f32>>;

    /// Records the position encoding of `x` (`[T, heads * head_dim]`) in layer `layer`,
    /// from the step's position inputs.
    fn apply(&self, x: &SymTensor, heads: usize, layer: usize, inputs: &[SymTensor]) -> SymTensor;
}

/// What a layer's attention reads besides its input.
pub struct LayerInputs<'a> {
    /// The layer's index.
    pub layer: usize,
    /// The layer's cached keys, `[cache, kv_row]`.
    pub k_cache: &'a SymTensor,
    /// The layer's cached values, `[cache, kv_row]`.
    pub v_cache: &'a SymTensor,
    /// The step's position inputs.
    pub positions: &'a [SymTensor],
    /// The model's positions block, which applies them.
    pub encoder: &'a dyn Positions,
    /// The number of cached tokens, read when the step runs.
    pub past: &'a PastLen,
}

impl LayerInputs<'_> {
    /// Records the position encoding of `x` (`[T, heads * head_dim]`) for this layer.
    pub fn encode(&self, x: &SymTensor, heads: usize) -> SymTensor {
        self.encoder.apply(x, heads, self.layer, self.positions)
    }
}

/// A layer's attention block: its output, and the step's keys and values for the cache.
pub struct AttentionOut {
    /// `[T, hidden]`.
    pub out: SymTensor,
    /// The step's keys, `[T, kv_row]`, as the cache stores them.
    pub k: SymTensor,
    /// The step's values, `[T, kv_row]`.
    pub v: SymTensor,
}

/// A layer's attention over its KV cache.
pub trait Attention: Send + Sync {
    /// The width of one cached row of keys (and of values): `kv_heads * head_dim`.
    fn kv_row(&self) -> usize;

    /// Records the block on `h`, the normed `[T, hidden]` input.
    fn build(&self, h: &SymTensor, at: &LayerInputs<'_>) -> AttentionOut;
}

/// A layer's MLP: `[T, hidden]` to `[T, hidden]`.
pub trait Mlp: Send + Sync {
    /// Records the block on `h`, the normed input.
    fn build(&self, h: &SymTensor) -> SymTensor;
}

/// The norms around a layer's blocks, by their checkpoint names. Every standard decoder
/// norms each block's input; Gemma also norms each block's output before its residual.
/// Note Llama's `post_attention_layernorm` is its MLP's input norm, not Gemma's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerNorms {
    /// The attention's input: `input_layernorm` everywhere.
    pub pre_attention: &'static str,
    /// The attention's output: Gemma's `post_attention_layernorm`.
    pub post_attention: Option<&'static str>,
    /// The MLP's input: Gemma's `pre_feedforward_layernorm`, Llama's
    /// `post_attention_layernorm`.
    pub pre_mlp: &'static str,
    /// The MLP's output: Gemma's `post_feedforward_layernorm`.
    pub post_mlp: Option<&'static str>,
}

impl LayerNorms {
    /// Llama's, Qwen's and Mistral's: the blocks' inputs only.
    pub const PRE: Self = Self {
        pre_attention: "input_layernorm",
        post_attention: None,
        pre_mlp: "post_attention_layernorm",
        post_mlp: None,
    };

    /// Gemma's: both blocks' inputs and outputs.
    pub const SANDWICH: Self = Self {
        pre_attention: "input_layernorm",
        post_attention: Some("post_attention_layernorm"),
        pre_mlp: "pre_feedforward_layernorm",
        post_mlp: Some("post_feedforward_layernorm"),
    };
}

/// A standard decoder model, block by block.
pub struct DecoderSpec {
    /// Model width.
    pub hidden: usize,
    /// Decoder layers.
    pub layers: usize,
    /// Vocabulary size: the output head's width.
    pub vocab: usize,
    /// The token embedding, `model.embed_tokens`.
    pub embedding: Box<dyn Embedding>,
    /// Every norm: the layers' ([`Self::layer_norms`]) and the final `model.norm`.
    pub norm: Box<dyn Norm>,
    /// Which norms each layer has.
    pub layer_norms: LayerNorms,
    /// The position encoding.
    pub positions: Box<dyn Positions>,
    /// Each layer's attention, `self_attn`.
    pub attention: Box<dyn Attention>,
    /// Each layer's MLP, `mlp`.
    pub mlp: Box<dyn Mlp>,
}

impl DecoderSpec {
    /// Where the KV caches start among a step's inputs: after the token ids and the
    /// position inputs.
    pub fn caches_at(&self) -> usize {
        1 + self.positions.inputs().len()
    }

    /// The width of one layer's cached rows.
    pub fn kv_row(&self) -> usize {
        self.attention.kv_row()
    }
}

/// A recorded step graph. Its KV caches are state the step updates: `k_l` and `v_l` of
/// `outputs` are the rows to write into layer `l`'s at the past length.
pub struct StepGraph {
    /// The graph.
    pub graph: Rc<RefCell<Graph>>,
    /// Outputs: `logits`, then `k_l`, `v_l` per layer.
    pub outputs: Vec<(String, SymTensor)>,
    /// Per layer, the inputs holding its cached keys and values, and the ops computing the
    /// step's own.
    pub states: Vec<StateSlots>,
}

/// Records one step of `t` tokens of `spec` against a `cache`-row KV cache. Every attention
/// op reads the past length from `past`.
pub fn build_step(spec: &DecoderSpec, t: usize, cache: usize, past: &PastLen) -> StepGraph {
    let hid = spec.hidden;
    // The inputs, in feed order.
    let mut b = StepBuilder::new(&[Some(t)]);
    let ids = b.first().clone();
    let positions: Vec<SymTensor> = spec
        .positions
        .inputs()
        .iter()
        .map(|(_, width)| b.input(&[t, *width]))
        .collect();
    let caches: Vec<_> = (0..spec.layers)
        .map(|_| b.kv_cache(cache, spec.kv_row()))
        .collect();
    let norm = |leaf: &str, x: &SymTensor| within(leaf, || spec.norm.build(x, hid));
    let norms = spec.layer_norms;

    let model = name_scope("model");
    let mut x = within("embed_tokens", || spec.embedding.build(&ids));
    let mut kv_out = Vec::new();
    for (l, layer_cache) in caches.iter().enumerate() {
        let _layer = name_scope(format!("layers.{l}"));

        let h = norm(norms.pre_attention, &x);
        let at = LayerInputs {
            layer: l,
            k_cache: &layer_cache.k,
            v_cache: &layer_cache.v,
            positions: &positions,
            encoder: spec.positions.as_ref(),
            past,
        };
        let AttentionOut { out, k, v } = {
            let _attn = name_scope("self_attn");
            spec.attention.build(&h, &at)
        };
        b.kv_rows(layer_cache, &k, &v);
        kv_out.push((format!("k_{l}"), k));
        kv_out.push((format!("v_{l}"), v));
        let out = match norms.post_attention {
            Some(leaf) => norm(leaf, &out),
            None => out,
        };
        x = add(&x, &out).named(scoped("attention_residual"));

        let h = norm(norms.pre_mlp, &x);
        let out = {
            let _mlp = name_scope("mlp");
            spec.mlp.build(&h)
        };
        let out = match norms.post_mlp {
            Some(leaf) => norm(leaf, &out),
            None => out,
        };
        x = add(&x, &out).named(scoped("mlp_residual"));
    }
    let x = norm("norm", &x);
    drop(model);

    let last = x.record_custom(CustomData::new(LastRowOp::<f32>::default()), &[], None);
    // A tied head's slot loads `model.embed_tokens`' tensor (`runner::Weights`).
    let logits = within("lm_head", || linear::<f32>(&last, hid, spec.vocab));
    let mut outputs = vec![("logits".to_string(), logits)];
    outputs.extend(kv_out);
    let (graph, states) = b.finish();
    StepGraph {
        graph,
        outputs,
        states,
    }
}

#[cfg(test)]
mod tests {
    use super::blocks::{GatedMlp, GqaAttention, RmsNorm, Rope, TokenEmbedding};
    use super::*;
    use crate::kernels::{gated::GateAct, norm::RmsScale};

    /// A two-layer model shaped as Llama is: norms before each block only, one RoPE base,
    /// SwiGLU, no norm on `q` and `k`.
    fn llama_like() -> DecoderSpec {
        let (hidden, layers, head_dim) = (32, 2, 8);
        DecoderSpec {
            hidden,
            layers,
            vocab: 64,
            embedding: Box::new(TokenEmbedding {
                vocab: 64,
                hidden,
                scale: None,
            }),
            norm: Box::new(RmsNorm {
                scale: RmsScale::Weight,
            }),
            layer_norms: LayerNorms::PRE,
            positions: Box::new(Rope::single(head_dim, 10_000.0, layers)),
            attention: Box::new(GqaAttention {
                hidden,
                heads: 4,
                kv_heads: 2,
                head_dim,
                qk_norm: None,
                windows: vec![None; layers],
                scale: (head_dim as f32).powf(-0.5),
            }),
            mlp: Box::new(GatedMlp {
                hidden,
                intermediate: 48,
                act: GateAct::Silu { caps: None },
            }),
        }
    }

    #[test]
    fn test_a_pre_norm_decoder_has_llama_s_inputs_and_names() {
        let spec = llama_like();
        let step = build_step(&spec, 3, 16, &PastLen::default());
        let g = step.graph.borrow();

        // ids, one RoPE base's cos and sin, then two caches per layer.
        assert_eq!(spec.caches_at(), 3);
        let inputs: Vec<_> = g
            .nodes
            .iter()
            .take_while(|n| matches!(n.op, teeny_core::graph::Op::Input))
            .map(|n| n.shape.clone())
            .collect();
        assert_eq!(inputs.len(), spec.caches_at() + 2 * spec.layers);
        assert_eq!(inputs[1], vec![Some(3), Some(8)]);
        assert_eq!(inputs[3], vec![Some(16), Some(16)]);

        let names: Vec<&str> = g.names.values().map(String::as_str).collect();
        for want in [
            "model.embed_tokens",
            "model.layers.1.input_layernorm",
            "model.layers.1.self_attn.q_proj",
            "model.layers.1.self_attn.o_proj",
            "model.layers.1.post_attention_layernorm",
            "model.layers.1.mlp.act",
            "model.layers.1.mlp.down_proj",
            "model.norm",
            "lm_head",
        ] {
            assert!(names.contains(&want), "no node {want} in {names:?}");
        }
        for absent in [
            "q_norm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            assert!(
                !names.iter().any(|n| n.contains(absent)),
                "a Llama-shaped decoder has no {absent}"
            );
        }

        assert_eq!(step.states.len(), spec.layers);
        let outputs: Vec<&str> = step.outputs.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(outputs, ["logits", "k_0", "v_0", "k_1", "v_1"]);
    }

    #[test]
    fn test_rope_feeds_cos_and_sin_per_base() {
        let rope = Rope {
            head_dim: 4,
            bases: vec![("local".into(), 10_000.0), ("global".into(), 1e6)],
            layer_base: vec![0, 1],
        };
        let names: Vec<String> = rope.inputs().into_iter().map(|(n, _)| n).collect();
        assert_eq!(
            names,
            ["cos_local", "sin_local", "cos_global", "sin_global"]
        );
        let values = rope.values(&[0, 1]);
        assert_eq!(values.len(), 4);
        // Position 0 has cos 1 and sin 0 at every base.
        assert!(values[2][..4].iter().all(|&c| c == 1.0));
        assert!(values[3][..4].iter().all(|&s| s == 0.0));
    }
}
