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

//! The Gemma 3 decoder (`Gemma3ForCausalLM`) as a teeny graph that processes one
//! step of `T` new tokens against a KV cache.
//!
//! Every weight slot is named by its `state_dict` key (`model.layers.3.mlp.up_proj.weight`),
//! so checkpoint tensors load by name. The output projection is tied to
//! `model.embed_tokens`: its slot is `lm_head.weight`, which loads the same tensor.
//!
//! Step graph inputs, in creation (and therefore feed) order:
//!
//! | index | input | shape |
//! |---|---|---|
//! | 0 | `ids` (token ids as f32) | `[T]` |
//! | 1, 2 | `cos_local`, `sin_local` (sliding layers' RoPE) | `[T, head_dim]` |
//! | 3, 4 | `cos_global`, `sin_global` (full layers' RoPE) | `[T, head_dim]` |
//! | 5 + 2l, 6 + 2l | `k_cache_l`, `v_cache_l` | `[cache, kv_heads * head_dim]` |
//!
//! Outputs: `logits` `[1, vocab]` (the last token's), then `k_l`, `v_l` per layer
//! `[T, kv_heads * head_dim]`, the step's keys (normalised and rotated) and values
//! for the runtime to write into the cache, on the device that runs the layer's attention.

use teeny_core::dtype::FloatBytes;
use teeny_core::graph::{CustomData, Graph, SymTensor};
use teeny_runtime::state::StateSlots;

use super::config::GemmaConfig;
use crate::kernels::{
    attention::{AttentionSpec, GqaAttentionOp, PastLen},
    embed::{EmbedOp, EmbedWeights},
    gated::{GateAct, GateInputs, GatedActOp},
    last_row::LastRowOp,
    norm::{RmsNormOp, RmsScale},
    rope::RopeOp,
};
use crate::models::graph::{StepBuilder, add, linear};
use crate::models::naming::{RecordNamed, name_scope, scoped, within};

/// Gemma's RMSNorm over rows of `row`, named `leaf` in the current scope.
fn rmsnorm<D: FloatBytes + Send + Sync + 'static>(
    leaf: &str,
    x: &SymTensor,
    row: usize,
) -> SymTensor {
    within(leaf, || {
        x.record_named(
            CustomData::new(RmsNormOp::<D>::new(row, RmsScale::OnePlusWeight)),
            &[],
            None,
        )
    })
}

/// The inputs of one step graph, in feed order.
pub struct StepInputs {
    /// `(name, shape)` per input.
    pub shapes: Vec<(String, Vec<usize>)>,
}

/// Where the KV caches start among a step's inputs, after the token ids and the four RoPE
/// tables.
pub const CACHES_AT: usize = 5;

/// The step graph's inputs for `t` new tokens and a cache of `cache` rows.
pub fn step_inputs(cfg: &GemmaConfig, t: usize, cache: usize) -> StepInputs {
    let hd = cfg.head_dim;
    let kv = cfg.num_key_value_heads * hd;
    let mut shapes = vec![
        ("ids".to_string(), vec![t]),
        ("cos_local".to_string(), vec![t, hd]),
        ("sin_local".to_string(), vec![t, hd]),
        ("cos_global".to_string(), vec![t, hd]),
        ("sin_global".to_string(), vec![t, hd]),
    ];
    debug_assert_eq!(shapes.len(), CACHES_AT);
    for l in 0..cfg.num_hidden_layers {
        shapes.push((format!("k_cache_{l}"), vec![cache, kv]));
        shapes.push((format!("v_cache_{l}"), vec![cache, kv]));
    }
    StepInputs { shapes }
}

/// A recorded step graph. Its KV caches are state the step updates: `k_l` and `v_l` of
/// `outputs` are the rows to write into layer `l`'s at the past length.
pub struct StepGraph {
    /// The graph.
    pub graph: std::rc::Rc<std::cell::RefCell<Graph>>,
    /// Outputs: `logits`, then `k_l`, `v_l` per layer.
    pub outputs: Vec<(String, SymTensor)>,
    /// Per layer, the inputs holding its cached keys and values, and the ops computing the
    /// step's own.
    pub states: Vec<StateSlots>,
}

/// Records one step of `t` tokens against a `cache`-row KV cache. Every attention op
/// reads the past length from `past`.
pub fn build_step<D: FloatBytes + Send + Sync + 'static>(
    cfg: &GemmaConfig,
    t: usize,
    cache: usize,
    past: &PastLen,
) -> StepGraph {
    let (hid, hd) = (cfg.hidden_size, cfg.head_dim);
    let (nh, nkv) = (cfg.num_attention_heads, cfg.num_key_value_heads);
    // The inputs, in `step_inputs`' order.
    let mut b = StepBuilder::new(&[Some(t)]);
    let ids = b.first().clone();
    let (cos_l, sin_l) = (b.input(&[t, hd]), b.input(&[t, hd]));
    let (cos_g, sin_g) = (b.input(&[t, hd]), b.input(&[t, hd]));
    let caches: Vec<_> = (0..cfg.num_hidden_layers)
        .map(|_| b.kv_cache(cache, nkv * hd))
        .collect();
    let mut outputs = Vec::new();

    // Nodes are named after the checkpoint's tensors (Hugging Face's layout), so the
    // runner can load each weight into its parameter slot by name.
    let model = name_scope("model");
    let mut x = within("embed_tokens", || {
        ids.record_named(
            CustomData::new(
                EmbedOp::<D>::new(cfg.vocab_size, hid, EmbedWeights::F32)
                    .scaled((hid as f32).sqrt()),
            ),
            &[],
            None,
        )
    });

    let mut kv_out = Vec::new();
    for (l, layer_cache) in caches.iter().enumerate() {
        let _layer = name_scope(format!("layers.{l}"));
        let sliding = cfg.is_sliding(l);
        let (cos, sin) = if sliding {
            (&cos_l, &sin_l)
        } else {
            (&cos_g, &sin_g)
        };

        // Attention block.
        let h = rmsnorm::<D>("input_layernorm", &x, hid);
        let attn = {
            let _attn = name_scope("self_attn");
            let q = within("q_proj", || linear::<D>(&h, hid, nh * hd));
            let k = within("k_proj", || linear::<D>(&h, hid, nkv * hd));
            let v = within("v_proj", || linear::<D>(&h, hid, nkv * hd));
            let q = rmsnorm::<D>("q_norm", &q, hd);
            let k = rmsnorm::<D>("k_norm", &k, hd);
            let q = within("q_rope", || {
                q.record_named(CustomData::new(RopeOp::<D>::new(nh, hd)), &[cos, sin], None)
            });
            let k = within("k_rope", || {
                k.record_named(
                    CustomData::new(RopeOp::<D>::new(nkv, hd)),
                    &[cos, sin],
                    None,
                )
            });
            let spec = AttentionSpec {
                heads: nh,
                kv_heads: nkv,
                head_dim: hd,
                window: sliding.then_some(cfg.sliding_window),
                scale: cfg.query_pre_attn_scalar.powf(-0.5) as f32,
            };
            let o = within("attention", || {
                q.record_named(
                    CustomData::new(GqaAttentionOp::<D>::new(spec, past.clone())),
                    &[&k, &v, &layer_cache.k, &layer_cache.v],
                    None,
                )
            });
            b.kv_rows(layer_cache, &k, &v);
            kv_out.push((format!("k_{l}"), k));
            kv_out.push((format!("v_{l}"), v));
            within("o_proj", || linear::<D>(&o, nh * hd, hid))
        };
        let attn = rmsnorm::<D>("post_attention_layernorm", &attn, hid);
        x = add(&x, &attn).named(scoped("attention_residual"));

        // MLP block.
        let h = rmsnorm::<D>("pre_feedforward_layernorm", &x, hid);
        let mlp = {
            let _mlp = name_scope("mlp");
            let gate = within("gate_proj", || linear::<D>(&h, hid, cfg.intermediate_size));
            let up = within("up_proj", || linear::<D>(&h, hid, cfg.intermediate_size));
            let act = within("act", || {
                gate.record_named(
                    CustomData::new(GatedActOp::<D>::new(
                        cfg.intermediate_size,
                        GateAct::GeluTanh,
                        GateInputs::Separate,
                    )),
                    &[&up],
                    None,
                )
            });
            within("down_proj", || {
                linear::<D>(&act, cfg.intermediate_size, hid)
            })
        };
        let mlp = rmsnorm::<D>("post_feedforward_layernorm", &mlp, hid);
        x = add(&x, &mlp).named(scoped("mlp_residual"));
    }

    let x = rmsnorm::<D>("norm", &x, hid);
    drop(model);
    let last = x.record_custom(CustomData::new(LastRowOp::<D>::default()), &[], None);
    // Tied to the embedding: its slot loads `model.embed_tokens`' tensor.
    let logits = within("lm_head", || linear::<D>(&last, hid, cfg.vocab_size));

    outputs.push(("logits".to_string(), logits));
    outputs.extend(kv_out);
    let (graph, states) = b.finish();
    StepGraph {
        graph,
        outputs,
        states,
    }
}
