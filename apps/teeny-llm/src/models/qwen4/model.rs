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

//! Qwen4 on step graphs (SPEC.md 0): the blocks of [`crate::models::decoder::blocks`],
//! put together per SPEC.md's picture, and an [`Engine`] that runs them.
//!
//! ```text
//! R = expand(token_embd[token])
//! for each layer:
//!     the n-gram layer: R = ple(R, emb)
//!     R = combine(R, gdn or attention(mix(R)))
//!     R = combine(R, moe(mix(R)))
//! logits = output(head_mix(R)[last token])
//! ```
//!
//! [`Plan`] reads the GGUF once: the config, how each tensor is stored on the device
//! (in its GGML blocks where a kernel reads them, else decoded to f32) and where each
//! graph parameter's data comes from, splitting llama.cpp's merged tensors
//! (`attn_qkv_gate`, `ssm_beta_alpha`) into the blocks' halves.
//!
//! The [`Engine`] keeps a sequence's state on the host between steps: the attention
//! layers' KV caches, the recurrent layers' convolution histories and delta-rule states,
//! and the n-gram convolution's history. Each step feeds them in and reads the step's
//! new rows back. Keeping them on the device (and the weights shared between a prompt's
//! graph and a decode step's) is #557's.

use std::collections::HashMap;
use std::ops::Range;

use teeny_core::graph::{CustomData, Graph, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_kvcache::PastLen;
use teeny_runtime::model::RuntimeModel;

use super::config::Config;
use crate::gguf::Gguf;
use crate::gguf::quants::Kind;
use crate::kernels::gated_delta::{GdnDims, last_rows, next_history, state_after};
use crate::kernels::ggml::{KINDS, ROWS, ggml_rows, project};
use crate::kernels::hyper::Streams;
use crate::kernels::last_row::LastRowOp;
use crate::kernels::sparse_attention::{PartialRope, SparseAttentionSpec};
use crate::models::decoder::blocks::{
    GatedDeltaNet, GdnKinds, HyperConnections, Indexer, Mlp as _, MoeKinds, MoeMlp, PleHash,
    PleInjection, PleKinds, PleTable, SparseAttention, SparseAttentionCaches, SparseAttentionKinds,
};
use crate::models::graph::StepBuilder;
use crate::models::naming::{RecordNamed as _, within};

/// Where a graph parameter's data comes from.
#[derive(Debug, Clone)]
enum Source {
    /// Rows `rows` of a matrix (`ne[0]` wide), stored as `kind`: GGML rows for
    /// [`crate::kernels::ggml::GgmlLinearOp`], or decoded f32.
    Matrix {
        tensor: String,
        rows: Range<usize>,
        kind: Kind,
    },
    /// A stack of `experts` matrices of `[n, k]`, in their GGML blocks.
    Experts {
        tensor: String,
        experts: usize,
        n: usize,
        k: usize,
        kind: Kind,
    },
    /// A whole tensor decoded to f32.
    Vector { tensor: String },
}

/// How each tensor is stored on the device, and where each graph parameter comes from.
pub struct Plan {
    /// The hyperparameters.
    pub cfg: Config,
    sources: HashMap<String, Source>,
    kinds: HashMap<String, Kind>,
    shapes: HashMap<String, Vec<usize>>,
}

impl Plan {
    /// Plans `g`'s model.
    ///
    /// # Errors
    /// If the metadata is not a Qwen4 model's, or a tensor the model needs is missing.
    pub fn new(g: &Gguf) -> anyhow::Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let kinds = g.tensors.iter().map(|(n, i)| (n.clone(), i.kind)).collect();
        let shapes = g
            .tensors
            .iter()
            .map(|(n, i)| (n.clone(), i.ne.clone()))
            .collect();
        Ok(Self {
            cfg,
            sources: HashMap::new(),
            kinds,
            shapes,
        })
    }

    /// How a projection of `tensor`'s rows to `n` outputs is stored: in its GGML blocks
    /// when a kernel reads them and `n` fills whole row blocks, else as f32.
    fn storage(&self, tensor: &str, n: usize) -> anyhow::Result<Kind> {
        let kind = *self
            .kinds
            .get(tensor)
            .ok_or_else(|| anyhow::anyhow!("no tensor {tensor} in the GGUF"))?;
        Ok(if KINDS.contains(&kind) && n.is_multiple_of(ROWS) {
            kind
        } else {
            Kind::F32
        })
    }

    /// One storage for several projections read by one block: theirs if they agree,
    /// else f32.
    fn common(&self, parts: &[(&str, usize)]) -> anyhow::Result<Kind> {
        let kinds = parts
            .iter()
            .map(|(t, n)| self.storage(t, *n))
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(if kinds.windows(2).all(|w| w[0] == w[1]) {
            kinds[0]
        } else {
            Kind::F32
        })
    }

    fn matrix(&mut self, param: String, tensor: &str, rows: Range<usize>, kind: Kind) {
        let tensor = tensor.to_string();
        self.sources
            .insert(param, Source::Matrix { tensor, rows, kind });
    }

    fn vector(&mut self, param: String, tensor: &str) {
        let tensor = tensor.to_string();
        self.sources.insert(param, Source::Vector { tensor });
    }

    /// The data of the parameter `name`.
    ///
    /// # Errors
    /// If no tensor feeds it, or its tensor cannot be read.
    fn load(&self, g: &Gguf, name: &str) -> anyhow::Result<Vec<f32>> {
        let source = self
            .sources
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Qwen4: no GGUF tensor feeds the parameter {name}"))?;
        match source {
            Source::Matrix { tensor, rows, kind } => {
                let info = g.info(tensor)?;
                let k = info.row();
                let row = info.kind.bytes(k)?;
                let raw = g.raw(tensor)?;
                let bytes = raw
                    .get(rows.start * row..rows.end * row)
                    .ok_or_else(|| anyhow::anyhow!("{tensor}: rows {rows:?} are out of range"))?;
                if *kind == Kind::F32 {
                    let mut out = Vec::with_capacity(rows.len() * k);
                    crate::gguf::quants::decode(info.kind, bytes, &mut out);
                    Ok(out)
                } else {
                    ggml_rows(*kind, bytes, 1, rows.len(), k)
                }
            }
            Source::Experts {
                tensor,
                experts,
                n,
                k,
                kind,
            } => ggml_rows(*kind, g.raw(tensor)?, *experts, *n, *k),
            Source::Vector { tensor } => g.f32(tensor),
        }
    }
}

/// One compiled step graph.
struct Step {
    model: RuntimeModel<'static>,
    outputs: Vec<usize>,
}

/// Records the step graph for `t` tokens, registering each parameter's source in
/// `plan`, and returns the graph and its outputs: the logits, the n-gram convolution's
/// input, then each layer's new state (`qkv` and the scan's output for a recurrent
/// layer; keys, values and any raw indexer keys for an attention layer).
#[allow(clippy::too_many_lines)]
fn build(
    plan: &mut Plan,
    t: usize,
    capacity: usize,
    past: &PastLen,
) -> anyhow::Result<(std::rc::Rc<std::cell::RefCell<Graph>>, Vec<SymTensor>)> {
    let c = plan.cfg.clone();
    let (e, hcd) = (c.embd, c.hc_dim());
    let streams = Streams {
        width: e,
        streams: c.hc,
    };
    let hc = HyperConnections {
        streams,
        low_rank: c.hc_rank,
        eps: c.eps,
        kind: Kind::F32,
    };
    let dims = GdnDims {
        key_heads: c.ssm_k_heads,
        value_heads: c.ssm_v_heads,
        head_dim: c.ssm_state,
        eps: c.eps,
    };
    let rope = PartialRope {
        rot: c.rope_dims,
        theta: f64::from(c.rope_base),
    };
    let ple_rows = (c.ple_conv - 1) * c.ple_ngram;

    let b = StepBuilder::new(&[Some(t), Some(e)]);
    let emb = b.input(&[t, e]);
    let ple_hist = b.input(&[ple_rows, hcd]);
    let mut r = within("embed", || hc.expand(b.first()));
    let mut ple_xn = None;
    let mut state_outs = Vec::new();

    for l in 0..c.layers {
        // A graph parameter and a GGUF tensor of the layer are both `blk.{l}.*`.
        let at = |name: &str| format!("blk.{l}.{name}");
        let blk = at;
        if l == c.ple_layer {
            let kinds = PleKinds {
                key: plan.storage(&at("ple_key.weight"), hcd)?,
                value: plan.storage(&at("ple_value.weight"), e)?,
            };
            plan.matrix(
                blk("ple.key_proj.weight"),
                &at("ple_key.weight"),
                0..hcd,
                kinds.key,
            );
            plan.matrix(
                blk("ple.value_proj.weight"),
                &at("ple_value.weight"),
                0..e,
                kinds.value,
            );
            for (leaf, tensor) in [
                ("norm_key", "ple_norm_key"),
                ("norm_query", "ple_norm_query"),
                ("norm_conv", "ple_norm_conv"),
                ("conv", "ple_conv1d"),
            ] {
                plan.vector(
                    blk(&format!("ple.{leaf}.weight")),
                    &at(&format!("{tensor}.weight")),
                );
            }
            let ple = PleInjection {
                streams,
                ngram: c.ple_ngram,
                conv_width: c.ple_conv,
                eps: c.eps,
                kinds,
            };
            let out = within(format!("blk.{l}"), || {
                within("ple", || ple.build(&r, &emb, &ple_hist))
            });
            r = out.r;
            ple_xn = Some(out.xn);
        }

        // The mixer, between its hyper-connections.
        // A mix's parameters (`{part}_mix.*`) from `hc_{part}_*`, its down projection the
        // merged `[down | inject]`.
        let mix_params = |plan: &mut Plan, part: &str| {
            plan.vector(
                at(&format!("{part}_mix.norm.weight")),
                &at(&format!("hc_{part}_norm.weight")),
            );
            plan.matrix(
                at(&format!("{part}_mix.down_proj.weight")),
                &at(&format!("hc_{part}_down_inject.weight")),
                0..c.hc_rank + c.hc,
                Kind::F32,
            );
            plan.matrix(
                at(&format!("{part}_mix.up_proj.weight")),
                &at(&format!("hc_{part}_up.weight")),
                0..hcd,
                Kind::F32,
            );
        };
        mix_params(plan, "attn");
        let m = within(blk("attn_mix"), || hc.mix(&r, true));
        let y = if c.is_recurrent(l) {
            let (vd, cd, hv) = (dims.value_dim(), dims.conv_dim(), dims.value_heads);
            let qkvz = at("attn_qkv_gate.weight");
            let kinds = GdnKinds {
                qkv: plan.common(&[(&qkvz, cd), (&qkvz, vd)])?,
                gate: Kind::F32,
                beta_alpha: Kind::F32,
                out: plan.storage(&at("ssm_out.weight"), e)?,
            };
            let kinds = GdnKinds {
                gate: kinds.qkv,
                ..kinds
            };
            plan.matrix(blk("gdn.qkv_proj.weight"), &qkvz, 0..cd, kinds.qkv);
            plan.matrix(blk("gdn.gate_proj.weight"), &qkvz, cd..cd + vd, kinds.gate);
            let ba = at("ssm_beta_alpha.weight");
            plan.matrix(blk("gdn.beta_proj.weight"), &ba, 0..hv, Kind::F32);
            plan.matrix(blk("gdn.alpha_proj.weight"), &ba, hv..2 * hv, Kind::F32);
            plan.vector(blk("gdn.conv.weight"), &at("ssm_conv1d.weight"));
            plan.vector(blk("gdn.scan.dt_bias"), &at("ssm_dt.bias"));
            plan.vector(blk("gdn.scan.a"), &at("ssm_a"));
            plan.vector(blk("gdn.norm.weight"), &at("ssm_norm.weight"));
            plan.matrix(
                blk("gdn.out_proj.weight"),
                &at("ssm_out.weight"),
                0..e,
                kinds.out,
            );
            let gdn = GatedDeltaNet {
                hidden: e,
                dims,
                conv_width: c.conv_kernel,
                kinds,
                keep: 1,
            };
            let hist = b.input(&[c.conv_kernel - 1, cd]);
            let state = b.input(&[dims.head_dim, vd]);
            let out = within(blk("gdn"), || gdn.build(&m.h, &hist, &state));
            state_outs.extend([out.qkv, out.scan]);
            out.out
        } else {
            let (hd, kv_row) = (c.head_dim, c.kv_heads * c.head_dim);
            let q_rows = 2 * c.heads * hd;
            let kinds = SparseAttentionKinds {
                q: plan.storage(&at("attn_q.weight"), q_rows)?,
                kv: plan.common(&[
                    (&at("attn_k.weight"), kv_row),
                    (&at("attn_v.weight"), kv_row),
                ])?,
                o: plan.storage(&at("attn_output.weight"), e)?,
                indexer: Kind::F32,
            };
            plan.matrix(
                blk("attn.q_proj.weight"),
                &at("attn_q.weight"),
                0..q_rows,
                kinds.q,
            );
            plan.matrix(
                blk("attn.k_proj.weight"),
                &at("attn_k.weight"),
                0..kv_row,
                kinds.kv,
            );
            plan.matrix(
                blk("attn.v_proj.weight"),
                &at("attn_v.weight"),
                0..kv_row,
                kinds.kv,
            );
            plan.matrix(
                blk("attn.o_proj.weight"),
                &at("attn_output.weight"),
                0..e,
                kinds.o,
            );
            plan.vector(blk("attn.q_norm.weight"), &at("attn_q_norm.weight"));
            plan.vector(blk("attn.k_norm.weight"), &at("attn_k_norm.weight"));
            let kpool = c.compress.get(l).copied().unwrap_or(0);
            let indexer = (kpool > 0).then(|| Indexer {
                heads: c.idx_heads,
                idx_dim: c.idx_dim,
                kpool,
                top_blocks: c.idx_top_k / kpool,
            });
            if indexer.is_some() {
                let id = c.idx_dim;
                plan.matrix(
                    blk("attn.indexer.q_proj.weight"),
                    &at("indexer.q_proj.weight"),
                    0..c.idx_heads * id,
                    Kind::F32,
                );
                plan.matrix(
                    blk("attn.indexer.k_proj.weight"),
                    &at("indexer.k_proj.weight"),
                    0..id,
                    Kind::F32,
                );
                plan.vector(
                    blk("attn.indexer.q_norm.weight"),
                    &at("indexer.q_norm.weight"),
                );
                plan.vector(
                    blk("attn.indexer.k_norm.weight"),
                    &at("indexer.k_norm.weight"),
                );
            }
            let attn = SparseAttention {
                hidden: e,
                spec: SparseAttentionSpec {
                    heads: c.heads,
                    kv_heads: c.kv_heads,
                    head_dim: hd,
                    scale: 1.0 / (hd as f32).sqrt(),
                },
                rope,
                eps: c.eps,
                indexer,
                kinds,
                past: past.clone(),
            };
            let cache = b.kv_cache(capacity, kv_row);
            let index = indexer.map(|ix| b.input(&[capacity, ix.idx_dim]));
            let caches = SparseAttentionCaches {
                k: &cache.k,
                v: &cache.v,
                index: index.as_ref(),
            };
            let out = within(blk("attn"), || attn.build(&m.h, &caches));
            state_outs.extend([out.k, out.v]);
            state_outs.extend(out.index_k);
            out.out
        };
        r = within(blk("attn_mix"), || hc.combine(&r, &y, &m));

        mix_params(plan, "ffn");
        let m = within(blk("ffn_mix"), || hc.mix(&r, true));
        let ff = g_ne1(plan, &at("ffn_gate_exps.weight"))?;
        let sff = g_ne1(plan, &at("ffn_gate_shexp.weight"))?;
        let expert = |plan: &Plan, name: &str, n: usize| -> anyhow::Result<Kind> {
            let kind = plan.storage(&at(name), n)?;
            anyhow::ensure!(
                kind != Kind::F32,
                "Qwen4: {} is stored as {:?}, which the expert kernels do not read",
                at(name),
                plan.kinds[&at(name)]
            );
            Ok(kind)
        };
        let kinds = MoeKinds {
            expert_gate_up: expert(plan, "ffn_gate_exps.weight", ff)?,
            expert_down: expert(plan, "ffn_down_exps.weight", e)?,
            shared_gate_up: plan.common(&[
                (&at("ffn_gate_shexp.weight"), sff),
                (&at("ffn_up_shexp.weight"), sff),
            ])?,
            shared_down: plan.storage(&at("ffn_down_shexp.weight"), e)?,
        };
        anyhow::ensure!(
            plan.kinds[&at("ffn_up_exps.weight")] == kinds.expert_gate_up,
            "Qwen4: layer {l}'s expert gate and up projections are stored differently"
        );
        for (leaf, tensor, n, k, kind) in [
            ("gate_proj", "ffn_gate_exps", ff, e, kinds.expert_gate_up),
            ("up_proj", "ffn_up_exps", ff, e, kinds.expert_gate_up),
            ("down_proj", "ffn_down_exps", e, ff, kinds.expert_down),
        ] {
            plan.sources.insert(
                blk(&format!("mlp.experts.{leaf}.weight")),
                Source::Experts {
                    tensor: at(&format!("{tensor}.weight")),
                    experts: c.experts,
                    n,
                    k,
                    kind,
                },
            );
        }
        plan.matrix(
            blk("mlp.router.weight"),
            &at("ffn_gate_inp.weight"),
            0..c.experts,
            Kind::F32,
        );
        plan.matrix(
            blk("mlp.shared_expert.gate_proj.weight"),
            &at("ffn_gate_shexp.weight"),
            0..sff,
            kinds.shared_gate_up,
        );
        plan.matrix(
            blk("mlp.shared_expert.up_proj.weight"),
            &at("ffn_up_shexp.weight"),
            0..sff,
            kinds.shared_gate_up,
        );
        plan.matrix(
            blk("mlp.shared_expert.down_proj.weight"),
            &at("ffn_down_shexp.weight"),
            0..e,
            kinds.shared_down,
        );
        plan.vector(
            blk("mlp.shared_expert_gate.weight"),
            &at("ffn_gate_inp_shexp.weight"),
        );
        let moe = MoeMlp {
            hidden: e,
            experts: c.experts,
            top_k: c.experts_used,
            expert_ff: ff,
            shared_ff: sff,
            kinds,
        };
        let y = within(blk("mlp"), || moe.build(&m.h));
        r = within(blk("ffn_mix"), || hc.combine(&r, &y, &m));
    }

    // The head: its mix is the final norm.
    plan.vector("head.mix.norm.weight".into(), "output_hc_norm.weight");
    plan.matrix(
        "head.mix.down_proj.weight".into(),
        "output_hc_down.weight",
        0..c.hc_rank,
        Kind::F32,
    );
    plan.matrix(
        "head.mix.up_proj.weight".into(),
        "output_hc_up.weight",
        0..hcd,
        Kind::F32,
    );
    let output = if plan.kinds.contains_key("output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let out_kind = plan.storage(output, c.vocab)?;
    plan.matrix("head.output.weight".into(), output, 0..c.vocab, out_kind);
    let logits = within("head", || {
        let m = within("mix", || hc.mix(&r, false));
        let last = within("last", || {
            m.h.record_named(CustomData::new(LastRowOp::<f32>::default()), &[], None)
        });
        within("output", || project(&last, out_kind, c.vocab, e))
    });

    let ple_xn = ple_xn.ok_or_else(|| {
        anyhow::anyhow!(
            "Qwen4: the n-gram layer {} is past the last layer",
            c.ple_layer
        )
    })?;
    let mut outputs = vec![logits, ple_xn];
    outputs.extend(state_outs);
    let (graph, _) = b.finish();
    Ok((graph, outputs))
}

fn g_ne1(plan: &Plan, tensor: &str) -> anyhow::Result<usize> {
    plan.shapes
        .get(tensor)
        .and_then(|ne| ne.get(1).copied())
        .ok_or_else(|| anyhow::anyhow!("no tensor {tensor} in the GGUF"))
}

/// A layer's state between steps.
enum LayerState {
    Recurrent {
        /// The convolution's last `conv_kernel - 1` inputs.
        hist: Vec<f32>,
        /// The delta rule's state, `[head_dim, value_dim]`.
        state: Vec<f32>,
    },
    Attention {
        /// `[capacity, kv_row]`, rows `0 .. past` valid.
        k: Vec<f32>,
        v: Vec<f32>,
        /// The raw indexer keys, `[capacity, idx_dim]`.
        index: Option<Vec<f32>>,
    },
}

/// Runs Qwen4 over one sequence, a step (a prompt chunk, or one token) at a time.
pub struct Engine<'g> {
    g: &'g Gguf,
    plan: Plan,
    capacity: usize,
    past: PastLen,
    steps: HashMap<usize, Step>,
    layers: Vec<LayerState>,
    ple_hist: Vec<f32>,
    tokens: Vec<u32>,
    hash: PleHash,
    /// Last, so it drops after the compiled steps' buffers.
    device: teeny_runtime::Device<'static>,
}

impl<'g> Engine<'g> {
    /// An engine for `g`'s model, holding up to `capacity` tokens.
    ///
    /// # Errors
    /// If the GGUF is not a Qwen4 model's or the device does not open.
    pub fn new(g: &'g Gguf, capacity: usize) -> anyhow::Result<Self> {
        let plan = Plan::new(g)?;
        let c = &plan.cfg;
        let hash = PleHash {
            ngram: c.ple_ngram,
            heads_per_ngram: c.ple_heads_per_ngram,
            multipliers: c.ple_mult.clone(),
            offsets: c.ple_offsets.clone(),
            vocab_sizes: c.ple_vocab.clone(),
            eos: c.ple_eos,
        };
        let mut me = Self {
            g,
            plan,
            capacity,
            past: PastLen::default(),
            steps: HashMap::new(),
            layers: Vec::new(),
            ple_hist: Vec::new(),
            tokens: Vec::new(),
            hash,
            device: teeny_runtime::open::<'static>()?,
        };
        me.reset();
        Ok(me)
    }

    /// The model's hyperparameters.
    pub fn config(&self) -> &Config {
        &self.plan.cfg
    }

    /// Forgets the sequence.
    pub fn reset(&mut self) {
        let c = &self.plan.cfg;
        let vd = c.ssm_v_heads * c.ssm_state;
        self.layers = (0..c.layers)
            .map(|l| {
                if c.is_recurrent(l) {
                    LayerState::Recurrent {
                        hist: vec![0.0; (c.conv_kernel - 1) * c.conv_dim()],
                        state: vec![0.0; c.ssm_state * vd],
                    }
                } else {
                    let row = c.kv_heads * c.head_dim;
                    let indexer = c.compress.get(l).is_some_and(|&k| k > 0);
                    LayerState::Attention {
                        k: vec![0.0; self.capacity * row],
                        v: vec![0.0; self.capacity * row],
                        index: indexer.then(|| vec![0.0; self.capacity * c.idx_dim]),
                    }
                }
            })
            .collect();
        self.ple_hist = vec![0.0; (c.ple_conv - 1) * c.ple_ngram * c.hc_dim()];
        self.tokens.clear();
        self.past.set(0);
    }

    fn compile(&mut self, t: usize) -> anyhow::Result<()> {
        if self.steps.contains_key(&t) {
            return Ok(());
        }
        let (graph, outputs) = build(&mut self.plan, t, self.capacity, &self.past)?;
        let graph_ref: &Graph = &graph.borrow();
        let lowering = TritonLowering::new();
        let (_, graph_to_dag) = lowering.lower_with_mapping(graph_ref, LoweringMode::Inference)?;
        let target = teeny_runtime::default_target(&self.device)?;
        let mut model = RuntimeModel::compile(
            &self.device,
            graph_ref,
            &lowering,
            LoweringMode::Inference,
            &target,
            t,
            false,
        )?;
        for (name, node, idx) in model.param_info_named().collect::<Vec<_>>() {
            if name.ends_with(".inv_freq") || name.ends_with(".grid") {
                continue; // filled when the op loads
            }
            let data = self.plan.load(self.g, &name)?;
            model
                .load_param_f32(node, idx, &data)
                .map_err(|e| anyhow::anyhow!("loading {name}: {e}"))?;
        }
        let outputs = outputs.iter().map(|o| graph_to_dag[o.node_id]).collect();
        self.steps.insert(t, Step { model, outputs });
        Ok(())
    }

    /// Feeds `tokens` and returns the logits after the last of them.
    ///
    /// # Errors
    /// If the sequence would pass the engine's capacity, or a step fails to compile or
    /// run.
    pub fn step(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let t = tokens.len();
        let past = self.tokens.len();
        anyhow::ensure!(t > 0, "Qwen4: a step needs at least one token");
        anyhow::ensure!(
            past + t <= self.capacity,
            "Qwen4: {past} tokens and {t} more overrun the engine's {} positions",
            self.capacity
        );
        self.compile(t)?;
        let c = self.plan.cfg.clone();

        // The host's share of the step: the token and n-gram embeddings.
        let mut x0 = Vec::with_capacity(t * c.embd);
        for &tok in tokens {
            self.g.rows("token_embd.weight", tok as usize, 1, &mut x0)?;
        }
        let info = self.g.info("per_layer_token_embd.weight")?;
        let table = PleTable {
            kind: info.kind,
            raw: self.g.raw("per_layer_token_embd.weight")?,
            head_dim: c.ple_head_dim,
            scale: self
                .g
                .f32("per_layer_token_embd.scale")
                .ok()
                .and_then(|s| s.first().copied()),
        };
        let mut emb = Vec::with_capacity(t * c.embd);
        let mut seen = self.tokens.clone();
        for &tok in tokens {
            emb.extend(table.embed(&self.hash.rows(&seen, tok))?);
            seen.push(tok);
        }

        let mut feeds: Vec<&[f32]> = vec![&x0, &emb, &self.ple_hist];
        for layer in &self.layers {
            match layer {
                LayerState::Recurrent { hist, state } => feeds.extend([hist.as_slice(), state]),
                LayerState::Attention { k, v, index } => {
                    feeds.extend([k.as_slice(), v]);
                    feeds.extend(index.as_deref());
                }
            }
        }
        self.past.set(past);
        let step = self.steps.get_mut(&t).expect("compiled above");
        let mut outs = step
            .model
            .run(&self.device, &feeds, &step.outputs)?
            .into_iter();
        let logits = outs.next().expect("the logits");

        // The step's new state.
        let hcd = c.hc_dim();
        let xn = outs.next().expect("the n-gram convolution's input");
        let ple_rows = (c.ple_conv - 1) * c.ple_ngram;
        self.ple_hist = last_rows(&self.ple_hist, &xn, hcd, ple_rows, t);
        let dims = GdnDims {
            key_heads: c.ssm_k_heads,
            value_heads: c.ssm_v_heads,
            head_dim: c.ssm_state,
            eps: c.eps,
        };
        for layer in &mut self.layers {
            match layer {
                LayerState::Recurrent { hist, state } => {
                    let qkv = outs.next().expect("a recurrent layer's qkv");
                    let scan = outs.next().expect("a recurrent layer's scan");
                    *hist = next_history(hist, &qkv, c.conv_dim(), c.conv_kernel, t);
                    *state = state_after(&scan, dims, t, 1, t - 1)?.to_vec();
                }
                LayerState::Attention { k, v, index } => {
                    let row = c.kv_heads * c.head_dim;
                    let nk = outs.next().expect("an attention layer's keys");
                    let nv = outs.next().expect("an attention layer's values");
                    k[past * row..(past + t) * row].copy_from_slice(&nk);
                    v[past * row..(past + t) * row].copy_from_slice(&nv);
                    if let Some(index) = index {
                        let ni = outs.next().expect("an attention layer's indexer keys");
                        let id = c.idx_dim;
                        index[past * id..(past + t) * id].copy_from_slice(&ni);
                    }
                }
            }
        }
        self.tokens.extend_from_slice(tokens);
        Ok(logits)
    }
}
