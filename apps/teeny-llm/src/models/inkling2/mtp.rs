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

//! Inkling-2-Mini's speculative draft model (`mtp.safetensors`), after SGLang's
//! `Inkling2ForConditionalGenerationMTP` (a DSpark drafter).
//!
//! Three dense layers run over a block of eight slots: the anchor token's embedding,
//! then seven copies of `mask_embed`, attending without a causal mask to themselves
//! and to a context cache. That cache's keys and values come from the target, not
//! from the drafter: each committed position's four tap states ([`Engine::last_taps`])
//! are mixed by `fuse_weight`, normed, and projected. A small gated RNN then turns
//! the block's slots into draft tokens one at a time, each conditioned on the last.
//!
//! The drafts are only proposals: [`Engine::step_speculative`] checks them against
//! the target's own greedy choice, so the output is greedy decoding's either way.
//! That frees three approximations that make a draft cheap:
//!
//! - the linears run on the target's int8 kernels;
//! - the context attends to the last [`Drafter::window`] positions only;
//! - logits cover a pruned vocabulary (`INKLING2_MTP_VOCAB`, token ids most frequent
//!   first): the target verifies over the whole vocabulary.
//!
//! The matrix products run on the device; norms, rotary embedding, attention over
//! the block's eight queries and the RNN's gates are small and run on the host.

#![cfg(any(feature = "cuda", feature = "qemu", feature = "riscv", feature = "x86", feature = "xpu"))]

use std::path::Path;

use anyhow::Context;
use safetensors::{Dtype, SafeTensors};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_test::model::{RuntimeModel, runtime};

use super::engine::{Builder, Compiled, Engine, MAX_TOKENS};
use super::kernels::norm::RmsNormOp;
use super::kernels::swiglu::SwigluOp;
use super::model::{add, linear};
use super::naming::RecordNamed;
use teeny_core::graph::{CustomData, SymTensor};
use super::naming::name_scope;
use super::weights::Checkpoint;
use crate::kernels::linear::{
    flip_lanes_i8, quantize_lanes_i8, signed_i8_linears, vnni_lanes_i8, vnni_lanes_layout,
};

const HID: usize = 2304;
const HEADS: usize = 24;
const KVH: usize = 8;
const HD: usize = 128;
const RANK: usize = 256;
const BLOCK: usize = 8;
const LAYERS: usize = 3;
const INTER: usize = 9216;
const EPS: f32 = 1e-6;
const THETA: f64 = 1_000_000.0;
/// Rows of the unembedding that are real tokens; the rest is padding.
const VOCAB_LIMIT: usize = 200_058;

struct Layer<'d> {
    /// `(x, residual)` to `(x + residual, q, k, v)`: the residual add, the input
    /// norm and the three projections.
    attn_in: Compiled<'d>,
    /// `(attention, residual)` to `(residual + o_proj(attention), mlp(...))`: the
    /// output projection, the residual add, the post-attention norm and the MLP.
    attn_out: Compiled<'d>,
    ctx: Compiled<'d>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    k_norm_ctx: Vec<f32>,
    dflare_norm: Vec<f32>,
    /// The context cache: post-norm, post-rotary keys and values, `[len, KVH, HD]`.
    k: Vec<f32>,
    v: Vec<f32>,
}

/// The draft model and its context cache.
pub struct Drafter<'d> {
    layers: Vec<Layer<'d>>,
    rnn: Compiled<'d>,
    unembed: Compiled<'d>,
    /// The pruned vocabulary: row `j` of `unembed` is token `vocab[j]`.
    vocab: Vec<u32>,
    /// `softmax(fuse_weight)`, `[4 consumers, 4 taps]`: the three layers, then the RNN.
    alpha: [[f32; 4]; 4],
    mask_embed: Vec<f32>,
    norm: Vec<f32>,
    rnn_norm: Vec<f32>,
    rnn_bias: Vec<f32>,
    hidden_out_w: Vec<f32>,
    hidden_out_b: Vec<f32>,
    /// `markov_w1`, bf16 bits, `[vocab, RANK]`.
    markov_w1: Vec<u16>,
    /// Each context position's RNN input from the target (`f_rnn`), `[len, HID]`.
    f_rnn: Vec<f32>,
    len: usize,
    /// How many of the latest context positions a draft attends to.
    pub window: usize,
    /// Slots in a draft block (at most the trained 8): the anchor and the masks
    /// after it. Fewer than 8 changes what the non-causal attention sees, but each
    /// linear's kernel reads its weights once per four rows.
    pub block: usize,
    /// Drafting stops at the first token the draft model gives less than this
    /// probability: a check of a token costs most of a step on a mixture of experts,
    /// since each token brings its own experts, so only likely tokens are worth it.
    pub min_p: f32,
}

fn bf16_bits(st: &SafeTensors<'_>, name: &str) -> anyhow::Result<(Vec<u16>, Vec<usize>)> {
    let t = st
        .tensor(name)
        .map_err(|e| anyhow::anyhow!("mtp: no tensor {name}: {e}"))?;
    anyhow::ensure!(
        t.dtype() == Dtype::BF16,
        "mtp: {name} is {:?}, not bf16",
        t.dtype()
    );
    let bits = t
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    Ok((bits, t.shape().to_vec()))
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn floats(st: &SafeTensors<'_>, name: &str, shape: &[usize]) -> anyhow::Result<Vec<f32>> {
    let (bits, got) = bf16_bits(st, name)?;
    anyhow::ensure!(got == shape, "mtp: {name} is {got:?}, expected {shape:?}");
    Ok(bits.into_iter().map(bf16_to_f32).collect())
}

/// A parameter of a drafter graph: an int8 linear's `[n, k]` weight, or a vector
/// loaded as it is (a norm's scale).
enum Param<'a> {
    I8(&'a [f32], usize, usize),
    Raw(&'a [f32]),
}

/// Compiles the graph `b` built, with outputs `outs`, and loads each `(scope, param)`
/// into the slot its scope names.
fn compile<'d>(
    device: &runtime::Device<'d>,
    b: &Builder,
    outs: &[SymTensor],
    params: &[(String, Param<'_>)],
) -> anyhow::Result<Compiled<'d>> {
    let target = runtime::default_target(device)?;
    let mut model = {
        let g = b.graph.borrow();
        RuntimeModel::compile(
            device,
            &g,
            &TritonLowering::new(),
            LoweringMode::Inference,
            &target,
            MAX_TOKENS,
            false,
        )?
    };
    let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
    for (slot, node, idx) in slots {
        let param = params.iter().find_map(|(scope, p)| match p {
            Param::I8(..) if slot == format!("{scope}.weight_i8") => Some(p),
            Param::Raw(_) if slot == format!("{scope}.weight") => Some(p),
            _ => None,
        });
        match param {
            Some(Param::I8(values, n, k)) => {
                let (n, k) = (*n, *k);
                anyhow::ensure!(
                    values.len() == n * k,
                    "mtp: {slot} has {} values, not {n} x {k}",
                    values.len()
                );
                let mut buf = quantize_lanes_i8(values, n, k).map_err(anyhow::Error::msg)?;
                if vnni_lanes_layout() && k % 16 == 0 {
                    vnni_lanes_i8(&mut buf, n, k);
                } else if signed_i8_linears() {
                    flip_lanes_i8(&mut buf, n, k);
                }
                model.load_param_f32(node, idx, &buf)?;
            }
            Some(Param::Raw(values)) => model.load_param_f32(node, idx, values)?,
            None => anyhow::bail!(
                "mtp: unexpected parameter slot {slot} (the drafter needs the int8 linears)"
            ),
        }
    }
    let map = model.graph_to_dag();
    let outs = outs.iter().map(|t| map[t.node_id]).collect();
    Ok(Compiled { model, outs })
}

/// An int8 linear of `x` (`k` features) to `n`, named `scope`.
fn lin(x: &SymTensor, scope: &str, k: usize, n: usize) -> SymTensor {
    let _g = name_scope(scope.to_string());
    linear::<f32>(x, k, n)
}

/// An RMS norm of `x`'s `width`-wide rows, its scale named `scope`.
fn norm(x: &SymTensor, scope: &str, width: usize) -> SymTensor {
    let _g = name_scope(scope.to_string());
    x.record_named(CustomData::new(RmsNormOp::<f32>::new(width)), &[], None)
}

/// Compiles one graph of bias-free linears that all read the same `[rows, k]` input,
/// each `(scope, weight [n, k], n)`, on the int8 kernels the target uses.
fn linears<'d>(
    device: &runtime::Device<'d>,
    k: usize,
    parts: &[(&str, &[f32], usize)],
) -> anyhow::Result<Compiled<'d>> {
    let b = Builder::new_dyn(&[None, Some(k)]);
    let outs: Vec<_> = parts
        .iter()
        .map(|(name, _, n)| {
            let _g = name_scope(format!("mtp_{name}"));
            linear::<f32>(&b.first, k, *n)
        })
        .collect();
    let target = runtime::default_target(device)?;
    let mut model = {
        let g = b.graph.borrow();
        RuntimeModel::compile(
            device,
            &g,
            &TritonLowering::new(),
            LoweringMode::Inference,
            &target,
            MAX_TOKENS,
            false,
        )?
    };
    let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
    for (slot, node, idx) in slots {
        let (_, values, n) = parts
            .iter()
            .find(|(name, _, _)| slot == format!("mtp_{name}.weight_i8"))
            .ok_or_else(|| {
                anyhow::anyhow!("mtp: unexpected parameter slot {slot} (the drafter needs the int8 linears)")
            })?;
        anyhow::ensure!(
            values.len() == n * k,
            "mtp: {slot} has {} values, not {n} x {k}",
            values.len()
        );
        let mut buf = quantize_lanes_i8(values, *n, k).map_err(anyhow::Error::msg)?;
        if vnni_lanes_layout() && k % 16 == 0 {
            vnni_lanes_i8(&mut buf, *n, k);
        } else if signed_i8_linears() {
            flip_lanes_i8(&mut buf, *n, k);
        }
        model.load_param_f32(node, idx, &buf)?;
    }
    let map = model.graph_to_dag();
    let outs = outs.iter().map(|t| map[t.node_id]).collect();
    Ok(Compiled { model, outs })
}

/// RMS norm of each `w.len()`-wide row of `x`, in place.
fn rms(x: &mut [f32], w: &[f32]) {
    for row in x.chunks_mut(w.len()) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / w.len() as f32;
        let s = 1.0 / (ms + EPS).sqrt();
        for (v, g) in row.iter_mut().zip(w) {
            *v *= s * g;
        }
    }
}

/// Neox-style rotary embedding over a whole head, in place, for each `HD`-wide head
/// of `x` at position `pos`.
fn rope(x: &mut [f32], pos: usize) {
    const HALF: usize = HD / 2;
    let (mut cos, mut sin) = ([0f32; HALF], [0f32; HALF]);
    for i in 0..HALF {
        let inv = 1.0 / THETA.powf(i as f64 / HALF as f64);
        let a = pos as f64 * inv;
        cos[i] = a.cos() as f32;
        sin[i] = a.sin() as f32;
    }
    for head in x.chunks_mut(HD) {
        let (x1, x2) = head.split_at_mut(HALF);
        for i in 0..HALF {
            let (a, b) = (x1[i], x2[i]);
            x1[i] = a * cos[i] - b * sin[i];
            x2[i] = b * cos[i] + a * sin[i];
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Attention of the block's queries `q` `[BLOCK, HEADS, HD]` over the context rows
/// `kc`/`vc` `[n, KVH, HD]` then the block's own `kb`/`vb` `[BLOCK, KVH, HD]`, no mask.
fn attend(q: &[f32], kc: &[f32], vc: &[f32], kb: &[f32], vb: &[f32]) -> Vec<f32> {
    let n = kc.len() / (KVH * HD);
    let blk = kb.len() / (KVH * HD);
    let s_len = n + blk;
    let scale = 1.0 / (HD as f32).sqrt();
    let row = |s: usize, g: usize, keys: bool| -> &[f32] {
        let (src, r) = match (s < n, keys) {
            (true, true) => (kc, s),
            (true, false) => (vc, s),
            (false, true) => (kb, s - n),
            (false, false) => (vb, s - n),
        };
        let at = (r * KVH + g) * HD;
        &src[at..at + HD]
    };
    const THREADS: usize = 8;
    let per = HEADS.div_ceil(THREADS);
    let parts: Vec<Vec<(usize, Vec<f32>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..THREADS)
            .map(|t| {
                let row = &row;
                scope.spawn(move || {
                    let mut done = Vec::new();
                    let mut scores = vec![0f32; s_len];
                    for h in t * per..((t + 1) * per).min(HEADS) {
                        let g = h / (HEADS / KVH);
                        let mut o = vec![0f32; blk * HD];
                        for r in 0..blk {
                            let qa = (r * HEADS + h) * HD;
                            let qv = &q[qa..qa + HD];
                            let mut max = f32::NEG_INFINITY;
                            for (s, sc) in scores.iter_mut().enumerate() {
                                let k = row(s, g, true);
                                *sc = qv.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                                max = max.max(*sc);
                            }
                            let mut sum = 0f32;
                            for sc in scores.iter_mut() {
                                *sc = (*sc - max).exp();
                                sum += *sc;
                            }
                            let orow = &mut o[r * HD..(r + 1) * HD];
                            for (s, sc) in scores.iter().enumerate() {
                                let w = sc / sum;
                                for (ov, vv) in orow.iter_mut().zip(row(s, g, false)) {
                                    *ov += w * vv;
                                }
                            }
                        }
                        done.push((h, o));
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("attention thread"))
            .collect()
    });
    let mut out = vec![0f32; blk * HEADS * HD];
    for (h, o) in parts.into_iter().flatten() {
        for r in 0..blk {
            let to = (r * HEADS + h) * HD;
            out[to..to + HD].copy_from_slice(&o[r * HD..(r + 1) * HD]);
        }
    }
    out
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

impl<'d> Drafter<'d> {
    /// Loads `mtp` (the draft model's safetensors) and the target's unembedding from
    /// the checkpoint in `model_dir`, pruned to the first `vocab_size` ids of the
    /// `vocab` file (one token id a line, most frequent first) or, without one, to
    /// every real token.
    pub fn load(
        device: &runtime::Device<'d>,
        model_dir: &Path,
        mtp: &Path,
        vocab: Option<&Path>,
        vocab_size: usize,
    ) -> anyhow::Result<Self> {
        let bytes = std::fs::read(mtp).with_context(|| format!("reading {}", mtp.display()))?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| anyhow::anyhow!("parsing {}: {e}", mtp.display()))?;

        let fuse = floats(&st, "fuse_weight", &[4, 4])?;
        let mut alpha = [[0f32; 4]; 4];
        for (r, out) in alpha.iter_mut().enumerate() {
            let w = &fuse[r * 4..r * 4 + 4];
            let m = w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = w.iter().map(|x| (x - m).exp()).collect();
            let s: f32 = e.iter().sum();
            for (a, x) in out.iter_mut().zip(&e) {
                *a = x / s;
            }
        }

        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let w = |n: &str, shape: &[usize]| floats(&st, &format!("layers.{i}.{n}"), shape);
            let q = w("self_attn.q_proj.weight", &[HEADS * HD, HID])?;
            let k = w("self_attn.k_proj.weight", &[KVH * HD, HID])?;
            let v = w("self_attn.v_proj.weight", &[KVH * HD, HID])?;
            let input_norm = w("input_layernorm.weight", &[HID])?;
            let attn_in = {
                let b = Builder::new_dyn(&[None, Some(HID)]);
                let residual = b.input_dyn(&[None, Some(HID)]);
                let r = add(&b.first, &residual);
                let h = norm(&r, "mtp_in", HID);
                let outs = [
                    r.clone(),
                    lin(&h, "mtp_q", HID, HEADS * HD),
                    lin(&h, "mtp_k", HID, KVH * HD),
                    lin(&h, "mtp_v", HID, KVH * HD),
                ];
                compile(
                    device,
                    &b,
                    &outs,
                    &[
                        ("mtp_in".into(), Param::Raw(&input_norm)),
                        ("mtp_q".into(), Param::I8(&q, HEADS * HD, HID)),
                        ("mtp_k".into(), Param::I8(&k, KVH * HD, HID)),
                        ("mtp_v".into(), Param::I8(&v, KVH * HD, HID)),
                    ],
                )?
            };
            let o = w("self_attn.o_proj.weight", &[HID, HEADS * HD])?;
            let post_norm = w("post_attention_layernorm.weight", &[HID])?;
            let g = w("mlp.gate_proj.weight", &[INTER, HID])?;
            let u = w("mlp.up_proj.weight", &[INTER, HID])?;
            // SwigluOp reads gate and up interleaved down a row.
            let mut gu = Vec::with_capacity(2 * INTER * HID);
            for j in 0..INTER {
                gu.extend_from_slice(&g[j * HID..(j + 1) * HID]);
                gu.extend_from_slice(&u[j * HID..(j + 1) * HID]);
            }
            drop((g, u));
            let d = w("mlp.down_proj.weight", &[HID, INTER])?;
            let attn_out = {
                let b = Builder::new_dyn(&[None, Some(HEADS * HD)]);
                let residual = b.input_dyn(&[None, Some(HID)]);
                let proj = lin(&b.first, "mtp_o", HEADS * HD, HID);
                let r = add(&residual, &proj);
                let h = norm(&r, "mtp_post", HID);
                let gu_out = lin(&h, "mtp_gu", HID, 2 * INTER);
                // Caps far above any activation: the plain SiLU-gated product.
                let a = gu_out.record_named(
                    CustomData::new(SwigluOp::<f32>::new(INTER, 1e4, 1e4)),
                    &[],
                    None,
                );
                let down = lin(&a, "mtp_down", INTER, HID);
                compile(
                    device,
                    &b,
                    &[r, down],
                    &[
                        ("mtp_o".into(), Param::I8(&o, HID, HEADS * HD)),
                        ("mtp_post".into(), Param::Raw(&post_norm)),
                        ("mtp_gu".into(), Param::I8(&gu, 2 * INTER, HID)),
                        ("mtp_down".into(), Param::I8(&d, HID, INTER)),
                    ],
                )?
            };
            let kc = w("self_attn.k_proj_ctx.weight", &[KVH * HD, HID])?;
            let vc = w("self_attn.v_proj_ctx.weight", &[KVH * HD, HID])?;
            let ctx = linears(device, HID, &[("kc", &kc, KVH * HD), ("vc", &vc, KVH * HD)])?;
            layers.push(Layer {
                attn_in,
                attn_out,
                ctx,
                q_norm: w("self_attn.q_norm.weight", &[HD])?,
                k_norm: w("self_attn.k_norm.weight", &[HD])?,
                k_norm_ctx: w("self_attn.k_norm_ctx.weight", &[HD])?,
                dflare_norm: w("dflare_norm.weight", &[HID])?,
                k: Vec::new(),
                v: Vec::new(),
            });
        }

        let rnn_w = floats(
            &st,
            "markov_head.rnn_proj.weight",
            &[3 * RANK, 2 * RANK + 2 * HID],
        )?;
        let rnn = linears(device, 2 * RANK + 2 * HID, &[("rnn", &rnn_w, 3 * RANK)])?;
        let (markov_w1, w1_shape) = bf16_bits(&st, "markov_head.markov_w1.weight")?;
        anyhow::ensure!(w1_shape.len() == 2 && w1_shape[1] == RANK, "mtp: markov_w1 is {w1_shape:?}");

        // The pruned unembedding.
        let mut ids: Vec<u32> = match vocab {
            Some(path) => std::fs::read_to_string(path)
                .with_context(|| format!("reading {}", path.display()))?
                .lines()
                .filter_map(|l| l.trim().parse::<u32>().ok())
                .filter(|&id| (id as usize) < VOCAB_LIMIT)
                .take(vocab_size)
                .collect(),
            None => (0..VOCAB_LIMIT as u32).collect(),
        };
        // The int8 kernel takes outputs in blocks of 32.
        ids.truncate(ids.len() / 32 * 32);
        anyhow::ensure!(!ids.is_empty(), "mtp: the draft vocabulary is empty");
        let mut ck = Checkpoint::open(model_dir)?;
        let (u, shape, _) = ck.tensor("model.llm.unembed.weight")?;
        anyhow::ensure!(shape.len() == 2 && shape[1] == HID, "unembed is {shape:?}");
        let mut rows = Vec::with_capacity(ids.len() * HID);
        for &id in &ids {
            let at = id as usize * HID;
            rows.extend_from_slice(&u[at..at + HID]);
        }
        drop(u);
        let unembed = linears(device, HID, &[("unembed", &rows, ids.len())])?;

        Ok(Self {
            layers,
            rnn,
            unembed,
            vocab: ids,
            alpha,
            mask_embed: floats(&st, "mask_embed", &[HID])?,
            norm: floats(&st, "norm.weight", &[HID])?,
            rnn_norm: floats(&st, "markov_head.dflare_norm.weight", &[HID])?,
            rnn_bias: floats(&st, "markov_head.rnn_proj.bias", &[3 * RANK])?,
            hidden_out_w: floats(&st, "markov_head.hidden_out.weight", &[HID, RANK])?,
            hidden_out_b: floats(&st, "markov_head.hidden_out.bias", &[HID])?,
            markov_w1,
            f_rnn: Vec::new(),
            len: 0,
            window: 1024,
            block: 4,
            min_p: 0.85,
        })
    }

    /// Context positions held.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the context is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Drops the context after `len` positions (nothing if it holds no more).
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        for l in &mut self.layers {
            l.k.truncate(len * KVH * HD);
            l.v.truncate(len * KVH * HD);
        }
        self.f_rnn.truncate(len * HID);
        self.len = len;
    }

    /// Writes the context's first `n` positions (at most [`Self::len`]).
    pub fn save(&self, n: usize, w: &mut impl std::io::Write) -> anyhow::Result<()> {
        use super::engine::write_words;
        anyhow::ensure!(n <= self.len, "mtp: {n} positions wanted, {} held", self.len);
        for l in &self.layers {
            write_words(w, &l.k[..n * KVH * HD])?;
            write_words(w, &l.v[..n * KVH * HD])?;
        }
        write_words(w, &self.f_rnn[..n * HID])
    }

    /// Replaces the context with `n` positions [`Self::save`] wrote.
    pub fn load_context(&mut self, n: usize, r: &mut impl std::io::Read) -> anyhow::Result<()> {
        use super::engine::read_words;
        for l in &mut self.layers {
            l.k = read_words(r, n * KVH * HD)?;
            l.v = read_words(r, n * KVH * HD)?;
        }
        self.f_rnn = read_words(r, n * HID)?;
        self.len = n;
        Ok(())
    }

    /// `taps` `[4, HID]` mixed by consumer `which`'s weights, then normed by `w`.
    fn mix(&self, taps: &[f32], which: usize, w: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; HID];
        for (t, a) in self.alpha[which].iter().enumerate() {
            for (o, x) in out.iter_mut().zip(&taps[t * HID..(t + 1) * HID]) {
                *o += a * x;
            }
        }
        rms(&mut out, w);
        out
    }

    /// Appends the first `rows` positions of `taps` (`[T, 4, HID]`, as
    /// [`Engine::last_taps`] holds them) to the context.
    pub fn append(
        &mut self,
        device: &runtime::Device<'d>,
        taps: &[f32],
        rows: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            taps.len() >= rows * 4 * HID,
            "mtp: {rows} rows of taps wanted, {} values given",
            taps.len()
        );
        for start in (0..rows).step_by(MAX_TOKENS) {
            let t = (rows - start).min(MAX_TOKENS);
            let row = |r: usize| &taps[(start + r) * 4 * HID..(start + r + 1) * 4 * HID];
            for i in 0..LAYERS {
                let mut input = Vec::with_capacity(t * HID);
                for r in 0..t {
                    input.extend(self.mix(row(r), i, &self.layers[i].dflare_norm));
                }
                let first = self.len + start;
                let layer = &mut self.layers[i];
                layer.ctx.set_rows(t)?;
                let mut outs = layer.ctx.run(device, &[&input])?;
                let (mut k, v) = (outs.remove(0), outs.remove(0));
                rms(&mut k, &layer.k_norm_ctx);
                for r in 0..t {
                    rope(&mut k[r * KVH * HD..(r + 1) * KVH * HD], first + r);
                }
                layer.k.extend_from_slice(&k);
                layer.v.extend_from_slice(&v);
            }
            for r in 0..t {
                let f = self.mix(row(r), 3, &self.rnn_norm);
                self.f_rnn.extend(f);
            }
        }
        self.len += rows;
        Ok(())
    }

    /// Up to `k` (at most 7) greedy drafts to follow `anchor`, the token about to go
    /// in at position [`Self::len`]. The context must hold exactly the target's
    /// positions before it.
    pub fn draft(
        &mut self,
        device: &runtime::Device<'d>,
        engine: &mut Engine<'d>,
        anchor: u32,
        k: usize,
    ) -> anyhow::Result<Vec<u32>> {
        let k = k.min(BLOCK - 1);
        let blk = self.block.clamp(k + 1, BLOCK);
        if k == 0 {
            return Ok(Vec::new());
        }
        anyhow::ensure!(
            self.len == engine.len(),
            "mtp: the context holds {} positions, the target {}",
            self.len,
            engine.len()
        );
        let pos = self.len;
        let from = pos.saturating_sub(self.window);
        let timing = std::env::var_os("INKLING2_MTP_TIMING").is_some();
        let t0 = std::time::Instant::now();
        let mut t_gpu = 0f64;
        let mut t_attn = 0f64;
        let mut x = Vec::with_capacity(blk * HID);
        x.extend(engine.embed_row(device, anchor)?);
        for _ in 1..blk {
            x.extend_from_slice(&self.mask_embed);
        }
        let mut residual = vec![0f32; blk * HID];
        for layer in &mut self.layers {
            layer.attn_in.set_rows(blk)?;
            let t = std::time::Instant::now();
            let mut outs = layer.attn_in.run(device, &[&x, &residual])?;
            t_gpu += t.elapsed().as_secs_f64();
            residual = outs.remove(0);
            let (mut q, mut kb, vb) = (outs.remove(0), outs.remove(0), outs.remove(0));
            rms(&mut q, &layer.q_norm);
            rms(&mut kb, &layer.k_norm);
            for r in 0..blk {
                rope(&mut q[r * HEADS * HD..(r + 1) * HEADS * HD], pos + r);
                rope(&mut kb[r * KVH * HD..(r + 1) * KVH * HD], pos + r);
            }
            let (c0, c1) = (from * KVH * HD, pos * KVH * HD);
            let t = std::time::Instant::now();
            let attn = attend(&q, &layer.k[c0..c1], &layer.v[c0..c1], &kb, &vb);
            t_attn += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            layer.attn_out.set_rows(blk)?;
            let mut outs = layer.attn_out.run(device, &[&attn, &residual])?;
            residual = outs.remove(0);
            x = outs.remove(0);
            t_gpu += t.elapsed().as_secs_f64();
        }
        let t_layers = t0.elapsed().as_secs_f64();
        let mut hidden: Vec<f32> = x.iter().zip(&residual).map(|(a, b)| a + b).collect();
        rms(&mut hidden, &self.norm);

        let f_rnn: Vec<f32> = if pos > 0 {
            self.f_rnn[(pos - 1) * HID..pos * HID].to_vec()
        } else {
            vec![0f32; HID]
        };
        let mut state = [0f32; RANK];
        let mut prev = anchor;
        let mut out = Vec::with_capacity(k);
        self.rnn.set_rows(1)?;
        self.unembed.set_rows(1)?;
        for kk in 0..k {
            let hk = &hidden[(kk + 1) * HID..(kk + 2) * HID];
            let mut inp = Vec::with_capacity(2 * RANK + 2 * HID);
            inp.extend_from_slice(&state);
            let w1 = prev as usize * RANK;
            inp.extend(self.markov_w1[w1..w1 + RANK].iter().map(|b| bf16_to_f32(*b)));
            inp.extend_from_slice(hk);
            inp.extend_from_slice(&f_rnn);
            let mut proj = self.rnn.run(device, &[&inp])?.remove(0);
            for (p, b) in proj.iter_mut().zip(&self.rnn_bias) {
                *p += b;
            }
            let mut latent = [0f32; RANK];
            for j in 0..RANK {
                let gate = sigmoid(proj[j]);
                let cand = proj[RANK + j].tanh();
                state[j] = gate * state[j] + (1.0 - gate) * cand;
                latent[j] = proj[2 * RANK + j].tanh();
            }
            // unembed(h_k) + unembed(hidden_out(latent)) = unembed(h_k + hidden_out(latent)).
            let mut z = hk.to_vec();
            for (r, zv) in z.iter_mut().enumerate() {
                let w = &self.hidden_out_w[r * RANK..(r + 1) * RANK];
                *zv += self.hidden_out_b[r] + w.iter().zip(&latent).map(|(a, b)| a * b).sum::<f32>();
            }
            let logits = self.unembed.run(device, &[&z])?.remove(0);
            let best = argmax(&logits);
            if self.min_p > 0.0 {
                let m = logits[best];
                let sum: f32 = logits.iter().map(|l| (l - m).exp()).sum();
                if 1.0 / sum < self.min_p {
                    break;
                }
            }
            prev = self.vocab[best];
            out.push(prev);
        }
        if timing {
            eprintln!(
                "mtp draft: layers {:.2} ms (gpu runs {:.2}, attention {:.2}), rnn {:.2} ms",
                1e3 * t_layers,
                1e3 * t_gpu,
                1e3 * t_attn,
                1e3 * (t0.elapsed().as_secs_f64() - t_layers)
            );
        }
        Ok(out)
    }
}
