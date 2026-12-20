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

//! Vosk's text encoder and duration predictor (`matcha.encoder`), and the expansion of its output
//! to frames.
//!
//! ```text
//! e   = cat(emb[id0] * sqrt(96), punc_emb[id1..4] * 4)          [T, 160]    on the host
//! mu  = e + bert_proj(bert word vectors)                          [T, 160]    the decoder's prior, per phoneme
//! x   = mu, then 6 DiT blocks conditioned on the speaker (dur_spk_emb[sid] -> adaLN):
//!     x += gate_msa * conv_o(attention(rope(qkv(LN(x) * (1 + scale_msa) + shift_msa))))   4 heads of 40
//!     x += gate_mlp * conv_2(silu(conv_1(LN(x) * (1 + scale_mlp) + shift_mlp)))           160 -> 1024 -> 160, width 3
//! d   = max(1, round(sum_c sigmoid(proj(x)) / speech_rate))     frames per phoneme   proj: 160 -> 50, on the host
//! ```
//!
//! On the device: `mu` (one width-1 convolution over `[bert | e]`, the embedding half an identity)
//! and the blocks. The speaker's modulation is folded into parameters: `LN(x) * (1 + scale) + shift`
//! is a layer norm with that gamma and beta, and each gate scales its convolution's output channels.
//! [`VoskEncoder::set_speaker`] reloads those (a few hundred kilobytes), so nothing recompiles.
//! RoPE turns the first 20 channels of each 40-channel q and k head (base 10000).

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use teeny_core::graph::{CustomData, DtypeRepr, Graph, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use {teeny_runtime as runtime, teeny_runtime::model::RuntimeModel};

use crate::speech::piper::kernels::{Conv1d, Conv1dOp, Pre, RelAttentionOp, RopeOp, RowNormOp};
use crate::speech::piper::weights::pack_conv;

/// `nn.LayerNorm`'s default epsilon, as the DiT blocks use it.
const EPS: f32 = 1e-5;
const HEAD_DIM: usize = 40;
const ROTARY: usize = 20;
const ROPE_BASE: f64 = 10000.0;
const BERT: usize = 768;

/// `<model>.safetensors`, the speech graph's weights from `vosk-convert.py`.
pub struct Checkpoint {
    mmap: Mmap,
}

impl Checkpoint {
    pub fn open(dir: &Path, name: &str) -> Result<Self> {
        let path = dir.join(format!("{name}.safetensors"));
        let file = File::open(&path).with_context(|| {
            format!(
                "opening {} (convert the model with scripts/vosk-convert.py)",
                path.display()
            )
        })?;
        // SAFETY: read-only, and the file is not modified while it is open.
        let mmap =
            unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
        SafeTensors::deserialize(&mmap).with_context(|| format!("reading {}", path.display()))?;
        Ok(Self { mmap })
    }

    fn tensors(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.mmap).expect("checked in open")
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors().tensor(name).is_ok()
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self
            .tensors()
            .tensor(name)
            .with_context(|| format!("Vosk: no tensor {name}"))?
            .shape()
            .to_vec())
    }

    /// `name` as float32, as stored.
    pub fn tensor(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensors();
        let view = t
            .tensor(name)
            .with_context(|| format!("Vosk: no tensor {name}"))?;
        if view.dtype() != Dtype::F32 {
            bail!("Vosk: {name} is {:?}, expected F32", view.dtype());
        }
        Ok(view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    /// A PyTorch conv weight `[C_out, C_in, K]` as the convolution kernel's `[K, C_in, C_out]`,
    /// each output channel times `scale[co]` (or 1).
    pub fn conv(&self, name: &str, scale: Option<&[f32]>) -> Result<Vec<f32>> {
        let s = self.shape(name)?;
        ensure!(s.len() == 3, "Vosk: {name} is {s:?}, not a 1-D conv weight");
        let w = self.tensor(name)?;
        let (co_n, ci_n, k_n) = (s[0], s[1], s[2]);
        Ok(pack_conv(k_n, ci_n, co_n, |k, ci, co| {
            w[(co * ci_n + ci) * k_n + k] * scale.map_or(1.0, |s| s[co])
        }))
    }
}

/// The encoder's sizes, read from the checkpoint.
#[derive(Clone, Debug)]
pub struct EncoderConfig {
    pub hidden: usize,
    pub phoneme_dim: usize,
    pub punc_dim: usize,
    pub blocks: usize,
    pub heads: usize,
    pub mlp: usize,
    pub proj: usize,
    pub speakers: usize,
}

impl EncoderConfig {
    pub fn from_checkpoint(ck: &Checkpoint) -> Result<Self> {
        let emb = ck.shape("matcha.encoder.emb.weight")?;
        let punc = ck.shape("matcha.encoder.punc_emb.weight")?;
        let bert = ck.shape("matcha.encoder.bert_proj.weight")?; // [hidden, 768, 1]
        let mlp = ck.shape("matcha.encoder.dp_encoder.encoder.0.mlp.conv_1.weight")?;
        let proj = ck.shape("matcha.encoder.dp_encoder.proj.weight")?;
        let spk = ck.shape("matcha.dur_spk_emb.weight")?;
        let mut blocks = 0;
        while ck.has(&format!(
            "matcha.encoder.dp_encoder.encoder.{blocks}.attn.conv_q.weight"
        )) {
            blocks += 1;
        }
        let hidden = bert[0];
        ensure!(
            bert[1] == BERT && emb[1] + 4 * punc[1] == hidden && hidden % HEAD_DIM == 0,
            "unexpected Vosk encoder"
        );
        Ok(Self {
            hidden,
            phoneme_dim: emb[1],
            punc_dim: punc[1],
            blocks,
            heads: hidden / HEAD_DIM,
            mlp: mlp[0],
            proj: proj[0],
            speakers: spk[0],
        })
    }
}

fn record(x: &SymTensor, op: CustomData, others: &[&SymTensor], name: &str) -> SymTensor {
    x.record_custom(op, others, None).named(name.to_string())
}

fn conv(x: &SymTensor, c: Conv1d, others: &[&SymTensor], name: &str) -> SymTensor {
    record(x, CustomData::new(Conv1dOp::<f32>::new(c)), others, name)
}

/// The encoder graph's outputs.
pub struct EncoderNodes {
    /// `[T, hidden]`, the prior per phoneme (`mu`).
    pub mu: SymTensor,
    /// `[T, proj]`, the duration head's logits.
    pub logits: SymTensor,
}

const P: &str = "matcha.encoder.dp_encoder.encoder";

/// Records the encoder on `[T, 768 + hidden]` (`[bert | embeddings]`), with the speaker-free
/// weights it built. The speaker's are [`speaker_params`].
pub fn build_encoder(
    cfg: &EncoderConfig,
    ck: &Checkpoint,
    input: &SymTensor,
    max_len: usize,
) -> Result<(EncoderNodes, HashMap<String, Vec<f32>>)> {
    let h = cfg.hidden;
    let mut prepared = HashMap::new();
    // mu = [bert | e] @ [bert_proj^T ; I] + bias
    let bp = ck.tensor("matcha.encoder.bert_proj.weight")?; // [h, 768, 1]
    prepared.insert(
        "matcha.encoder.mu.weight".to_string(),
        pack_conv(1, BERT + h, h, |_, ci, co| {
            if ci < BERT {
                bp[co * BERT + ci]
            } else if ci - BERT == co {
                1.0
            } else {
                0.0
            }
        }),
    );
    prepared.insert(
        "matcha.encoder.mu.bias".to_string(),
        ck.tensor("matcha.encoder.bert_proj.bias")?,
    );
    let mu = conv(
        input,
        Conv1d::new(BERT + h, h, 1, 1),
        &[],
        "matcha.encoder.mu",
    );

    let (cos, sin) = rope_tables(max_len, ROTARY);

    let mut x = mu.clone();
    for b in 0..cfg.blocks {
        let p = format!("{P}.{b}");
        let n1 = record(
            &x,
            CustomData::new(RowNormOp::<f32>::new(h, EPS)),
            &[],
            &format!("{p}.norm1"),
        );
        let mut ws = Vec::new();
        let mut bias = Vec::new();
        for part in ["conv_q", "conv_k", "conv_v"] {
            ws.push(ck.tensor(&format!("{p}.attn.{part}.weight"))?); // [h, h, 1]
            bias.extend(ck.tensor(&format!("{p}.attn.{part}.bias"))?);
        }
        prepared.insert(
            format!("{p}.attn.qkv.weight"),
            pack_conv(1, h, 3 * h, |_, ci, co| ws[co / h][(co % h) * h + ci]),
        );
        prepared.insert(format!("{p}.attn.qkv.bias"), bias);
        prepared.insert(format!("{p}.attn.rope.cos"), cos.clone());
        prepared.insert(format!("{p}.attn.rope.sin"), sin.clone());
        prepared.insert(format!("{p}.attn.emb_rel_k"), vec![0.0; HEAD_DIM]);
        prepared.insert(format!("{p}.attn.emb_rel_v"), vec![0.0; HEAD_DIM]);
        let qkv = conv(
            &n1,
            Conv1d::new(h, 3 * h, 1, 1),
            &[],
            &format!("{p}.attn.qkv"),
        );
        let qkv = record(
            &qkv,
            CustomData::new(RopeOp::<f32>::new(cfg.heads, HEAD_DIM, ROTARY, max_len)),
            &[],
            &format!("{p}.attn.rope"),
        );
        let att = record(
            &qkv,
            CustomData::new(RelAttentionOp::<f32>::new(cfg.heads, HEAD_DIM, 0)),
            &[],
            &format!("{p}.attn"),
        );
        x = conv(
            &att,
            Conv1d::new(h, h, 1, 1).add(),
            &[&x],
            &format!("{p}.attn.conv_o"),
        );
        let n2 = record(
            &x,
            CustomData::new(RowNormOp::<f32>::new(h, EPS)),
            &[],
            &format!("{p}.norm2"),
        );
        prepared.insert(
            format!("{p}.mlp.conv_1.weight"),
            ck.conv(&format!("{p}.mlp.conv_1.weight"), None)?,
        );
        let mid = conv(
            &n2,
            Conv1d::new(h, cfg.mlp, 3, 1),
            &[],
            &format!("{p}.mlp.conv_1"),
        );
        x = conv(
            &mid,
            Conv1d::new(cfg.mlp, h, 3, 1).pre(Pre::Silu).add(),
            &[&x],
            &format!("{p}.mlp.conv_2"),
        );
    }
    prepared.insert(
        "matcha.encoder.dp_encoder.proj.weight".into(),
        ck.conv("matcha.encoder.dp_encoder.proj.weight", None)?,
    );
    let logits = conv(
        &x,
        Conv1d::new(h, cfg.proj, 1, 1),
        &[],
        "matcha.encoder.dp_encoder.proj",
    );
    Ok((EncoderNodes { mu, logits }, prepared))
}

/// The parameters that depend on the speaker: each block's two layer norms' gamma and beta,
/// and its two output convolutions scaled by the gates.
pub fn speaker_params(
    cfg: &EncoderConfig,
    ck: &Checkpoint,
    sid: usize,
) -> Result<HashMap<String, Vec<f32>>> {
    ensure!(
        sid < cfg.speakers,
        "speaker {sid}: the model has {}",
        cfg.speakers
    );
    let h = cfg.hidden;
    let spk = ck.tensor("matcha.dur_spk_emb.weight")?;
    let c = &spk[sid * 128..(sid + 1) * 128];
    let mut out = HashMap::new();
    for b in 0..cfg.blocks {
        let p = format!("{P}.{b}");
        let m = ada_ln(ck, &format!("{p}.adaLN_modulation"), c)?;
        modulated_params(ck, &p, &m, h, &mut out)?;
    }
    Ok(out)
}

/// `y = W x + b` with `W` `[out, in]` (PyTorch's layout), accumulated in f64.
pub(crate) fn linear(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
    let n_in = x.len();
    b.iter()
        .enumerate()
        .map(|(o, &bo)| {
            (bo as f64
                + (0..n_in)
                    .map(|i| w[o * n_in + i] as f64 * x[i] as f64)
                    .sum::<f64>()) as f32
        })
        .collect()
}

pub(crate) fn silu(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&v| v / (1.0 + (-v).exp())).collect()
}

/// A DiT block's adaLN modulation for condition `c`: `Linear(SiLU(Linear(c)))`, six chunks of the
/// block's width: shift, scale, gate for the attention, then for the MLP.
pub(crate) fn ada_ln(ck: &Checkpoint, prefix: &str, c: &[f32]) -> Result<Vec<f32>> {
    let hid = linear(
        &ck.tensor(&format!("{prefix}.0.weight"))?,
        &ck.tensor(&format!("{prefix}.0.bias"))?,
        c,
    );
    Ok(linear(
        &ck.tensor(&format!("{prefix}.2.weight"))?,
        &ck.tensor(&format!("{prefix}.2.bias"))?,
        &silu(&hid),
    ))
}

/// The parameters a DiT block's modulation sets, under `p`: its layer norms' gamma and beta
/// (`norm1`, `norm2`) and its output convolutions (`conv_o`, `conv_2`) scaled by the gates.
pub(crate) fn modulated_params(
    ck: &Checkpoint,
    p: &str,
    m: &[f32],
    h: usize,
    out: &mut HashMap<String, Vec<f32>>,
) -> Result<()> {
    let chunk = |k: usize| &m[k * h..(k + 1) * h];
    let (shift_msa, scale_msa, gate_msa) = (chunk(0), chunk(1), chunk(2));
    let (shift_mlp, scale_mlp, gate_mlp) = (chunk(3), chunk(4), chunk(5));
    out.insert(
        format!("{p}.norm1.gamma"),
        scale_msa.iter().map(|s| 1.0 + s).collect(),
    );
    out.insert(format!("{p}.norm1.beta"), shift_msa.to_vec());
    out.insert(
        format!("{p}.norm2.gamma"),
        scale_mlp.iter().map(|s| 1.0 + s).collect(),
    );
    out.insert(format!("{p}.norm2.beta"), shift_mlp.to_vec());
    for (conv_name, gate) in [("attn.conv_o", gate_msa), ("mlp.conv_2", gate_mlp)] {
        let w = format!("{p}.{conv_name}");
        out.insert(
            format!("{w}.weight"),
            ck.conv(&format!("{w}.weight"), Some(gate))?,
        );
        let bias = ck.tensor(&format!("{w}.bias"))?;
        out.insert(
            format!("{w}.bias"),
            bias.iter().zip(gate).map(|(b, g)| b * g).collect(),
        );
    }
    Ok(())
}

/// RoPE tables `[max_len, rotary]`: angle = t * base^(-2i / rotary), float32 as ONNX computes it.
pub(crate) fn rope_tables(max_len: usize, rotary: usize) -> (Vec<f32>, Vec<f32>) {
    let mut cos = Vec::with_capacity(max_len * rotary);
    let mut sin = Vec::with_capacity(max_len * rotary);
    for t in 0..max_len {
        for c in 0..rotary {
            let i = c % (rotary / 2);
            let inv = (1.0 / ROPE_BASE.powf(2.0 * i as f64 / rotary as f64)) as f32;
            let angle = t as f32 * inv;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    (cos, sin)
}

/// The encoder's result for one sentence.
pub struct Encoded {
    /// `[T, hidden]`, the prior per phoneme.
    pub mu: Vec<f32>,
    /// Frames per phoneme before rounding.
    pub raw: Vec<f32>,
    /// Frames per phoneme: `max(1, round(raw))`, ties to even as ONNX rounds.
    pub durations: Vec<usize>,
}

/// The encoder compiled on a device for up to `max_len` phonemes.
pub struct VoskEncoder<'d> {
    pub cfg: EncoderConfig,
    ck: Checkpoint,
    model: RuntimeModel<'d>,
    slots: HashMap<String, (usize, usize)>,
    outputs: [usize; 2],
    emb: Vec<f32>,
    punc: Vec<f32>,
    pub max_len: usize,
    speaker: Option<usize>,
}

impl<'d> VoskEncoder<'d> {
    pub fn open(
        device: &runtime::Device<'d>,
        dir: &Path,
        name: &str,
        max_len: usize,
    ) -> Result<Self> {
        let ck = Checkpoint::open(dir, name)?;
        let cfg = EncoderConfig::from_checkpoint(&ck)?;
        let (input, graph): (SymTensor, Rc<RefCell<Graph>>) =
            SymTensor::input(DtypeRepr::F32, vec![None, Some(BERT + cfg.hidden)]);
        let (nodes, prepared) = build_encoder(&cfg, &ck, &input, max_len)?;
        let graph: &Graph = &graph.borrow();
        let lowering = TritonLowering::new();
        let (_, graph_to_dag) = lowering
            .lower_with_mapping(graph, LoweringMode::Inference)
            .context("lowering the Vosk encoder")?;
        let target = runtime::default_target(device)?;
        let mut model = RuntimeModel::compile(
            device,
            graph,
            &lowering,
            LoweringMode::Inference,
            &target,
            max_len,
            false,
        )
        .context("compiling the Vosk encoder")?;
        model.set_trace(std::env::var_os("PIPER_TRACE").is_some_and(|v| v != "0"));
        // Speaker 0's parameters to start: every slot gets loaded once.
        let speaker0 = speaker_params(&cfg, &ck, 0)?;
        let mut slots = HashMap::new();
        for (name, node, idx) in model.param_info_named().collect::<Vec<_>>() {
            let data = match prepared.get(&name).or_else(|| speaker0.get(&name)) {
                Some(d) => d.clone(),
                None => ck
                    .tensor(&name)
                    .with_context(|| format!("the encoder's parameter {name}"))?,
            };
            model
                .load_param_f32(node, idx, &data)
                .with_context(|| format!("loading {name}"))?;
            slots.insert(name, (node, idx));
        }
        let outputs = [
            graph_to_dag[nodes.mu.node_id],
            graph_to_dag[nodes.logits.node_id],
        ];
        let emb = ck.tensor("matcha.encoder.emb.weight")?;
        let punc = ck.tensor("matcha.encoder.punc_emb.weight")?;
        Ok(Self {
            cfg,
            ck,
            model,
            slots,
            outputs,
            emb,
            punc,
            max_len,
            speaker: Some(0),
        })
    }

    /// Loads speaker `sid`'s modulation (a no-op if it is already loaded).
    pub fn set_speaker(&mut self, sid: usize) -> Result<()> {
        if self.speaker == Some(sid) {
            return Ok(());
        }
        self.speaker = None;
        for (name, data) in speaker_params(&self.cfg, &self.ck, sid)? {
            let &(node, idx) = self
                .slots
                .get(&name)
                .with_context(|| format!("no parameter slot {name}"))?;
            self.model
                .load_param_f32(node, idx, &data)
                .with_context(|| format!("loading {name}"))?;
        }
        self.speaker = Some(sid);
        Ok(())
    }

    /// The embeddings per phoneme, `[T, hidden]`, from the five id streams.
    pub fn embed(&self, ids: &[[i64; 5]]) -> Result<Vec<f32>> {
        let (pd, cd) = (self.cfg.phoneme_dim, self.cfg.punc_dim);
        let rows = self.emb.len() / pd;
        let mut out = Vec::with_capacity(ids.len() * self.cfg.hidden);
        for row in ids {
            for (s, &id) in row.iter().enumerate() {
                ensure!(
                    id >= 0 && (id as usize) < rows,
                    "id {id} in stream {s}: the tables have {rows}"
                );
                let id = id as usize;
                if s == 0 {
                    out.extend(
                        self.emb[id * pd..(id + 1) * pd]
                            .iter()
                            .map(|v| v * (pd as f32).sqrt()),
                    );
                } else {
                    out.extend(
                        self.punc[id * cd..(id + 1) * cd]
                            .iter()
                            .map(|v| v * (cd as f32).sqrt()),
                    );
                }
            }
        }
        Ok(out)
    }

    /// Runs the encoder: `ids` (five streams per phoneme), `words` (`[T, 768]`, each phoneme's
    /// word vector), speaker `sid`, and the speech rate (above 1 is faster).
    pub fn run(
        &mut self,
        device: &runtime::Device<'d>,
        ids: &[[i64; 5]],
        words: &[f32],
        sid: usize,
        speech_rate: f32,
    ) -> Result<Encoded> {
        let t = ids.len();
        ensure!(
            t > 0 && t <= self.max_len,
            "{t} phonemes; the encoder was compiled for 1 to {}",
            self.max_len
        );
        ensure!(
            words.len() == t * BERT,
            "word vectors: {} values for {t} phonemes",
            words.len()
        );
        ensure!(speech_rate > 0.0, "speech rate {speech_rate}");
        self.set_speaker(sid)?;
        let h = self.cfg.hidden;
        let e = self.embed(ids)?;
        let mut input = Vec::with_capacity(t * (BERT + h));
        for p in 0..t {
            input.extend_from_slice(&words[p * BERT..(p + 1) * BERT]);
            input.extend_from_slice(&e[p * h..(p + 1) * h]);
        }
        self.model.set_rows(t)?;
        let mut got = self.model.run(device, &[&input], &self.outputs)?;
        let logits = got.remove(1);
        let mu = got.remove(0);
        let rate = 1.0 / speech_rate;
        let raw: Vec<f32> = logits
            .chunks_exact(self.cfg.proj)
            .map(|row| row.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).sum::<f32>() * rate)
            .collect();
        let durations = raw
            .iter()
            .map(|r| r.round_ties_even().max(1.0) as usize)
            .collect();
        Ok(Encoded { mu, raw, durations })
    }
}

/// Frames are padded to a multiple of this (Matcha's decoder halves the length twice).
pub const FRAME_MULTIPLE: usize = 4;

/// Repeats each phoneme's row of `mu` (`[T, c]`) for its frames, then zero rows up to a multiple
/// of [`FRAME_MULTIPLE`]: `[padded, c]`, as Matcha's alignment does. The real frame count is
/// `durations.iter().sum()`.
pub fn expand(mu: &[f32], c: usize, durations: &[usize]) -> Vec<f32> {
    let frames: usize = durations.iter().sum();
    let padded = frames.div_ceil(FRAME_MULTIPLE) * FRAME_MULTIPLE;
    let mut out = Vec::with_capacity(padded * c);
    for (row, &d) in mu.chunks_exact(c).zip(durations) {
        for _ in 0..d {
            out.extend_from_slice(row);
        }
    }
    out.resize(padded * c, 0.0);
    out
}
