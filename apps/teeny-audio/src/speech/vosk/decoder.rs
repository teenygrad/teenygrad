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

//! Vosk's flow-matching decoder (`matcha.decoder`): from the prior per frame to an 80-band mel.
//!
//! ```text
//! x = x0 (noise * noise_level)
//! for each Euler step k (10, dt = 0.1):
//!     v_c = estimator(x, cond_proj(mu),           speaker,      t_k)
//!     v_u = estimator(x, cond_proj(fake_content), fake_speaker, t_k)
//!     x  += dt_k * (v_c + cfg * (v_c - v_u))                       classifier-free guidance, cfg 0.5
//! mel = x * std + mean
//!
//! estimator: h = h0 = in_proj([x | c])                             336 -> 256
//!     for each of 6 blocks:
//!         h = lsc_i([h | skip])        before blocks 3, 4, 5: long skips from blocks 1, 0 and h0, width 3
//!         h = film(h)                                              h * scale_t + shift_t (from the step's time)
//!         h += gate_msa * conv_o(attention(rope(qkv(LN(h) * (1 + scale_msa) + shift_msa))))   4 heads of 64
//!         h += gate_mlp * conv_2(silu(conv_1(LN(h) * (1 + scale_mlp) + shift_mlp)))           256 -> 1024 -> 256, width 3
//!     v = final_proj(h)                                            256 -> 80
//! ```
//!
//! What runs where: `cond_proj` (three width-3 convolutions) depends only on the sentence, so it
//! runs once per branch per sentence, not per step, over the frames padded to a multiple of 4 as
//! Matcha's graph does, then is cut to the real frames. The estimator runs on the real frames:
//! Matcha masks the padding (zero inputs to the convolutions, no attention to it), which is the
//! same as leaving it out. The two branches are two compiled copies of the estimator, one with the
//! speaker's adaLN folded into its parameters and one with `fake_speaker`'s. The time MLP and the
//! FiLM vectors are computed on the host when the model opens, and each step loads its own.
//!
//! One place the padding is not masked: the last long skip reads `h0` unmasked, so the real last
//! frame sees the first padded frame's `h0` through its width-3 convolution. That frame's `h0` is
//! fixed for the sentence (the padded `x` stays at its start, zero here), so the host computes its
//! contribution once and feeds it in as extra input channels, added to that convolution's output.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context, Result, ensure};
use teeny_core::graph::{CustomData, DtypeRepr, Graph, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use {teeny_runtime as runtime, teeny_runtime::model::RuntimeModel};

use super::encoder::{Checkpoint, ada_ln, linear, modulated_params, rope_tables, silu};
use crate::speech::piper::kernels::{
    AffineOp, Conv1d, Conv1dOp, Pre, RelAttentionOp, RopeOp, RowNormOp,
};

const EPS: f32 = 1e-5;
const HEAD_DIM: usize = 64;
const ROTARY: usize = 32;
const E: &str = "matcha.decoder.estimator";

/// The decoder's sizes and schedule, read from the checkpoint.
#[derive(Clone, Debug)]
pub struct DecoderConfig {
    pub mel: usize,
    pub prior: usize,
    pub hidden: usize,
    pub cond: usize,
    pub blocks: usize,
    pub heads: usize,
    pub mlp: usize,
    /// Long skip connections (`lsc_layers`), before the last this many blocks.
    pub skips: usize,
    pub speakers: usize,
    /// Step sizes of the Euler schedule.
    pub dt: Vec<f32>,
    /// The guidance weight.
    pub cfg: f32,
}

impl DecoderConfig {
    pub fn from_checkpoint(ck: &Checkpoint) -> Result<Self> {
        let inp = ck.shape(&format!("{E}.in_proj.weight"))?; // [hidden, mel + cond, 1]
        let c0 = ck.shape(&format!("{E}.cond_proj.0.weight"))?; // [1024, prior, 3]
        let fin = ck.shape(&format!("{E}.final_proj.weight"))?; // [mel, hidden, 1]
        let mlp = ck.shape(&format!("{E}.blocks.0.block.mlp.conv_1.weight"))?;
        let mut blocks = 0;
        while ck.has(&format!("{E}.blocks.{blocks}.block.attn.conv_q.weight")) {
            blocks += 1;
        }
        let mut skips = 0;
        while ck.has(&format!("{E}.lsc_layers.{skips}.weight")) {
            skips += 1;
        }
        let hidden = inp[0];
        ensure!(skips < blocks, "{skips} long skips for {blocks} blocks");
        ensure!(
            hidden % HEAD_DIM == 0 && blocks > 0,
            "unexpected Vosk decoder"
        );
        Ok(Self {
            mel: fin[0],
            prior: c0[1],
            hidden,
            cond: inp[1] - fin[0],
            blocks,
            heads: hidden / HEAD_DIM,
            mlp: mlp[0],
            skips,
            speakers: ck.shape("matcha.spk_emb.weight")?[0],
            dt: ck.tensor("matcha.decoder.dt")?,
            cfg: ck.tensor("matcha.decoder.cfg")?[0],
        })
    }
}

fn record(x: &SymTensor, op: CustomData, others: &[&SymTensor], name: &str) -> SymTensor {
    x.record_custom(op, others, None).named(name.to_string())
}

fn conv(x: &SymTensor, c: Conv1d, others: &[&SymTensor], name: &str) -> SymTensor {
    record(x, CustomData::new(Conv1dOp::<f32>::new(c)), others, name)
}

/// `cond_proj` on `[F, prior]` to `[F, cond]`.
fn build_cond(
    cfg: &DecoderConfig,
    ck: &Checkpoint,
    input: &SymTensor,
) -> Result<(SymTensor, HashMap<String, Vec<f32>>)> {
    let mut prepared = HashMap::new();
    let c1 = ck.shape(&format!("{E}.cond_proj.0.weight"))?[0];
    let mut x = input.clone();
    for (i, (c_in, c_out, pre)) in [
        (cfg.prior, c1, Pre::None),
        (c1, c1, Pre::Silu),
        (c1, cfg.cond, Pre::Silu),
    ]
    .into_iter()
    .enumerate()
    {
        let name = format!("{E}.cond_proj.{}", 2 * i);
        prepared.insert(
            format!("{name}.weight"),
            ck.conv(&format!("{name}.weight"), None)?,
        );
        x = conv(&x, Conv1d::new(c_in, c_out, 3, 1).pre(pre), &[], &name);
    }
    Ok((x, prepared))
}

/// The estimator on `[F, mel + cond + hidden]` (`[x | cond_proj | last skip's padding term]`) to
/// the velocity `[F, mel]`, with its speaker- and time-free weights.
fn build_estimator(
    cfg: &DecoderConfig,
    ck: &Checkpoint,
    input: &SymTensor,
    max_frames: usize,
) -> Result<(SymTensor, HashMap<String, Vec<f32>>)> {
    let h = cfg.hidden;
    let mut prepared = HashMap::new();
    let (cos, sin) = rope_tables(max_frames, ROTARY);
    let (xc, width) = (cfg.mel + cfg.cond, cfg.mel + cfg.cond + h);
    let w_in = ck.conv(&format!("{E}.in_proj.weight"), None)?; // [1, xc, h]
    let mut w = vec![0.0f32; width * h];
    w[..xc * h].copy_from_slice(&w_in);
    prepared.insert(format!("{E}.in_proj.weight"), w);
    let h0 = conv(
        input,
        Conv1d::new(width, h, 1, 1),
        &[],
        &format!("{E}.in_proj"),
    );
    prepared.insert(
        format!("{E}.pad_term.weight"),
        crate::speech::piper::weights::pack_conv(1, width, h, |_, ci, co| {
            if ci == xc + co { 1.0 } else { 0.0 }
        }),
    );
    let pad_term = conv(
        input,
        Conv1d::new(width, h, 1, 1).no_bias(),
        &[],
        &format!("{E}.pad_term"),
    );
    let mut skips = vec![h0.clone()];
    let mut x = h0;
    for b in 0..cfg.blocks {
        let blk = format!("{E}.blocks.{b}");
        let p = format!("{blk}.block");
        if b + cfg.skips >= cfg.blocks {
            // lsc([x | skip]) as two convolutions over the halves of its input channels.
            let i = b + cfg.skips - cfg.blocks;
            let l = format!("{E}.lsc_layers.{i}");
            let skip = skips.pop().expect("a skip per long-skip layer");
            let s = ck.shape(&format!("{l}.weight"))?; // [h, 2h, 3]
            let wl = ck.tensor(&format!("{l}.weight"))?;
            let half = |off: usize| {
                crate::speech::piper::weights::pack_conv(3, h, h, |k, ci, co| {
                    wl[(co * s[1] + off + ci) * 3 + k]
                })
            };
            prepared.insert(format!("{l}.x.weight"), half(0));
            prepared.insert(format!("{l}.x.bias"), ck.tensor(&format!("{l}.bias"))?);
            prepared.insert(format!("{l}.skip.weight"), half(h));
            let last = i + 1 == cfg.skips;
            let y = if last {
                conv(
                    &x,
                    Conv1d::new(h, h, 3, 1).add(),
                    &[&pad_term],
                    &format!("{l}.x"),
                )
            } else {
                conv(&x, Conv1d::new(h, h, 3, 1), &[], &format!("{l}.x"))
            };
            x = conv(
                &skip,
                Conv1d::new(h, h, 3, 1).no_bias().add(),
                &[&y],
                &format!("{l}.skip"),
            );
        }
        x = record(
            &x,
            CustomData::new(AffineOp::<f32>::new(h)),
            &[],
            &format!("{blk}.time_fusion"),
        );
        let n1 = record(
            &x,
            CustomData::new(RowNormOp::<f32>::new(h, EPS)),
            &[],
            &format!("{p}.norm1"),
        );
        let mut ws = Vec::new();
        let mut bias = Vec::new();
        for part in ["conv_q", "conv_k", "conv_v"] {
            ws.push(ck.tensor(&format!("{p}.attn.{part}.weight"))?);
            bias.extend(ck.tensor(&format!("{p}.attn.{part}.bias"))?);
        }
        prepared.insert(
            format!("{p}.attn.qkv.weight"),
            crate::speech::piper::weights::pack_conv(1, h, 3 * h, |_, ci, co| {
                ws[co / h][(co % h) * h + ci]
            }),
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
            CustomData::new(RopeOp::<f32>::new(cfg.heads, HEAD_DIM, ROTARY, max_frames)),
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
        if b + 1 < cfg.skips {
            skips.push(x.clone());
        }
    }
    ensure!(skips.is_empty() || cfg.skips == 0, "long skips left over");
    prepared.insert(
        format!("{E}.final_proj.weight"),
        ck.conv(&format!("{E}.final_proj.weight"), None)?,
    );
    let v = conv(
        &x,
        Conv1d::new(h, cfg.mel, 1, 1),
        &[],
        &format!("{E}.final_proj"),
    );
    Ok((v, prepared))
}

/// Every block's adaLN-derived parameters for condition `c` (a speaker embedding).
fn speaker_params(
    cfg: &DecoderConfig,
    ck: &Checkpoint,
    c: &[f32],
) -> Result<HashMap<String, Vec<f32>>> {
    let mut out = HashMap::new();
    for b in 0..cfg.blocks {
        let p = format!("{E}.blocks.{b}.block");
        let m = ada_ln(ck, &format!("{p}.adaLN_modulation"), c)?;
        modulated_params(ck, &p, &m, cfg.hidden, &mut out)?;
    }
    Ok(out)
}

/// Matcha's sinusoidal time embedding of `t` in [0, 1]: `[sin(1000 t f_i), cos(1000 t f_i)]`,
/// `f_i = 10000^(-i / (half - 1))`. Matches the export's constants to float rounding.
pub fn time_embedding(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let step = (10000f64).ln() / (half - 1) as f64;
    let angles: Vec<f32> = (0..half)
        .map(|i| 1000.0 * t * ((i as f64 * -step).exp() as f32))
        .collect();
    angles
        .iter()
        .map(|a| a.sin())
        .chain(angles.iter().map(|a| a.cos()))
        .collect()
}

/// Each step's FiLM parameters, `[step][block] -> (scale, shift)`: `time_mlp` on the step's time
/// embedding (`temb`, `[steps, dim]`), then each block's `time_fusion.film` (a width-1 convolution
/// on one vector).
#[allow(clippy::type_complexity)]
fn film_schedule(
    cfg: &DecoderConfig,
    ck: &Checkpoint,
    temb: &[f32],
    steps: usize,
) -> Result<Vec<Vec<(Vec<f32>, Vec<f32>)>>> {
    let dim = temb.len() / steps;
    let (w0, b0) = (
        ck.tensor(&format!("{E}.time_mlp.layer.0.weight"))?,
        ck.tensor(&format!("{E}.time_mlp.layer.0.bias"))?,
    );
    let (w2, b2) = (
        ck.tensor(&format!("{E}.time_mlp.layer.2.weight"))?,
        ck.tensor(&format!("{E}.time_mlp.layer.2.bias"))?,
    );
    let films: Vec<(Vec<f32>, Vec<f32>)> = (0..cfg.blocks)
        .map(|b| {
            let f = format!("{E}.blocks.{b}.time_fusion.film");
            Ok((
                ck.tensor(&format!("{f}.weight"))?,
                ck.tensor(&format!("{f}.bias"))?,
            ))
        })
        .collect::<Result<_>>()?;
    let h = cfg.hidden;
    Ok((0..steps)
        .map(|k| {
            let t = linear(
                &w2,
                &b2,
                &silu(&linear(&w0, &b0, &temb[k * dim..(k + 1) * dim])),
            );
            films
                .iter()
                .map(|(w, b)| {
                    let film = linear(w, b, &t);
                    (film[..h].to_vec(), film[h..].to_vec())
                })
                .collect()
        })
        .collect())
}

/// A compiled graph, its output node, and its parameter slots by name.
pub(crate) struct Compiled<'d> {
    model: RuntimeModel<'d>,
    output: usize,
    slots: HashMap<String, (usize, usize)>,
}

impl<'d> Compiled<'d> {
    pub(crate) fn new(
        device: &runtime::Device<'d>,
        graph: &Rc<RefCell<Graph>>,
        out: &SymTensor,
        rows: usize,
        params: &[&HashMap<String, Vec<f32>>],
        ck: &Checkpoint,
        what: &str,
    ) -> Result<Self> {
        let graph: &Graph = &graph.borrow();
        let lowering = TritonLowering::new();
        let (_, graph_to_dag) = lowering
            .lower_with_mapping(graph, LoweringMode::Inference)
            .with_context(|| format!("lowering the {what}"))?;
        let target = runtime::default_target(device)?;
        let mut model = RuntimeModel::compile(
            device,
            graph,
            &lowering,
            LoweringMode::Inference,
            &target,
            rows,
            false,
        )
        .with_context(|| format!("compiling the {what}"))?;
        model.set_trace(std::env::var_os("PIPER_TRACE").is_some_and(|v| v != "0"));
        let mut slots = HashMap::new();
        for (name, node, idx) in model.param_info_named().collect::<Vec<_>>() {
            let data = match params.iter().find_map(|p| p.get(&name)) {
                Some(d) => d.clone(),
                None => ck
                    .tensor(&name)
                    .with_context(|| format!("the {what}'s parameter {name}"))?,
            };
            model
                .load_param_f32(node, idx, &data)
                .with_context(|| format!("loading {name}"))?;
            slots.insert(name, (node, idx));
        }
        Ok(Self {
            model,
            output: graph_to_dag[out.node_id],
            slots,
        })
    }

    pub(crate) fn load(&mut self, name: &str, data: &[f32]) -> Result<()> {
        let &(node, idx) = self
            .slots
            .get(name)
            .with_context(|| format!("no parameter slot {name}"))?;
        self.model
            .load_param_f32(node, idx, data)
            .with_context(|| format!("loading {name}"))
    }

    pub(crate) fn run(
        &mut self,
        device: &runtime::Device<'d>,
        rows: usize,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        self.model.set_rows(rows)?;
        Ok(self.model.run(device, &[input], &[self.output])?.remove(0))
    }
}

/// What the decoder gives back.
pub struct Decoded {
    /// `[frames, mel]`, denormalized: the vocoder's input.
    pub mel: Vec<f32>,
    /// The first step's guided velocity, `[frames, mel]`.
    pub v0: Vec<f32>,
    /// The Euler state after each step, `[frames, mel]` each.
    pub states: Vec<Vec<f32>>,
}

/// The decoder compiled on a device for up to `max_frames` frames.
pub struct VoskDecoder<'d> {
    pub cfg: DecoderConfig,
    ck: Checkpoint,
    cond: Compiled<'d>,
    /// The estimator with the speaker's modulation, and with `fake_speaker`'s.
    est: [Compiled<'d>; 2],
    films: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    /// The step sizes in use: the export's schedule, or [`VoskDecoder::set_steps`]'s.
    dt: Vec<f32>,
    fake_content: Vec<f32>,
    /// `in_proj`'s weight `[mel + cond, hidden]` and bias, and the last long skip's weight on the
    /// next frame's `h0` (`[hidden in, hidden out]`), for the padding term.
    in_proj: (Vec<f32>, Vec<f32>),
    lsc_next: Vec<f32>,
    std: f32,
    mean: f32,
    pub max_frames: usize,
    speaker: Option<usize>,
    /// The step whose FiLM parameters are loaded.
    step: Option<usize>,
}

impl<'d> VoskDecoder<'d> {
    pub fn open(
        device: &runtime::Device<'d>,
        dir: &Path,
        name: &str,
        max_frames: usize,
    ) -> Result<Self> {
        let ck = Checkpoint::open(dir, name)?;
        let cfg = DecoderConfig::from_checkpoint(&ck)?;
        let max_frames =
            max_frames.div_ceil(super::encoder::FRAME_MULTIPLE) * super::encoder::FRAME_MULTIPLE;

        let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(cfg.prior)]);
        let (out, prepared) = build_cond(&cfg, &ck, &input)?;
        let cond = Compiled::new(
            device,
            &graph,
            &out,
            max_frames,
            &[&prepared],
            &ck,
            "decoder's cond_proj",
        )?;

        let films = film_schedule(
            &cfg,
            &ck,
            &ck.tensor("matcha.decoder.time_emb")?,
            cfg.dt.len(),
        )?;
        let mut film0 = HashMap::new();
        for (b, (s, sh)) in films[0].iter().enumerate() {
            film0.insert(format!("{E}.blocks.{b}.time_fusion.scale"), s.clone());
            film0.insert(format!("{E}.blocks.{b}.time_fusion.shift"), sh.clone());
        }
        let spk = ck.tensor("matcha.spk_emb.weight")?;
        let speaker0 = speaker_params(&cfg, &ck, &spk[..128])?;
        let fake = speaker_params(&cfg, &ck, &ck.tensor("matcha.fake_speaker")?)?;
        let (input, graph) = SymTensor::input(
            DtypeRepr::F32,
            vec![None, Some(cfg.mel + cfg.cond + cfg.hidden)],
        );
        let (v, prepared) = build_estimator(&cfg, &ck, &input, max_frames)?;
        let est_c = Compiled::new(
            device,
            &graph,
            &v,
            max_frames,
            &[&prepared, &film0, &speaker0],
            &ck,
            "decoder's estimator",
        )?;
        let est_u = Compiled::new(
            device,
            &graph,
            &v,
            max_frames,
            &[&prepared, &film0, &fake],
            &ck,
            "decoder's estimator",
        )?;

        let fake_content = ck.tensor("matcha.fake_content")?;
        ensure!(
            fake_content.len() == cfg.prior,
            "fake_content: {} values",
            fake_content.len()
        );
        let in_proj = (
            ck.conv(&format!("{E}.in_proj.weight"), None)?,
            ck.tensor(&format!("{E}.in_proj.bias"))?,
        );
        let lsc_next = if cfg.skips > 0 {
            let l = format!("{E}.lsc_layers.{}.weight", cfg.skips - 1);
            let s = ck.shape(&l)?;
            let wl = ck.tensor(&l)?;
            let h = cfg.hidden;
            // Tap 2 (the next frame) of the skip half: [ci, co].
            (0..h * h)
                .map(|i| wl[((i % h) * s[1] + h + i / h) * 3 + 2])
                .collect()
        } else {
            Vec::new()
        };
        let std = ck.tensor("matcha.mel.std")?[0];
        let mean = ck.tensor("matcha.mel.mean")?[0];
        let dt = cfg.dt.clone();
        Ok(Self {
            cfg,
            ck,
            cond,
            est: [est_c, est_u],
            films,
            dt,

            fake_content,
            in_proj,
            lsc_next,
            std,
            mean,
            max_frames,
            speaker: Some(0),
            step: Some(0),
        })
    }

    /// Loads speaker `sid`'s modulation into the conditional estimator.
    pub fn set_speaker(&mut self, sid: usize) -> Result<()> {
        if self.speaker == Some(sid) {
            return Ok(());
        }
        ensure!(
            sid < self.cfg.speakers,
            "speaker {sid}: the model has {}",
            self.cfg.speakers
        );
        self.speaker = None;
        let spk = self.ck.tensor("matcha.spk_emb.weight")?;
        for (name, data) in speaker_params(&self.cfg, &self.ck, &spk[sid * 128..(sid + 1) * 128])? {
            self.est[0].load(&name, &data)?;
        }
        self.speaker = Some(sid);
        Ok(())
    }

    /// The Euler step count: the export's 10, or `n` equal steps (fewer is faster; the time
    /// embeddings for other counts come from the same sinusoidal formula).
    pub fn set_steps(&mut self, n: usize) -> Result<()> {
        ensure!(n > 0, "at least one step");
        if n == self.dt.len() {
            return Ok(());
        }
        let (dt, temb) = if n == self.cfg.dt.len() {
            (
                self.cfg.dt.clone(),
                self.ck.tensor("matcha.decoder.time_emb")?,
            )
        } else {
            let dim = self.ck.shape("matcha.decoder.time_emb")?[1];
            (
                (0..n).map(|_| 1.0 / n as f32).collect(),
                (0..n)
                    .flat_map(|k| time_embedding(k as f32 / n as f32, dim))
                    .collect(),
            )
        };
        self.films = film_schedule(&self.cfg, &self.ck, &temb, n)?;
        self.dt = dt;
        self.step = None;
        Ok(())
    }

    /// The Euler steps in use.
    pub fn steps(&self) -> usize {
        self.dt.len()
    }

    fn set_step(&mut self, k: usize) -> Result<()> {
        if self.step == Some(k) {
            return Ok(());
        }
        self.step = None;
        for (b, (s, sh)) in self.films[k].iter().enumerate() {
            for est in &mut self.est {
                est.load(&format!("{E}.blocks.{b}.time_fusion.scale"), s)?;
                est.load(&format!("{E}.blocks.{b}.time_fusion.shift"), sh)?;
            }
        }
        self.step = Some(k);
        Ok(())
    }

    /// Decodes: `mu` is the prior expanded to frames and padded (`[padded, prior]`, from
    /// [`super::expand`]), `frames` the real frame count, `x0` the starting point `[frames, mel]`
    /// (noise times the noise level; zeros for none).
    pub fn run(
        &mut self,
        device: &runtime::Device<'d>,
        mu: &[f32],
        frames: usize,
        x0: &[f32],
        sid: usize,
    ) -> Result<Decoded> {
        let (p, m, c) = (self.cfg.prior, self.cfg.mel, self.cfg.cond);
        let padded = mu.len() / p;
        ensure!(
            mu.len() == padded * p && frames <= padded && frames > 0,
            "mu: {} values for {frames} frames",
            mu.len()
        );
        ensure!(
            padded <= self.max_frames,
            "{padded} frames; the decoder was compiled for at most {}",
            self.max_frames
        );
        ensure!(
            x0.len() == frames * m,
            "x0: {} values for {frames} frames",
            x0.len()
        );
        self.set_speaker(sid)?;

        let cond_c = self.cond.run(device, padded, mu)?;
        let fake: Vec<f32> = (0..padded)
            .flat_map(|_| self.fake_content.iter().copied())
            .collect();
        let cond_u = self.cond.run(device, padded, &fake)?;
        let conds = [&cond_c[..frames * c], &cond_u[..frames * c]];
        // The padding term per branch: the last long skip's weight on the first padded frame's h0
        // (x there is zero), on the last real frame's row.
        let h = self.cfg.hidden;
        let pad_terms: Vec<Vec<f32>> = [&cond_c, &cond_u]
            .iter()
            .map(|cond| {
                let mut term = vec![0.0f32; h];
                if padded > frames && self.cfg.skips > 0 {
                    let (w, b) = &self.in_proj;
                    let row = &cond[frames * c..(frames + 1) * c];
                    let h0: Vec<f64> = (0..h)
                        .map(|o| {
                            b[o] as f64
                                + (0..c)
                                    .map(|i| w[(m + i) * h + o] as f64 * row[i] as f64)
                                    .sum::<f64>()
                        })
                        .collect();
                    for (o, t) in term.iter_mut().enumerate() {
                        *t = (0..h)
                            .map(|i| self.lsc_next[i * h + o] as f64 * h0[i])
                            .sum::<f64>() as f32;
                    }
                }
                term
            })
            .collect();

        let mut x = x0.to_vec();
        let mut states = Vec::with_capacity(self.dt.len());
        let mut v0 = Vec::new();
        let width = m + c + h;
        let mut input = vec![0.0f32; frames * width];
        for k in 0..self.dt.len() {
            self.set_step(k)?;
            let mut v = [Vec::new(), Vec::new()];
            for (branch, est) in self.est.iter_mut().enumerate() {
                for f in 0..frames {
                    let row = &mut input[f * width..(f + 1) * width];
                    row[..m].copy_from_slice(&x[f * m..(f + 1) * m]);
                    row[m..m + c].copy_from_slice(&conds[branch][f * c..(f + 1) * c]);
                    if f + 1 == frames {
                        row[m + c..].copy_from_slice(&pad_terms[branch]);
                    }
                }
                v[branch] = est.run(device, frames, &input)?;
            }
            // As the graph computes it: v_c + cfg * (v_c - v_u), then x + dt * that.
            let (cfg, dt) = (self.cfg.cfg, self.dt[k]);
            let guided: Vec<f32> = v[0]
                .iter()
                .zip(&v[1])
                .map(|(&a, &b)| a + (a - b) * cfg)
                .collect();
            for (xi, g) in x.iter_mut().zip(&guided) {
                *xi += dt * g;
            }
            if k == 0 {
                v0 = guided;
            }
            states.push(x.clone());
        }
        let mel = x.iter().map(|v| v * self.std + self.mean).collect();
        Ok(Decoded { mel, v0, states })
    }
}
