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

//! A Piper voice ready to speak: two compiled graphs and the alignment between them.
//!
//! ```text
//! front  [T, 3] (id, noise, noise)  ->  encoder, duration predictor  ->  logw [T, 1], stats [T, 384]
//! host   durations, prior stretched over F frames, noise             ->  z_p [F, 192]
//! flow   [F, 192]                   ->  flow                         ->  z [F, 192]
//! dec    z in chunks, each padded by [`DECODER_PAD`] frames  ->  audio, 256 samples a frame
//! ```
//!
//! The decoder runs in chunks so a sentence's first audio is ready before the rest is
//! decoded: a short first chunk, then longer ones. Its receptive field is about 11 frames,
//! so a chunk padded by 16 on each side gives the samples the whole sentence would.
//!
//! Each graph is compiled once for the longest sentence it takes ([`Limits`]) and runs any
//! shorter one by changing its row count, so nothing recompiles per sentence.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context, Result, ensure};
use teeny_core::graph::{CustomData, DtypeRepr, Graph, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use {teeny_runtime as runtime, teeny_runtime::model::RuntimeModel};

use super::align::{durations, expand_prior};
use super::decoder::{DecoderConfig, build_decoder};
use super::duration::{DurationConfig, build_duration};
use super::encoder::{EncoderConfig, build_encoder};
use super::flow::{FlowConfig, build_flow};
use super::kernels::{Conv1d, Conv1dOp};
use super::weights::{Prepared, Voice, pack_conv};

/// Frames of context on each side of a decoder chunk (its receptive field is about 11).
pub const DECODER_PAD: usize = 16;
/// The first chunk's frames (0.74 s at 22,050 Hz), then the rest's.
const FIRST_CHUNK: usize = 64;
const CHUNK: usize = 256;

/// The longest sentence each graph is compiled for.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Phoneme ids per sentence (with Piper's padding, about 2 per phoneme).
    pub phonemes: usize,
    /// Latent frames per sentence (256 samples each: 4096 is 47.6 s at 22,050 Hz). Only the flow
    /// is compiled for this many; the decoder runs in chunks.
    pub frames: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            phonemes: 2048,
            frames: 4096,
        }
    }
}

/// How to speak: Piper's `inference` settings, and the noise's seed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Synthesis {
    /// Duration multiplier: above 1 is slower.
    pub length_scale: f32,
    /// The prior's noise (Piper's `noise_scale`, 0.667).
    pub noise_scale: f32,
    /// The duration predictor's noise (`noise_w`, 0.8).
    pub noise_w: f32,
    pub seed: u64,
    /// Extra silence after each word, in seconds: the word boundary (` `) is held this much longer.
    pub word_pause: f32,
}

/// A compiled graph and the nodes it returns.
struct Compiled<'d> {
    model: RuntimeModel<'d>,
    outputs: Vec<usize>,
}

/// Compiles the graph behind `outs` for up to `rows` rows and loads its parameters
/// (a builder's `prepared` first, then the checkpoint).
fn compile<'d>(
    device: &runtime::Device<'d>,
    graph: &Rc<RefCell<Graph>>,
    outs: &[&SymTensor],
    voice: &Voice,
    prepared: &Prepared,
    rows: usize,
    what: &str,
) -> Result<Compiled<'d>> {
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
    // `PIPER_TRACE=1` prints each node's time as it runs.
    model.set_trace(std::env::var_os("PIPER_TRACE").is_some_and(|v| v != "0"));
    let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
    for (name, node, idx) in &slots {
        let data = voice
            .param(name, prepared)
            .with_context(|| format!("the {what}'s parameter {name}"))?;
        model
            .load_param_f32(*node, *idx, &data)
            .with_context(|| format!("loading {name}"))?;
    }
    Ok(Compiled {
        model,
        outputs: outs.iter().map(|n| graph_to_dag[n.node_id]).collect(),
    })
}

/// An open voice on a device.
pub struct PiperVoice<'d> {
    pub voice: Voice,
    /// Piper's defaults for this voice, from its config.
    pub defaults: Synthesis,
    pub sample_rate: u32,
    /// The espeak-ng voice that phonemizes its text (`ru`, `en-us`).
    pub espeak_voice: String,
    pub limits: Limits,
    id_map: HashMap<String, Vec<f32>>,
    /// The word boundary's id, if the voice has one.
    space: Option<f32>,
    hidden: usize,
    hop: usize,
    front: Compiled<'d>,
    flow: Compiled<'d>,
    decoder: Compiled<'d>,
}

impl<'d> PiperVoice<'d> {
    /// Opens `<dir>/<name>` (a converted voice) and compiles its two graphs on `device`.
    pub fn open(
        device: &runtime::Device<'d>,
        dir: &Path,
        name: &str,
        limits: Limits,
    ) -> Result<Self> {
        let voice = Voice::open(dir, name)?;
        let enc = EncoderConfig::from_voice(&voice)?;
        let dp = DurationConfig::from_voice(&voice)?;
        let flow = FlowConfig::from_voice(&voice)?;
        let dec = DecoderConfig::from_voice(&voice)?;
        ensure!(
            flow.channels == dec.inter_channels && enc.hidden == flow.channels,
            "voice {name}: mismatched widths"
        );

        // Front: ids and the duration noise to log durations and the prior's statistics.
        let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(3)]);
        let (nodes, mut prepared) = build_encoder(&enc, &voice, &input)?;
        prepared.insert(
            "dp.noise.weight".into(),
            pack_conv(1, 3, 2, |_, ci, co| if ci == co + 1 { 1.0 } else { 0.0 }),
        );
        let noise = input
            .record_custom(
                CustomData::new(Conv1dOp::<f32>::new(Conv1d::new(3, 2, 1, 1).no_bias())),
                &[],
                None,
            )
            .named("dp.noise".to_string());
        let (logw, dp_prepared) = build_duration(&dp, &voice, &nodes.x, &noise)?;
        prepared.extend(dp_prepared);
        let front = compile(
            device,
            &graph,
            &[&logw, &nodes.stats],
            &voice,
            &prepared,
            limits.phonemes,
            "encoder",
        )?;

        // Flow: the prior over frames to the decoder's latents.
        let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(flow.channels)]);
        let (z, prepared) = build_flow(&flow, &voice, &input)?;
        let flow_graph = compile(
            device,
            &graph,
            &[&z],
            &voice,
            &prepared,
            limits.frames,
            "flow",
        )?;

        // Decoder: one padded chunk of latents to audio.
        let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(flow.channels)]);
        let audio = build_decoder(&dec, &input).audio;
        let decoder = compile(
            device,
            &graph,
            &[&audio],
            &voice,
            &Prepared::default(),
            CHUNK + 2 * DECODER_PAD,
            "decoder",
        )?;

        let cfg = &voice.config;
        let inference = &cfg["inference"];
        let num = |v: &serde_json::Value, d: f64| v.as_f64().unwrap_or(d) as f32;
        let defaults = Synthesis {
            length_scale: num(&inference["length_scale"], 1.0),
            noise_scale: num(&inference["noise_scale"], 0.667),
            noise_w: num(&inference["noise_w"], 0.8),
            seed: 0,
            word_pause: 0.0,
        };
        let id_map: HashMap<String, Vec<f32>> = cfg["phoneme_id_map"]
            .as_object()
            .context("the config has no phoneme_id_map")?
            .iter()
            .map(|(k, v)| {
                let ids = v
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|i| i.as_f64())
                            .map(|i| i as f32)
                            .collect()
                    })
                    .unwrap_or_default();
                (k.clone(), ids)
            })
            .collect();
        Ok(Self {
            sample_rate: cfg["audio"]["sample_rate"].as_u64().unwrap_or(22_050) as u32,
            espeak_voice: cfg["espeak"]["voice"]
                .as_str()
                .unwrap_or("en-us")
                .to_string(),
            defaults,
            limits,
            space: id_map
                .get(" ")
                .and_then(|ids: &Vec<f32>| ids.first().copied()),
            id_map,
            hidden: flow.channels,
            hop: dec.hop(),
            front,
            flow: flow_graph,
            decoder,
            voice,
        })
    }

    /// Piper's ids for one sentence's phonemes (NFD codepoints): `^ _ p1 _ p2 _ ... $`.
    /// Phonemes the voice has no id for are skipped, as Piper does.
    pub fn phoneme_ids(&self, phonemes: &[String]) -> Vec<f32> {
        let get = |p: &str| self.id_map.get(p).cloned().unwrap_or_default();
        let pad = get("_");
        let mut ids = get("^");
        ids.extend(&pad);
        for p in phonemes {
            if let Some(id) = self.id_map.get(p.as_str()) {
                ids.extend(id);
                ids.extend(&pad);
            }
        }
        ids.extend(get("$"));
        ids
    }

    /// Speaks one sentence's ids: mono samples in `[-1, 1]` at [`Self::sample_rate`].
    pub fn synthesize_ids(
        &mut self,
        device: &runtime::Device<'d>,
        ids: &[f32],
        s: &Synthesis,
    ) -> Result<Vec<f32>> {
        let mut audio = Vec::new();
        self.synthesize_ids_chunked(device, ids, s, |chunk| {
            audio.extend_from_slice(chunk);
            true
        })?;
        Ok(audio)
    }

    /// [`Self::synthesize_ids`], handing the audio to `sink` a chunk at a time as it is
    /// decoded (the first after [`FIRST_CHUNK`] frames). `sink` returns false to stop.
    pub fn synthesize_ids_chunked(
        &mut self,
        device: &runtime::Device<'d>,
        ids: &[f32],
        s: &Synthesis,
        mut sink: impl FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        ensure!(!ids.is_empty(), "no phoneme ids");
        ensure!(
            ids.len() <= self.limits.phonemes,
            "{} phoneme ids; this voice was compiled for at most {}",
            ids.len(),
            self.limits.phonemes
        );
        let mut rng = Normal::new(s.seed);
        let input: Vec<f32> = ids
            .iter()
            .flat_map(|&id| [id, rng.sample() * s.noise_w, rng.sample() * s.noise_w])
            .collect();
        self.front.model.set_rows(ids.len())?;
        let got = self
            .front
            .model
            .run(device, &[&input], &self.front.outputs)?;
        let (logw, stats) = (&got[0], &got[1]);

        let mut frames_per_id = durations(logw, s.length_scale);
        if let Some(space) = self.space.filter(|_| s.word_pause > 0.0) {
            let extra = (s.word_pause * self.sample_rate as f32 / self.hop as f32).round() as usize;
            for (n, &id) in frames_per_id.iter_mut().zip(ids) {
                if id == space {
                    *n += extra;
                }
            }
        }
        let frames = frames_per_id.iter().sum::<usize>().max(1);
        ensure!(
            frames <= self.limits.frames,
            "the sentence is {frames} frames ({:.1} s); this voice was compiled for at most {}",
            (frames * self.hop) as f32 / self.sample_rate as f32,
            self.limits.frames
        );
        let z_p = expand_prior(stats, self.hidden, &frames_per_id, s.noise_scale, || {
            rng.sample()
        });
        self.flow.model.set_rows(frames)?;
        let z = self
            .flow
            .model
            .run(device, &[&z_p], &self.flow.outputs)?
            .remove(0);

        let c = self.hidden;
        let mut start = 0;
        while start < frames {
            let len = (if start == 0 { FIRST_CHUNK } else { CHUNK }).min(frames - start);
            // The chunk with up to DECODER_PAD frames of context each side (fewer at the
            // sentence's ends, where the decoder pads with zeros as it would for the whole).
            let lo = start.saturating_sub(DECODER_PAD);
            let hi = (start + len + DECODER_PAD).min(frames);
            self.decoder.model.set_rows(hi - lo)?;
            let audio = self
                .decoder
                .model
                .run(device, &[&z[lo * c..hi * c]], &self.decoder.outputs)?
                .remove(0);
            let skip = (start - lo) * self.hop;
            if !sink(&audio[skip..skip + len * self.hop]) {
                break;
            }
            start += len;
        }
        Ok(())
    }
}

/// Standard normal samples (SplitMix64, Box-Muller): reproducible for a seed.
struct Normal {
    state: u64,
    spare: Option<f32>,
}

impl Normal {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
            spare: None,
        }
    }

    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn sample(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let (u, v) = (self.uniform(), self.uniform());
        let r = (-2.0 * u.ln()).sqrt();
        let theta = std::f64::consts::TAU * v;
        self.spare = Some((r * theta.sin()) as f32);
        (r * theta.cos()) as f32
    }
}
