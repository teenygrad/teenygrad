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

//! Piper's kernels against host references of their formulas, and Piper's stages against
//! ONNX Runtime's tensors (`scripts/piper-reference.py`).
//!
//! The stage tests need a converted voice and its reference tensors, and skip without them:
//! - `PIPER_VOICES` (default `~/models/piper`): `<voice>.safetensors` and `<voice>.json`;
//! - `PIPER_REFERENCE` (default `~/models/piper/reference`): `<voice>/sentence<k>.safetensors`;
//! - `PIPER_VOICE` (default `ru_RU-irina-medium`).
//!
//! ```text
//! cargo test -p teeny-audio --features piper,x86 --test test_piper -- --test-threads=1
//! ```

#![cfg(all(feature = "piper", any(feature = "cuda", feature = "x86")))]

use std::path::PathBuf;

use teeny_audio::speech::piper::align::{durations, expand_prior};
use teeny_audio::speech::piper::decoder::{DecoderConfig, build_decoder};
use teeny_audio::speech::piper::duration::{DurationConfig, build_duration};
use teeny_audio::speech::piper::encoder::{EncoderConfig, build_encoder};
use teeny_audio::speech::piper::flow::{FlowConfig, build_flow};
use teeny_audio::speech::piper::kernels::{
    Conv1d, Conv1dOp, ConvTranspose1d, ConvTranspose1dOp, Pre,
};
use teeny_audio::speech::piper::weights::{Prepared, Voice, pack_conv};
use teeny_audio::speech::piper::{Limits, Phonemizer, PiperSpeech, PiperVoice, Synthesis};
use teeny_core::graph::{CustomData, DtypeRepr, Graph, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use {teeny_runtime as runtime, teeny_runtime::model::RuntimeModel};

/// Deterministic values in `[-1, 1)`.
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// The worst error of `got` against `want`, relative to `want`'s largest magnitude.
fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "output length");
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()))
        / scale
}

fn leaky(v: f32, slope: f32) -> f32 {
    if v > 0.0 { v } else { v * slope }
}

/// Compiles a graph whose single input is `[rows, c]`, loads `params` in slot order, runs.
fn run_one(
    c_in: usize,
    rows: usize,
    op: CustomData,
    residual: bool,
    x: &[f32],
    params: &[&[f32]],
) -> Vec<f32> {
    let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(c_in)]);
    let _ = residual;
    let out = input.record_custom(op, &[], None).named("op".to_string());
    let graph: &Graph = &graph.borrow();
    let lowering = TritonLowering::new();
    let (_, graph_to_dag) = lowering
        .lower_with_mapping(graph, LoweringMode::Inference)
        .expect("lowering");
    let device = runtime::open().expect("opening the device");
    let target = runtime::default_target(&device).expect("the device's target");
    let mut model = RuntimeModel::compile(
        &device,
        graph,
        &lowering,
        LoweringMode::Inference,
        &target,
        rows,
        false,
    )
    .expect("compiling through teenyc");
    let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
    assert_eq!(slots.len(), params.len(), "parameter slots: {slots:?}");
    for ((_, node, idx), data) in slots.iter().zip(params) {
        model
            .load_param_f32(*node, *idx, data)
            .expect("loading a parameter");
    }
    let mut got = model
        .run(&device, &[x], &[graph_to_dag[out.node_id]])
        .expect("running");
    got.remove(0)
}

/// `conv1d` with dilation, a leaky ReLU before and the residual after, against the formula.
#[test]
fn test_conv1d_matches_a_host_convolution() {
    let (t_len, c_in, c_out, k, dil, slope) = (37, 5, 40, 5, 3, 0.1f32);
    let x = values(t_len * c_in, 1);
    let w = values(k * c_in * c_out, 2); // [K, C_in, C_out]
    let b = values(c_out, 3);
    for (residual, tanh) in [(false, false), (false, true)] {
        let mut conv = Conv1d::new(c_in, c_out, k, dil).pre(Pre::LeakyRelu(slope));
        if tanh {
            conv = conv.tanh();
        }
        let got = run_one(
            c_in,
            t_len,
            CustomData::new(Conv1dOp::<f32>::new(conv)),
            residual,
            &x,
            &[&w, &b],
        );
        let pad = dil * (k - 1) / 2;
        let mut want = vec![0.0f32; t_len * c_out];
        for t in 0..t_len {
            for co in 0..c_out {
                let mut acc = b[co];
                for kk in 0..k {
                    let src = t as isize + (kk * dil) as isize - pad as isize;
                    if src < 0 || src >= t_len as isize {
                        continue;
                    }
                    for ci in 0..c_in {
                        acc += w[(kk * c_in + ci) * c_out + co]
                            * leaky(x[src as usize * c_in + ci], slope);
                    }
                }
                want[t * c_out + co] = if tanh { acc.tanh() } else { acc };
            }
        }
        let err = worst(&got, &want);
        println!("conv1d tanh={tanh}: worst relative error {err:.2e}");
        assert!(err < 1e-5, "conv1d tanh={tanh}: worst relative error {err}");
    }
}

/// The residual form: `y = x + conv(leaky(x))`, as HiFi-GAN's resblocks use it.
#[test]
fn test_conv1d_residual_matches_a_host_convolution() {
    let (t_len, c, k, dil, slope) = (29, 33, 3, 2, 0.1f32);
    let x = values(t_len * c, 4);
    let w = values(k * c * c, 5);
    let b = values(c, 6);
    let conv = Conv1d::new(c, c, k, dil)
        .pre(Pre::LeakyRelu(slope))
        .residual();
    let got = run_one(
        c,
        t_len,
        CustomData::new(Conv1dOp::<f32>::new(conv)),
        true,
        &x,
        &[&w, &b],
    );
    let pad = dil * (k - 1) / 2;
    let mut want = vec![0.0f32; t_len * c];
    for t in 0..t_len {
        for co in 0..c {
            let mut acc = b[co] + x[t * c + co];
            for kk in 0..k {
                let src = t as isize + (kk * dil) as isize - pad as isize;
                if (0..t_len as isize).contains(&src) {
                    for ci in 0..c {
                        acc += w[(kk * c + ci) * c + co] * leaky(x[src as usize * c + ci], slope);
                    }
                }
            }
            want[t * c + co] = acc;
        }
    }
    let err = worst(&got, &want);
    println!("conv1d residual: worst relative error {err:.2e}");
    assert!(err < 1e-5, "conv1d residual: worst relative error {err}");
}

/// The transposed convolution against PyTorch's definition: every input frame scatters
/// `K` taps starting `P` before `t * S`.
#[test]
fn test_conv_transpose1d_matches_a_host_convolution() {
    for (k, s) in [(16usize, 8usize), (8, 4)] {
        let (t_in, c_in, c_out, slope) = (11, 6, 35, 0.1f32);
        let p = (k - s) / 2;
        let x = values(t_in * c_in, 7);
        let w = values(k * c_in * c_out, 8); // [K, C_in, C_out]
        let b = values(c_out, 9);
        let conv = ConvTranspose1d::new(c_in, c_out, k, s, Pre::LeakyRelu(slope));
        let got = run_one(
            c_in,
            t_in,
            CustomData::new(ConvTranspose1dOp::<f32>::new(conv)),
            false,
            &x,
            &[&w, &b],
        );
        let t_out = t_in * s;
        let mut want: Vec<f32> = (0..t_out * c_out).map(|i| b[i % c_out]).collect();
        for ti in 0..t_in {
            for kk in 0..k {
                let to = (ti * s + kk) as isize - p as isize;
                if !(0..t_out as isize).contains(&to) {
                    continue;
                }
                for ci in 0..c_in {
                    let v = leaky(x[ti * c_in + ci], slope);
                    for co in 0..c_out {
                        want[to as usize * c_out + co] += v * w[(kk * c_in + ci) * c_out + co];
                    }
                }
            }
        }
        let err = worst(&got, &want);
        println!("conv_transpose1d K={k} S={s}: worst relative error {err:.2e}");
        assert!(
            err < 1e-5,
            "conv_transpose1d K={k} S={s}: worst relative error {err}"
        );
    }
}

fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
}

/// The voice and its reference directory, or `None` (the test then skips).
fn voice_and_reference() -> Option<(Voice, PathBuf)> {
    let voices = std::env::var("PIPER_VOICES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home().join("models/piper"));
    let reference = std::env::var("PIPER_REFERENCE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home().join("models/piper/reference"));
    let name = std::env::var("PIPER_VOICE").unwrap_or_else(|_| "ru_RU-irina-medium".into());
    let dir = reference.join(&name);
    match Voice::open(&voices, &name) {
        Ok(voice) if dir.join("sentence0.safetensors").exists() => Some((voice, dir)),
        Ok(_) => {
            println!(
                "skipping: no reference tensors in {} (run scripts/piper-reference.py)",
                dir.display()
            );
            None
        }
        Err(e) => {
            println!("skipping: {e:#}");
            None
        }
    }
}

/// A reference tensor `[1, C, T]` (or `[1, 1, 1, S]`), returned time-major `[T, C]`.
fn reference(file: &std::path::Path, name: &str) -> (Vec<f32>, usize, usize) {
    let bytes = std::fs::read(file).expect("reading the reference");
    let tensors = safetensors::SafeTensors::deserialize(&bytes).expect("parsing the reference");
    let view = tensors
        .tensor(name)
        .unwrap_or_else(|_| panic!("reference has no {name}"));
    let data: Vec<f32> = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let shape = view.shape();
    let (c, t) = if shape.len() == 4 {
        (1, shape[3])
    } else {
        (shape[1], shape[2])
    };
    let mut out = vec![0.0f32; data.len()];
    for ci in 0..c {
        for ti in 0..t {
            out[ti * c + ci] = data[ci * t + ti];
        }
    }
    (out, t, c)
}

/// The decoder, from the reference's `dec.in` to its audio, every stage checked on the way.
#[test]
fn test_decoder_matches_onnx_runtime() {
    let Some((voice, dir)) = voice_and_reference() else {
        return;
    };
    let cfg = DecoderConfig::from_voice(&voice).expect("decoder config");
    let file = dir.join("sentence0.safetensors");
    let (z, frames, channels) = reference(&file, "dec.in");
    assert_eq!(channels, cfg.inter_channels);

    let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(cfg.inter_channels)]);
    let nodes = build_decoder(&cfg, &input);
    let graph: &Graph = &graph.borrow();
    let lowering = TritonLowering::new();
    let (_, graph_to_dag) = lowering
        .lower_with_mapping(graph, LoweringMode::Inference)
        .expect("lowering");
    let device = runtime::open().expect("opening the device");
    let target = runtime::default_target(&device).expect("the device's target");
    let started = std::time::Instant::now();
    let mut model = RuntimeModel::compile(
        &device,
        graph,
        &lowering,
        LoweringMode::Inference,
        &target,
        frames,
        false,
    )
    .expect("compiling the decoder");
    println!("compiled in {:.1}s", started.elapsed().as_secs_f32());
    let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
    for (name, node, idx) in &slots {
        let data = voice
            .param(name, &Prepared::new())
            .expect("a decoder weight");
        model
            .load_param_f32(*node, *idx, &data)
            .unwrap_or_else(|e| panic!("loading {name}: {e:#}"));
    }

    let mut outs: Vec<(String, &SymTensor)> = Vec::new();
    for (i, n) in nodes.ups.iter().enumerate() {
        outs.push((format!("dec.up{i}"), n));
    }
    for (i, n) in nodes.stages.iter().enumerate() {
        outs.push((format!("dec.stage{i}"), n));
    }
    outs.push(("audio".into(), &nodes.audio));
    let ids: Vec<usize> = outs.iter().map(|(_, n)| graph_to_dag[n.node_id]).collect();
    let _ = model.run(&device, &[&z], &ids).expect("warm-up run");
    let started = std::time::Instant::now();
    let got = model
        .run(&device, &[&z], &ids)
        .expect("running the decoder");
    let secs = started.elapsed().as_secs_f32();
    let audio_secs = (frames * cfg.hop()) as f32 / 22050.0;
    println!(
        "decoded {frames} frames ({audio_secs:.2}s of audio) in {:.0} ms: {:.1}x realtime",
        secs * 1e3,
        audio_secs / secs
    );
    for ((name, _), got) in outs.iter().zip(&got) {
        let (want, _, _) = reference(&file, name);
        let err = worst(got, &want);
        println!("  {name:11} worst error {err:.2e} of its largest value");
        assert!(err < 1e-3, "{name}: worst relative error {err}");
    }
}

/// Phoneme ids from a reference (`[1, T]`, int64), as the floats the encoder takes.
fn reference_ids(file: &std::path::Path) -> Vec<f32> {
    let bytes = std::fs::read(file).expect("reading the reference");
    let tensors = safetensors::SafeTensors::deserialize(&bytes).expect("parsing the reference");
    let view = tensors
        .tensor("phoneme_ids")
        .expect("reference has no phoneme_ids");
    assert_eq!(view.dtype(), safetensors::Dtype::I64, "phoneme_ids dtype");
    view.data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b) as f32)
        .collect()
}

/// Compiles the graph behind `outs`, loads every parameter (a builder's `prepared` first, then
/// the checkpoint), runs `input` (`rows` rows) twice and returns the second run's outputs.
fn run_graph(
    graph: &std::rc::Rc<std::cell::RefCell<Graph>>,
    outs: &[&SymTensor],
    voice: &Voice,
    prepared: &Prepared,
    input: &[f32],
    rows: usize,
    what: &str,
) -> Vec<Vec<f32>> {
    let graph: &Graph = &graph.borrow();
    let lowering = TritonLowering::new();
    let (_, graph_to_dag) = lowering
        .lower_with_mapping(graph, LoweringMode::Inference)
        .expect("lowering");
    let device = runtime::open().expect("opening the device");
    let target = runtime::default_target(&device).expect("the device's target");
    let mut model = RuntimeModel::compile(
        &device,
        graph,
        &lowering,
        LoweringMode::Inference,
        &target,
        rows,
        false,
    )
    .unwrap_or_else(|e| panic!("compiling the {what}: {e:#}"));
    let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
    for (name, node, idx) in &slots {
        let data = voice
            .param(name, prepared)
            .unwrap_or_else(|e| panic!("{what} parameter {name}: {e:#}"));
        model
            .load_param_f32(*node, *idx, &data)
            .unwrap_or_else(|e| panic!("loading {name}: {e:#}"));
    }
    let ids: Vec<usize> = outs.iter().map(|n| graph_to_dag[n.node_id]).collect();
    let _ = model.run(&device, &[input], &ids).expect("warm-up run");
    let started = std::time::Instant::now();
    let got = model
        .run(&device, &[input], &ids)
        .unwrap_or_else(|e| panic!("running the {what}: {e:#}"));
    println!(
        "{what}: {rows} rows in {:.1} ms",
        started.elapsed().as_secs_f32() * 1e3
    );
    got
}

fn check(name: &str, got: &[f32], want: &[f32], tol: f32) {
    let err = worst(got, want);
    println!("  {name:11} worst error {err:.2e} of its largest value");
    assert!(err < tol, "{name}: worst relative error {err}");
}

/// The reverse flow, from the reference's `z_p` to the decoder's input.
#[test]
fn test_flow_matches_onnx_runtime() {
    let Some((voice, dir)) = voice_and_reference() else {
        return;
    };
    let cfg = FlowConfig::from_voice(&voice).expect("flow config");
    let file = dir.join("sentence0.safetensors");
    let (z_p, frames, channels) = reference(&file, "align.z_p");
    assert_eq!(channels, cfg.channels);
    let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(cfg.channels)]);
    let (z, prepared) = build_flow(&cfg, &voice, &input).expect("building the flow");
    let got = run_graph(&graph, &[&z], &voice, &prepared, &z_p, frames, "flow");
    check("flow.z", &got[0], &reference(&file, "flow.z").0, 1e-4);
}

/// The text encoder, from phoneme ids to its hidden states and the prior's statistics.
#[test]
fn test_encoder_matches_onnx_runtime() {
    let Some((voice, dir)) = voice_and_reference() else {
        return;
    };
    let cfg = EncoderConfig::from_voice(&voice).expect("encoder config");
    let file = dir.join("sentence0.safetensors");
    let ids = reference_ids(&file);
    let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(1)]);
    let (nodes, prepared) = build_encoder(&cfg, &voice, &input).expect("building the encoder");
    let got = run_graph(
        &graph,
        &[&nodes.x, &nodes.stats],
        &voice,
        &prepared,
        &ids,
        ids.len(),
        "encoder",
    );
    check("enc.x", &got[0], &reference(&file, "enc.x").0, 1e-4);
    let (m, t, h) = reference(&file, "enc.m_p");
    let (logs, _, _) = reference(&file, "enc.logs_p");
    let mut stats = Vec::with_capacity(2 * t * h);
    for ti in 0..t {
        stats.extend_from_slice(&m[ti * h..(ti + 1) * h]);
        stats.extend_from_slice(&logs[ti * h..(ti + 1) * h]);
    }
    check("enc.stats", &got[1], &stats, 1e-4);
}

/// The encoder and the duration predictor as one graph: phoneme ids and the duration noise
/// (`[T, 3]`: id, then two noise values) to log durations, checked with the noise at 0.
#[test]
fn test_durations_match_onnx_runtime() {
    let Some((voice, dir)) = voice_and_reference() else {
        return;
    };
    let enc = EncoderConfig::from_voice(&voice).expect("encoder config");
    let dp = DurationConfig::from_voice(&voice).expect("duration config");
    let file = dir.join("sentence0.safetensors");
    let ids = reference_ids(&file);
    let input: Vec<f32> = ids.iter().flat_map(|&id| [id, 0.0, 0.0]).collect();

    let (x, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(3)]);
    let (nodes, mut prepared) = build_encoder(&enc, &voice, &x).expect("building the encoder");
    // The noise is columns 1 and 2 of the input.
    prepared.insert(
        "dp.noise.weight".into(),
        pack_conv(1, 3, 2, |_, ci, co| if ci == co + 1 { 1.0 } else { 0.0 }),
    );
    let noise = x
        .record_custom(
            CustomData::new(Conv1dOp::<f32>::new(Conv1d::new(3, 2, 1, 1).no_bias())),
            &[],
            None,
        )
        .named("dp.noise".to_string());
    let (logw, dp_prepared) =
        build_duration(&dp, &voice, &nodes.x, &noise).expect("building the duration predictor");
    prepared.extend(dp_prepared);
    let got = run_graph(
        &graph,
        &[&logw, &nodes.stats],
        &voice,
        &prepared,
        &input,
        ids.len(),
        "encoder + durations",
    );
    let (want, _, _) = reference(&file, "dp.logw");
    check("dp.logw", &got[0], &want, 1e-4);

    let ours = durations(&got[0], 1.0);
    let (w_ceil, _, _) = reference(&file, "align.w_ceil");
    let theirs: Vec<usize> = w_ceil.iter().map(|&v| v as usize).collect();
    assert_eq!(
        durations(&want, 1.0),
        theirs,
        "durations from ONNX Runtime's logw"
    );
    let differ = ours.iter().zip(&theirs).filter(|(a, b)| a != b).count();
    println!(
        "  durations   {differ} of {} phonemes differ, {} frames",
        ours.len(),
        ours.iter().sum::<usize>()
    );
    assert!(
        differ <= 1,
        "{differ} durations differ: ours {ours:?}, theirs {theirs:?}"
    );

    // The prior over frames, from ONNX Runtime's statistics, with no noise.
    let (m, t, h) = reference(&file, "enc.m_p");
    let (logs, _, _) = reference(&file, "enc.logs_p");
    let stats: Vec<f32> = (0..t)
        .flat_map(|ti| {
            m[ti * h..(ti + 1) * h]
                .iter()
                .chain(&logs[ti * h..(ti + 1) * h])
                .copied()
                .collect::<Vec<_>>()
        })
        .collect();
    let z_p = expand_prior(&stats, h, &theirs, 0.0, || 0.0);
    check("align.z_p", &z_p, &reference(&file, "align.z_p").0, 1e-6);
}

fn voices_dir() -> PathBuf {
    std::env::var("PIPER_VOICES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home().join("models/piper"))
}

/// The whole voice, ids to audio, on every reference sentence, with the noise at 0: the audio
/// must match ONNX Runtime's, and each sentence is timed.
#[test]
fn test_voice_matches_onnx_runtime_end_to_end() {
    let Some((voice, dir)) = voice_and_reference() else {
        return;
    };
    let device = runtime::open().expect("opening the device");
    let started = std::time::Instant::now();
    let mut piper = PiperVoice::open(&device, &voices_dir(), &voice.name, Limits::default())
        .expect("opening the voice");
    println!(
        "opened and compiled {} in {:.1}s",
        voice.name,
        started.elapsed().as_secs_f32()
    );
    let quiet = Synthesis {
        length_scale: 1.0,
        noise_scale: 0.0,
        noise_w: 0.0,
        seed: 0,
        word_pause: 0.0,
    };
    let (mut audio_total, mut time_total) = (0.0f32, 0.0f32);
    for k in 0.. {
        let file = dir.join(format!("sentence{k}.safetensors"));
        if !file.exists() {
            break;
        }
        let ids = reference_ids(&file);
        let _ = piper
            .synthesize_ids(&device, &ids, &quiet)
            .expect("warm-up");
        // Best of 5, as the ONNX Runtime comparison times it.
        let mut secs = f32::MAX;
        let mut got = Vec::new();
        for _ in 0..5 {
            let started = std::time::Instant::now();
            got = piper
                .synthesize_ids(&device, &ids, &quiet)
                .expect("speaking");
            secs = secs.min(started.elapsed().as_secs_f32());
        }
        let audio_secs = got.len() as f32 / piper.sample_rate as f32;
        println!(
            "sentence{k}: {} ids, {audio_secs:.2}s of audio in {:.0} ms: {:.1}x realtime",
            ids.len(),
            secs * 1e3,
            audio_secs / secs
        );
        let started = std::time::Instant::now();
        let mut first = None;
        piper
            .synthesize_ids_chunked(&device, &ids, &quiet, |_| {
                first.get_or_insert(started.elapsed());
                true
            })
            .expect("speaking in chunks");
        println!(
            "  first audio after {:.0} ms",
            first.unwrap().as_secs_f32() * 1e3
        );
        audio_total += audio_secs;
        time_total += secs;
        check("audio", &got, &reference(&file, "audio").0, 1e-3);
    }
    println!("all sentences: {:.1}x realtime", audio_total / time_total);
}

/// Hands back one reference sentence's phonemes whatever the text, to drive the speech API.
struct ReferencePhonemizer(Vec<String>);

impl Phonemizer for ReferencePhonemizer {
    fn phonemize(&self, _voice: &str, text: &str) -> anyhow::Result<Vec<Vec<String>>> {
        Ok(text.split('|').map(|_| self.0.clone()).collect())
    }
}

/// The speech API: each sentence in chunks (64 frames first), then the usage.
#[test]
fn test_speech_model_streams_sentences() {
    use futures::StreamExt;
    use teeny_audio::speech::{SpeechEvent, SpeechModel, SpeechRequest};
    let Some((voice, dir)) = voice_and_reference() else {
        return;
    };
    // The sentence's phonemes, from its ids: drop `^`, `$` and the pads.
    let ids = reference_ids(&dir.join("sentence0.safetensors"));
    let by_id: std::collections::HashMap<u64, String> = voice.config["phoneme_id_map"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (v[0].as_u64().unwrap(), k.clone()))
        .collect();
    let phonemes: Vec<String> = ids
        .iter()
        .map(|&i| by_id[&(i as u64)].clone())
        .filter(|p| !matches!(p.as_str(), "^" | "$" | "_"))
        .collect();
    let speech = PiperSpeech::load(
        voices_dir(),
        vec![voice.name.clone()],
        Limits::default(),
        std::sync::Arc::new(ReferencePhonemizer(phonemes)),
    )
    .expect("loading the speech model");
    let request = SpeechRequest {
        voice: voice.name.clone(),
        input: "one|two".into(),
        ..Default::default()
    };
    let events: Vec<_> = futures::executor::block_on(async {
        speech
            .speak(request)
            .await
            .expect("speaking")
            .collect::<Vec<_>>()
            .await
    });
    let events: Vec<SpeechEvent> = events.into_iter().map(|e| e.expect("an event")).collect();
    let rate = speech.capabilities().sample_rate as f32;
    let (last, chunks) = events.split_last().expect("events");
    assert!(matches!(last, SpeechEvent::Done(_)));
    let chunks: Vec<&Vec<f32>> = chunks
        .iter()
        .map(|e| match e {
            SpeechEvent::Samples(s) => s,
            _ => panic!("expected samples"),
        })
        .collect();
    // Two sentences of 1-4 s each (their noise differs), each in at least two chunks.
    assert!(chunks.len() >= 4, "{} chunks", chunks.len());
    assert_eq!(chunks[0].len(), 64 * 256, "the first chunk is 64 frames");
    let secs = chunks.iter().map(|c| c.len()).sum::<usize>() as f32 / rate;
    println!("two sentences: {secs:.2}s in {} chunks", chunks.len());
    assert!((2.0..8.0).contains(&secs) && chunks.iter().all(|c| c.iter().all(|v| v.abs() <= 1.0)));
}

/// espeak-ng's data: `PIPER_ESPEAK_DATA`, else Piper's copy in the voices directory if there
/// is one, else the library's own.
#[cfg(feature = "espeak")]
fn espeak() -> teeny_audio::speech::piper::EspeakNg {
    let dir = std::env::var("PIPER_ESPEAK_DATA")
        .map(PathBuf::from)
        .ok()
        .or_else(|| {
            let d = home().join("models/piper/espeak-ng-data");
            d.exists().then_some(d)
        });
    println!(
        "espeak-ng data: {}",
        dir.as_ref()
            .map_or("the library's".into(), |d| d.display().to_string())
    );
    teeny_audio::speech::piper::EspeakNg::new(dir.as_deref()).expect("initialising espeak-ng")
}

/// Text to phonemes, against Piper's own phonemizer (`reference/phonemes.json`).
#[cfg(feature = "espeak")]
#[test]
fn test_espeak_matches_piper() {
    let file = std::env::var("PIPER_REFERENCE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home().join("models/piper/reference"))
        .join("phonemes.json");
    let Ok(json) = std::fs::read_to_string(&file) else {
        println!("skipping: no {}", file.display());
        return;
    };
    let cases: serde_json::Value = serde_json::from_str(&json).expect("parsing the cases");
    let espeak = espeak();
    // Piper links its own espeak-ng build; 1.52.0's library (with Piper's data) differs from it
    // here only: "p.m." is `pˌiːˈɛm`, not `pˌiːʲˈɛm`.
    const KNOWN: [&str; 1] = ["The meeting is at 3:45 p.m. on Dec. 4th; bring 2 laptops."];
    let mut failed = 0;
    for case in cases.as_array().unwrap() {
        let (voice, text) = (
            case["voice"].as_str().unwrap(),
            case["text"].as_str().unwrap(),
        );
        let want: Vec<Vec<String>> = serde_json::from_value(case["sentences"].clone()).unwrap();
        let got = espeak.phonemize(voice, text).expect("phonemizing");
        let same = got == want;
        println!("{} {voice}: {text}", if same { "same" } else { "DIFF" });
        if !same {
            failed += usize::from(!KNOWN.contains(&text));
            println!(
                "   piper: {:?}\n   ours:  {:?}",
                want.iter().map(|s| s.concat()).collect::<Vec<_>>(),
                got.iter().map(|s| s.concat()).collect::<Vec<_>>()
            );
        }
    }
    assert_eq!(failed, 0, "{failed} texts phonemize differently");
}

/// Real text, through espeak-ng and the speech API, to WAV files under `PIPER_SAMPLES`
/// (default `~/models/piper/samples`) to listen to; timed.
#[cfg(feature = "espeak")]
#[test]
fn test_speaks_text() {
    use futures::StreamExt;
    use teeny_audio::speech::{SpeechEvent, SpeechModel, SpeechRequest};
    if voice_and_reference().is_none() {
        return;
    }
    let out = std::env::var("PIPER_SAMPLES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home().join("models/piper/samples"));
    std::fs::create_dir_all(&out).unwrap();
    let names = ["ru_RU-irina-medium", "en_US-lessac-medium"];
    let speech = PiperSpeech::load(
        voices_dir(),
        names.iter().map(|s| s.to_string()).collect(),
        Limits::default(),
        std::sync::Arc::new(espeak()),
    )
    .expect("loading the voices");
    let rate = speech.capabilities().sample_rate;
    let texts = [
        (
            "ru_RU-irina-medium",
            "Привет! Это синтез речи на teenygrad. Голос работает на ядрах Triton, без ONNX.",
        ),
        (
            "en_US-lessac-medium",
            "Hello! This voice runs on teenygrad's own kernels. Each sentence streams as soon as it is ready.",
        ),
    ];
    for (voice, text) in texts {
        let request = SpeechRequest {
            voice: voice.into(),
            input: text.into(),
            ..Default::default()
        };
        let started = std::time::Instant::now();
        let events: Vec<_> = futures::executor::block_on(async {
            speech
                .speak(request)
                .await
                .expect("speaking")
                .collect::<Vec<_>>()
                .await
        });
        let secs = started.elapsed().as_secs_f32();
        let mut samples = Vec::new();
        for e in events {
            if let SpeechEvent::Samples(s) = e.expect("an event") {
                samples.extend(s);
            }
        }
        let audio = samples.len() as f32 / rate as f32;
        println!(
            "{voice}: {audio:.2}s of audio in {:.0} ms ({:.1}x realtime, phonemizing included)",
            secs * 1e3,
            audio / secs
        );
        assert!(audio > 2.0);
        let path = out.join(format!("teenygrad-{voice}.wav"));
        let mut wav = Vec::new();
        let data = (samples.len() * 2) as u32;
        wav.extend(b"RIFF");
        wav.extend((36 + data).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        for v in [16u32, 1 | (1 << 16), rate, rate * 2, 2 | (16 << 16)] {
            wav.extend(v.to_le_bytes());
        }
        wav.extend(b"data");
        wav.extend(data.to_le_bytes());
        for s in samples {
            wav.extend(((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
        }
        std::fs::write(&path, wav).unwrap();
        println!("  wrote {}", path.display());
    }
}
