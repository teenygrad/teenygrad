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

//! Vosk TTS against the reference tensors `scripts/vosk-reference.py` saves from ONNX Runtime.
//!
//! - `VOSK_MODELS`: where `vosk-convert.py` wrote the model (default `~/models/vosk`).
//! - `VOSK_REFERENCE`: the reference tensors (default `$VOSK_MODELS/reference`).
//! - `VOSK_MODEL` (default `vosk-model-tts-ru-0.9-multi`).
//!
//! Tests skip, saying so, when the model or references are missing.

#![cfg(feature = "vosk")]

use std::path::PathBuf;

use safetensors::SafeTensors;
use teeny_audio::speech::vosk::TextFrontEnd;

fn models() -> PathBuf {
    std::env::var("VOSK_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join("models/vosk")
        })
}

fn name() -> String {
    std::env::var("VOSK_MODEL").unwrap_or_else(|_| "vosk-model-tts-ru-0.9-multi".into())
}

fn reference_dir() -> PathBuf {
    std::env::var("VOSK_REFERENCE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| models().join("reference"))
        .join(name())
}

/// The model's front end and the reference manifest, or `None` (with a note) when missing.
fn setup() -> Option<(TextFrontEnd, serde_json::Value)> {
    let manifest = reference_dir().join("manifest.json");
    if !models().join(format!("{}.dictionary", name())).exists() || !manifest.exists() {
        eprintln!(
            "skipped: no Vosk model in {} or references in {}",
            models().display(),
            reference_dir().display()
        );
        return None;
    }
    let front = TextFrontEnd::open(&models(), &name()).expect("opening the front end");
    let manifest = serde_json::from_str(&std::fs::read_to_string(manifest).unwrap()).unwrap();
    Some((front, manifest))
}

fn i64s(t: &SafeTensors, name: &str) -> (Vec<i64>, Vec<usize>) {
    let v = t.tensor(name).unwrap_or_else(|_| panic!("no {name}"));
    (
        v.data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect(),
        v.shape().to_vec(),
    )
}

fn f32s(t: &SafeTensors, name: &str) -> (Vec<f32>, Vec<usize>) {
    let v = t.tensor(name).unwrap_or_else(|_| panic!("no {name}"));
    (
        v.data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        v.shape().to_vec(),
    )
}

#[test]
fn test_front_end_matches_vosk_tts() {
    let Some((front, manifest)) = setup() else {
        return;
    };
    // The text is the same for every speaker: speaker 0's file per sentence.
    for entry in manifest["entries"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["speaker"] == 0)
    {
        let text = entry["text"].as_str().unwrap();
        let bytes = std::fs::read(reference_dir().join(entry["file"].as_str().unwrap())).unwrap();
        let t = SafeTensors::deserialize(&bytes).unwrap();
        let got = front
            .encode(text)
            .unwrap_or_else(|e| panic!("{text}: {e:#}"));

        // The five id streams, [1, 5, T].
        let (ids, shape) = i64s(&t, "text.ids");
        let len = shape[2];
        assert_eq!(got.ids.len(), len, "{text}: phoneme count");
        for (p, row) in got.ids.iter().enumerate() {
            for (s, &id) in row.iter().enumerate() {
                assert_eq!(id, ids[s * len + p], "{text}: stream {s}, phoneme {p}");
            }
        }

        // ruBert's tokens.
        let (tokens, _) = i64s(&t, "bert.input_ids");
        let got_tokens: Vec<i64> = got.bert_tokens.iter().map(|&t| t as i64).collect();
        assert_eq!(got_tokens, tokens, "{text}: WordPiece tokens");

        // Each phoneme's word vector, [1, 768, T], picked from ruBert's output by our word map.
        // `bert.words` comes from vosk-tts's own (optimized) ruBert session and `bert.out` from an
        // unoptimized one, so they agree to float rounding, not bit for bit.
        let (out, _) = f32s(&t, "bert.out");
        let (words, _) = f32s(&t, "bert.words");
        for p in 0..len {
            let token = got.word_tokens[got.phoneme_word[p]];
            for d in 0..768 {
                let (a, b) = (out[token * 768 + d], words[d * len + p]);
                assert!(
                    (a - b).abs() <= 1e-5 * (1.0 + b.abs()),
                    "{text}: phoneme {p}'s word vector: {a} vs {b}"
                );
            }
        }
        println!(
            "{text}: {len} phonemes, {} tokens, {} words: match",
            tokens.len(),
            got.word_tokens.len()
        );
    }
}

#[test]
fn test_front_end_matches_vosk_tts_on_more_text() {
    let Some((front, _)) = setup() else { return };
    let path = reference_dir().join("front_end.json");
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in &cases {
        let text = case["text"].as_str().unwrap();
        let got = front.encode(text);
        let Some(want) = case["ids"].as_array() else {
            // vosk-tts raised on this text; so must we.
            assert!(
                got.is_err(),
                "{text}: vosk-tts fails ({}), the port encodes it",
                case["error"]
            );
            continue;
        };
        let got = got.unwrap_or_else(|e| panic!("{text}: {e:#}"));
        let want: Vec<[i64; 5]> = want
            .iter()
            .map(|p| {
                let v: Vec<i64> = p
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_i64().unwrap())
                    .collect();
                [v[0], v[1], v[2], v[3], v[4]]
            })
            .collect();
        assert_eq!(got.ids, want, "{text}: ids");
        let tokens: Vec<u32> = case["bert_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(got.bert_tokens, tokens, "{text}: WordPiece tokens");
    }
    println!("{} texts match vosk-tts", cases.len());
}

#[test]
fn test_front_end_refuses_latin_text_by_name() {
    let Some((front, _)) = setup() else { return };
    let err = front.encode("альбом qwzxv").unwrap_err().to_string();
    assert!(err.contains("Russian only"), "{err}");
}

/// ruBert on the GPU against ONNX Runtime, stage by stage: the embeddings' LayerNorm and each layer.
/// Needs `--features vosk,piper,x86` (or another backend).
#[cfg(all(feature = "piper", any(feature = "cuda", feature = "x86")))]
#[test]
fn test_bert_matches_onnx_runtime() {
    use teeny_audio::speech::vosk::Bert;
    use teeny_runtime as runtime;
    let Some((_, manifest)) = setup() else { return };
    let device = runtime::open().expect("opening the device");
    let start = std::time::Instant::now();
    let mut bert = Bert::open(&device, &models(), &name(), 256).expect("compiling ruBert");
    println!(
        "ruBert: {} layers, compiled and loaded in {:.1}s",
        bert.weights.layers,
        start.elapsed().as_secs_f32()
    );
    let mut worst_all = 0.0f32;
    for entry in manifest["entries"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["speaker"] == 0)
    {
        let bytes = std::fs::read(reference_dir().join(entry["file"].as_str().unwrap())).unwrap();
        let t = SafeTensors::deserialize(&bytes).unwrap();
        let (tokens, _) = i64s(&t, "bert.input_ids");
        let tokens: Vec<u32> = tokens.iter().map(|&v| v as u32).collect();
        let got = bert.run_all(&device, &tokens).expect("running ruBert");
        let mut stages = vec!["bert.emb".to_string()];
        stages.extend((0..bert.weights.layers).map(|i| format!("bert.layer{i}")));
        let mut line = String::new();
        for (stage, got) in stages.iter().zip(&got) {
            let (want, _) = f32s(&t, stage);
            assert_eq!(got.len(), want.len(), "{stage}: length");
            let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
            let err = got
                .iter()
                .zip(&want)
                .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()))
                / scale;
            line += &format!(" {err:.1e}");
            worst_all = worst_all.max(err);
            assert!(err < 1e-3, "{}: {stage} is off by {err:.2e}", entry["text"]);
        }
        // Speed: the sentence again, timed.
        let start = std::time::Instant::now();
        let out = bert.run(&device, &tokens).unwrap();
        let ms = start.elapsed().as_secs_f32() * 1000.0;
        assert_eq!(out, got[got.len() - 1]);
        println!("{} tokens: worst per stage{line}; {ms:.1} ms", tokens.len());
    }
    println!("ruBert matches ONNX Runtime: worst {worst_all:.2e}");
}

/// `[1, C, T]` (as the reference stores stages) to `[T, C]`.
#[cfg(all(feature = "piper", any(feature = "cuda", feature = "x86")))]
fn time_major(v: &[f32], c: usize) -> Vec<f32> {
    let t = v.len() / c;
    (0..t)
        .flat_map(|p| (0..c).map(move |d| v[d * t + p]))
        .collect()
}

#[cfg(all(feature = "piper", any(feature = "cuda", feature = "x86")))]
fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length");
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()))
        / scale
}

/// The encoder and duration predictor on the GPU against ONNX Runtime, every sentence and speaker:
/// the prior per phoneme, the durations before rounding, the rounded durations (exactly), and the
/// prior expanded to frames.
#[cfg(all(feature = "piper", any(feature = "cuda", feature = "x86")))]
#[test]
fn test_encoder_matches_onnx_runtime() {
    use teeny_audio::speech::vosk::{VoskEncoder, expand};
    use teeny_runtime as runtime;
    let Some((_, manifest)) = setup() else { return };
    let device = runtime::open().expect("opening the device");
    let start = std::time::Instant::now();
    let mut enc =
        VoskEncoder::open(&device, &models(), &name(), 512).expect("compiling the encoder");
    println!(
        "encoder: {:?}, compiled and loaded in {:.1}s",
        enc.cfg,
        start.elapsed().as_secs_f32()
    );
    let h = enc.cfg.hidden;
    let (mut worst_mu, mut worst_raw) = (0.0f32, 0.0f32);
    for entry in manifest["entries"].as_array().unwrap() {
        let bytes = std::fs::read(reference_dir().join(entry["file"].as_str().unwrap())).unwrap();
        let t = SafeTensors::deserialize(&bytes).unwrap();
        let (ids, shape) = i64s(&t, "text.ids");
        let len = shape[2];
        let ids: Vec<[i64; 5]> = (0..len)
            .map(|p| core::array::from_fn(|s| ids[s * len + p]))
            .collect();
        let words = time_major(&f32s(&t, "bert.words").0, 768);
        let sid = entry["speaker"].as_u64().unwrap() as usize;
        let start = std::time::Instant::now();
        let got = enc
            .run(&device, &ids, &words, sid, 1.0)
            .expect("running the encoder");
        let ms = start.elapsed().as_secs_f32() * 1000.0;

        let mu_err = worst(&got.mu, &time_major(&f32s(&t, "enc.out").0, h));
        let raw_err = worst(&got.raw, &f32s(&t, "dp.raw").0);
        let want_d: Vec<usize> = f32s(&t, "dp.durations")
            .0
            .iter()
            .map(|&d| d as usize)
            .collect();
        let near_half = got
            .raw
            .iter()
            .zip(&want_d)
            .filter(|(r, _)| (r.fract() - 0.5).abs() < 1e-3)
            .count();
        assert_eq!(
            got.durations, want_d,
            "{} speaker {sid}: durations (raw off by {raw_err:.1e})",
            entry["text"]
        );
        let frames = expand(&got.mu, h, &got.durations);
        let mu_frames_err = worst(&frames, &time_major(&f32s(&t, "align.mu").0, h));
        println!(
            "sentence {} speaker {sid}: {len} phonemes, {} frames; mu {mu_err:.1e}, raw durations {raw_err:.1e}, frames {mu_frames_err:.1e}{}; {ms:.1} ms",
            entry["sentence"],
            frames.len() / h,
            if near_half > 0 {
                format!(", {near_half} near a rounding tie")
            } else {
                String::new()
            }
        );
        assert!(
            mu_err < 1e-4 && raw_err < 1e-4 && mu_frames_err < 1e-4,
            "{} speaker {sid}",
            entry["text"]
        );
        worst_mu = worst_mu.max(mu_err.max(mu_frames_err));
        worst_raw = worst_raw.max(raw_err);
    }
    println!(
        "encoder matches ONNX Runtime: mu {worst_mu:.2e}, raw durations {worst_raw:.2e}, rounded durations exactly"
    );
}

/// The flow-matching decoder on the GPU against ONNX Runtime, every sentence and speaker, from the
/// reference prior at noise 0: the first guided velocity, the Euler states after steps 1, 5 and 10,
/// and the mel.
#[cfg(all(feature = "piper", any(feature = "cuda", feature = "x86")))]
#[test]
fn test_decoder_matches_onnx_runtime() {
    use teeny_audio::speech::vosk::VoskDecoder;
    use teeny_runtime as runtime;
    let Some((_, manifest)) = setup() else { return };
    let device = runtime::open().expect("opening the device");
    let start = std::time::Instant::now();
    let mut dec =
        VoskDecoder::open(&device, &models(), &name(), 1024).expect("compiling the decoder");
    println!(
        "decoder: {} blocks, {} steps, compiled and loaded in {:.1}s",
        dec.cfg.blocks,
        dec.cfg.dt.len(),
        start.elapsed().as_secs_f32()
    );
    let (p, m) = (dec.cfg.prior, dec.cfg.mel);
    let rate = manifest["sample_rate"].as_f64().unwrap() as f32;
    let mut worst_all = 0.0f32;
    for entry in manifest["entries"].as_array().unwrap() {
        let bytes = std::fs::read(reference_dir().join(entry["file"].as_str().unwrap())).unwrap();
        let t = SafeTensors::deserialize(&bytes).unwrap();
        let mu = time_major(&f32s(&t, "align.mu").0, p);
        let mel_ref = time_major(&f32s(&t, "mel").0, m);
        let frames = mel_ref.len() / m;
        let sid = entry["speaker"].as_u64().unwrap() as usize;
        let start = std::time::Instant::now();
        let got = dec
            .run(&device, &mu, frames, &vec![0.0; frames * m], sid)
            .expect("running the decoder");
        let secs = start.elapsed().as_secs_f32();
        // The reference's decoder states are padded; compare the real frames.
        let cut = |name: &str| time_major(&f32s(&t, name).0, m)[..frames * m].to_vec();
        let mut line = String::new();
        let mut checks = vec![("v0", worst(&got.v0, &cut("dec.v0")))];
        for k in [0, 4, 9] {
            checks.push((
                ["step1", "step5", "step10"][[0, 4, 9].iter().position(|&x| x == k).unwrap()],
                worst(&got.states[k], &cut(&format!("dec.step{k}"))),
            ));
        }
        checks.push(("mel", worst(&got.mel, &mel_ref)));
        for (what, err) in &checks {
            line += &format!(" {what} {err:.1e}");
            worst_all = worst_all.max(*err);
        }
        let audio = frames as f32 * 256.0 / rate;
        println!(
            "sentence {} speaker {sid}: {frames} frames ({audio:.2}s audio);{line}; {:.0} ms, {:.1}x realtime",
            entry["sentence"],
            secs * 1000.0,
            audio / secs
        );
        assert!(
            checks.iter().all(|(_, e)| *e < 1e-3),
            "{} speaker {sid}:{line}",
            entry["text"]
        );
    }
    println!("decoder matches ONNX Runtime: worst {worst_all:.2e}");
}

/// Fewer Euler steps: how far the mel moves from the 10-step result, and how much faster it is.
/// Informational (the listening test comes with the vocoder); asserts only that 10 equal steps
/// computed from the formula reproduce the export's schedule.
#[cfg(all(feature = "piper", any(feature = "cuda", feature = "x86")))]
#[test]
fn test_decoder_step_counts() {
    use teeny_audio::speech::vosk::VoskDecoder;
    use teeny_audio::speech::vosk::decoder::time_embedding;
    use teeny_runtime as runtime;
    let Some((_, manifest)) = setup() else { return };
    let device = runtime::open().expect("opening the device");
    let mut dec =
        VoskDecoder::open(&device, &models(), &name(), 1024).expect("compiling the decoder");
    let (p, m) = (dec.cfg.prior, dec.cfg.mel);
    // The formula against the export's constants.
    let ck = teeny_audio::speech::vosk::Checkpoint::open(&models(), &name()).unwrap();
    let temb = ck.tensor("matcha.decoder.time_emb").unwrap();
    let dim = temb.len() / dec.cfg.dt.len();
    for k in 0..dec.cfg.dt.len() {
        let got = time_embedding(k as f32 / dec.cfg.dt.len() as f32, dim);
        let err = got
            .iter()
            .zip(&temb[k * dim..])
            .fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
        assert!(err < 2e-4, "time embedding {k}: off by {err}");
    }
    let entry = manifest["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["sentence"] == 1 && e["speaker"] == 0)
        .unwrap();
    let bytes = std::fs::read(reference_dir().join(entry["file"].as_str().unwrap())).unwrap();
    let t = SafeTensors::deserialize(&bytes).unwrap();
    let mu = time_major(&f32s(&t, "align.mu").0, p);
    let mel_ref = time_major(&f32s(&t, "mel").0, m);
    let frames = mel_ref.len() / m;
    let x0 = vec![0.0; frames * m];
    for steps in [10, 8, 6, 5, 4, 3, 2] {
        dec.set_steps(steps).unwrap();
        dec.run(&device, &mu, frames, &x0, 0).unwrap(); // warm
        let start = std::time::Instant::now();
        let got = dec.run(&device, &mu, frames, &x0, 0).unwrap();
        let ms = start.elapsed().as_secs_f32() * 1000.0;
        let rms = (got
            .mel
            .iter()
            .zip(&mel_ref)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / mel_ref.len() as f32)
            .sqrt();
        println!(
            "steps {steps:2}: mel rms off the 10-step reference {rms:.4} (worst rel {:.1e}); {ms:.0} ms for {:.2}s audio",
            worst(&got.mel, &mel_ref),
            frames as f32 * 256.0 / 22050.0
        );
    }
}

/// Vocos on the GPU against ONNX Runtime: the reference mel to audio, every sentence and speaker.
#[cfg(all(feature = "piper", any(feature = "cuda", feature = "x86")))]
#[test]
fn test_vocoder_matches_onnx_runtime() {
    use teeny_audio::speech::vosk::VoskVocoder;
    use teeny_runtime as runtime;
    let Some((_, manifest)) = setup() else { return };
    let device = runtime::open().expect("opening the device");
    let start = std::time::Instant::now();
    let mut voc =
        VoskVocoder::open(&device, &models(), &name(), 1024).expect("compiling the vocoder");
    println!(
        "vocoder: compiled and loaded in {:.1}s",
        start.elapsed().as_secs_f32()
    );
    let mut worst_all = 0.0f32;
    for entry in manifest["entries"].as_array().unwrap() {
        let bytes = std::fs::read(reference_dir().join(entry["file"].as_str().unwrap())).unwrap();
        let t = SafeTensors::deserialize(&bytes).unwrap();
        let mel = time_major(&f32s(&t, "mel").0, voc.mel);
        let (want, _) = f32s(&t, "audio");
        let start = std::time::Instant::now();
        let got = voc.run(&device, &mel).expect("running the vocoder");
        let ms = start.elapsed().as_secs_f32() * 1000.0;
        let err = worst(&got, &want);
        // Error power against signal power: the phase is an angle, so a 1e-6 relative error in a
        // large one moves a sample by more; what matters is that it is far below hearing.
        let noise: f64 = got
            .iter()
            .zip(&want)
            .map(|(g, w)| ((g - w) as f64).powi(2))
            .sum();
        let signal: f64 = want.iter().map(|w| (*w as f64).powi(2)).sum();
        let snr = 10.0 * (signal / noise.max(1e-30)).log10();
        println!(
            "sentence {} speaker {}: {} samples; worst {err:.1e} of peak, SNR {snr:.0} dB; {ms:.0} ms",
            entry["sentence"],
            entry["speaker"],
            got.len()
        );
        assert!(
            err < 5e-3 && snr > 70.0,
            "{} speaker {}: worst {err:.2e}, SNR {snr:.0} dB",
            entry["text"],
            entry["speaker"]
        );
        worst_all = worst_all.max(err);
    }
    println!("vocoder matches ONNX Runtime: worst {worst_all:.2e}");
}

/// The whole voice from text, against ONNX Runtime's audio at noise 0, every sentence and speaker;
/// then each speaker at the default noise to WAV files for listening (in `VOSK_SAMPLES`, if set).
#[cfg(all(feature = "piper", any(feature = "cuda", feature = "x86")))]
#[test]
fn test_voice_end_to_end() {
    use teeny_audio::speech::vosk::normalize::normalize;
    use teeny_audio::speech::vosk::{VoskLimits, VoskSynthesis, VoskVoice};
    use teeny_runtime as runtime;
    let Some((_, manifest)) = setup() else { return };
    let device = runtime::open().expect("opening the device");
    let start = std::time::Instant::now();
    let mut voice = VoskVoice::open(&device, &models(), &name(), VoskLimits::default())
        .expect("opening the voice");
    println!("voice: opened in {:.1}s", start.elapsed().as_secs_f32());
    for entry in manifest["entries"].as_array().unwrap() {
        let bytes = std::fs::read(reference_dir().join(entry["file"].as_str().unwrap())).unwrap();
        let t = SafeTensors::deserialize(&bytes).unwrap();
        let (want, _) = f32s(&t, "audio");
        let s = VoskSynthesis {
            speaker: entry["speaker"].as_u64().unwrap() as usize,
            noise_level: 0.0,
            ..Default::default()
        };
        let start = std::time::Instant::now();
        let got = voice
            .synthesize(&device, entry["text"].as_str().unwrap(), &s)
            .expect("synthesizing");
        let secs = start.elapsed().as_secs_f32();
        assert_eq!(got.len(), want.len(), "{}: samples", entry["text"]);
        let noise: f64 = got
            .iter()
            .zip(&want)
            .map(|(g, w)| ((g - w) as f64).powi(2))
            .sum();
        let signal: f64 = want.iter().map(|w| (*w as f64).powi(2)).sum();
        let snr = 10.0 * (signal / noise.max(1e-30)).log10();
        let audio = got.len() as f32 / voice.sample_rate as f32;
        println!(
            "sentence {} speaker {}: {audio:.2}s audio, SNR {snr:.0} dB against ONNX Runtime; {:.0} ms, {:.1}x realtime",
            entry["sentence"],
            entry["speaker"],
            secs * 1000.0,
            audio / secs
        );
        // Each stage matches to 1e-5 or better; through all five the error compounds to 50-95 dB.
        // The low end is a short sentence that is mostly silence ("Раз, два, три."), so little
        // signal against the same error; 45 dB leaves room for ONNX Runtime versions to differ.
        assert!(
            snr > 45.0,
            "{} speaker {}: SNR {snr:.0} dB",
            entry["text"],
            entry["speaker"]
        );
    }
    let Some(dir) = std::env::var_os("VOSK_SAMPLES").map(PathBuf::from) else {
        return;
    };
    std::fs::create_dir_all(&dir).unwrap();
    let text = normalize(
        "Нашёл кое-что интересное. По свежим подборкам этого года выделяют альбомы Канье Уэста, новую пластинку Би-Ти-Эс, а ещё много хорошего в инди-сцене. Сервер слушает порт 8880, версия 1.5.",
    );
    for speaker in 0..voice.speakers() {
        let mut all = Vec::new();
        let start = std::time::Instant::now();
        for (i, sentence) in teeny_audio::speech::vosk::normalize::sentences(&text, 220)
            .iter()
            .enumerate()
        {
            let s = VoskSynthesis {
                speaker,
                seed: i as u64 + 1,
                ..Default::default()
            };
            all.extend(
                voice
                    .synthesize(&device, sentence, &s)
                    .expect("synthesizing"),
            );
            all.extend(std::iter::repeat_n(0.0, voice.sample_rate as usize / 4));
        }
        let secs = start.elapsed().as_secs_f32();
        let pcm: Vec<u8> = all
            .iter()
            .flat_map(|v| ((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
            .collect();
        let mut wav = Vec::new();
        let rate = voice.sample_rate;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        for v in [1u16, 1] {
            wav.extend_from_slice(&v.to_le_bytes());
        }
        for v in [rate, rate * 2] {
            wav.extend_from_slice(&v.to_le_bytes());
        }
        for v in [2u16, 16] {
            wav.extend_from_slice(&v.to_le_bytes());
        }
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(&pcm);
        let path = dir.join(format!("vosk-teenygrad-speaker{speaker}.wav"));
        std::fs::write(&path, wav).unwrap();
        println!(
            "speaker {speaker}: {:.1}s audio in {secs:.2}s -> {}",
            all.len() as f32 / rate as f32,
            path.display()
        );
    }
}
