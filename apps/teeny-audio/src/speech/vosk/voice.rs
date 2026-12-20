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

//! [`VoskVoice`]: the whole model on one device, text to audio for one sentence.
//!
//! ```text
//! text -> normalize -> front end (5 id streams, WordPiece tokens)
//!      -> ruBert -> each phoneme's word vector
//!      -> encoder (prior per phoneme, durations) -> expand to frames
//!      -> flow-matching decoder (from noise * noise_level) -> mel -> Vocos -> 22,050 Hz audio
//! ```

use std::path::Path;

use anyhow::{Context, Result, ensure};
use teeny_runtime as runtime;

use super::bert::Bert;
use super::decoder::VoskDecoder;
use super::encoder::{VoskEncoder, expand};
use super::text::TextFrontEnd;
use super::vocoder::VoskVocoder;

/// The longest sentence each graph is compiled for.
#[derive(Clone, Copy, Debug)]
pub struct VoskLimits {
    pub tokens: usize,
    pub phonemes: usize,
    /// Mel frames (86 a second): 2048 is 23.8 s.
    pub frames: usize,
}

impl Default for VoskLimits {
    fn default() -> Self {
        Self {
            tokens: 512,
            phonemes: 512,
            frames: 2048,
        }
    }
}

/// How to speak.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoskSynthesis {
    pub speaker: usize,
    /// Above 1 is faster.
    pub speech_rate: f32,
    /// The flow's starting noise (vosk-tts's `noise_level`, 0.8): 0 is flat and deterministic.
    pub noise_level: f32,
    pub seed: u64,
}

impl Default for VoskSynthesis {
    fn default() -> Self {
        Self {
            speaker: 0,
            speech_rate: 1.0,
            noise_level: 0.8,
            seed: 0,
        }
    }
}

/// Gaussian noise from a seed (xorshift64*, Box-Muller).
struct Normal(u64);

impl Normal {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn sample(&mut self) -> f32 {
        let (u, v) = (self.uniform(), self.uniform());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }
}

/// Vosk on a device.
pub struct VoskVoice<'d> {
    pub front: TextFrontEnd,
    pub bert: Bert<'d>,
    pub encoder: VoskEncoder<'d>,
    pub decoder: VoskDecoder<'d>,
    pub vocoder: VoskVocoder<'d>,
    pub sample_rate: u32,
}

impl<'d> VoskVoice<'d> {
    /// Opens `<dir>/<name>` (converted by `vosk-convert.py`) and compiles its graphs.
    pub fn open(
        device: &runtime::Device<'d>,
        dir: &Path,
        name: &str,
        limits: VoskLimits,
    ) -> Result<Self> {
        let front = TextFrontEnd::open(dir, name).context("opening the front end")?;
        let bert = Bert::open(device, dir, name, limits.tokens)?;
        let encoder = VoskEncoder::open(device, dir, name, limits.phonemes)?;
        let decoder = VoskDecoder::open(device, dir, name, limits.frames)?;
        let vocoder = VoskVocoder::open(device, dir, name, limits.frames)?;
        let config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{name}.json")))?)?;
        let sample_rate = config["audio"]["sample_rate"].as_u64().unwrap_or(22050) as u32;
        Ok(Self {
            front,
            bert,
            encoder,
            decoder,
            vocoder,
            sample_rate,
        })
    }

    pub fn speakers(&self) -> usize {
        self.encoder.cfg.speakers
    }

    /// One sentence of front-end-ready text (see [`super::normalize`]) to audio.
    pub fn synthesize(
        &mut self,
        device: &runtime::Device<'d>,
        text: &str,
        s: &VoskSynthesis,
    ) -> Result<Vec<f32>> {
        let enc = self.front.encode(text)?;
        let words = self.bert.run(device, &enc.bert_tokens)?;
        let mut per_phoneme = Vec::with_capacity(enc.ids.len() * 768);
        for &w in &enc.phoneme_word {
            let t = enc.word_tokens[w];
            per_phoneme.extend_from_slice(&words[t * 768..(t + 1) * 768]);
        }
        let e = self
            .encoder
            .run(device, &enc.ids, &per_phoneme, s.speaker, s.speech_rate)?;
        let h = self.encoder.cfg.hidden;
        let frames: usize = e.durations.iter().sum();
        ensure!(
            frames <= self.decoder.max_frames,
            "the sentence is {frames} frames ({:.1} s); this voice was compiled for at most {}",
            frames as f32 * 256.0 / self.sample_rate as f32,
            self.decoder.max_frames
        );
        let mu = expand(&e.mu, h, &e.durations);
        let m = self.decoder.cfg.mel;
        let mut noise = Normal::new(s.seed);
        let x0: Vec<f32> = (0..frames * m)
            .map(|_| noise.sample() * s.noise_level)
            .collect();
        let mel = self.decoder.run(device, &mu, frames, &x0, s.speaker)?.mel;
        if frames < 2 {
            return Ok(Vec::new());
        }
        self.vocoder.run(device, &mel)
    }
}
