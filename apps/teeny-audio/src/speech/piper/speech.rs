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

//! [`PiperSpeech`]: Piper voices as a [`SpeechModel`].
//!
//! The device and the compiled graphs belong to one worker thread; requests reach it over
//! a channel, and each sentence's samples come back a decoded chunk at a time, so a reply
//! starts playing after its first chunk (64 frames, 0.74 s of audio).
//!
//! Text becomes phonemes through a [`Phonemizer`]. Piper voices were trained on espeak-ng's
//! IPA, clause by clause with the clause's punctuation kept, so a phonemizer must produce
//! exactly that for the voice to sound right.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};

use futures::channel::mpsc as stream_mpsc;
use futures::future::BoxFuture;

use super::model::{Limits, PiperVoice};
use crate::speech::{
    SpeechCapabilities, SpeechEvent, SpeechModel, SpeechRequest, SpeechStream, SpeechStyle,
    SpeechUsage,
};
use crate::{Error, ModelInfo, Result};

/// Text to phonemes, grouped by sentence: each phoneme one NFD codepoint, as Piper's
/// `phonemize_espeak` produces them.
pub trait Phonemizer: Send + Sync + 'static {
    /// `espeak_voice` is the voice config's `espeak.voice` (`ru`, `en-us`).
    fn phonemize(&self, espeak_voice: &str, text: &str) -> anyhow::Result<Vec<Vec<String>>>;
}

/// One request for the worker.
struct Job {
    voice: usize,
    sentences: Vec<Vec<String>>,
    speed: f32,
    style: SpeechStyle,
    reply: stream_mpsc::UnboundedSender<Result<SpeechEvent>>,
}

/// What the worker reports once its voices are open.
struct Opened {
    names: Vec<String>,
    espeak: Vec<String>,
    sample_rate: u32,
}

/// Piper voices on teenygrad, speaking OpenAI's speech API.
pub struct PiperSpeech {
    id: String,
    voices: Vec<String>,
    espeak: Vec<String>,
    sample_rate: u32,
    phonemizer: Arc<dyn Phonemizer>,
    jobs: Mutex<mpsc::Sender<Job>>,
}

impl PiperSpeech {
    pub const MODEL_ID: &'static str = "piper";

    /// Opens the converted voices `names` in `dir` on the build's backend and compiles them;
    /// blocks until they are ready. The first voice is the default. All must share a rate.
    pub fn load(
        dir: PathBuf,
        names: Vec<String>,
        limits: Limits,
        phonemizer: Arc<dyn Phonemizer>,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(!names.is_empty(), "no voices to open");
        let (jobs, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<anyhow::Result<Opened>>();
        std::thread::Builder::new()
            .name("piper".into())
            .spawn(move || {
                let device = match runtime_open() {
                    Ok(d) => d,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let mut voices = Vec::new();
                for name in &names {
                    match PiperVoice::open(&device, &dir, name, limits) {
                        Ok(v) => voices.push(v),
                        Err(e) => {
                            let _ = ready_tx.send(Err(e.context(format!("opening voice {name}"))));
                            return;
                        }
                    }
                }
                let rate = voices[0].sample_rate;
                if let Some(v) = voices.iter().find(|v| v.sample_rate != rate) {
                    let _ = ready_tx.send(Err(anyhow::anyhow!(
                        "voice {} is {} Hz, not {rate}",
                        v.voice.name,
                        v.sample_rate
                    )));
                    return;
                }
                let _ = ready_tx.send(Ok(Opened {
                    names: names.clone(),
                    espeak: voices.iter().map(|v| v.espeak_voice.clone()).collect(),
                    sample_rate: rate,
                }));
                // Serve until every handle is dropped.
                while let Ok(job) = rx.recv() {
                    let voice = &mut voices[job.voice];
                    let mut s = voice.defaults;
                    s.length_scale /= job.speed;
                    // Slower speech also pauses between words: 0.1 s at 0.8, 0.25 s at 0.67.
                    s.word_pause = if job.speed < 1.0 {
                        (1.0 / job.speed - 1.0) * 0.5
                    } else {
                        0.0
                    };
                    let style = job.style;
                    s.noise_scale = style.noise_scale.unwrap_or(s.noise_scale);
                    s.noise_w = style.noise_w.unwrap_or(s.noise_w);
                    s.word_pause = style.word_pause.unwrap_or(s.word_pause);
                    let (mut phonemes, mut samples) = (0u32, 0u32);
                    for (i, sentence) in job.sentences.iter().enumerate() {
                        let ids = voice.phoneme_ids(sentence);
                        s.seed = i as u64;
                        // Each decoded chunk goes out as it is made.
                        let mut listening = true;
                        let done = voice.synthesize_ids_chunked(&device, &ids, &s, |audio| {
                            samples += audio.len() as u32;
                            listening = job
                                .reply
                                .unbounded_send(Ok(SpeechEvent::Samples(audio.to_vec())))
                                .is_ok();
                            listening
                        });
                        phonemes += sentence.len() as u32;
                        if let Err(e) = done {
                            let _ = job
                                .reply
                                .unbounded_send(Err(Error::Inference(format!("{e:#}"))));
                            break;
                        }
                        if !listening {
                            break; // the listener left
                        }
                    }
                    let _ = job.reply.unbounded_send(Ok(SpeechEvent::Done(SpeechUsage {
                        input_tokens: phonemes,
                        output_tokens: samples,
                    })));
                }
            })?;
        let opened = ready_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("the piper worker stopped while opening"))??;
        Ok(Self {
            id: Self::MODEL_ID.to_string(),
            voices: opened.names,
            espeak: opened.espeak,
            sample_rate: opened.sample_rate,
            phonemizer,
            jobs: Mutex::new(jobs),
        })
    }
}

fn runtime_open<'a>() -> anyhow::Result<teeny_runtime::Device<'a>> {
    teeny_runtime::open()
}

impl SpeechModel for PiperSpeech {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: self.id.clone(),
            created: 0,
            owned_by: "teenygrad".to_owned(),
        }
    }

    fn capabilities(&self) -> SpeechCapabilities {
        SpeechCapabilities {
            voices: self.voices.clone(),
            speed: (0.25, 4.0),
            instructions: false,
            streaming: true,
            max_input_chars: 4096,
            sample_rate: self.sample_rate,
        }
    }

    fn speak(&self, request: SpeechRequest) -> BoxFuture<'_, Result<SpeechStream>> {
        Box::pin(async move {
            let voice = self
                .voices
                .iter()
                .position(|v| *v == request.voice)
                .unwrap_or(0);
            let sentences = self
                .phonemizer
                .phonemize(&self.espeak[voice], &request.input)
                .map_err(|e| Error::Inference(format!("phonemizing: {e:#}")))?;
            let (reply, events) = stream_mpsc::unbounded();
            self.jobs
                .lock()
                .map_err(|_| Error::Inference("the piper worker's queue is poisoned".into()))?
                .send(Job {
                    voice,
                    sentences,
                    speed: request.speed,
                    style: request.style,
                    reply,
                })
                .map_err(|_| Error::Inference("the piper worker has stopped".into()))?;
            let stream: SpeechStream = Box::pin(events);
            Ok(stream)
        })
    }
}
