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

//! [`VoskSpeech`]: Vosk's speakers as a [`SpeechModel`], voices `ru_RU-vosk-0` .. `ru_RU-vosk-4`.
//!
//! As with Piper, one worker thread owns the device and the compiled graphs; each sentence's
//! audio goes out as soon as it is made. Request options: `speed` is the speech rate,
//! `style.noise_scale` the flow's noise level (default 0.8); `noise_w` and `word_pause` have no
//! Vosk counterpart and are ignored. `VOSK_STEPS` sets the decoder's Euler steps (default 10).

use std::path::PathBuf;
use std::sync::{Mutex, mpsc};

use futures::channel::mpsc as stream_mpsc;
use futures::future::BoxFuture;

use super::normalize::{normalize, sentences};
use super::voice::{VoskLimits, VoskSynthesis, VoskVoice};
use crate::speech::{
    SpeechCapabilities, SpeechEvent, SpeechModel, SpeechRequest, SpeechStream, SpeechStyle,
    SpeechUsage,
};
use crate::{Error, ModelInfo, Result};

/// The longest piece of text one pass synthesizes, in characters: well inside the graphs' limits.
const MAX_SENTENCE_CHARS: usize = 220;

struct Job {
    speaker: usize,
    sentences: Vec<String>,
    speed: f32,
    style: SpeechStyle,
    reply: stream_mpsc::UnboundedSender<Result<SpeechEvent>>,
}

/// Vosk on teenygrad, speaking OpenAI's speech API.
pub struct VoskSpeech {
    voices: Vec<String>,
    sample_rate: u32,
    jobs: Mutex<mpsc::Sender<Job>>,
}

impl VoskSpeech {
    pub const MODEL_ID: &'static str = "vosk";

    /// The voice name of speaker `i`.
    pub fn voice_name(i: usize) -> String {
        format!("ru_RU-vosk-{i}")
    }

    /// Opens the converted model `name` in `dir` on the build's backend and compiles it; blocks
    /// until ready. `default_speaker` comes first in the voice list.
    pub fn load(
        dir: PathBuf,
        name: String,
        limits: VoskLimits,
        default_speaker: usize,
    ) -> anyhow::Result<Self> {
        let (jobs, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<anyhow::Result<(usize, u32)>>();
        std::thread::Builder::new()
            .name("vosk".into())
            .spawn(move || {
                let device = match teeny_runtime::open() {
                    Ok(d) => d,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let mut voice = match VoskVoice::open(&device, &dir, &name, limits) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.context(format!("opening {name}"))));
                        return;
                    }
                };
                if let Some(steps) = std::env::var("VOSK_STEPS")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    && let Err(e) = voice.decoder.set_steps(steps)
                {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
                let _ = ready_tx.send(Ok((voice.speakers(), voice.sample_rate)));
                while let Ok(job) = rx.recv() {
                    let mut s = VoskSynthesis {
                        speaker: job.speaker,
                        speech_rate: job.speed,
                        ..Default::default()
                    };
                    s.noise_level = job.style.noise_scale.unwrap_or(s.noise_level);
                    let (mut chars, mut samples) = (0u32, 0u32);
                    for (i, sentence) in job.sentences.iter().enumerate() {
                        s.seed = i as u64 + 1;
                        let audio = match voice.synthesize(&device, sentence, &s) {
                            Ok(a) => a,
                            Err(e) => {
                                let _ = job.reply.unbounded_send(Err(Error::Inference(format!(
                                    "{sentence}: {e:#}"
                                ))));
                                break;
                            }
                        };
                        chars += sentence.chars().count() as u32;
                        samples += audio.len() as u32;
                        if job
                            .reply
                            .unbounded_send(Ok(SpeechEvent::Samples(audio)))
                            .is_err()
                        {
                            break; // the listener left
                        }
                    }
                    let _ = job.reply.unbounded_send(Ok(SpeechEvent::Done(SpeechUsage {
                        input_tokens: chars,
                        output_tokens: samples,
                    })));
                }
            })?;
        let (speakers, sample_rate) = ready_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("the vosk worker stopped while opening"))??;
        anyhow::ensure!(
            default_speaker < speakers,
            "speaker {default_speaker}: the model has {speakers}"
        );
        let mut voices: Vec<String> = (0..speakers).map(Self::voice_name).collect();
        voices.swap(0, default_speaker);
        Ok(Self {
            voices,
            sample_rate,
            jobs: Mutex::new(jobs),
        })
    }
}

impl SpeechModel for VoskSpeech {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: Self::MODEL_ID.to_owned(),
            created: 0,
            owned_by: "teenygrad".to_owned(),
        }
    }

    fn capabilities(&self) -> SpeechCapabilities {
        SpeechCapabilities {
            voices: self.voices.clone(),
            speed: (0.5, 2.0),
            instructions: false,
            streaming: true,
            max_input_chars: 4096,
            sample_rate: self.sample_rate,
        }
    }

    fn speak(&self, request: SpeechRequest) -> BoxFuture<'_, Result<SpeechStream>> {
        Box::pin(async move {
            let voice = if self.voices.contains(&request.voice) {
                &request.voice
            } else {
                &self.voices[0]
            };
            let speaker: usize = voice
                .rsplit('-')
                .next()
                .and_then(|n| n.parse().ok())
                .unwrap_or(0);
            let sentences = sentences(&normalize(&request.input), MAX_SENTENCE_CHARS);
            let (reply, events) = stream_mpsc::unbounded();
            self.jobs
                .lock()
                .map_err(|_| Error::Inference("the vosk worker's queue is poisoned".into()))?
                .send(Job {
                    speaker,
                    sentences,
                    speed: request.speed,
                    style: request.style,
                    reply,
                })
                .map_err(|_| Error::Inference("the vosk worker has stopped".into()))?;
            let stream: SpeechStream = Box::pin(events);
            Ok(stream)
        })
    }
}
