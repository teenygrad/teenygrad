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

//! Vosk TTS (vosk-model-tts-ru-0.9-multi): Russian speech from a dictionary and rules front end,
//! ruBert prosody vectors, a Matcha flow-matching decoder and a Vocos vocoder. Being ported to
//! teenygrad in phases (`vosk-teenygrad-plan.md`); so far the text front end and, with `piper` and a
//! backend, ruBert, the encoder with its durations and the
//! flow-matching decoder.

#[cfg(feature = "piper")]
pub mod bert;
#[cfg(feature = "piper")]
pub mod decoder;
#[cfg(feature = "piper")]
pub mod encoder;
pub mod text;

#[cfg(feature = "piper")]
pub use bert::{Bert, BertWeights};
#[cfg(feature = "piper")]
pub use decoder::{Decoded, VoskDecoder};
#[cfg(feature = "piper")]
pub use encoder::{Checkpoint, VoskEncoder, expand};

pub use text::{Dictionary, Encoded, TextFrontEnd, WordPiece};
