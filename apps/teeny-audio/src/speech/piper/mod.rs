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

//! Piper voices (VITS, <https://github.com/OHF-Voice/piper1-gpl>) on teenygrad's kernels.
//!
//! A voice is a converted checkpoint (`apps/teeny-audio/scripts/piper-convert.py`):
//! `<voice>.safetensors` plus `<voice>.json`. Activations are time-major, `[T, C]`.
//!
//! The port goes stage by stage, each checked against ONNX Runtime's tensors
//! (`scripts/piper-reference.py`): the HiFi-GAN decoder ([`decoder`]), the reverse flow ([`flow`]) and the text encoder
//! ([`encoder`]).

pub mod align;
pub mod decoder;
pub mod duration;
pub mod encoder;
#[cfg(feature = "espeak")]
pub mod espeak;
pub mod flow;
pub mod kernels;
pub mod model;
pub mod speech;
pub mod weights;

pub use model::{Limits, PiperVoice, Synthesis};
pub use speech::{Phonemizer, PiperSpeech};
#[cfg(feature = "espeak")]
pub use espeak::EspeakNg;
