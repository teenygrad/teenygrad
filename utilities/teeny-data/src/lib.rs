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

//! Data loading for [teenygrad](https://teenygrad.org): model checkpoints from the Hugging
//! Face hub ([`hub`]), converted once and cached ([`convert`]), memory-mapped `safetensors`
//! ([`safetensors`]), with the `gguf` feature GGUF files and CPU decoders for GGML's block
//! quantisations ([`gguf`]), and, with the `dataset` feature, CSV datasets over HTTP.

#![warn(missing_docs)]

pub mod convert;
#[cfg(feature = "dataset")]
pub mod dataset;
/// Error types.
pub mod error;
#[cfg(feature = "gguf")]
pub mod gguf;
pub mod hub;
pub mod safetensors;
