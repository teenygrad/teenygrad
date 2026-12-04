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

//! GigaChat4 (ai-sage/GigaChat4-37B-A4B): a 37B mixture-of-experts model (4B active)
//! that interleaves Gated DeltaNet layers with multi-head latent attention, read from
//! llama.cpp's `gigachat4` GGUF.
//!
//! So far this holds the GGUF reader, the GGML quantisations the published GGUFs use,
//! the tokenizer and an f32 CPU reference forward pass; the GPU path builds on them.

pub mod config;
pub mod gguf;
#[cfg(feature = "gigachat4-cuda")]
pub mod gpu;
#[cfg(feature = "gigachat4-cuda")]
pub(crate) mod serve;
mod iq_tables;
pub mod quants;
pub mod reference;
pub mod tokenizer;
