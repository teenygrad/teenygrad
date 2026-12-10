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

//! Qwen4 (Qwen/Qwen4-35B-A3B): a 35B mixture-of-experts model (3B active) with a
//! four-stream hyper-connection residual, Gated DeltaNet layers, gated attention with a
//! sparse-block indexer every fourth layer and a hashed n-gram embedding, read from
//! llama.cpp's `qwen4exp` GGUF. SPEC.md describes the forward pass.
//!
//! It reads the GGUF through [`crate::gguf`]. `gpu` is the CUDA engine, on
//! teeny-cuda's native kernels; `reference` is a CPU forward pass to check it against.

pub mod config;
#[cfg(feature = "qwen4-cuda")]
pub mod gpu;
pub mod reference;
#[cfg(feature = "qwen4-cuda")]
pub(crate) mod serve;
