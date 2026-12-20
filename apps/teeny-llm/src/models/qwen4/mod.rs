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

//! Qwen4 (llama.cpp's `qwen4exp`, Qwen4-35B-A3B): a 35B mixture of experts with 3B
//! active, read from its GGUF. `SPEC.md` (next to this file) describes the forward pass.
//!
//! - [`config`]: the hyperparameters, from the GGUF's metadata.
//! - [`reference`]: a plain f32 forward pass on the CPU, one token at a time, the oracle
//!   the port is tested against.
//! - [`model`]: the model on step graphs of Triton-DSL kernels, built from
//!   [`crate::models::decoder::blocks`], and an engine that runs them.

pub mod config;
pub mod model;
pub mod reference;

pub use config::Config;
pub use model::{Engine, Plan};
pub use reference::Reference;
