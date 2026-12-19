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

//! Gemma 3 text models (`Gemma3ForCausalLM`) on teenygrad, starting with Google's
//! FunctionGemma (`google/functiongemma-270m-it`).
//!
//! Gemma 3 is a standard decoder: [`GemmaConfig::decoder`] describes it as a
//! [`DecoderSpec`](crate::models::decoder::DecoderSpec), whose step graph the host runs
//! for the prompt and then once per generated token, with the
//! [`runner`](crate::models::decoder::runner). What's FunctionGemma's own is its chat
//! format: the prompt template, and the tool calls in its replies ([`chat`], [`tools`]).
//! See `docs/running-models.md` for running it on CUDA, on a RISC-V board and on an x86_64
//! CPU.

#[cfg(not(feature = "backend"))]
compile_error!(
    "the `functiongemma3` feature needs a backend to run on: enable `cuda`, `riscv`, `qemu`, `x86` or `host` with it"
);

pub mod chat;
pub mod config;
#[cfg(feature = "backend")]
pub mod serve;
pub mod spec;
pub mod tools;

pub use crate::kernels::attention::PastLen;
pub use config::GemmaConfig;
#[cfg(feature = "backend")]
pub(crate) use serve::load;
