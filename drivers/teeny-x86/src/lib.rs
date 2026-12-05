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

//! The x86_64 CPU backend for [teenygrad](https://teenygrad.org) — `Target`/`Capability` types
//! for the `mlir`/Triton compiler backend's x86_64 path ([`compiler`]), `teeny_core::device`
//! implementations ([`device`]), and a `libloading` wrapper for calling a kernel's exported
//! symbol ([`runtime`]). The code it shares with teeny-riscv -- compiling, the native launcher,
//! buffers -- is in [`teeny_elf`], with [`compiler::target::X86Arch`] as its architecture.
//!
//! Kernels are compiled for `x86_64-unknown-linux-gnu` and an LLVM cpu ([`Capability`]), which
//! decides their vector instructions: SSE, AVX2, AVX-512 or AMX. Built for an `x86_64` host,
//! [`device::X86Device`] runs launched kernels natively, in-process, over every core. Built for
//! any other host, it can still compile them, and launching one panics.
//!
//! [`Capability`]: compiler::target::Capability

#![warn(missing_docs)]

/// teeny-core's [`teeny_core::device::backend::Backend`] for this driver.
pub mod backend;
/// `Target`/`Capability` types for compiling kernels via `LlvmCompiler`.
pub mod compiler;
/// `teeny_core::device` trait implementations -- a "device" here is just the local machine,
/// not a discrete accelerator.
pub mod device;
/// Error types.
pub mod errors;
/// The host CPU's vector features, and AMX permission.
pub mod host;
/// Loading and calling a compiled kernel's shared library.
pub mod runtime;
