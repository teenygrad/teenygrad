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

/// Ahead-of-time kernel compilation.
pub mod aot;
/// x86_64 kernel compilation driver (`teenyc` / LLVM path).
pub mod driver;
/// Compiling a `teeny-core` graph's kernels.
pub mod graph;
/// AOT compile options (`--options` on the AOT compile CLI).
pub mod options;
/// `-C target-cpu` names and the [`teeny_core::compiler::Target`] impl for x86_64.
pub mod target;

/// Compiles a kernel to an x86_64 ELF shared library via `teenyc` (see [`driver::compile_kernel`]).
pub use driver::compile_kernel;

/// `--target` triple `teenyc` uses for the x86_64 backend, set on `LlvmCompiler` via
/// [`teeny_compiler::compiler::backend::llvm::compiler::LlvmCompiler::with_target_triple`].
///
/// The standard Linux triple: `teenyc`'s `mlir` codegen backend (chosen with
/// `-Zcodegen-backend=mlir`) sends every `x86_64` target to its x86 backend, so no dedicated
/// target spec is needed, unlike RISC-V's `riscv64-generic`.
pub const TARGET_TRIPLE: &str = "x86_64-unknown-linux-gnu";
