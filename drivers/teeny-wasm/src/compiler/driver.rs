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

use teeny_compiler::compiler::backend::llvm::compiler::{LlvmCompiler, LogLevel};
use teeny_core::compiler::{Compiler, CompilerOptions, Target as _};
use teeny_core::device::program::Kernel;

use crate::compiler::TARGET_TRIPLE;
use crate::compiler::target::Target;
use crate::errors::Result;

/// Compiles `kernel` for `target` via the LLVM backend's WebAssembly path (`wasm32-teeny-kernel`),
/// using the `teenyc` binary resolved by [`teeny_compiler::compiler::find_teenyc`] (or
/// `$TEENYC_PATH`) and the default cache directory. Same signature as the other drivers'
/// `compile_kernel` (e.g. `teeny_riscv::compiler::compile_kernel`).
///
/// Returns the path of a linked WebAssembly module (`<cache>/<kernel>_<hash>.wasm`) that imports
/// its memory as `env.memory` and exports `kernel.entry_point_name()`; the generated assembly
/// sits beside it as `<kernel>_<hash>.s`.
pub fn compile_kernel(
    kernel: &impl Kernel,
    target: &Target,
    force: bool,
    debug: bool,
) -> Result<String> {
    let cache_dir = teeny_compiler::compiler::default_cache_dir();
    let mut compiler = LlvmCompiler::with_default_teenyc(cache_dir)?
        .with_target_triple(TARGET_TRIPLE)
        .with_target_cpu(
            target
                .target_cpu()
                .expect("Target::target_cpu is always Some"),
        )
        .with_target_features(target.capability.target_features().iter().copied());
    if debug {
        compiler = compiler.with_log_level(LogLevel::Debug);
    }
    let options = CompilerOptions {
        force,
        emit_asm: true,
        emit_bin: true,
    };
    with_pipeline_logging(debug, || compiler.compile(kernel, target, &options))
}

/// When `debug` is set, install a thread-local stderr tracing subscriber for the duration of `f`
/// so `teenyc` pipeline-stage IR is visible under `--nocapture`.
fn with_pipeline_logging<T>(debug: bool, f: impl FnOnce() -> Result<T>) -> Result<T> {
    if !debug {
        return f();
    }
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .finish();
    tracing::subscriber::with_default(subscriber, f)
}
