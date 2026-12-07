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

use teeny_compiler::compiler::backend::llvm::compiler::LlvmCompiler;
use teeny_core::graph::Graph;
use teeny_core::model::{Lowering, LoweringMode};

use crate::CpuArch;
use crate::compiler::Target;
use crate::compiler::graph::{CompiledKernel, GraphCompiler};
use crate::compiler::options::Options;
use crate::errors::Result;

/// Ahead-of-time compile an already-traced `graph` to `A` kernel shared libraries on disk,
/// driven by an already-parsed [`Options`] (see [`Options::parse`]).
///
/// The CPU counterpart of `teeny_cuda::compiler::aot::compile_graph`. `cache_dir` is where
/// compiled kernels are written/read; kernels are keyed by kernel id and `capability`, so
/// passing the directory a later run resolves via `TEENYC_CACHE_DIR` pre-warms its cache. The
/// `teenyc` binary is resolved via [`teeny_compiler::compiler::find_teenyc`].
///
/// With [`Options::plans`], a core group's kernel a plan doesn't place is left out of the
/// cache, so a package built from a board's tune holds only the variants it runs.
pub fn compile_graph<'a, A: CpuArch, L: Lowering<'a>>(
    graph: &Graph,
    lowering: &L,
    mode: LoweringMode,
    options: &Options<A>,
    cache_dir: &str,
    force: bool,
) -> Result<Vec<CompiledKernel>> {
    let teenyc_path = teeny_compiler::compiler::find_teenyc()?;

    let mut compiler = LlvmCompiler::new(teenyc_path, cache_dir.to_string())?;
    if let Some(log_level) = options.log_level {
        compiler = compiler.with_log_level(log_level);
    }
    let graph_compiler = GraphCompiler::<A>::new(compiler);
    // One pass per capability, the device's then each core group's, into the one cache: a
    // packaged model then loads on every unit without compiling.
    // With `plans=`, a group's kernel stays in the cache only if a plan places it; the
    // device's (the reference unit's) all stay.
    let placed = options
        .plans
        .as_deref()
        .map(crate::compiler::plans::placed_binaries)
        .transpose()?;
    let mut compiled = Vec::new();
    for (i, capability) in options.capabilities().into_iter().enumerate() {
        let target = Target::<A>::new(capability);
        for kernel in graph_compiler.compile_graph(graph, lowering, &target, mode, force)? {
            let library = std::path::Path::new(&kernel.library_path);
            match &placed {
                Some(placed) if !crate::compiler::plans::keep_variant(i == 0, library, placed) => {
                    let _ = std::fs::remove_file(library);
                    let _ = std::fs::remove_file(library.with_extension("s"));
                }
                _ => compiled.push(kernel),
            }
        }
    }
    Ok(compiled)
}
