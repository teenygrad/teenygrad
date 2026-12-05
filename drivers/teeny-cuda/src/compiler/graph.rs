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
use teeny_core::{
    compiler::{Compiler, CompilerOptions, Target as _},
    device::program::Kernel,
    graph::Graph,
    model::{ExecutableOp, Lowering, LoweringMode},
};

use crate::compiler::target::Target;
use crate::errors::Result;

/// Which of an op's kernels a [`KernelAdapter`] compiles.
#[derive(Clone, Copy)]
enum Pass {
    Forward,
    #[cfg(feature = "training")]
    Backward,
}

/// Adapts one of a `&dyn ExecutableOp`'s kernels to the `Kernel` trait, so that
/// `LlvmCompiler` can compile it without knowing the concrete argument types.
struct KernelAdapter<'a>(&'a dyn ExecutableOp, Pass);

impl KernelAdapter<'_> {
    fn kernel(&self) -> &str {
        match self.1 {
            Pass::Forward => self.0.forward_kernel_source(),
            #[cfg(feature = "training")]
            Pass::Backward => self.0.backward_kernel_source(),
        }
    }
}

impl Kernel for KernelAdapter<'_> {
    /// Argument types are not needed at compile time; `()` satisfies the bound.
    type Args<'b> = ();

    fn name(&self) -> &str {
        self.0.name()
    }

    fn source(&self) -> &str {
        self.kernel()
    }

    fn kernel_source(&self) -> &str {
        self.kernel()
    }

    fn entry_point_source(&self) -> &str {
        ""
    }
}

/// An op's kernels, compiled by [`CudaGraphCompiler::compile_graph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledKernel {
    /// The op's kernel name.
    pub name: String,
    /// The forward kernel's entry point.
    pub entry_point: String,
    /// Path of the forward kernel's PTX in the cache directory.
    pub ptx_path: String,
    /// The backward kernel's entry point and PTX path. Compiled only in
    /// [`LoweringMode::Training`], and only for an op that has a backward kernel.
    #[cfg(feature = "training")]
    pub backward: Option<(String, String)>,
}

/// Compiles every kernel a `teeny-core` [`Graph`] references for a CUDA [`Target`].
///
/// This doesn't assemble a runnable model; it only populates the kernel cache, as
/// `teeny_elf::compiler::graph::GraphCompiler` does for the CPU drivers. To run a graph,
/// compile it with `teeny_runtime::model::RuntimeModel::compile`.
#[derive(Debug, Clone)]
pub struct CudaGraphCompiler {
    compiler: LlvmCompiler,
}

impl CudaGraphCompiler {
    /// Wraps an [`LlvmCompiler`] as a graph compiler.
    pub fn new(compiler: LlvmCompiler) -> Self {
        Self { compiler }
    }

    /// Lowers `graph` and compiles each non-input op's forward kernel for `target`, and in
    /// [`LoweringMode::Training`] its backward kernel too, returning them in DAG order.
    pub fn compile_graph<'a, L: Lowering<'a>>(
        &self,
        graph: &Graph,
        lowering: &L,
        target: &Target,
        mode: LoweringMode,
        force: bool,
    ) -> Result<Vec<CompiledKernel>> {
        let (op_dag, _graph_to_dag) = lowering.lower_with_mapping(graph, mode)?;

        let compiler = match target.target_cpu() {
            Some(cpu) => self.compiler.clone().with_target_cpu(cpu),
            None => self.compiler.clone(),
        };
        // Emit both outputs, matching `driver::compile_kernel`: the cache only counts as warm
        // for an output that was requested, so a runtime compile asking for the assembly too
        // would otherwise recompile every kernel compiled here.
        let options = CompilerOptions {
            force,
            emit_asm: true,
            emit_bin: true,
        };

        let mut compiled = Vec::new();
        for i in 0..op_dag.len() {
            let op = op_dag.node(i).value.as_ref();
            if op.is_input() {
                continue;
            }
            if op.forward_kernel_source().is_empty() {
                return Err(anyhow::anyhow!(
                    "no forward kernel source for op {}",
                    op.name()
                ));
            }
            let ptx_path = compiler.compile(&KernelAdapter(op, Pass::Forward), target, &options)?;

            #[cfg(feature = "training")]
            let backward =
                if mode == LoweringMode::Training && !op.backward_kernel_source().is_empty() {
                    let path =
                        compiler.compile(&KernelAdapter(op, Pass::Backward), target, &options)?;
                    Some((op.backward_kernel_entry_point().to_string(), path))
                } else {
                    None
                };

            compiled.push(CompiledKernel {
                name: op.name().to_string(),
                entry_point: op.forward_kernel_entry_point().to_string(),
                ptx_path,
                #[cfg(feature = "training")]
                backward,
            });
        }
        Ok(compiled)
    }
}
