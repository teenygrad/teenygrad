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

//! Integration test: trace the MNIST LeNet-5 model, lower it, and compile
//! every kernel to PTX using the CUDA graph compiler.

use dotenv::dotenv;
use teeny_compiler::compiler::backend::llvm::compiler::LlvmCompiler;
use teeny_core::{
    graph::{DtypeRepr, SymTensor},
    model::LoweringMode,
    nn::Layer,
};
use teeny_cuda::compiler::graph::CudaGraphCompiler;
use teeny_cuda::compiler::target::Target;
use teeny_kernels::graph::TritonLowering;
use teeny_test::cuda as testing;
use teeny_vision::mnist;

#[test]
fn test_mnist_graph_compiles() -> anyhow::Result<()> {
    dotenv().ok();

    // ── CUDA environment ──────────────────────────────────────────────────────
    let env = testing::setup_cuda_env()?;
    let target = Target::new(env.capability);

    // ── Trace the MNIST (LeNet-5) graph ───────────────────────────────────────
    // Input: batch of single-channel 28×28 images (batch dim is dynamic).
    let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(1), Some(28), Some(28)]);
    let _output = Layer::call(&mnist::mnist::<f32>(), input);
    let graph = graph.borrow();

    // LeNet-5 has 14 graph nodes: 1 Input + 13 ops.
    assert_eq!(graph.nodes.len(), 14, "unexpected number of graph nodes");
    println!("[1/3] traced MNIST graph: {} nodes", graph.nodes.len());

    // ── Build the compiler ────────────────────────────────────────────────────
    let teenyc_path = teeny_compiler::compiler::find_teenyc()?;
    let cache_dir =
        std::env::var("TEENYC_CACHE_DIR").unwrap_or_else(|_| "/tmp/teenyc_cache".to_string());
    let compiler = LlvmCompiler::new(teenyc_path, cache_dir)?;
    let graph_compiler = CudaGraphCompiler::new(compiler);
    println!("[2/3] built graph compiler (target: {})", env.capability);

    // ── Compile ───────────────────────────────────────────────────────────────
    let lowering = TritonLowering::new();
    let kernels =
        graph_compiler.compile_graph(&graph, &lowering, &target, LoweringMode::Inference, false)?;
    println!("[3/3] compiled all kernels");

    // ── Verify compiled kernels ───────────────────────────────────────────────
    // Every op except the Input placeholder has a kernel, whose PTX exists on disk.
    //
    // In LoweringMode::Inference, TritonLowering lowers each biased Conv2d to a
    // single fused conv2d_bias_forward kernel (spinorml-ia5) rather than
    // splitting it into a bias-free Conv2dForward kernel plus a separate
    // NchwBiasAddRuntimeOp node, so there is one kernel per traced op.
    for kernel in &kernels {
        assert!(
            std::path::Path::new(&kernel.ptx_path).exists(),
            "PTX file not found for {}: {}",
            kernel.entry_point,
            kernel.ptx_path,
        );
        println!("  {} → {}", kernel.entry_point, kernel.ptx_path);
    }
    assert_eq!(
        kernels.len(),
        graph.nodes.len() - 1,
        "expected one compiled kernel per traced op (all nodes except Input): \
         inference-mode Conv2d+bias fuses into one kernel"
    );

    Ok(())
}
