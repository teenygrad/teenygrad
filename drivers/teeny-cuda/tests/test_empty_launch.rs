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

//! Nodes whose output has no elements: CUDA refuses a launch with no blocks and an
//! allocation of no bytes, so [`LoadedModel`] must skip the one and avoid the other.

use std::sync::{Mutex, MutexGuard, PoisonError};

use dotenv::dotenv;
use teeny_compiler::compiler::backend::llvm::compiler::LlvmCompiler;
use teeny_core::{
    graph::{DtypeRepr, Graph, Op, SymTensor},
    model::LoweringMode,
    nn::{Layer, activation::sigmoid::Silu},
};
use teeny_cuda::{
    compiler::{graph::CudaGraphCompiler, target::Target},
    errors::Result,
    model::{CudaModel, TensorRef},
};
use teeny_kernels::graph::TritonLowering;
use teeny_test::cuda as testing;

fn compile(
    graph: &Graph,
    capability: teeny_cuda::compiler::target::Capability,
    mode: LoweringMode,
) -> Result<CudaModel<'static>> {
    let cache_dir =
        std::env::var("TEENYC_CACHE_DIR").unwrap_or_else(|_| "/tmp/teenyc_cache".to_string());
    let compiler = LlvmCompiler::new(teeny_compiler::compiler::find_teenyc()?, cache_dir)?;
    CudaGraphCompiler::new(compiler).compile_model(
        graph,
        &TritonLowering::new(),
        &Target::new(capability),
        mode,
        false,
    )
}

/// Held by each test for its whole run: while `capture_graph` records, CUDA refuses other
/// threads' calls in the process, and the tests otherwise run in parallel.
static DEVICE: Mutex<()> = Mutex::new(());

fn lock_device() -> MutexGuard<'static, ()> {
    DEVICE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `concat(relu(a), b)`, where `a` is empty: one node with nothing to compute, then one
/// whose first launch is empty and whose second is not.
fn relu_concat_graph() -> Graph {
    let shape = |rows| vec![Some(rows), Some(3)];
    let mut g = Graph::new();
    let a = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape(0));
    let b = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape(2));
    let relu = g.add_node(Op::Relu, vec![a], DtypeRepr::F32, shape(0));
    g.add_node(
        Op::Concat { axis: 0 },
        vec![relu, b],
        DtypeRepr::F32,
        shape(2),
    );
    g
}

const B: [f32; 6] = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0];

#[test]
fn test_empty_node_feeding_a_concat() -> Result<()> {
    let _device = lock_device();
    dotenv().ok();
    let env = testing::setup_cuda_env()?;
    let loaded = compile(
        &relu_concat_graph(),
        env.capability,
        LoweringMode::Inference,
    )?
    .load(&env.device, 1)?;

    let a = TensorRef::from_host_f32(&[], vec![0, 3])?;
    let b = TensorRef::from_host_f32(&B, vec![2, 3])?;
    let out = loaded.forward(&env.device, 1, &[a.clone(), b.clone()])?;
    assert_eq!(out.shape, [2, 3]);
    assert_eq!(out.to_host_f32()?, B);

    out.free()?;
    b.free()?;
    a.free()
}

#[test]
fn test_captured_graph_with_an_empty_node() -> Result<()> {
    let _device = lock_device();
    dotenv().ok();
    let env = testing::setup_cuda_env()?;
    let loaded = compile(
        &relu_concat_graph(),
        env.capability,
        LoweringMode::Inference,
    )?
    .load(&env.device, 1)?;

    let terminals = loaded.terminal_node_indices_sorted_by_size();
    let captured = loaded.capture_graph(&env.device, 1, &[vec![0, 3], vec![2, 3]], &terminals)?;
    for _ in 0..2 {
        assert_eq!(captured.run(&[&[], &B])?[0], B);
    }
    Ok(())
}

/// A batch of none, through the forward, its returned output and the backward.
#[test]
fn test_training_on_an_empty_batch() -> Result<()> {
    let _device = lock_device();
    dotenv().ok();
    let env = testing::setup_cuda_env()?;
    let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(8)]);
    let _output = Layer::call(&Silu::<f32, SymTensor, 2>::default(), input);
    let mut loaded =
        compile(&graph.borrow(), env.capability, LoweringMode::Training)?.load(&env.device, 0)?;

    let x = TensorRef::from_host_f32(&[], vec![0, 8])?;
    let (out, cache) = loaded.forward_train(&env.device, 0, std::slice::from_ref(&x))?;
    assert_eq!(out.shape, [0, 8]);
    assert!(out.to_host_f32()?.is_empty());

    let dy = TensorRef::from_host_f32(&[], vec![0, 8])?;
    loaded.backward(&env.device, 0, dy.clone(), &cache)?;
    dy.free()?;
    drop(cache);
    Ok(())
}
