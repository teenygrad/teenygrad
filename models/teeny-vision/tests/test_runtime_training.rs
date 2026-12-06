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

//! An MNIST training step through teeny-runtime's `RuntimeModel` matches the same step
//! through teeny-cuda's `LoadedModel` (teenygrad#271): LeNet-5's logits, every
//! parameter's gradient, and the logits after two AdamW steps.
//!
//!   cargo test -p teeny-vision --test test_runtime_training

use dotenv::dotenv;
use teeny_compiler::compiler::backend::llvm::compiler::LlvmCompiler;
use teeny_core::{
    graph::{DtypeRepr, SymTensor},
    model::LoweringMode,
    nn::Layer,
};
use teeny_cuda::{
    compiler::{compile_kernel, graph::CudaGraphCompiler, target::Target},
    device::mem,
    model::{AdamwKernel, TensorRef},
};
use teeny_kernels::{graph::TritonLowering, nn::optim::adam::AdamwStep};
use teeny_runtime::model::{AdamW, AdamwProgram, RuntimeModel};
use teeny_vision::mnist::mnist_lenet5;

const BATCH: usize = 4;
const CLASSES: usize = 10;
const ADAMW_BLOCK: i32 = 1024;
const STEPS: usize = 2;

/// Deterministic values in `[-scale, scale]`.
fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// The largest difference, relative to the larger of 1 and the reference's largest
/// magnitude.
fn relative_error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0f32, f32::max)
        / scale
}

#[test]
fn test_an_mnist_step_matches_loaded_model() -> anyhow::Result<()> {
    dotenv().ok();
    let env = teeny_test::cuda::setup_cuda_env()?;
    let device = env.device;
    let target = Target::new(env.capability);

    let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(1), Some(28), Some(28)]);
    let _logits = Layer::call(&mnist_lenet5::<f32>(), input);
    let graph = graph.borrow();
    let lowering = TritonLowering::new();

    // teeny-cuda's executor.
    let compiler = LlvmCompiler::new(
        teeny_compiler::compiler::find_teenyc()?,
        teeny_test::teenyc_cache_dir(),
    )?;
    let mut loaded = CudaGraphCompiler::new(compiler)
        .compile_model(&graph, &lowering, &target, LoweringMode::Training, false)?
        .load(&device, BATCH)?;
    let adamw_ptx = std::fs::read(compile_kernel(
        &AdamwStep::new(ADAMW_BLOCK),
        &target,
        false,
        false,
    )?)?;
    let loaded_adamw = AdamwKernel::from_ptx(&adamw_ptx)?;

    // teeny-runtime's.
    let mut model = RuntimeModel::compile(
        &device,
        &graph,
        &lowering,
        LoweringMode::Training,
        &target,
        BATCH,
        false,
    )?;
    let adamw = AdamwProgram::load(
        &teeny_runtime::compile_kernel(&AdamwStep::new(ADAMW_BLOCK), &target, false, false)?,
        ADAMW_BLOCK as usize,
    )?;
    let hyper = AdamW {
        lr: 1e-2,
        ..AdamW::default()
    };

    // The same weights in both, slot by slot. `LoadedModel::param_info` lists every
    // slot, named or not; each must have the same shape in `RuntimeModel`.
    let slots: Vec<(usize, usize, usize)> = loaded
        .param_info()
        .flat_map(|(node, shapes)| {
            shapes
                .iter()
                .enumerate()
                .map(move |(param, shape)| (node, param, shape.clone()))
        })
        .map(|(node, param, shape)| {
            assert_eq!(
                model.param_shape(node, param),
                Some(shape.as_slice()),
                "node {node} slot {param}"
            );
            (node, param, shape.iter().product())
        })
        .collect();
    assert_eq!(
        slots.len(),
        5,
        "LeNet-5 has two convolutions and three Linears"
    );
    for (k, &(node, param, n)) in slots.iter().enumerate() {
        let w = values(n, 100 + k as u64, 0.2);
        model.load_param_f32(node, param, &w)?;
        loaded.load_param_f32(node, param, &w)?;
    }

    let logits = *loaded
        .terminal_node_indices()
        .first()
        .expect("a terminal node");
    for step in 0..STEPS {
        let x = values(BATCH * 28 * 28, 7 + step as u64, 1.0);
        let dy = values(BATCH * CLASSES, 11 + step as u64, 1.0 / BATCH as f32);

        // LoadedModel.
        loaded.zero_grad();
        let x_ref = TensorRef::from_host_f32(&x, vec![BATCH, 1, 28, 28])?;
        let (out, cache) = loaded.forward_train(&device, BATCH, &[x_ref])?;
        let want_logits = out.to_host_f32()?;
        let dy_ref = TensorRef::from_host_f32(&dy, vec![BATCH, CLASSES])?;
        loaded.backward(&device, BATCH, dy_ref.clone(), &cache)?;
        drop(cache);
        mem::free(dy_ref.ptr)?;

        // RuntimeModel.
        model.zero_grad()?;
        let got_logits = model.forward_train(&device, &[&x], &[logits])?.remove(0);
        model.backward(&device, &[(logits, &dy)])?;

        let err = relative_error(&got_logits, &want_logits);
        assert!(err < 1e-5, "step {step}: logits differ by {err}");
        for &(node, param, _) in &slots {
            let got = model.read_param_grad_f32(node, param)?;
            let want = loaded.read_param_grad_f32(node, param)?;
            let err = relative_error(&got, &want);
            assert!(
                err < 1e-4,
                "step {step}: node {node} slot {param} gradient differs by {err}"
            );
        }

        loaded.adamw_step(
            &device,
            &loaded_adamw,
            hyper.lr,
            hyper.beta1,
            hyper.beta2,
            hyper.eps,
            hyper.weight_decay,
        )?;
        model.adamw_step(&device, &adamw, &hyper)?;
    }

    // The updated weights agree: both give the same logits.
    let x = values(BATCH * 28 * 28, 99, 1.0);
    let x_ref = TensorRef::from_host_f32(&x, vec![BATCH, 1, 28, 28])?;
    let out = loaded.forward(&device, BATCH, std::slice::from_ref(&x_ref))?;
    let want = out.to_host_f32()?;
    mem::free(out.ptr)?;
    mem::free(x_ref.ptr)?;
    let got = model.run(&device, &[&x], &[logits])?.remove(0);
    let err = relative_error(&got, &want);
    assert!(err < 1e-4, "after {STEPS} steps: logits differ by {err}");
    Ok(())
}
