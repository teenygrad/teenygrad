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

//! Minimal autograd correctness check.
//!
//! Network: Linear(K→N, no bias), K=4, N=2, batch B=2.
//!
//! With known x and a hand-specified grad_output (upstream gradient of the
//! loss w.r.t. the layer output), the expected weight gradient is:
//!
//!   dW = grad_output^T @ x
//!
//! We run:
//!   1. forward_train  → logits (shape [B, N])
//!   2. inject a known grad_output directly (no loss kernel)
//!   3. backward       → writes dW to the weight's gradient slot
//!   4. read dW back   → compare with expected
//!
//! Then repeat for a 2-layer network: Linear(4→4) → ReLU → Linear(4→2).
//! This verifies that gradients chain correctly through ReLU.
//!
//! Runs through teeny-runtime's `RuntimeModel`, on its backend (CUDA, as teeny-vision's
//! dev-dependencies set it). teeny-kernels' `test_runtime_training` checks the same on
//! every backend.

use anyhow::Result;
use teeny_core::{
    graph::{DtypeRepr, Graph, SymTensor},
    model::LoweringMode,
    nn::{Layer, activation::relu::Relu, linear::Linear},
    sequential,
};
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::{Device, Target, model::RuntimeModel};

// ── helpers ───────────────────────────────────────────────────────────────────

/// Matrix multiply A (M×K) @ B (K×N) → C (M×N), row-major, host-side.
fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0_f32; m * n];
    for i in 0..m {
        for j in 0..n {
            for l in 0..k {
                c[i * n + j] += a[i * k + l] * b[l * n + j];
            }
        }
    }
    c
}

/// Transpose a (rows×cols) matrix stored row-major.
fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0_f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            t[j * rows + i] = a[i * cols + j];
        }
    }
    t
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

// ── network factories ─────────────────────────────────────────────────────────

fn net_linear_only<D: teeny_core::dtype::Float>() -> impl Fn(SymTensor) -> SymTensor {
    sequential![Linear::<D, _, _, 2>::new(4, 2, false)]
}

fn net_linear_relu_linear<D: teeny_core::dtype::Float>() -> impl Fn(SymTensor) -> SymTensor {
    sequential![
        Linear::<D, _, _, 2>::new(4, 4, false),
        Relu::<D, _, 2>::new(),
        Linear::<D, _, _, 2>::new(4, 2, false)
    ]
}

/// Compiles `graph` for training at `rows` rows.
fn compile<'a>(
    device: &Device<'a>,
    target: &Target,
    graph: &Graph,
    rows: usize,
) -> Result<RuntimeModel<'a>> {
    RuntimeModel::compile(
        device,
        graph,
        &TritonLowering::new(),
        LoweringMode::Training,
        target,
        rows,
        false,
    )
}

/// The nodes that have a parameter slot, in DAG order.
fn param_nodes(model: &RuntimeModel<'_>) -> Vec<usize> {
    (0..model.len())
        .filter(|&node| model.param_shape(node, 0).is_some())
        .collect()
}

// ── main ─────────────────────────────────────────────────────────────────────

fn main() -> Result<()> {
    let device = teeny_runtime::open()?;
    let target = teeny_runtime::default_target(&device)?;
    println!("backend: {}", teeny_runtime::BACKEND_NAME);

    // ─────────────────────────────────────────────────────────────────────────
    // TEST 1: Single Linear(4→2), no bias
    // ─────────────────────────────────────────────────────────────────────────
    println!("\n═══════════════════════════════════════");
    println!("Test 1: single Linear(4→2), no bias");
    println!("═══════════════════════════════════════");

    const B: usize = 2; // batch size
    const K: usize = 4; // in_features
    const N: usize = 2; // out_features

    // x[B, K] — input activation
    let x: Vec<f32> = vec![
        1.0, 2.0, 3.0, 4.0, // row 0
        5.0, 6.0, 7.0, 8.0, // row 1
    ];
    // W[N, K] — weight matrix
    let w: Vec<f32> = vec![
        0.1, 0.2, 0.3, 0.4, // row 0
        0.5, 0.6, 0.7, 0.8, // row 1
    ];
    // grad_output[B, N] — upstream gradient (injected directly, no loss kernel)
    let grad_out_host: Vec<f32> = vec![
        1.0, 0.0, // row 0
        0.0, 1.0, // row 1
    ];

    // Expected dW = grad_output^T @ x
    // grad_output^T is [N, B], x is [B, K] → dW is [N, K]
    let grad_out_t = transpose(&grad_out_host, B, N);
    let expected_dw = matmul(&grad_out_t, &x, N, B, K);
    println!("expected dW = {:?}", expected_dw);

    let (input_sym, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(K)]);
    let output = Layer::call(&net_linear_only::<f32>(), input_sym).node_id;
    let graph = graph.borrow();

    let mut model = compile(&device, &target, &graph, B)?;
    let output = model.graph_to_dag()[output];
    let weights = param_nodes(&model);
    assert_eq!(weights.len(), 1, "expected exactly one node with params");
    let weight_node = weights[0];
    model.load_param_f32(weight_node, 0, &w)?;

    model.zero_grad()?;
    let _logits = model.forward_train(&device, &[&x], &[output])?;
    model.backward(&device, &[(output, &grad_out_host)])?;
    let actual_dw = model.read_param_grad_f32(weight_node, 0)?;

    println!("actual  dW = {:?}", actual_dw);
    let err1 = max_abs_diff(&actual_dw, &expected_dw);
    println!("max |actual - expected| = {err1:.2e}");
    if err1 < 1e-4 {
        println!("✓  Test 1 PASSED");
    } else {
        println!("✗  Test 1 FAILED");
    }

    // ─────────────────────────────────────────────────────────────────────────
    // TEST 2: Linear(4→4) → ReLU → Linear(4→2), gradient chain
    // ─────────────────────────────────────────────────────────────────────────
    println!("\n═══════════════════════════════════════");
    println!("Test 2: Linear(4→4) → ReLU → Linear(4→2)");
    println!("═══════════════════════════════════════");

    const K2: usize = 4;
    const H: usize = 4; // hidden
    const N2: usize = 2;
    const B2: usize = 2;

    // Known weights
    // W1[H, K2]
    let w1: Vec<f32> = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    // W2[N2, H]
    let w2: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];

    // x[B2, K2]
    let x2: Vec<f32> = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, -6.0, 7.0, -8.0, // some negatives to exercise ReLU masking
    ];

    // Compute forward pass analytically:
    // h_pre = x2 @ W1^T  (W1 is identity, so h_pre = x2)
    // h = ReLU(h_pre)     → zero out negatives
    // y = h @ W2^T        (W2 selects first 2 features from h)

    let h_pre = matmul(&x2, &transpose(&w1, H, K2), B2, K2, H); // [B2, H]
    let h: Vec<f32> = h_pre.iter().map(|&v| v.max(0.0)).collect();
    let y = matmul(&h, &transpose(&w2, N2, H), B2, H, N2); // [B2, N2]
    println!("h_pre = {h_pre:?}");
    println!("h     = {h:?}");
    println!("y     = {y:?}");

    // grad_output[B2, N2] = all-ones
    let grad_out2_host = vec![1.0_f32; B2 * N2];

    // Expected dW2 = grad_output^T @ h  (shape [N2, H])
    let grad_out2_t = transpose(&grad_out2_host, B2, N2);
    let expected_dw2 = matmul(&grad_out2_t, &h, N2, B2, H);
    println!("expected dW2 = {expected_dw2:?}");

    // dh = grad_output @ W2 (shape [B2, H])
    let dh = matmul(&grad_out2_host, &w2, B2, N2, H);
    // dh_pre = dh * (h_pre > 0)  (ReLU backward)
    let dh_pre: Vec<f32> = dh
        .iter()
        .zip(h_pre.iter())
        .map(|(&g, &a)| if a > 0.0 { g } else { 0.0 })
        .collect();
    // Expected dW1 = dh_pre^T @ x2  (shape [H, K2])
    let dh_pre_t = transpose(&dh_pre, B2, H);
    let expected_dw1 = matmul(&dh_pre_t, &x2, H, B2, K2);
    println!("expected dW1 = {expected_dw1:?}");

    let (input_sym2, graph2) = SymTensor::input(DtypeRepr::F32, vec![None, Some(K2)]);
    let output2 = Layer::call(&net_linear_relu_linear::<f32>(), input_sym2).node_id;
    let graph2 = graph2.borrow();

    let mut model2 = compile(&device, &target, &graph2, B2)?;
    let output2 = model2.graph_to_dag()[output2];

    // Nodes are in topological order; the first is the first Linear.
    let weights = param_nodes(&model2);
    assert_eq!(weights.len(), 2, "expected 2 weight nodes");
    let (w1_node, w2_node) = (weights[0], weights[1]);
    model2.load_param_f32(w1_node, 0, &w1)?;
    model2.load_param_f32(w2_node, 0, &w2)?;

    model2.zero_grad()?;
    let _logits2 = model2.forward_train(&device, &[&x2], &[output2])?;
    model2.backward(&device, &[(output2, &grad_out2_host)])?;

    let actual_dw1 = model2.read_param_grad_f32(w1_node, 0)?;
    let actual_dw2 = model2.read_param_grad_f32(w2_node, 0)?;

    println!("actual  dW2 = {actual_dw2:?}");
    let err2a = max_abs_diff(&actual_dw2, &expected_dw2);
    println!("max |dW2 actual - expected| = {err2a:.2e}");

    println!("actual  dW1 = {actual_dw1:?}");
    let err2b = max_abs_diff(&actual_dw1, &expected_dw1);
    println!("max |dW1 actual - expected| = {err2b:.2e}");

    if err2a < 1e-4 && err2b < 1e-4 {
        println!("✓  Test 2 PASSED");
    } else {
        println!("✗  Test 2 FAILED");
    }

    Ok(())
}
