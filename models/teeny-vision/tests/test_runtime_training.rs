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

//! MNIST LeNet-5 trains through teeny-runtime's `RuntimeModel` (teenygrad#271, #272):
//! every parameter slot gets a gradient, and a few AdamW steps on one batch lower its
//! loss. Run for both LeNet-5 variants: the bias-free one the `mnist` example trains, and
//! the one with biased convolutions, which Training mode lowers to a convolution and a
//! separate bias add so that both have a backward kernel.
//!
//!   cargo test -p teeny-vision --test test_runtime_training

use dotenv::dotenv;
use teeny_core::{
    graph::{DtypeRepr, Op, SymTensor},
    model::LoweringMode,
    nn::Layer,
};
use teeny_kernels::{graph::TritonLowering, nn::optim::adam::AdamwStep};
use teeny_runtime::model::{AdamW, AdamwProgram, RuntimeModel};
use teeny_vision::mnist::{mnist, mnist_lenet5};

const BATCH: usize = 8;
const CLASSES: usize = 10;
const ADAMW_BLOCK: i32 = 1024;
const STEPS: usize = 10;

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

/// Every parameter slot as `(node, slot, shape)`.
fn slots(model: &RuntimeModel<'_>) -> Vec<(usize, usize, Vec<usize>)> {
    (0..model.len())
        .flat_map(|node| {
            (0..).map_while(move |slot| Some((node, slot, model.param_shape(node, slot)?.to_vec())))
        })
        .collect()
}

/// Half the squared distance from `y` to the one-hot `labels`, averaged over the batch,
/// and its gradient with respect to `y`.
fn loss_and_grad(y: &[f32], labels: &[usize]) -> (f32, Vec<f32>) {
    let mut loss = 0.0;
    let mut dy = vec![0.0; y.len()];
    for (row, &label) in labels.iter().enumerate() {
        for c in 0..CLASSES {
            let i = row * CLASSES + c;
            let d = y[i] - if c == label { 1.0 } else { 0.0 };
            loss += 0.5 * d * d;
            dy[i] = d / labels.len() as f32;
        }
    }
    (loss / labels.len() as f32, dy)
}

/// Which node's output the loss is taken on.
enum Loss {
    /// The model's output.
    OnOutput,
    /// The input of the model's final Softmax: the logits, as cross-entropy takes them.
    BeforeSoftmax,
}

/// Compiles `layer` for training, gives every slot `slots_expected` deterministic
/// Kaiming-scaled weights, and runs `STEPS` steps of zero_grad → forward_train →
/// backward → AdamW on one fixed batch.
fn trains(
    layer: impl Fn(SymTensor) -> SymTensor,
    loss_on: Loss,
    slots_expected: usize,
) -> anyhow::Result<()> {
    dotenv().ok();
    let device = teeny_runtime::open()?;
    let target = teeny_runtime::default_target(&device)?;

    let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(1), Some(28), Some(28)]);
    let output = Layer::call(&layer, input).node_id;
    let graph = graph.borrow();
    let logits = match loss_on {
        Loss::OnOutput => output,
        Loss::BeforeSoftmax => {
            let softmax = &graph.nodes[output];
            assert!(
                matches!(softmax.op, Op::Softmax { .. }),
                "the output is {:?}",
                softmax.op
            );
            softmax.inputs[0]
        }
    };
    let mut model = RuntimeModel::compile(
        &device,
        &graph,
        &TritonLowering::new(),
        LoweringMode::Training,
        &target,
        BATCH,
        false,
    )?;
    let logits = model.graph_to_dag()[logits];
    let adamw = AdamwProgram::load(
        &teeny_runtime::compile_kernel(&AdamwStep::new(ADAMW_BLOCK), &target, false, false)?,
        ADAMW_BLOCK as usize,
    )?;
    let hyper = AdamW {
        lr: 1e-3,
        ..AdamW::default()
    };

    let slots = slots(&model);
    assert_eq!(slots.len(), slots_expected, "slots: {slots:?}");
    for (k, (node, slot, shape)) in slots.iter().enumerate() {
        let fan_in: usize = shape[1..].iter().product::<usize>().max(1);
        let n = shape.iter().product();
        let w = values(n, 100 + k as u64, (6.0 / fan_in as f32).sqrt());
        model.load_param_f32(*node, *slot, &w)?;
    }

    let x = values(BATCH * 28 * 28, 7, 1.0);
    let labels: Vec<usize> = (0..BATCH).map(|i| i % CLASSES).collect();
    let mut losses = Vec::new();
    for step in 0..STEPS {
        model.zero_grad()?;
        let y = model.forward_train(&device, &[&x], &[logits])?.remove(0);
        let (loss, dy) = loss_and_grad(&y, &labels);
        assert!(loss.is_finite(), "step {step}: loss {loss}");
        losses.push(loss);
        model.backward(&device, &[(logits, &dy)])?;

        // A node without a backward kernel stops the gradient there and before it.
        for (node, slot, _) in &slots {
            let grad = model.read_param_grad_f32(*node, *slot)?;
            assert!(
                grad.iter().all(|g| g.is_finite()) && grad.iter().any(|&g| g != 0.0),
                "step {step}: node {node} slot {slot} has no gradient"
            );
        }
        model.adamw_step(&device, &adamw, &hyper)?;
    }

    let (first, last) = (losses[0], losses[STEPS - 1]);
    assert!(
        last < first * 0.9,
        "loss went from {first} to {last} over {STEPS} steps: {losses:?}"
    );
    Ok(())
}

#[test]
fn test_lenet5_trains() -> anyhow::Result<()> {
    // Two convolutions and three Linears, none biased.
    trains(mnist_lenet5::<f32>(), Loss::OnOutput, 5)
}

#[test]
fn test_lenet5_with_biased_convolutions_trains() -> anyhow::Result<()> {
    // Each convolution has its weight on one node and its bias on the bias add after
    // it; each Linear has a weight and a bias. It ends in a Softmax, which has no
    // backward kernel, so the loss is on its input.
    trains(mnist::<f32>(), Loss::BeforeSoftmax, 10)
}
