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

// A maximum memory per memory domain (teenygrad#475), on a CUDA GPU and the x86 CPU: loading
// fails before allocating when the weights don't fit, models on one device share its limit,
// the buffer pool stops at it, and a split fits a GPU limit the whole model doesn't.
//
// The ledger is the process's, so everything runs in one test, in order.
//
//   cargo test -p teeny-kernels --features cuda,x86,hardware --test test_memory_limit

#![cfg(all(feature = "hardware", feature = "cuda", feature = "x86"))]

use teeny_core::device::backend::Backend;
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::backends::{Cuda, X86};
use teeny_runtime::memory::{DEVICE_OVERHEAD_BYTES, MemoryLimits, held};
use teeny_runtime::model::{BackendModel, CompileOptions, Pins};
use teeny_runtime::split::{OnDevice, SplitDevice, SplitModel};

const ROWS: usize = 64;
const IN: usize = 256;
const HIDDEN: usize = 1024;

/// `x -> up (Linear IN->HIDDEN) -> act (Relu) -> down (Linear HIDDEN->IN)`.
fn graph() -> (Graph, usize) {
    let mut g = Graph::new();
    let x = g.add_node(
        Op::Input,
        vec![],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(IN)],
    );
    let linear = |g: &mut Graph, input: usize, inf: usize, outf: usize| {
        g.add_node(
            Op::Linear {
                in_features: inf,
                out_features: outf,
                has_bias: true,
            },
            vec![input],
            DtypeRepr::F32,
            vec![Some(ROWS), Some(outf)],
        )
    };
    let up = linear(&mut g, x, IN, HIDDEN);
    let act = g.add_node(
        Op::Relu,
        vec![up],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(HIDDEN)],
    );
    let down = linear(&mut g, act, HIDDEN, IN);
    for (node, name) in [(x, "x"), (up, "up"), (act, "act"), (down, "down")] {
        g.names.insert(node, name.to_string());
    }
    (g, down)
}

/// Bytes of the weights and the input: what loading reserves.
const LOADED: u64 = 4 * ((HIDDEN * IN + HIDDEN) + (IN * HIDDEN + IN) + ROWS * IN) as u64;

fn compile<'a>(
    gpu: &'a <Cuda as Backend>::Device<'a>,
    limit: Option<u64>,
) -> anyhow::Result<BackendModel<'a, Cuda>> {
    let (g, _) = graph();
    let target = <Cuda as Backend>::default_target(gpu)?;
    let memory = match limit {
        Some(bytes) => MemoryLimits::parse(&format!("cuda:0:{bytes}"))?,
        None => MemoryLimits::default(),
    };
    BackendModel::<Cuda>::compile_with(
        gpu,
        &g,
        &TritonLowering::new(),
        LoweringMode::Inference,
        &target,
        ROWS,
        false,
        &CompileOptions {
            memory,
            ..CompileOptions::default()
        },
    )
}

#[test]
fn test_a_memory_limit_is_respected_at_load_across_models_and_in_the_pool() {
    dotenv::dotenv().ok();
    let gpu = teeny_runtime::open().expect("opening the GPU");
    let x = vec![0.5f32; ROWS * IN];

    // No limit: the model loads and runs, and the ledger counts what it holds.
    let mut model = compile(&gpu, None).expect("compiling without a limit");
    assert_eq!(model.memory_domain(), "cuda:0");
    assert_eq!(model.memory_bytes(), LOADED);
    assert_eq!(held("cuda:0"), DEVICE_OVERHEAD_BYTES + LOADED);
    let to_dag = model.graph_to_dag().to_vec();
    let (_, down) = graph();
    model
        .run(&gpu, &[&x], &[to_dag[down]])
        .expect("running without a limit");
    let grown = model.memory_bytes();
    assert!(grown > LOADED, "the pool's activations count too");
    drop(model);
    assert_eq!(
        held("cuda:0"),
        DEVICE_OVERHEAD_BYTES,
        "dropping the model releases it"
    );

    // A limit smaller than the weights: refused before anything is allocated.
    let err = compile(&gpu, Some(DEVICE_OVERHEAD_BYTES + LOADED / 2))
        .err()
        .expect("weights over the limit are refused");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("cuda:0") && msg.contains("weights") && msg.contains("TEENY_MEMORY"),
        "{msg}"
    );
    assert_eq!(
        held("cuda:0"),
        DEVICE_OVERHEAD_BYTES,
        "nothing was reserved"
    );

    // Room for the weights but not the activations: loads, and the pool refuses to grow.
    let mut tight =
        compile(&gpu, Some(DEVICE_OVERHEAD_BYTES + LOADED + 1024)).expect("the weights fit");
    let err = tight
        .run(&gpu, &[&x], &[to_dag[down]])
        .expect_err("the activations don't fit");
    let msg = format!("{err:#}");
    assert!(msg.contains("activations"), "{msg}");

    // Two models on the GPU share its limit: the second doesn't fit beside the first.
    let limit = DEVICE_OVERHEAD_BYTES + grown + LOADED / 2;
    drop(tight);
    let first = compile(&gpu, Some(limit)).expect("the first model fits");
    assert!(
        compile(&gpu, Some(limit)).is_err(),
        "the second doesn't, beside it"
    );
    drop(first);
    compile(&gpu, Some(limit)).expect("it does once the first is dropped");

    // A split under the GPU's limit: all on the GPU doesn't fit, `up` on the CPU does.
    let cpu = <X86 as Backend>::Device::new(Default::default());
    let gpu_side = OnDevice::<Cuda>::new(
        &gpu,
        <Cuda as Backend>::default_target(&gpu).expect("the GPU's target"),
    )
    .expect("naming the GPU");
    let cpu_side = OnDevice::<X86>::new(
        &cpu,
        <X86 as Backend>::default_target(&cpu).expect("the CPU's target"),
    )
    .expect("naming the CPU");
    let devices: [&dyn SplitDevice<'_>; 2] = [&gpu_side, &cpu_side];
    let up_bytes = 4 * (HIDDEN * IN + HIDDEN) as u64;
    let limits = MemoryLimits::parse(&format!(
        "cuda:0:{}",
        DEVICE_OVERHEAD_BYTES + LOADED - up_bytes / 2
    ))
    .unwrap();
    let (g, _) = graph();
    let split = |pins: &str| {
        SplitModel::compile_with(
            &devices,
            &g,
            &TritonLowering::new(),
            LoweringMode::Inference,
            ROWS,
            false,
            &Pins::parse(pins).unwrap(),
            &limits,
        )
    };
    let err = split("").err().expect("all on the GPU is over its limit");
    assert!(format!("{err:#}").contains("cuda:0"), "{err:#}");
    let model = split("up=x86").expect("with `up` on the CPU, the GPU's share fits");
    assert_eq!(model.node_device(1), Some("x86"));
}
