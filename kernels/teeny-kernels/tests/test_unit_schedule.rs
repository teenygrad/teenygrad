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

// A schedule across memory domains (teenygrad#391): elementwise ops split between the x86 CPU
// and a GPU, with a copy wherever one reads the other's value, against the same ops all on
// the CPU.
//
//   cargo test -p teeny-kernels --features cuda,x86,hardware,training --test test_unit_schedule

#![cfg(all(feature = "hardware", feature = "cuda", feature = "x86"))]

use teeny_core::device::backend::Backend;
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::{ExecutableOp, LoweringMode};
use teeny_core::utils::dag::Dag;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::backends::{Cuda, X86};
use teeny_runtime::unit::{Schedule, Source, Task, Units};

const ROWS: usize = 8;
const COLS: usize = 256;
/// SELU's scale, which is all of SELU for the non-negative values a ReLU leaves.
const SELU_SCALE: f32 = 1.050_701;

/// `x [8, 256] -> Relu -> Selu`, lowered: the DAG and the Relu's and Selu's nodes in it.
fn lowered() -> (Dag<Box<dyn ExecutableOp>>, usize, usize) {
    let mut g = Graph::new();
    let shape = vec![Some(ROWS), Some(COLS)];
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
    let relu = g.add_node(Op::Relu, vec![x], DtypeRepr::F32, shape.clone());
    let selu = g.add_node(Op::Selu, vec![relu], DtypeRepr::F32, shape);
    let (dag, graph_to_dag) = TritonLowering::new()
        .lower_with_mapping(&g, LoweringMode::Inference)
        .expect("lowering");
    (dag, graph_to_dag[relu], graph_to_dag[selu])
}

fn input() -> Vec<f32> {
    (0..ROWS * COLS)
        .map(|i| ((i * 37) % 101) as f32 / 25.0 - 2.0)
        .collect()
}

fn reference() -> Vec<f32> {
    input().iter().map(|&x| SELU_SCALE * x.max(0.0)).collect()
}

fn assert_close(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-5 * w.abs().max(1.0),
            "{name}[{i}] = {g}, want {w}"
        );
    }
}

/// The GPU as unit 0, and the CPU's whole-device unit as unit 1 (its core groups, if any,
/// follow).
fn with_units(check: impl FnOnce(&Units<'_>)) {
    dotenv::dotenv().ok();
    let gpu = teeny_runtime::open().expect("opening the GPU");
    let cpu = <X86 as Backend>::Device::new(Default::default());
    let mut units = Units::new();
    units.add::<Cuda>(&gpu).expect("the GPU's units");
    units.add::<X86>(&cpu).expect("the CPU's units");
    assert!(units.len() >= 2, "a GPU unit and a CPU unit");
    check(&units);
}

/// Relu on unit `relu_on`, then Selu on unit `selu_on`; the result and the copies made.
fn relu_then_selu(units: &Units<'_>, relu_on: usize, selu_on: usize) -> (Vec<f32>, usize) {
    let (dag, relu, selu) = lowered();
    let shape = vec![ROWS, COLS];
    let tasks = [
        Task {
            op: dag.node(relu).value.as_ref(),
            unit: relu_on,
            inputs: vec![Source::Feed(0)],
            output_shape: shape.clone(),
        },
        Task {
            op: dag.node(selu).value.as_ref(),
            unit: selu_on,
            inputs: vec![Source::Task(0)],
            output_shape: shape.clone(),
        },
    ];
    let mut schedule = Schedule::build(units, &tasks, &[shape]).expect("building");
    let out = schedule.run(&[&input()], 1).expect("running");
    (out, schedule.copies())
}

#[test]
fn test_cuda_op_result_matches_cpu_op() {
    const GPU: usize = 0;
    const CPU: usize = 1;
    with_units(|units| {
        let want = reference();
        let (cpu, copies) = relu_then_selu(units, CPU, CPU);
        assert_eq!(copies, 0, "one domain needs no copy");
        assert_close("cpu", &cpu, &want);

        // The feed stays on the CPU; the ReLU's output is copied to the GPU for the SELU.
        let (cpu_gpu, copies) = relu_then_selu(units, CPU, GPU);
        assert_eq!(copies, 1);
        assert_close("cpu then gpu", &cpu_gpu, &cpu);

        // The feed is copied to the GPU, and the ReLU's output back for the CPU's SELU.
        let (gpu_cpu, copies) = relu_then_selu(units, GPU, CPU);
        assert_eq!(copies, 2);
        assert_close("gpu then cpu", &gpu_cpu, &cpu);
    });
}

#[test]
fn test_borrowed_feed_is_not_passed_to_cuda() {
    const GPU: usize = 0;
    const CPU: usize = 1;
    with_units(|units| {
        let (dag, relu, _) = lowered();
        let shape = vec![ROWS, COLS];
        let task = |unit| Task {
            op: dag.node(relu).value.as_ref(),
            unit,
            inputs: vec![Source::Feed(0)],
            output_shape: shape.clone(),
        };
        let mut schedule =
            Schedule::build(units, &[task(CPU), task(GPU)], &[shape.clone()]).expect("building");
        assert_eq!(schedule.copies(), 1, "only the GPU's read is copied");
        let feed = input();
        let on_cpu = schedule.run(&[&feed], 0).expect("running");
        let on_gpu = schedule.run(&[&feed], 1).expect("running");
        let feed_ptr = feed.as_ptr().cast_mut().cast();
        assert_eq!(
            schedule.last_inputs(0),
            &[feed_ptr],
            "the CPU reads the feed in place"
        );
        assert_ne!(
            schedule.last_inputs(1),
            &[feed_ptr],
            "the GPU reads its own copy"
        );
        assert_close("relu", &on_gpu, &on_cpu);
    });
}

#[test]
fn test_a_cuda_graph_refuses_a_cpu_task() {
    const GPU: usize = 0;
    const CPU: usize = 1;
    with_units(|units| {
        let (dag, relu, selu) = lowered();
        let shape = vec![ROWS, COLS];
        let tasks = [
            Task {
                op: dag.node(relu).value.as_ref(),
                unit: CPU,
                inputs: vec![Source::Feed(0)],
                output_shape: shape.clone(),
            },
            Task {
                op: dag.node(selu).value.as_ref(),
                unit: GPU,
                inputs: vec![Source::Task(0)],
                output_shape: shape.clone(),
            },
        ];
        let mut schedule = Schedule::build(units, &tasks, &[shape]).expect("building");
        let err = schedule
            .lower_to_cuda_graph()
            .expect_err("a CPU task in a CUDA graph");
        assert!(format!("{err:#}").contains("GPU"), "{err:#}");
        assert_eq!(schedule.cuda_streams(), 0);
        // Still runs launch by launch.
        let out = schedule.run(&[&input()], 1).expect("running");
        assert_close("unrecorded", &out, &reference());
    });
}
