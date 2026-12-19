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

// A unit schedule as one CUDA graph, with a stream per unit (teenygrad#392), against the same
// schedule run launch by launch.
//
//   cargo test -p teeny-kernels --features cuda,hardware,training --test test_cuda_graph_schedule

#![cfg(all(feature = "hardware", feature = "cuda"))]

use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::{ExecutableOp, LoweringMode};
use teeny_core::utils::dag::Dag;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::backends::Cuda;
use teeny_runtime::unit::{Schedule, Source, Task, Units};

const ROWS: usize = 8;
const COLS: usize = 256;

fn input(seed: usize) -> Vec<f32> {
    (0..ROWS * COLS)
        .map(|i| ((i * 37 + seed * 11) % 101) as f32 / 25.0 - 2.0)
        .collect()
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

/// `x [8, 256]` through `ops`, each node reading the nodes `inputs` names (the input is node
/// 0), lowered; the DAG and each op's node in it.
fn lowered(ops: &[(Op, Vec<usize>)]) -> (Dag<Box<dyn ExecutableOp>>, Vec<usize>) {
    let mut g = Graph::new();
    let shape = vec![Some(ROWS), Some(COLS)];
    let mut nodes = vec![g.add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone())];
    for (op, inputs) in ops {
        let inputs = inputs.iter().map(|&i| nodes[i]).collect();
        nodes.push(g.add_node(op.clone(), inputs, DtypeRepr::F32, shape.clone()));
    }
    let (dag, graph_to_dag) = TritonLowering::new()
        .lower_with_mapping(&g, LoweringMode::Inference)
        .expect("lowering");
    let ops = nodes[1..].iter().map(|&n| graph_to_dag[n]).collect();
    (dag, ops)
}

/// The tasks for `ops` on `units`: a node reading node 0 reads feed 0, and one reading node
/// `n > 0` reads task `n - 1`.
fn tasks<'o>(
    dag: &'o Dag<Box<dyn ExecutableOp>>,
    nodes: &[usize],
    reads: &[Vec<usize>],
    units: &[usize],
) -> Vec<Task<'o>> {
    nodes
        .iter()
        .zip(reads)
        .zip(units)
        .map(|((&node, reads), &unit)| Task {
            op: dag.node(node).value.as_ref(),
            unit,
            inputs: reads
                .iter()
                .map(|&r| {
                    if r == 0 {
                        Source::Feed(0)
                    } else {
                        Source::Task(r - 1)
                    }
                })
                .collect(),
            output_shape: vec![ROWS, COLS],
        })
        .collect()
}

#[test]
fn test_off_cuda_capture_replays() {
    dotenv::dotenv().ok();
    let gpu = teeny_runtime::open().expect("opening the GPU");
    let mut units = Units::new();
    units.add::<Cuda>(&gpu).expect("the GPU's unit");
    let reads = vec![vec![0], vec![1]];
    let (dag, nodes) = lowered(&[(Op::Relu, reads[0].clone()), (Op::Selu, reads[1].clone())]);
    let tasks = tasks(&dag, &nodes, &reads, &[0, 0]);
    let shape = vec![ROWS, COLS];
    let mut sequential = Schedule::build(&units, &tasks, &[shape.clone()]).expect("building");
    let mut graph = Schedule::build(&units, &tasks, &[shape]).expect("building");
    graph.lower_to_cuda_graph().expect("recording");
    assert_eq!(
        graph.cuda_streams(),
        1,
        "one unit, one stream: today's capture"
    );
    // Replayed with new feeds each time: the graph's copies run afresh.
    for seed in 0..3 {
        let x = input(seed);
        let want = sequential.run(&[&x], 1).expect("running");
        let got = graph.run(&[&x], 1).expect("replaying");
        assert_close(&format!("replay {seed}"), &got, &want);
    }
}

#[test]
fn test_two_streams_replay_a_diamond() {
    dotenv::dotenv().ok();
    let gpu = teeny_runtime::open().expect("opening the GPU");
    // The GPU twice, as two units of one domain: the diamond's arms go on separate streams.
    let mut units = Units::new();
    units.add::<Cuda>(&gpu).expect("the GPU's unit");
    units.add::<Cuda>(&gpu).expect("the GPU's unit, again");
    assert_eq!(units.len(), 2);
    //   x -> relu -> selu ----> add
    //            \-> sigmoid -/
    let reads = vec![vec![0], vec![1], vec![1], vec![2, 3]];
    let (dag, nodes) = lowered(&[
        (Op::Relu, reads[0].clone()),
        (Op::Selu, reads[1].clone()),
        (Op::Sigmoid, reads[2].clone()),
        (Op::Add, reads[3].clone()),
    ]);
    let on = [0, 0, 1, 0];
    let shape = vec![ROWS, COLS];
    let mut sequential =
        Schedule::build(&units, &tasks(&dag, &nodes, &reads, &on), &[shape.clone()])
            .expect("building");
    let mut graph =
        Schedule::build(&units, &tasks(&dag, &nodes, &reads, &on), &[shape]).expect("building");
    graph.lower_to_cuda_graph().expect("recording");
    assert_eq!(graph.cuda_streams(), 2);
    assert_eq!(graph.copies(), 1, "the feed, once, shared by both units");
    for seed in 0..3 {
        let x = input(seed);
        let want = sequential.run(&[&x], 3).expect("running");
        let got = graph.run(&[&x], 3).expect("replaying");
        assert_close(&format!("replay {seed}"), &got, &want);
        // And the formula, so equal-and-wrong can't pass.
        let formula: Vec<f32> = x
            .iter()
            .map(|&v| {
                let r = v.max(0.0);
                1.050_701 * r + 1.0 / (1.0 + (-r).exp())
            })
            .collect();
        assert_close(&format!("formula {seed}"), &got, &formula);
    }
}

#[test]
fn test_a_graph_refuses_an_empty_schedule() {
    dotenv::dotenv().ok();
    let gpu = teeny_runtime::open().expect("opening the GPU");
    let mut units = Units::new();
    units.add::<Cuda>(&gpu).expect("the GPU's unit");
    let mut empty = Schedule::build(&units, &[], &[]).expect("building");
    assert!(empty.lower_to_cuda_graph().is_err());
    assert_eq!(empty.cuda_streams(), 0);
}
