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

// One model across a CUDA GPU and the x86 CPU (teenygrad#474): `SplitModel` places the ops
// `TEENY_PLACE`-style pins name on the CPU, the rest on the GPU, compiles each run of ops as a
// model on its backend, and its answers match the same graph run on the GPU alone.
//
//   cargo test -p teeny-kernels --features cuda,x86,hardware --test test_split_model

#![cfg(all(feature = "hardware", feature = "cuda", feature = "x86"))]

use teeny_core::device::backend::Backend;
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::backends::{Cuda, X86};
use teeny_runtime::model::{BackendModel, CompileOptions, Pins};
use teeny_runtime::split::{Kept, OnDevice, SplitDevice, SplitModel, keep_split};

const ROWS: usize = 4;
const IN: usize = 32;
const HIDDEN: usize = 48;
const OUT: usize = 16;

/// The graph's nodes a test feeds, loads and reads.
struct Nodes {
    x: usize,
    up: usize,
    act: usize,
    down: usize,
    out: usize,
}

/// `x -> up (Linear IN->HIDDEN) -> act (Relu) -> down (Linear HIDDEN->OUT)`, plus
/// `out = down + skip(x)` where `skip` is a Linear IN->OUT reading `x` too.
fn graph() -> (Graph, Nodes, usize) {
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
    let down = linear(&mut g, act, HIDDEN, OUT);
    let skip = linear(&mut g, x, IN, OUT);
    let out = g.add_node(
        Op::Add,
        vec![down, skip],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(OUT)],
    );
    for (node, name) in [
        (x, "x"),
        (up, "up"),
        (act, "act"),
        (down, "down"),
        (skip, "skip"),
        (out, "out"),
    ] {
        g.names.insert(node, name.to_string());
    }
    (
        g,
        Nodes {
            x,
            up,
            act,
            down,
            out,
        },
        skip,
    )
}

/// A value in [-1, 1) that differs from one index (and `salt`) to the next.
fn value(i: usize, salt: usize) -> f32 {
    ((i * 37 + salt * 11) % 64) as f32 / 32.0 - 1.0
}

/// Each parameter slot's data, by its `<node>.<slot>` key.
fn param(key: &str) -> Vec<f32> {
    let (salt, n) = match key {
        "up.weight" => (1, HIDDEN * IN),
        "up.bias" => (2, HIDDEN),
        "down.weight" => (3, OUT * HIDDEN),
        "down.bias" => (4, OUT),
        "skip.weight" => (5, OUT * IN),
        "skip.bias" => (6, OUT),
        _ => panic!("unexpected parameter slot {key}"),
    };
    (0..n).map(|i| value(i, salt) / 4.0).collect()
}

fn input() -> Vec<f32> {
    (0..ROWS * IN).map(|i| value(i, 7)).collect()
}

/// `up`, `act` and `out`, from the graph run on the GPU alone.
fn on_gpu(gpu: &<Cuda as Backend>::Device<'_>) -> Vec<Vec<f32>> {
    let (g, n, _) = graph();
    let target = <Cuda as Backend>::default_target(gpu).expect("the GPU's target");
    let mut model = BackendModel::<Cuda>::compile_with(
        gpu,
        &g,
        &TritonLowering::new(),
        LoweringMode::Inference,
        &target,
        ROWS,
        false,
        &CompileOptions::default(),
    )
    .unwrap_or_else(|e| panic!("compiling on the GPU: {e:#}"));
    let slots: Vec<_> = model.param_info_named().collect();
    for (key, node, idx) in slots {
        model
            .load_param_f32(node, idx, &param(&key))
            .expect("loading a parameter");
    }
    let to_dag = model.graph_to_dag().to_vec();
    model
        .run(
            gpu,
            &[&input()],
            &[to_dag[n.up], to_dag[n.act], to_dag[n.out]],
        )
        .unwrap_or_else(|e| panic!("running on the GPU: {e:#}"))
}

/// The graph split by `pins` across `devices`, loaded.
fn split<'a>(devices: &[&dyn SplitDevice<'a>], pins: &str) -> (SplitModel<'a>, Nodes) {
    let (g, n, _) = graph();
    let mut model = SplitModel::compile(
        devices,
        &g,
        &TritonLowering::new(),
        LoweringMode::Inference,
        ROWS,
        false,
        &Pins::parse(pins).expect("pins"),
    )
    .unwrap_or_else(|e| panic!("compiling the split model ({pins}): {e:#}"));
    for (key, slot) in model.param_info_named() {
        model
            .load_param_f32(slot, &param(&key))
            .expect("loading a parameter");
    }
    (model, n)
}

fn assert_close(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-4 * w.abs().max(1.0),
            "{name}[{i}] = {g}, want {w}"
        );
    }
}

#[test]
fn test_ops_pinned_to_the_cpu_match_the_gpu_alone() {
    dotenv::dotenv().ok();
    let gpu = teeny_runtime::open().expect("opening the GPU");
    let cpu = <X86 as Backend>::Device::new(Default::default());
    let want = on_gpu(&gpu);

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

    // `act` and `down` on the CPU: GPU [up, skip], CPU [act, down], GPU [out].
    let (mut model, n) = split(&devices, "act=x86, down=x86");
    assert_eq!(
        model.segments(),
        vec![("cuda:0", 2), ("x86", 2), ("cuda:0", 1)],
        "segments"
    );
    assert_eq!(model.node_device(n.act), Some("x86"));
    assert_eq!(model.node_device(n.down), Some("x86"));
    assert_eq!(model.node_device(n.up), Some("cuda:0"));
    // `up` goes to the CPU, and `down` and `skip` to the last GPU segment.
    assert_eq!(model.crossings(), 3, "values passed between segments");
    assert_eq!(model.feed_nodes(), &[n.x]);
    let got = model
        .run(&[&input()], &[n.up, n.act, n.out])
        .unwrap_or_else(|e| panic!("running the split model: {e:#}"));
    assert_close("up", &got[0], &want[0]);
    assert_close("act", &got[1], &want[1]);
    assert_close("out", &got[2], &want[2]);

    // A second run on the same model gives the same answer.
    let again = model.run(&[&input()], &[n.out]).expect("running again");
    assert_close("out, again", &again[0], &want[2]);

    // `cuda` is shorthand for `cuda:0`.
    let (model, _) = split(&devices, "act=x86, *=cuda");
    assert_eq!(
        model.segments(),
        vec![("cuda:0", 2), ("x86", 1), ("cuda:0", 2)]
    );

    // Everything on the CPU, by pinning every op there.
    let (mut model, n) = split(&devices, "*=x86");
    assert_eq!(model.segments(), vec![("x86", 5)]);
    assert_eq!(model.crossings(), 0);
    let got = model
        .run(&[&input()], &[n.out])
        .expect("running on the CPU alone");
    assert_close("out, CPU alone", &got[0], &want[2]);
}

#[test]
fn test_a_pin_to_an_unknown_device_is_refused() {
    dotenv::dotenv().ok();
    let gpu = teeny_runtime::open().expect("opening the GPU");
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
    let (g, _, _) = graph();
    let err = SplitModel::compile(
        &devices,
        &g,
        &TritonLowering::new(),
        LoweringMode::Inference,
        ROWS,
        false,
        &Pins::parse("act=tpu").expect("pins"),
    )
    .err()
    .expect("a pin to `tpu` is refused");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("`tpu`") && msg.contains("cuda:0, x86"),
        "{msg}"
    );
}

#[test]
fn test_the_gate_keeps_the_faster_of_the_split_and_the_gpu_alone() {
    dotenv::dotenv().ok();
    let gpu = teeny_runtime::open().expect("opening the GPU");
    let cpu = <X86 as Backend>::Device::new(Default::default());
    let want = on_gpu(&gpu);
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
    let (mut split_model, n) = split(&devices, "act=x86, down=x86");
    let (mut alone, _) = split(&devices, "");
    assert_eq!(
        alone.segments(),
        vec![("cuda:0", 5)],
        "no pins: all on the first device"
    );
    assert_eq!(alone.feed_lens(), &[ROWS * IN]);

    let kept = keep_split(&mut split_model, &mut alone, &[n.out], 5).expect("measuring");
    println!("{kept:?}");
    let model = match kept {
        Kept::Split { split, alone } => {
            assert!(split < alone, "{kept:?}");
            &mut split_model
        }
        Kept::Alone { split, alone: a } => {
            assert!(split >= a, "{kept:?}");
            &mut alone
        }
    };
    // Whichever is kept still answers correctly.
    let got = model
        .run(&[&input()], &[n.out])
        .expect("running the kept model");
    assert_close("out, kept", &got[0], &want[2]);
}
