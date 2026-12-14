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
use teeny_runtime::model::{BackendModel, CompileOptions, Feed, Pins};
use teeny_runtime::split::{
    Captured, Kept, OnDevice, SplitDevice, SplitDevices, SplitModel, SplitOptions, keep_split,
};
use teeny_runtime::state::{StateSlots, StateUpdate};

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
    // `skip` goes from the first GPU segment to the last on the GPU (teenygrad#491).
    assert_eq!(model.device_crossings(), 1, "values kept on the GPU");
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

/// A different input for each `salt`.
fn input_n(salt: usize) -> Vec<f32> {
    (0..ROWS * IN).map(|i| value(i, 7 + salt)).collect()
}

#[test]
fn test_gpu_stretches_replay_as_cuda_graphs_around_the_cpu_ops() {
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

    // GPU [up, skip], CPU [act, down], GPU [out]: two GPU stretches, a graph each.
    let (mut model, n) = split(&devices, "act=x86, down=x86");
    let outputs = [n.up, n.out];
    let direct: Vec<Vec<Vec<f32>>> = (0..3)
        .map(|salt| {
            model
                .run(&[&input_n(salt)], &outputs)
                .expect("a direct run")
        })
        .collect();
    assert_eq!(model.replayed(), 0);
    let captured = model
        .capture(&outputs, teeny_runtime::split::MIN_GRAPH_LAUNCHES)
        .expect("capturing");
    assert_eq!(
        captured,
        Captured {
            graphs: 2,
            direct: 0,
        }
    );
    // Replays with new inputs match the direct runs, several times over.
    for round in 0..2 {
        for (salt, want) in direct.iter().enumerate() {
            let got = model.run(&[&input_n(salt)], &outputs).expect("a replay");
            assert_eq!(model.replayed(), 2, "both GPU stretches replay");
            assert_close(
                &format!("up, round {round}, input {salt}"),
                &got[0],
                &want[0],
            );
            assert_close(
                &format!("out, round {round}, input {salt}"),
                &got[1],
                &want[1],
            );
        }
    }
    // A run for `act` needs only the first stretch, which returns what it was captured
    // for (`up` and `skip`, which the CPU reads), so it replays; the last isn't run.
    let got = model
        .run(&[&input_n(0)], &[n.act])
        .expect("a run for `act`");
    assert_eq!(model.replayed(), 1);
    assert!(got[0].iter().all(|&v| v >= 0.0), "act is a ReLU");

    // Stretches shorter than the threshold launch directly.
    let captured = model.capture(&outputs, usize::MAX).expect("capturing");
    assert_eq!(
        captured,
        Captured {
            graphs: 0,
            direct: 2,
        }
    );
    let got = model.run(&[&input_n(1)], &outputs).expect("a direct run");
    assert_eq!(model.replayed(), 0);
    assert_close("out, uncaptured", &got[1], &direct[1][1]);

    // With nothing on the CPU, the whole step is one graph.
    let (mut alone, n) = split(&devices, "");
    let captured = alone.capture(&[n.out], 1).expect("capturing");
    assert_eq!(captured.graphs, 1);
    let got = alone.run(&[&input_n(2)], &[n.out]).expect("a replay");
    assert_eq!(alone.replayed(), 1);
    assert_close("out, one graph", &got[0], &direct[2][1]);
}

/// Two CUDA contexts on one GPU, as a machine with two GPUs has (teenygrad#491): opening the
/// second makes it current, so every call for the first must make the first's current again.
#[test]
fn test_a_split_across_two_cuda_contexts_matches_one_gpu() {
    dotenv::dotenv().ok();
    let first = teeny_runtime::open().expect("opening the GPU");
    let second = teeny_runtime::open().expect("opening the GPU again, in a second context");
    // The first context, used after the second was opened.
    let want = on_gpu(&first);

    let target = |gpu| <Cuda as Backend>::default_target(gpu).expect("the GPU's target");
    // The second context stands in for a second GPU, under its name; the same layout as
    // `test_a_split_across_two_gpus_and_the_cpu_matches_one_gpu`.
    let cpu = <X86 as Backend>::Device::new(Default::default());
    let a = OnDevice::<Cuda>::new(&first, target(&first)).expect("naming the GPU");
    let b = OnDevice::<Cuda>::named("cuda:1", &second, target(&second));
    let c = OnDevice::<X86>::new(
        &cpu,
        <X86 as Backend>::default_target(&cpu).expect("the CPU's target"),
    )
    .expect("naming the CPU");
    let devices: [&dyn SplitDevice<'_>; 3] = [&a, &b, &c];

    // A third context, current while the split compiles, then destroyed: a segment that put
    // anything in it, rather than in its own device's context, fails from then on.
    let third = teeny_runtime::open().expect("opening the GPU a third time");
    let (mut model, n) = split(&devices, "act=x86, down=cuda:1");
    drop(third);
    assert_eq!(
        model.segments(),
        vec![("cuda:0", 2), ("x86", 1), ("cuda:1", 1), ("cuda:0", 1)],
        "segments"
    );
    // `up` to the CPU and `act` from it go through the host; `skip` stays on cuda:0, and
    // `down` is a peer copy from cuda:1 to cuda:0.
    assert_eq!(model.crossings(), 4);
    assert_eq!(model.device_crossings(), 2);

    // Asked for, `down` is read back, and its reader copies it in from the host.
    let got = model
        .run(&[&input()], &[n.down, n.out])
        .expect("running for down");
    let on_one = split(&devices[..1], "").0.run(&[&input()], &[n.down]);
    assert_close("down", &got[0], &on_one.expect("down on one GPU")[0]);
    assert_close("out, down asked for", &got[1], &want[2]);
    for run in 0..2 {
        let got = model
            .run(&[&input()], &[n.up, n.act, n.out])
            .unwrap_or_else(|e| panic!("running across two contexts (run {run}): {e:#}"));
        assert_close("up", &got[0], &want[0]);
        assert_close("act", &got[1], &want[1]);
        assert_close("out", &got[2], &want[2]);
    }

    // Replayed as a CUDA graph per segment, each in its own context.
    let captured = model.capture(&[n.out], 1).expect("capturing");
    assert_eq!(captured.graphs, 3, "{captured:?}");
    let got = model.run(&[&input()], &[n.out]).expect("replaying");
    assert_close("out, replayed", &got[0], &want[2]);
    drop(model);
}

/// A model on the first of two CUDA contexts keeps its buffers and kernels in the first: it
/// still runs after the second, current when the model compiled, is destroyed
/// (teenygrad#491).
#[test]
fn test_a_model_lives_in_its_own_devices_cuda_context() {
    dotenv::dotenv().ok();
    let first = teeny_runtime::open().expect("opening the GPU");
    let want = on_gpu(&first);

    let second = teeny_runtime::open().expect("opening the GPU again, in a second context");
    let (g, n, _) = graph();
    let target = <Cuda as Backend>::default_target(&first).expect("the GPU's target");
    let mut model = BackendModel::<Cuda>::compile_with(
        &first,
        &g,
        &TritonLowering::new(),
        LoweringMode::Inference,
        &target,
        ROWS,
        false,
        &CompileOptions::default(),
    )
    .unwrap_or_else(|e| panic!("compiling on the first context: {e:#}"));
    let slots: Vec<_> = model.param_info_named().collect();
    for (key, node, idx) in slots {
        model
            .load_param_f32(node, idx, &param(&key))
            .expect("loading a parameter");
    }
    let out = model.graph_to_dag()[n.out];
    let got = model
        .run(&first, &[&input()], &[out])
        .unwrap_or_else(|e| panic!("running on the first context: {e:#}"));
    assert_close("out", &got[0], &want[2]);

    drop(second);
    let got = model
        .run(&first, &[&input()], &[out])
        .unwrap_or_else(|e| panic!("running after the second context is gone: {e:#}"));
    assert_close("out, second context gone", &got[0], &want[2]);
}

/// A device list opens its devices in order, named as pins name them (teenygrad#491).
#[test]
fn test_a_device_list_opens_its_devices_named_as_pins_name_them() {
    dotenv::dotenv().ok();
    let want = on_gpu(&teeny_runtime::open().expect("opening the GPU"));
    let opened = SplitDevices::open("cuda, x86").expect("opening cuda and x86");
    let sides = opened.sides().expect("the devices' targets");
    let names: Vec<&str> = sides.iter().map(|d| d.name()).collect();
    assert_eq!(names, ["cuda:0", "x86"]);

    let devices: Vec<&dyn SplitDevice<'_>> = sides.iter().map(|d| d.as_ref()).collect();
    let (mut model, n) = split(&devices, "act=x86, down=x86");
    assert_eq!(
        model.segments(),
        vec![("cuda:0", 2), ("x86", 2), ("cuda:0", 1)]
    );
    let got = model.run(&[&input()], &[n.out]).expect("running");
    assert_close("out", &got[0], &want[2]);
}

#[test]
fn test_a_device_list_refuses_what_it_cant_open() {
    dotenv::dotenv().ok();
    let refused = |list: &str| match SplitDevices::open(list) {
        Ok(_) => panic!("`{list}` opened"),
        Err(e) => format!("{e:#}"),
    };
    let msg = refused("cuda:64");
    assert!(
        msg.contains("cuda:64") && msg.contains("this machine has"),
        "{msg}"
    );
    let msg = refused("cuda, cuda:0");
    assert!(msg.contains("cuda:0 twice"), "{msg}");
    let msg = refused("x86, x86");
    assert!(msg.contains("x86 twice"), "{msg}");
    let msg = refused("tpu");
    assert!(
        msg.contains("`tpu`") && msg.contains("cuda:<n>, x86"),
        "{msg}"
    );
    let msg = refused("cuda:one");
    assert!(msg.contains("`cuda:one`"), "{msg}");
    let msg = refused(" , ");
    assert!(msg.contains("names no devices"), "{msg}");
}

/// Two GPUs and the CPU, on a machine with two GPUs; skipped, with a note, on one with fewer
/// (teenygrad#491).
#[test]
fn test_a_split_across_two_gpus_and_the_cpu_matches_one_gpu() {
    use teeny_core::device::context::Context as _;
    dotenv::dotenv().ok();
    let gpus = <Cuda as Backend>::context()
        .and_then(|c| c.list_devices())
        .expect("listing the GPUs")
        .len();
    if gpus < 2 {
        println!("skipped: this machine has {gpus} GPU(s), and the test needs two");
        return;
    }
    let want = on_gpu(&teeny_runtime::open().expect("opening the GPU"));
    let opened = SplitDevices::open("cuda:0, cuda:1, x86").expect("opening two GPUs and x86");
    let sides = opened.sides().expect("the devices' targets");
    let devices: Vec<&dyn SplitDevice<'_>> = sides.iter().map(|d| d.as_ref()).collect();
    let (mut model, n) = split(&devices, "act=x86, down=cuda:1");
    assert_eq!(
        model.segments(),
        vec![("cuda:0", 2), ("x86", 1), ("cuda:1", 1), ("cuda:0", 1)]
    );
    let got = model
        .run(&[&input()], &[n.up, n.act, n.out])
        .expect("running");
    assert_close("up", &got[0], &want[0]);
    assert_close("act", &got[1], &want[1]);
    assert_close("out", &got[2], &want[2]);
    let captured = model.capture(&[n.out], 1).expect("capturing");
    assert_eq!(captured.graphs, 3, "{captured:?}");
    let got = model.run(&[&input()], &[n.out]).expect("replaying");
    assert_close("out, replayed", &got[0], &want[2]);
}

/// A placement's node-by-node devices win over pins, an input nothing reads still takes a
/// feed as it does on one device, and each side measures the graph's ops and its link to
/// the host (teenygrad#497).
#[test]
fn test_assigned_devices_take_the_same_feeds_and_each_side_measures_the_graph() {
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

    let (mut g, n, skip) = graph();
    // An input after `x` that no op reads.
    let unread = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(ROWS), Some(3)]);
    // `act` and `down` on the CPU by assignment, though a pin says everything is on the GPU.
    let assigned = [(n.act, 1), (n.down, 1)].into_iter().collect();
    let mut model = SplitModel::compile_options(
        &devices,
        &g,
        &TritonLowering::new(),
        LoweringMode::Inference,
        ROWS,
        false,
        &SplitOptions {
            pins: Pins::parse("*=cuda").expect("pins"),
            assigned,
            ..SplitOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("compiling with assigned devices: {e:#}"));
    assert_eq!(model.node_device(n.act), Some("x86"));
    assert_eq!(model.node_device(n.down), Some("x86"));
    assert_eq!(model.node_device(skip), Some("cuda:0"));
    assert_eq!(model.feed_nodes(), &[n.x, unread]);
    for (key, slot) in model.param_info_named() {
        model.load_param_f32(slot, &param(&key)).expect("loading");
    }
    let got = model
        .run(&[&input(), &[0.0; ROWS * 3]], &[n.out])
        .unwrap_or_else(|e| panic!("running: {e:#}"));
    assert_close("out", &got[0], &want[2]);

    // A device that isn't among them is refused.
    let wrong = [(n.act, 2)].into_iter().collect();
    let err = SplitModel::compile_options(
        &devices,
        &g,
        &TritonLowering::new(),
        LoweringMode::Inference,
        ROWS,
        false,
        &SplitOptions {
            assigned: wrong,
            ..SplitOptions::default()
        },
    )
    .err()
    .expect("device 2 of 2")
    .to_string();
    assert!(err.contains("there are 2"), "{err}");

    // Every op is timed on both sides, at both row counts; the Linears hold weights.
    let (g, n, _) = graph();
    let tune = teeny_runtime::tune::TuneOptions::default();
    for side in devices {
        let found = side
            .measure(
                &g,
                &TritonLowering::new(),
                LoweringMode::Inference,
                &[1, ROWS],
                &tune,
                &mut teeny_runtime::tune::Rng::new(5),
            )
            .unwrap_or_else(|e| panic!("measuring on {}: {e:#}", side.name()));
        for op in [n.up, n.act, n.down, n.out] {
            let ns = &found.ns[&op];
            assert!(
                ns.iter().all(|t| t.is_some_and(|t| t > 0.0)),
                "{} on {}: {ns:?}",
                op,
                side.name()
            );
        }
        assert_eq!(
            found.param_bytes[&n.up],
            ((HIDDEN * IN + HIDDEN) * 4) as u64
        );
        assert_eq!(found.param_bytes.get(&n.act).copied().unwrap_or(0), 0);
    }
    let link = gpu_side
        .measure_link()
        .expect("measuring the link")
        .expect("a GPU has a link to the host");
    assert!(link.latency_ns > 0.0 && link.bytes_per_ns > 0.1, "{link:?}");
    assert!(cpu_side.measure_link().expect("the CPU's link").is_none());
}

/// Two layers with a state each, a KV cache in miniature: `k_l = relu(h)`, `v_l = h + h`,
/// `seen_l = k_cache_l + v_cache_l`, where layer 1's `h` is `x2 = k_0 + v_0` (so a value
/// passes from layer 0 to layer 1).
struct States {
    graph: Graph,
    slots: Vec<StateSlots>,
    seen: [usize; 2],
}

const CAPACITY: usize = 10;

fn states() -> States {
    let mut g = Graph::new();
    let rows = vec![Some(ROWS), Some(IN)];
    let cache = vec![Some(CAPACITY), Some(IN)];
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, rows.clone());
    g.names.insert(x, "x".into());
    let (mut h, mut slots, mut seen) = (x, Vec::new(), Vec::new());
    for l in 0..2 {
        let kc = g.add_node(Op::Input, vec![], DtypeRepr::F32, cache.clone());
        let vc = g.add_node(Op::Input, vec![], DtypeRepr::F32, cache.clone());
        let k = g.add_node(Op::Relu, vec![h], DtypeRepr::F32, rows.clone());
        let v = g.add_node(Op::Add, vec![h, h], DtypeRepr::F32, rows.clone());
        let s = g.add_node(Op::Add, vec![kc, vc], DtypeRepr::F32, cache.clone());
        h = g.add_node(Op::Add, vec![k, v], DtypeRepr::F32, rows.clone());
        for (node, name) in [
            (kc, "kc"),
            (vc, "vc"),
            (k, "k"),
            (v, "v"),
            (s, "seen"),
            (h, "h"),
        ] {
            g.names.insert(node, format!("l{l}.{name}"));
        }
        slots.push(StateSlots {
            caches: [kc, vc],
            rows: [k, v],
        });
        seen.push(s);
    }
    States {
        graph: g,
        slots,
        seen: [seen[0], seen[1]],
    }
}

/// Runs `pins` over the two layers for three steps, as it comes and then recorded, checking
/// what each step reads and leaves, and returns where each layer's state is.
fn check_states(devices: &[&dyn SplitDevice<'_>], pins: &str) -> Vec<String> {
    let direct = check_states_recorded(devices, pins, false);
    assert_eq!(check_states_recorded(devices, pins, true), direct);
    direct
}

fn check_states_recorded(
    devices: &[&dyn SplitDevice<'_>],
    pins: &str,
    record: bool,
) -> Vec<String> {
    let States { graph, slots, seen } = states();
    let mut model = SplitModel::compile_options(
        devices,
        &graph,
        &TritonLowering::new(),
        LoweringMode::Inference,
        ROWS,
        false,
        &SplitOptions {
            pins: Pins::parse(pins).expect("pins"),
            states: slots.clone(),
            ..SplitOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("compiling ({pins}): {e:#}"));
    for s in &slots {
        let on = model.node_device(s.rows[0]);
        assert_eq!(on, model.node_device(s.rows[1]), "{pins}");
    }
    let graphs = if record {
        model.capture(&seen, 1).expect("capturing").graphs
    } else {
        0
    };
    let buffers: Vec<_> = slots
        .iter()
        .map(|s| model.alloc_state(s).expect("allocating state"))
        .collect();
    let mut want = vec![[vec![0.0f32; CAPACITY * IN], vec![0.0f32; CAPACITY * IN]]; 2];
    for (step, row) in [0, ROWS, 2].into_iter().enumerate() {
        let x: Vec<f32> = (0..ROWS * IN).map(|i| value(i, step)).collect();
        let feeds: Vec<Feed<'_>> = model
            .feed_nodes()
            .iter()
            .map(|node| {
                let state = slots.iter().zip(&buffers).find_map(|(s, b)| {
                    let i = s.caches.iter().position(|c| c == node)?;
                    Some(&b[i])
                });
                state.map_or(Feed::Copy(&x), Feed::State)
            })
            .collect();
        let updates: Vec<StateUpdate<'_>> = slots
            .iter()
            .zip(&buffers)
            .map(|(s, [k, v])| StateUpdate {
                rows: s.rows,
                into: [k, v],
            })
            .collect();
        let got = model
            .run_updating(&feeds, &seen, &updates, row)
            .unwrap_or_else(|e| panic!("running ({pins}): {e:#}"));
        assert_eq!(
            model.replayed(),
            graphs,
            "{pins}, step {step}: segments replayed"
        );
        for (got, [k, v]) in got.iter().zip(&want) {
            let sum: Vec<f32> = k.iter().zip(v).map(|(a, b)| a + b).collect();
            assert_eq!(*got, sum, "{pins}, step {step}: what the step read");
        }
        let mut h = x;
        for (want, buffers) in want.iter_mut().zip(&buffers) {
            let k: Vec<f32> = h.iter().map(|h| h.max(0.0)).collect();
            let v: Vec<f32> = h.iter().map(|h| h + h).collect();
            h = k.iter().zip(&v).map(|(a, b)| a + b).collect();
            for ((want, rows), buffer) in want.iter_mut().zip([k, v]).zip(buffers) {
                want[row * IN..(row + ROWS) * IN].copy_from_slice(&rows);
                let mut left = vec![0.0; CAPACITY * IN];
                buffer.read(0, &mut left).expect("reading state");
                assert_eq!(left, *want, "{pins}, step {step}: what the step left");
            }
        }
    }
    buffers.iter().map(|b| b[0].domain().to_string()).collect()
}

/// Each layer's state is on the device its ops are pinned to, every op that uses it moves
/// there with the one that is pinned, and conflicting pins are refused (teenygrad#514).
#[test]
fn test_ops_that_share_a_state_run_where_it_is() {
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

    assert_eq!(check_states(&devices, ""), ["cuda:0", "cuda:0"]);
    assert_eq!(check_states(&devices, "*=x86"), ["host", "host"]);
    // One pinned op of a layer takes the rest of its group.
    assert_eq!(check_states(&devices, "l1.seen=x86"), ["cuda:0", "host"]);
    assert_eq!(check_states(&devices, "l0.k=x86"), ["host", "cuda:0"]);
    // An op that only reads the new rows can be anywhere: here it needs them on the CPU,
    // and the state on the GPU still gets them.
    assert_eq!(check_states(&devices, "l*.h=x86"), ["cuda:0", "cuda:0"]);

    let States { graph, slots, .. } = states();
    let err = SplitModel::compile_options(
        &devices,
        &graph,
        &TritonLowering::new(),
        LoweringMode::Inference,
        ROWS,
        false,
        &SplitOptions {
            pins: Pins::parse("l0.seen=x86, l0.v=cuda").expect("pins"),
            states: slots,
            ..SplitOptions::default()
        },
    )
    .err()
    .expect("one state on two devices")
    .to_string();
    for part in ["l0.seen", "l0.v", "x86", "cuda:0", "share a state"] {
        assert!(err.contains(part), "{err}");
    }
}
