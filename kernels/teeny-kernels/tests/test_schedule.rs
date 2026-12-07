// The sequential schedule (teenygrad#369): `Placement::Sequential` lays a forward run out
// once, every launch's arguments packed, and replays it while the outputs and row count stay
// the same. It must give exactly what a run planned as it comes (`off`) gives; training runs
// ignore it.
//
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_schedule

#![cfg(all(
    feature = "hardware",
    any(feature = "cuda", riscv_backend, x86_backend)
))]

mod testing;

use crate::testing::{compile, device_and_target};
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_runtime::model::{Placement, RuntimeModel};

const ROWS: usize = 5;
const IN: usize = 8;
/// Not a multiple of four, so the Linear writes a padded buffer the schedule unpads.
const OUT: usize = 6;

/// Distinct values, exact in TF32, so a wrong index or a stale buffer shows.
fn vals(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + salt) % 13) as f32 * 0.0625 - 0.375)
        .collect()
}

/// `x [5, 8] -> relu (a) -> Linear 8->6 (b) -> relu (c)`, and `a + x` (d) beside it.
fn graph() -> (Graph, [usize; 4]) {
    let mut g = Graph::new();
    let shape = |n| vec![Some(ROWS), Some(n)];
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape(IN));
    let a = g.add_node(Op::Relu, vec![x], DtypeRepr::F32, shape(IN));
    let b = g.add_node(
        Op::Linear {
            in_features: IN,
            out_features: OUT,
            has_bias: true,
        },
        vec![a],
        DtypeRepr::F32,
        shape(OUT),
    );
    let c = g.add_node(Op::Relu, vec![b], DtypeRepr::F32, shape(OUT));
    let d = g.add_node(Op::Add, vec![a, x], DtypeRepr::F32, shape(IN));
    (g, [a, b, c, d])
}

/// Fills every parameter slot of `model` with distinct values.
fn load_params(model: &mut RuntimeModel<'_>) {
    let view = &*model;
    let slots: Vec<(usize, usize)> = (0..view.graph_to_dag().len())
        .flat_map(|node| {
            (0..)
                .take_while(move |&param| view.param_shape(node, param).is_some())
                .map(move |param| (node, param))
                .collect::<Vec<_>>()
        })
        .collect();
    for (k, (node, param)) in slots.into_iter().enumerate() {
        let n: usize = model.param_shape(node, param).unwrap().iter().product();
        model.load_param_f32(node, param, &vals(n, 3 + k)).unwrap();
    }
}

#[test]
fn test_sequential_schedule_matches_run_inner() {
    dotenv::dotenv().ok();
    let (graph, nodes) = graph();
    let (device, target) = device_and_target();
    let mut off = compile(&device, &target, &graph, ROWS, LoweringMode::Inference);
    let mut seq = compile(&device, &target, &graph, ROWS, LoweringMode::Inference);
    load_params(&mut off);
    load_params(&mut seq);
    seq.set_placement(Placement::Sequential);
    assert_eq!(seq.schedule_refusal(), None);
    let outputs: Vec<usize> = nodes.iter().map(|&g| off.graph_to_dag()[g]).collect();

    // Several runs replay the one schedule, each with new feeds.
    for salt in 0..3 {
        let x = vals(ROWS * IN, salt);
        let want = off.run(&device, &[&x], &outputs).unwrap();
        assert_eq!(
            seq.run(&device, &[&x], &outputs).unwrap(),
            want,
            "feed {salt}"
        );
    }
    // Other outputs lay a new schedule out.
    let x = vals(ROWS * IN, 9);
    let last = &outputs[2..3];
    assert_eq!(
        seq.run(&device, &[&x], last).unwrap(),
        off.run(&device, &[&x], last).unwrap()
    );
}

#[test]
fn test_placement_parses_off_and_sequential_only() {
    assert_eq!("off".parse::<Placement>().unwrap(), Placement::Off);
    assert_eq!("".parse::<Placement>().unwrap(), Placement::Off);
    assert_eq!(
        "sequential".parse::<Placement>().unwrap(),
        Placement::Sequential
    );
    let err = "auto".parse::<Placement>().unwrap_err().to_string();
    assert!(err.contains("`off` and `sequential`"), "{err}");
}

#[cfg(feature = "training")]
#[test]
fn test_training_ignores_placement() {
    dotenv::dotenv().ok();
    let (graph, nodes) = graph();
    let (device, target) = device_and_target();
    let mut off = compile(&device, &target, &graph, ROWS, LoweringMode::Training);
    let mut seq = compile(&device, &target, &graph, ROWS, LoweringMode::Training);
    load_params(&mut off);
    load_params(&mut seq);
    seq.set_placement(Placement::Sequential);
    let outputs: Vec<usize> = nodes.iter().map(|&g| off.graph_to_dag()[g]).collect();
    let x = vals(ROWS * IN, 5);
    let want = off.forward_train(&device, &[&x], &outputs).unwrap();
    assert_eq!(seq.forward_train(&device, &[&x], &outputs).unwrap(), want);
    // The backward pass that follows reads the activations the forward run kept.
    let seed = vec![1.0; ROWS * OUT];
    let c = outputs[2];
    off.backward(&device, &[(c, &seed)]).unwrap();
    seq.backward(&device, &[(c, &seed)]).unwrap();
}
