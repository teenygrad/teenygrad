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
use teeny_core::device::Device as _;
use teeny_core::device::buffer::Buffer as _;
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_runtime::model::{DeviceValue, Feed, Placement, RuntimeModel};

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

/// An input read in place gives what a copied one does, on a run planned as it comes, a
/// replayed schedule and a capture, and the run after it doesn't read the old address.
#[test]
fn test_inputs_read_in_place_match_copied_ones() {
    dotenv::dotenv().ok();
    let (graph, nodes) = graph();
    let (device, target) = device_and_target();
    let build = || {
        let mut m = compile(&device, &target, &graph, ROWS, LoweringMode::Inference);
        load_params(&mut m);
        m
    };
    let (mut off, mut direct, mut seq, mut captured) = (build(), build(), build(), build());
    seq.set_placement(Placement::Sequential);
    let outputs: Vec<usize> = nodes.iter().map(|&g| off.graph_to_dag()[g]).collect();
    let capture = captured.capture(&device, &outputs).unwrap();
    let words = ROWS * IN;

    for salt in 0..3 {
        let x = vals(words, salt);
        let want = off.run(&device, &[&x], &outputs).unwrap();
        let mut held = device.buffer::<f32>(words).unwrap();
        held.to_device(&x).unwrap();
        // SAFETY: `held` is this device's, holds `words` words, and outlives the runs.
        let in_place = unsafe { Feed::in_place(DeviceValue::of(&held, words)) };
        for feed in [in_place, Feed::Borrow(&x)] {
            let copied = match feed {
                Feed::Borrow(_) if !teeny_runtime::HOST_MEMORY => words,
                _ => 0,
            };
            assert_eq!(direct.run_feeds(&device, &[feed], &outputs).unwrap(), want);
            assert_eq!(direct.copied_input_words(), copied, "direct {feed:?}");
            assert_eq!(seq.run_feeds(&device, &[feed], &outputs).unwrap(), want);
            let got = captured
                .run_captured_feeds(&device, &capture, &[feed])
                .unwrap();
            assert_eq!(got, want);
            // A recorded pass reads the model's own buffers, and a schedule of these ops is
            // recorded where a capture is.
            let copied = if capture.recorded() { words } else { copied };
            assert_eq!(seq.copied_input_words(), copied, "scheduled {feed:?}");
            assert_eq!(captured.copied_input_words(), copied, "captured {feed:?}");
        }
    }
    // Copied again: the launches go back to the model's own input buffer.
    let x = vals(words, 8);
    let want = off.run(&device, &[&x], &outputs).unwrap();
    assert_eq!(direct.run(&device, &[&x], &outputs).unwrap(), want);
    assert_eq!(seq.run(&device, &[&x], &outputs).unwrap(), want);

    // An input asked for as an output is read back from the model's buffer, so it's copied.
    let input = off.graph_to_dag()[0];
    let y = vals(words, 9);
    let got = direct
        .run_feeds(&device, &[Feed::Borrow(&y)], &[input, outputs[0]])
        .unwrap();
    assert_eq!(got[0], y);
    assert_eq!(direct.copied_input_words(), words);
}

#[test]
fn test_placement_parses_off_sequential_and_auto() {
    assert_eq!("off".parse::<Placement>().unwrap(), Placement::Off);
    assert_eq!("".parse::<Placement>().unwrap(), Placement::Off);
    assert_eq!(
        "sequential".parse::<Placement>().unwrap(),
        Placement::Sequential
    );
    assert_eq!("auto".parse::<Placement>().unwrap(), Placement::Auto);
    let err = "fastest".parse::<Placement>().unwrap_err().to_string();
    assert!(err.contains("`off`, `sequential` and `auto`"), "{err}");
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

/// `x [5, 8]`, then `depth` Linear 8->8 + ReLU pairs, with a skip `+ x` every other pair:
/// activations of several lifetimes, and parameters in every Linear.
fn deep_graph(depth: usize) -> (Graph, usize) {
    let mut g = Graph::new();
    let shape = vec![Some(ROWS), Some(IN)];
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
    let mut last = x;
    for layer in 0..depth {
        let linear = g.add_node(
            Op::Linear {
                in_features: IN,
                out_features: IN,
                has_bias: true,
            },
            vec![last],
            DtypeRepr::F32,
            shape.clone(),
        );
        last = g.add_node(Op::Relu, vec![linear], DtypeRepr::F32, shape.clone());
        if layer % 2 == 1 {
            last = g.add_node(Op::Add, vec![last, x], DtypeRepr::F32, shape.clone());
        }
    }
    (g, last)
}

#[test]
fn test_sequential_arena_matches_pool_results() {
    dotenv::dotenv().ok();
    let (graph, last) = deep_graph(6);
    let (device, target) = device_and_target();
    let mut off = compile(&device, &target, &graph, ROWS, LoweringMode::Inference);
    let mut seq = compile(&device, &target, &graph, ROWS, LoweringMode::Inference);
    load_params(&mut off);
    load_params(&mut seq);
    seq.set_placement(Placement::Sequential);
    let out = [off.graph_to_dag()[last]];
    for salt in 0..3 {
        let x = vals(ROWS * IN, salt);
        let want = off.run(&device, &[&x], &out).unwrap();
        assert_eq!(seq.run(&device, &[&x], &out).unwrap(), want, "feed {salt}");
    }
    // The arena shares storage between buffers whose lifetimes don't meet. Its peak also
    // counts padded staging rows and kernel scratch, which `off` keeps in buffers each op
    // holds outside its pool, so the two peaks aren't compared.
    let arena = seq.buffer_stats();
    assert!(arena.peak_words > 0 && arena.reused > 0, "{arena:?}");
    assert!(arena.peak_words <= arena.allocated_words, "{arena:?}");
}

#[test]
fn test_arena_does_not_reuse_a_parameter_buffer() {
    dotenv::dotenv().ok();
    let (graph, last) = deep_graph(4);
    let (device, target) = device_and_target();
    let mut seq = compile(&device, &target, &graph, ROWS, LoweringMode::Inference);
    load_params(&mut seq);
    seq.set_placement(Placement::Sequential);
    let slots: Vec<(usize, usize)> = (0..seq.graph_to_dag().len())
        .flat_map(|node| {
            let seq = &seq;
            (0..)
                .take_while(move |&param| seq.param_shape(node, param).is_some())
                .map(move |param| (node, param))
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(!slots.is_empty());
    let before: Vec<Vec<f32>> = slots
        .iter()
        .map(|&(node, param)| seq.read_param_f32(node, param).unwrap())
        .collect();
    let out = [seq.graph_to_dag()[last]];
    for salt in 0..3 {
        seq.run(&device, &[&vals(ROWS * IN, salt)], &out).unwrap();
    }
    for (&(node, param), want) in slots.iter().zip(&before) {
        assert_eq!(
            &seq.read_param_f32(node, param).unwrap(),
            want,
            "node {node} param {param} changed across scheduled runs"
        );
    }
}

/// `off`'s pool is untouched by the arena: the same fixture costs what it always has.
#[test]
fn test_off_peak_words_unchanged() {
    dotenv::dotenv().ok();
    let (graph, last) = deep_graph(6);
    let (device, target) = device_and_target();
    let mut off = compile(&device, &target, &graph, ROWS, LoweringMode::Inference);
    load_params(&mut off);
    let out = [off.graph_to_dag()[last]];
    off.run(&device, &[&vals(ROWS * IN, 1)], &out).unwrap();
    let stats = off.buffer_stats();
    assert_eq!(stats, off.planned_buffer_stats(&out));
    eprintln!("off: {stats:?}");
    assert_eq!(stats.peak_words, OFF_PEAK_WORDS, "{stats:?}");
}

/// What `test_off_peak_words_unchanged`'s fixture cost before the arena.
const OFF_PEAK_WORDS: usize = 80;
