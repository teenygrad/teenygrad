// The CPU backends load each kernel program once per process (teenygrad#365): two models
// of the same kernels, compiled on two threads, share them. CUDA loads a model's modules
// in its device's context, so a model on a second device loads its own.
//
// Its own test binary, so no other test's loads move the process's count.
//
//   cargo test -p teeny-kernels --features hardware --test test_program_cache
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_program_cache
//   cargo test -p teeny-kernels --no-default-features --features qemu,hardware,training \
//       --test test_program_cache

#![cfg(all(
    feature = "hardware",
    any(feature = "cuda", riscv_backend, x86_backend)
))]

mod testing;

use crate::testing::{compile, device_and_target};
use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_runtime::model::program_loads;

const ROWS: usize = 3;
const IN: usize = 8;
const OUT: usize = 4;

/// `x [3, 8] -> relu -> Linear 8->4`, with a bias.
fn graph() -> (Graph, usize) {
    let mut g = Graph::new();
    let x = g.add_node(
        Op::Input,
        vec![],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(IN)],
    );
    let a = g.add_node(
        Op::Relu,
        vec![x],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(IN)],
    );
    let b = g.add_node(
        Op::Linear {
            in_features: IN,
            out_features: OUT,
            has_bias: true,
        },
        vec![a],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(OUT)],
    );
    (g, b)
}

/// Compiles the graph on a device of its own, with every weight 0.5, and runs it on `x`,
/// in `mode`.
fn compile_and_run(mode: LoweringMode, x: &[f32]) -> Vec<f32> {
    let (graph, out) = graph();
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &graph, ROWS, mode);
    // Every slot of every node, named or not: the Linear's weight and bias.
    let view = &model;
    let slots: Vec<(usize, usize)> = (0..view.graph_to_dag().len())
        .flat_map(|node| {
            (0..)
                .take_while(move |&param| view.param_shape(node, param).is_some())
                .map(move |param| (node, param))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(slots.len(), 2, "the Linear's weight and bias: {slots:?}");
    for (node, param) in slots {
        let n: usize = model.param_shape(node, param).unwrap().iter().product();
        model.load_param_f32(node, param, &vec![0.5; n]).unwrap();
    }
    let out = model.graph_to_dag()[out];
    model.run(&device, &[x], &[out]).expect("run").remove(0)
}

/// The input, and what the model gives for it: each row's output is half the sum of its
/// positive inputs, plus the bias, in every column.
fn input_and_expected() -> (Vec<f32>, Vec<f32>) {
    let x: Vec<f32> = (0..ROWS * IN).map(|i| i as f32 - 10.0).collect();
    let want = x
        .chunks(IN)
        .flat_map(|row| [row.iter().map(|v| v.max(0.0)).sum::<f32>() * 0.5 + 0.5; OUT])
        .collect();
    (x, want)
}

#[cfg(not(feature = "cuda"))]
#[test]
fn test_cpu_program_is_loaded_once_for_two_models() {
    dotenv::dotenv().ok();
    let (x, want) = input_and_expected();

    let first = std::thread::scope(|s| {
        s.spawn(|| compile_and_run(LoweringMode::Inference, &x))
            .join()
            .unwrap()
    });
    let loads = program_loads();
    assert!(loads > 0, "the first model loaded no programs");

    let second = std::thread::scope(|s| {
        s.spawn(|| compile_and_run(LoweringMode::Inference, &x))
            .join()
            .unwrap()
    });
    assert_eq!(
        program_loads(),
        loads,
        "the second model, on another thread, loaded its programs again"
    );
    assert_eq!(first, want);
    assert_eq!(second, want);
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_program_is_not_cached_across_devices() {
    dotenv::dotenv().ok();
    let (x, want) = input_and_expected();
    let before = program_loads();
    // Each call opens a device of its own and drops it, with the modules it loaded.
    let first = compile_and_run(LoweringMode::Inference, &x);
    let per_model = program_loads() - before;
    assert!(per_model > 0, "the first model loaded no programs");
    let second = compile_and_run(LoweringMode::Inference, &x);
    assert_eq!(
        program_loads() - before,
        2 * per_model,
        "the second device reused the first's modules"
    );
    assert_eq!(first, want);
    assert_eq!(second, want);
}
