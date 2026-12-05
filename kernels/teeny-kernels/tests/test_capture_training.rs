// A training step captured once and replayed, on every backend (teenygrad#274): a
// forward pass, zero_grad, backward and an AdamW step, recorded as one CUDA graph on
// CUDA and issued again on RISC-V and x86.
//
// A captured run must train exactly as the uncaptured calls do, step for step, with
// inputs, seed gradients and a learning rate that change every step. Then a fan-out,
// whose gradient sum is recorded too, the checks a capture and a replay make, and on
// CUDA, the time per step against the uncaptured calls.
//
//   cargo test -p teeny-kernels --features hardware --test test_capture_training
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_capture_training
//   cargo test -p teeny-kernels --no-default-features --features qemu,hardware,training \
//       --test test_capture_training

#![cfg(all(
    feature = "hardware",
    feature = "training",
    any(feature = "cuda", riscv_backend, x86_backend)
))]

use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_kernels::nn::optim::adam::{AdamwStep, AdamwStepFromDevice};
use teeny_runtime::Target;
use teeny_runtime::model::{AdamW, AdamwCaptureProgram, AdamwProgram, RuntimeModel};

#[cfg(feature = "cuda")]
fn device_and_target<'a>() -> (teeny_runtime::Device<'a>, Target) {
    let env = teeny_test::cuda::setup_cuda_env().expect("cuda env");
    let target = Target::new(env.capability);
    (env.device, target)
}

#[cfg(all(riscv_backend, not(feature = "cuda")))]
fn device_and_target<'a>() -> (teeny_runtime::Device<'a>, Target) {
    use teeny_riscv::compiler::target::Capability;
    (
        teeny_runtime::Device::new(Default::default()),
        Target::new(Capability::SpacemitK3),
    )
}

#[cfg(all(x86_backend, not(any(feature = "cuda", riscv_backend))))]
fn device_and_target<'a>() -> (teeny_runtime::Device<'a>, Target) {
    use teeny_x86::compiler::target::Capability;
    (
        teeny_runtime::Device::new(Default::default()),
        Target::new(Capability::Native),
    )
}

const BLOCK: i32 = 1024;

/// `n` values in [-1, 1), different for each `seed`.
fn vals(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 101) % 64) as f32 - 32.0) / 32.0)
        .collect()
}

fn linear(g: &mut Graph, x: usize, rows: usize, k: usize, n: usize) -> usize {
    g.add_node(
        Op::Linear {
            in_features: k,
            out_features: n,
            has_bias: false,
        },
        vec![x],
        DtypeRepr::F32,
        vec![Some(rows), Some(n)],
    )
}

fn compile<'a>(
    device: &teeny_runtime::Device<'a>,
    target: &Target,
    graph: &Graph,
    rows: usize,
    mode: LoweringMode,
) -> RuntimeModel<'a> {
    RuntimeModel::compile(
        device,
        graph,
        &TritonLowering::new(),
        mode,
        target,
        rows,
        false,
    )
    .expect("compile")
}

fn adamw_programs(target: &Target) -> (AdamwProgram, AdamwCaptureProgram) {
    let path = teeny_runtime::compile_kernel(&AdamwStep::new(BLOCK), target, false, false)
        .expect("compile AdamwStep");
    let uncaptured = AdamwProgram::load(&path, BLOCK as usize).expect("load AdamwStep");
    let path =
        teeny_runtime::compile_kernel(&AdamwStepFromDevice::new(BLOCK), target, false, false)
            .expect("compile AdamwStepFromDevice");
    let captured = AdamwCaptureProgram::load(&path, BLOCK as usize).expect("load it");
    (uncaptured, captured)
}

/// Every parameter slot of the model compiled from `graph`, as `(node, slot)`.
fn param_slots(graph: &Graph, model: &RuntimeModel<'_>) -> Vec<(usize, usize)> {
    let mut nodes: Vec<usize> = (0..graph.nodes.len())
        .map(|g| model.graph_to_dag()[g])
        .collect();
    nodes.sort_unstable();
    nodes.dedup();
    nodes
        .into_iter()
        .flat_map(|n| (0..).map_while(move |s| model.param_shape(n, s).map(|_| (n, s))))
        .collect()
}

/// The learning rate at step `t`: a schedule, so a replay that kept the first step's
/// values would show.
fn hyper_at(t: usize) -> AdamW {
    AdamW {
        lr: 0.02 / t as f32,
        ..AdamW::default()
    }
}

fn assert_same(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-6 * w.abs().max(1.0),
            "{what} at {i}: captured {g}, uncaptured {w}"
        );
    }
}

/// Trains two copies of `graph` from the same weights, one with the uncaptured calls
/// and one through a capture, and checks after every step that their outputs, every
/// gradient and every parameter agree. Step `uncaptured_at` of the captured copy is
/// taken with the uncaptured calls instead, since the two share the model's AdamW
/// state and step count.
fn train_both(graph: &Graph, input: usize, out: usize, rows: usize, uncaptured_at: usize) {
    const STEPS: usize = 6;
    dotenv::dotenv().ok();
    let (device, target) = device_and_target();
    let (adamw, adamw_captured) = adamw_programs(&target);
    let mut plain = compile(&device, &target, graph, rows, LoweringMode::Training);
    let mut captured = compile(&device, &target, graph, rows, LoweringMode::Training);
    let out = plain.graph_to_dag()[out];
    let slots = param_slots(graph, &plain);
    assert!(!slots.is_empty(), "the graph has nothing to train");
    for (i, &(node, slot)) in slots.iter().enumerate() {
        let n: usize = plain
            .param_shape(node, slot)
            .expect("shape")
            .iter()
            .product();
        let w: Vec<f32> = vals(n, 7 + i).iter().map(|v| v * 0.5).collect();
        plain.load_param_f32(node, slot, &w).expect("load");
        captured.load_param_f32(node, slot, &w).expect("load");
    }
    let x_len: usize = plain
        .output_shape(plain.graph_to_dag()[input])
        .iter()
        .product();
    let dy_len: usize = plain.output_shape(out).iter().product();

    let mut capture = captured
        .capture_training_step(&device, &[out], &[out], &adamw_captured)
        .expect("capture the step");
    assert_eq!(capture.seeds(), vec![out]);
    for t in 1..=STEPS {
        let (x, dy, hyper) = (vals(x_len, t), vals(dy_len, 100 + t), hyper_at(t));

        plain.zero_grad().expect("zero_grad");
        let want = plain
            .forward_train(&device, &[&x], &[out])
            .expect("forward");
        plain.backward(&device, &[(out, &dy)]).expect("backward");
        let grads: Vec<Vec<f32>> = slots
            .iter()
            .map(|&(n, s)| plain.read_param_grad_f32(n, s).expect("grad"))
            .collect();
        plain.adamw_step(&device, &adamw, &hyper).expect("step");

        let got = if t == uncaptured_at {
            captured.zero_grad().expect("zero_grad");
            let y = captured.forward_train(&device, &[&x], &[out]).expect("fwd");
            captured.backward(&device, &[(out, &dy)]).expect("backward");
            captured.adamw_step(&device, &adamw, &hyper).expect("step");
            y
        } else {
            captured
                .run_training_step(&device, &mut capture, &[&x], &[&dy], &hyper)
                .expect("replay the step")
        };
        assert_same(&got[0], &want[0], &format!("output at step {t}"));
        for (&(n, s), want) in slots.iter().zip(&grads) {
            let grad = captured.read_param_grad_f32(n, s).expect("grad");
            assert_same(
                &grad,
                want,
                &format!("node {n} slot {s} gradient at step {t}"),
            );
            assert_same(
                &captured.read_param_f32(n, s).expect("param"),
                &plain.read_param_f32(n, s).expect("param"),
                &format!("node {n} slot {s} after step {t}"),
            );
        }
    }
}

/// Linear -> ReLU -> Linear, trained for six steps captured and uncaptured; the fourth
/// captured step is taken uncaptured.
#[test]
fn test_a_captured_training_step_trains_as_the_uncaptured_calls_do() {
    const B: usize = 4;
    const K: usize = 8;
    const H: usize = 16;
    const N: usize = 4;
    let mut g = Graph::new();
    let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(K)]);
    let a = linear(&mut g, input, B, K, H);
    let r = g.add_node(Op::Relu, vec![a], DtypeRepr::F32, vec![Some(B), Some(H)]);
    let out = linear(&mut g, r, B, H, N);
    train_both(&g, input, out, B, 4);
}

/// `a = Linear(x)`, `c = a + relu(a)`: `a`'s gradient is the sum of two paths, and the
/// sum is recorded in the capture too.
#[test]
fn test_a_captured_fan_out_sums_its_gradients() {
    const B: usize = 2;
    const K: usize = 4;
    const H: usize = 4;
    let mut g = Graph::new();
    let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(K)]);
    let a = linear(&mut g, input, B, K, H);
    let r = g.add_node(Op::Relu, vec![a], DtypeRepr::F32, vec![Some(B), Some(H)]);
    let c = g.add_node(Op::Add, vec![a, r], DtypeRepr::F32, vec![Some(B), Some(H)]);
    train_both(&g, input, c, B, 0);
}

/// The error `r` holds, with its context.
fn err<T>(r: anyhow::Result<T>) -> String {
    format!("{:#}", r.err().expect("an error"))
}

/// What a capture and a replay refuse, before anything runs.
#[test]
fn test_a_captured_training_step_refuses_what_it_cannot_do() {
    const B: usize = 2;
    const K: usize = 4;
    // Four outputs, so the Linear writes no padded output, which `set_rows` refuses.
    const N: usize = 4;
    dotenv::dotenv().ok();
    let mut g = Graph::new();
    let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(K)]);
    let l = linear(&mut g, input, B, K, N);
    let (device, target) = device_and_target();
    let (_, adamw) = adamw_programs(&target);

    let mut inference = compile(&device, &target, &g, B, LoweringMode::Inference);
    let li = inference.graph_to_dag()[l];
    let e = err(inference.capture_training_step(&device, &[li], &[li], &adamw));
    assert!(e.contains("compiled for training"), "{e}");

    let mut model = compile(&device, &target, &g, B, LoweringMode::Training);
    let l = model.graph_to_dag()[l];
    model.load_param_f32(l, 0, &vals(N * K, 1)).expect("load");
    let e = err(model.capture_training_step(&device, &[l], &[l, l], &adamw));
    assert!(e.contains("seeded twice"), "{e}");
    let e = err(model.capture_training_step(&device, &[l], &[99], &adamw));
    assert!(e.contains("seed node 99"), "{e}");

    let mut capture = model
        .capture_training_step(&device, &[l], &[l], &adamw)
        .expect("capture");
    let (x, dy) = (vals(B * K, 2), vals(B * N, 3));
    let hyper = AdamW::default();
    let e = err(model.run_training_step(&device, &mut capture, &[&x], &[], &hyper));
    assert!(e.contains("takes 1 seed gradient"), "{e}");
    let e = err(model.run_training_step(&device, &mut capture, &[&x], &[&dy[1..]], &hyper));
    assert!(e.contains("seed gradient for node"), "{e}");
    let e = err(model.run_training_step(&device, &mut capture, &[&x[1..]], &[&dy], &hyper));
    assert!(e.contains("feed 0"), "{e}");
    let before = model.read_param_f32(l, 0).expect("param");
    assert_eq!(
        before,
        vals(N * K, 1),
        "a refused replay changed the weights"
    );

    model.set_rows(1).expect("set_rows");
    let e = err(model.run_training_step(&device, &mut capture, &[&x], &[&dy], &hyper));
    assert!(e.contains("recorded at 2 rows"), "{e}");
    model.set_rows(B).expect("set_rows");
    model
        .run_training_step(&device, &mut capture, &[&x], &[&dy], &hyper)
        .expect("a replay at the captured row count");
    assert_ne!(
        model.read_param_f32(l, 0).expect("param"),
        before,
        "no update"
    );

    let mut other = compile(&device, &target, &g, B, LoweringMode::Training);
    other.load_param_f32(l, 0, &vals(N * K, 1)).expect("load");
    let e = err(other.run_training_step(&device, &mut capture, &[&x], &[&dy], &hyper));
    assert!(e.contains("another model"), "{e}");
}

/// A captured step against the uncaptured calls, for an MLP of eight Linear layers.
///
///   cargo test -p teeny-kernels --features hardware --test test_capture_training \
///       -- --ignored --nocapture test_a_captured_training_step_is_faster
#[cfg(feature = "cuda")]
#[test]
#[ignore = "a timing comparison; run it on a quiet GPU"]
fn test_a_captured_training_step_is_faster() {
    use std::time::Instant;

    dotenv::dotenv().ok();
    const B: usize = 32;
    const F: usize = 256;
    const DEPTH: usize = 8;
    const STEPS: usize = 200;

    let mut g = Graph::new();
    let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(F)]);
    let mut last = input;
    for i in 0..DEPTH {
        last = linear(&mut g, last, B, F, F);
        if i + 1 < DEPTH {
            last = g.add_node(Op::Relu, vec![last], DtypeRepr::F32, vec![Some(B), Some(F)]);
        }
    }
    let (device, target) = device_and_target();
    let (adamw, adamw_captured) = adamw_programs(&target);
    let mut model = compile(&device, &target, &g, B, LoweringMode::Training);
    let out = model.graph_to_dag()[last];
    let slots = param_slots(&g, &model);
    for (i, &(node, slot)) in slots.iter().enumerate() {
        let w: Vec<f32> = vals(F * F, i).iter().map(|v| v / 16.0).collect();
        model.load_param_f32(node, slot, &w).expect("load");
    }
    let (x, dy) = (vals(B * F, 1), vals(B * F, 2));
    let hyper = AdamW {
        lr: 1e-4,
        ..AdamW::default()
    };
    let mut capture = model
        .capture_training_step(&device, &[out], &[out], &adamw_captured)
        .expect("capture");

    let time = |f: &mut dyn FnMut()| {
        f();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let started = Instant::now();
            for _ in 0..STEPS {
                f();
            }
            best = best.min(started.elapsed().as_secs_f64() * 1e6 / STEPS as f64);
        }
        best
    };
    let captured_us = time(&mut || {
        model
            .run_training_step(&device, &mut capture, &[&x], &[&dy], &hyper)
            .expect("replay");
    });
    let uncaptured_us = time(&mut || {
        model.zero_grad().expect("zero_grad");
        model
            .forward_train(&device, &[&x], &[out])
            .expect("forward");
        model.backward(&device, &[(out, &dy)]).expect("backward");
        model.adamw_step(&device, &adamw, &hyper).expect("step");
    });
    println!(
        "training step, {DEPTH} Linear layers of {F} at batch {B} ({} launches): captured \
         {captured_us:.1} us, uncaptured {uncaptured_us:.1} us ({:.1}x)",
        capture.launches(),
        uncaptured_us / captured_us
    );
    assert!(
        captured_us < uncaptured_us,
        "a captured step ({captured_us:.1} us) is no faster than the uncaptured calls \
         ({uncaptured_us:.1} us)"
    );
}
