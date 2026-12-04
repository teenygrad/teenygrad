// Capturing a forward pass and replaying it (teenygrad#273).
//
// `RuntimeModel::capture` plans a pass once, with every buffer fixed, and
// `run_captured` replays it: one CUDA graph launch on CUDA, the same launches issued
// again on RISC-V and x86. A replay has to give exactly what an ordinary run gives,
// take new feeds each time, and refuse to run where its recorded shapes no longer hold.
//
//   cargo test -p teeny-kernels --features hardware --test test_capture
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware \
//       --test test_capture
//   cargo test -p teeny-kernels --no-default-features --features qemu,hardware \
//       --test test_capture

#![cfg(all(
    feature = "hardware",
    any(feature = "cuda", riscv_backend, x86_backend)
))]

use std::collections::BTreeMap;

use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_onnx::{Onnx, TensorData};
use teeny_runtime::Target;
use teeny_runtime::model::{GraphModel, RuntimeModel};

const ONNX_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/onnx_operands");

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

fn compile<'a>(
    device: &teeny_runtime::Device<'a>,
    target: &Target,
    graph: &Graph,
    rows: usize,
) -> RuntimeModel<'a> {
    RuntimeModel::compile(
        device,
        graph,
        &TritonLowering::new(),
        LoweringMode::Inference,
        target,
        rows,
        false,
    )
    .expect("compile")
}

/// Distinct values, exact in TF32, so a wrong index or a stale buffer shows.
fn vals(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + salt) % 13) as f32 * 0.0625 - 0.375)
        .collect()
}

const ROWS: usize = 5;
const IN: usize = 8;
/// Not a multiple of four, so the Linear writes a padded buffer that a run unpads.
const OUT: usize = 6;

/// `x [5, 8] -> relu (a) -> Linear 8->6 (b) -> relu (c)`, and `a + x` (d) beside it:
/// buffers are released and reused, `a` and `x` have two readers, and `b` is padded.
fn hand_built() -> (Graph, [usize; 4]) {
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
    let c = g.add_node(
        Op::Relu,
        vec![b],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(OUT)],
    );
    let d = g.add_node(
        Op::Add,
        vec![a, x],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(IN)],
    );
    (g, [a, b, c, d])
}

/// Fills every parameter slot with distinct values.
fn load_params(model: &mut RuntimeModel<'_>) {
    let slots: Vec<(usize, usize)> = model
        .param_info_named()
        .map(|(_, node, param)| (node, param))
        .collect();
    for (k, (node, param)) in slots.into_iter().enumerate() {
        let n: usize = model
            .param_shape(node, param)
            .expect("slot shape")
            .iter()
            .product();
        model
            .load_param_f32(node, param, &vals(n, 3 + k))
            .expect("load param");
    }
}

/// A replay gives bit for bit what a run gives, for new feeds each time, and so do the
/// intermediates it was asked to keep.
#[test]
fn test_a_captured_run_matches_an_ordinary_run() {
    dotenv::dotenv().ok();
    let (graph, nodes) = hand_built();
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &graph, ROWS);
    load_params(&mut model);
    let outputs: Vec<usize> = nodes.iter().map(|&g| model.graph_to_dag()[g]).collect();

    let capture = model.capture(&device, &outputs).expect("capture");
    assert_eq!(capture.outputs(), outputs.as_slice());
    assert!(capture.launches() >= nodes.len(), "{}", capture.launches());

    for salt in 0..3 {
        let x = vals(ROWS * IN, salt);
        let want = model.run(&device, &[&x], &outputs).expect("run");
        let got = model
            .run_captured(&device, &capture, &[&x])
            .expect("run_captured");
        assert_eq!(got, want, "feed {salt}");
        // c is relu(b): if the unpad step dropped or shifted a row, this fails too.
        assert_eq!(got[2].len(), ROWS * OUT);
    }

    // Two replays in a row, without a run between them to repair any buffer.
    let x = vals(ROWS * IN, 7);
    let want = model.run(&device, &[&x], &outputs).expect("run");
    let first = model.run_captured(&device, &capture, &[&x]).expect("first");
    let second = model
        .run_captured(&device, &capture, &[&x])
        .expect("second");
    assert_eq!(first, want);
    assert_eq!(second, want);
}

/// A capture holds its own buffers, so it reuses them as a run does: a long chain
/// needs two activations, not one per node.
#[test]
fn test_a_capture_reuses_buffers_within_the_pass() {
    dotenv::dotenv().ok();
    let n = 8usize;
    let elements = 64usize;
    let mut g = Graph::new();
    let mut last = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(elements)]);
    for _ in 0..n {
        last = g.add_node(Op::Relu, vec![last], DtypeRepr::F32, vec![Some(elements)]);
    }
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &g, 1);
    let end = model.graph_to_dag()[last];

    let capture = model.capture(&device, &[end]).expect("capture");
    let stats = capture.buffer_stats();
    assert_eq!(stats.acquired, n);
    assert!(
        stats.allocated_words <= 2 * elements,
        "a chain should hold about two buffers, not {} words",
        stats.allocated_words
    );

    let x: Vec<f32> = (0..elements).map(|i| i as f32 - 20.0).collect();
    let got = model
        .run_captured(&device, &capture, &[&x])
        .expect("replay");
    let want: Vec<f32> = x.iter().map(|v| v.max(0.0)).collect();
    assert_eq!(got, vec![want]);
}

/// The trait runs a model as the inherent methods do.
#[test]
fn test_graph_model_captures_through_the_trait() {
    fn captured_twice<'a, M: GraphModel<'a>>(
        model: &mut M,
        device: &teeny_runtime::Device<'a>,
        outputs: &[usize],
        x: &[f32],
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let ran = model.run(device, &[x], outputs).expect("run");
        let captured = model.capture(device, outputs).expect("capture");
        let replayed = model.run_captured(device, &captured, &[x]).expect("replay");
        (ran, replayed)
    }

    dotenv::dotenv().ok();
    let (graph, nodes) = hand_built();
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &graph, ROWS);
    load_params(&mut model);
    let c = model.graph_to_dag()[nodes[2]];
    assert_eq!(GraphModel::feed_names(&model), vec!["#0".to_string()]);
    assert_eq!(GraphModel::output_shape(&model, c), &[ROWS, OUT]);

    let (ran, replayed) = captured_twice(&mut model, &device, &[c], &vals(ROWS * IN, 1));
    assert_eq!(ran, replayed);
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// An imported model with its weights loaded as operands: the replay matches both a
/// run and ONNX Runtime.
#[test]
fn test_a_captured_onnx_model_matches_onnxruntime() {
    dotenv::dotenv().ok();
    let (graph, tensors): (Graph, BTreeMap<usize, TensorData>) =
        Onnx::from_path_with_tensors(format!("{ONNX_DIR}/model.onnx")).expect("import");
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &graph, 1);
    let y = model.graph_to_dag()[graph.nodes.len() - 1];

    // Weights not loaded yet: capturing is refused as running is.
    let err = model.capture(&device, &[y]).err().expect("nothing loaded");
    assert!(err.to_string().contains("never loaded"), "{err}");

    for (&g, tensor) in &tensors {
        let d = model.graph_to_dag()[g];
        model
            .load_operand_f32(d, &floats(&tensor.bytes))
            .expect("load operand");
    }
    let capture = model.capture(&device, &[y]).expect("capture");

    let x = floats(&std::fs::read(format!("{ONNX_DIR}/x.bin")).expect("x"));
    let want = floats(&std::fs::read(format!("{ONNX_DIR}/y.bin")).expect("y"));
    let ran = model.run(&device, &[&x], &[y]).expect("run");
    let replayed = model
        .run_captured(&device, &capture, &[&x])
        .expect("replay");
    assert_eq!(replayed, ran);
    let worst = replayed[0]
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0f32, f32::max);
    assert!(worst <= 1e-5, "worst |teenygrad - onnxruntime| = {worst}");
}

/// A replay checks its feeds as a run does, before anything runs.
#[test]
fn test_a_captured_run_checks_its_feeds() {
    dotenv::dotenv().ok();
    let (graph, nodes) = hand_built();
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &graph, ROWS);
    load_params(&mut model);
    let c = model.graph_to_dag()[nodes[2]];
    let capture = model.capture(&device, &[c]).expect("capture");

    let err = model
        .run_captured(&device, &capture, &[])
        .expect_err("no feeds");
    assert!(err.to_string().contains("takes 1 feed(s)"), "{err}");

    let short = vals(ROWS * IN - 1, 0);
    let err = model
        .run_captured(&device, &capture, &[&short])
        .expect_err("a short feed");
    assert!(err.to_string().contains("words"), "{err}");
}

/// A capture is made at one row count and refuses another, and recovers when the
/// model goes back to it.
#[test]
fn test_a_capture_is_stale_at_another_row_count() {
    dotenv::dotenv().ok();
    let width = 16usize;
    let mut g = Graph::new();
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![None, Some(width)]);
    let a = g.add_node(Op::Relu, vec![x], DtypeRepr::F32, vec![None, Some(width)]);
    let b = g.add_node(Op::Add, vec![a, x], DtypeRepr::F32, vec![None, Some(width)]);
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &g, 4);
    let out = model.graph_to_dag()[b];

    let at4 = model.capture(&device, &[out]).expect("capture at 4");
    model.set_rows(2).expect("set_rows");
    let at2 = model.capture(&device, &[out]).expect("capture at 2");
    assert_eq!((at4.rows(), at2.rows()), (4, 2));

    let x2 = vals(2 * width, 1);
    let err = model
        .run_captured(&device, &at4, &[&x2])
        .expect_err("captured at 4 rows");
    assert!(err.to_string().contains("recorded at 4 rows"), "{err}");
    let want = model.run(&device, &[&x2], &[out]).expect("run at 2");
    assert_eq!(
        model.run_captured(&device, &at2, &[&x2]).expect("at 2"),
        want
    );

    model.set_rows(4).expect("back to 4");
    let x4 = vals(4 * width, 2);
    let want = model.run(&device, &[&x4], &[out]).expect("run at 4");
    assert_eq!(
        model.run_captured(&device, &at4, &[&x4]).expect("at 4"),
        want
    );
    let err = model
        .run_captured(&device, &at2, &[&x4])
        .expect_err("captured at 2 rows");
    assert!(err.to_string().contains("recorded at 2 rows"), "{err}");
}

/// A capture's kernels read its own model's buffers, so another model may not replay
/// it, even one compiled from the same graph.
#[test]
fn test_a_capture_belongs_to_its_model() {
    dotenv::dotenv().ok();
    let (graph, nodes) = hand_built();
    let (device, target) = device_and_target();
    let mut one = compile(&device, &target, &graph, ROWS);
    let mut other = compile(&device, &target, &graph, ROWS);
    load_params(&mut one);
    load_params(&mut other);
    let c = one.graph_to_dag()[nodes[2]];
    let capture = one.capture(&device, &[c]).expect("capture");

    let x = vals(ROWS * IN, 0);
    let err = other
        .run_captured(&device, &capture, &[&x])
        .expect_err("another model");
    assert!(err.to_string().contains("another model"), "{err}");
}

/// Replaying a capture against teeny-cuda's `CudaGraphModel`, which it replaces, on a
/// chain long enough for launch overhead to dominate. Prints both, and fails if the
/// capture is clearly slower.
///
///   cargo test -p teeny-kernels --features hardware --test test_capture \
///       -- --ignored --nocapture test_capture_is_no_slower_than_cuda_graph_model
#[cfg(feature = "cuda")]
#[test]
#[ignore = "a timing comparison; run it on a quiet GPU"]
fn test_capture_is_no_slower_than_cuda_graph_model() {
    use std::time::Instant;
    use teeny_compiler::compiler::backend::llvm::compiler::LlvmCompiler;
    use teeny_cuda::compiler::graph::CudaGraphCompiler;

    dotenv::dotenv().ok();
    const BATCH: usize = 4;
    const FEATURES: usize = 1024;
    const DEPTH: usize = 64;
    const REPLAYS: usize = 500;

    let mut g = Graph::new();
    let mut last = g.add_node(
        Op::Input,
        vec![],
        DtypeRepr::F32,
        vec![Some(BATCH), Some(FEATURES)],
    );
    for _ in 0..DEPTH {
        last = g.add_node(
            Op::Relu,
            vec![last],
            DtypeRepr::F32,
            vec![Some(BATCH), Some(FEATURES)],
        );
    }
    let (device, target) = device_and_target();
    let x = vals(BATCH * FEATURES, 0);

    let mut model = compile(&device, &target, &g, BATCH);
    let end = model.graph_to_dag()[last];
    let capture = model.capture(&device, &[end]).expect("capture");
    let ours = model.run_captured(&device, &capture, &[&x]).expect("warm");

    let teenyc = teeny_compiler::compiler::find_teenyc().expect("teenyc");
    let cache = teeny_test::teenyc_cache_dir();
    let compiler = LlvmCompiler::new(teenyc, cache).expect("compiler");
    let compiled = CudaGraphCompiler::new(compiler)
        .compile_model(
            &g,
            &TritonLowering::new(),
            &target,
            LoweringMode::Inference,
            false,
        )
        .expect("compile for teeny-cuda");
    let loaded = compiled.load(&device, BATCH).expect("load");
    let terminals = loaded.terminal_node_indices_sorted_by_size();
    let theirs_model = loaded
        .capture_graph(&device, BATCH, &[vec![BATCH, FEATURES]], &terminals)
        .expect("capture_graph");
    let theirs = theirs_model.run(&[&x]).expect("warm");
    assert_eq!(ours[0], theirs[0], "the two captures disagree");

    let time = |f: &mut dyn FnMut()| {
        let mut best = f64::MAX;
        for _ in 0..3 {
            let started = Instant::now();
            for _ in 0..REPLAYS {
                f();
            }
            best = best.min(started.elapsed().as_secs_f64() * 1e6 / REPLAYS as f64);
        }
        best
    };
    let ours_us = time(&mut || {
        model
            .run_captured(&device, &capture, &[&x])
            .expect("replay");
    });
    let theirs_us = time(&mut || {
        theirs_model.run(&[&x]).expect("replay");
    });
    println!(
        "{DEPTH} relus on [{BATCH}, {FEATURES}]: RuntimeModel capture {ours_us:.1} us, \
         CudaGraphModel {theirs_us:.1} us per replay"
    );
    assert!(
        ours_us <= theirs_us * 1.10,
        "capture replays in {ours_us:.1} us, CudaGraphModel in {theirs_us:.1} us"
    );
}
