// Nodes whose output has no elements (teenygrad#272). CUDA refuses a launch with no
// blocks and an allocation of no bytes, so `RuntimeModel` must skip the one and avoid
// the other: in a run, in a captured replay, and in training. These moved here from
// teeny-cuda's executor tests when that executor was removed.
//
//   cargo test -p teeny-kernels --features hardware --test test_empty_nodes
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_empty_nodes
//   cargo test -p teeny-kernels --no-default-features --features qemu,hardware,training \
//       --test test_empty_nodes

#![cfg(all(
    feature = "hardware",
    any(feature = "cuda", riscv_backend, x86_backend)
))]

use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::Target;
use teeny_runtime::model::RuntimeModel;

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
    mode: LoweringMode,
    rows: usize,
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

/// `concat(relu(a), b)`, where `a` is empty: one node with nothing to compute, then one
/// whose first launch is empty and whose second is not. Returns the graph and the
/// concat's node.
fn relu_concat_graph() -> (Graph, usize) {
    let shape = |rows| vec![Some(rows), Some(3)];
    let mut g = Graph::new();
    let a = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape(0));
    let b = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape(2));
    let relu = g.add_node(Op::Relu, vec![a], DtypeRepr::F32, shape(0));
    let concat = g.add_node(
        Op::Concat { axis: 0 },
        vec![relu, b],
        DtypeRepr::F32,
        shape(2),
    );
    (g, concat)
}

const B: [f32; 6] = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0];

#[test]
fn test_empty_node_feeding_a_concat() {
    dotenv::dotenv().ok();
    let (device, target) = device_and_target();
    let (g, concat) = relu_concat_graph();
    let mut model = compile(&device, &target, &g, LoweringMode::Inference, 1);
    let concat = model.graph_to_dag()[concat];

    let out = model.run(&device, &[&[], &B], &[concat]).expect("run");
    assert_eq!(model.output_shape(concat), [2, 3]);
    assert_eq!(out[0], B);
}

#[test]
fn test_captured_run_with_an_empty_node() {
    dotenv::dotenv().ok();
    let (device, target) = device_and_target();
    let (g, concat) = relu_concat_graph();
    let mut model = compile(&device, &target, &g, LoweringMode::Inference, 1);
    let concat = model.graph_to_dag()[concat];

    let capture = model.capture(&device, &[concat]).expect("capture");
    for _ in 0..2 {
        let out = model
            .run_captured(&device, &capture, &[&[], &B])
            .expect("replay");
        assert_eq!(out[0], B);
    }
}

/// A batch of none, through the forward and the backward.
#[cfg(feature = "training")]
#[test]
fn test_training_on_an_empty_batch() {
    dotenv::dotenv().ok();
    let (device, target) = device_and_target();
    let mut g = Graph::new();
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![None, Some(8)]);
    let silu = g.add_node(Op::Silu, vec![x], DtypeRepr::F32, vec![None, Some(8)]);
    let mut model = compile(&device, &target, &g, LoweringMode::Training, 0);
    let silu = model.graph_to_dag()[silu];

    model.zero_grad().expect("zero_grad");
    let out = model
        .forward_train(&device, &[&[]], &[silu])
        .expect("forward");
    assert_eq!(model.output_shape(silu), [0, 8]);
    assert!(out[0].is_empty());
    model.backward(&device, &[(silu, &[])]).expect("backward");
}
