// An op that reads the same node twice (`a + a`, `a @ a`) gets that node in both of
// its operand slots (teenygrad#279). The DAG used to keep one edge per pair of nodes,
// so such an op had one parent where it needed two, and packing its arguments read
// past the end of its inputs.
//
//   cargo test -p teeny-kernels --features hardware --test test_repeated_inputs
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_repeated_inputs
//   cargo test -p teeny-kernels --no-default-features --features qemu,hardware,training \
//       --test test_repeated_inputs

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

/// Distinct values in [-0.5, 0.5), exact in TF32, different for each `salt`.
fn vals(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + salt) % 16) as f32 * 0.0625 - 0.5)
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-5 * w.abs().max(1.0),
            "{what} at {i}: got {g}, want {w}"
        );
    }
}

const N: usize = 8;

/// `x [N, N] -> relu (a) -> op(a, a)`. The relu makes `a` an op's output rather than
/// the feed, which is the case #279 was found in.
fn self_op(op: Op) -> (Graph, usize) {
    let mut g = Graph::new();
    let shape = vec![Some(N), Some(N)];
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
    let a = g.add_node(Op::Relu, vec![x], DtypeRepr::F32, shape.clone());
    let y = g.add_node(op, vec![a, a], DtypeRepr::F32, shape);
    (g, y)
}

/// Runs `op(relu(x), relu(x))` and checks it against `want(relu(x))`.
fn check_self_op(op: Op, want: impl Fn(&[f32]) -> Vec<f32>) {
    dotenv::dotenv().ok();
    let (graph, y) = self_op(op);
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &graph, N, LoweringMode::Inference);
    let y = model.graph_to_dag()[y];
    // Mixed signs, so the relu changes some of them.
    let x = vals(N * N, 3);
    let a: Vec<f32> = x.iter().map(|v| v.max(0.0)).collect();
    let got = model.run(&device, &[&x], &[y]).expect("run");
    assert_close(&got[0], &want(&a), "output");
}

#[test]
fn test_an_add_of_a_node_to_itself_doubles_it() {
    check_self_op(Op::Add, |a| a.iter().map(|v| v + v).collect());
}

#[test]
fn test_a_sub_of_a_node_from_itself_is_zero() {
    check_self_op(Op::Sub, |a| vec![0.0; a.len()]);
}

#[test]
fn test_a_mul_of_a_node_by_itself_squares_it() {
    check_self_op(Op::Mul, |a| a.iter().map(|v| v * v).collect());
}

#[test]
fn test_a_matmul_of_a_node_by_itself_squares_the_matrix() {
    check_self_op(Op::MatMul, |a| {
        let mut out = vec![0.0; N * N];
        for i in 0..N {
            for j in 0..N {
                out[i * N + j] = (0..N).map(|k| a[i * N + k] * a[k * N + j]).sum();
            }
        }
        out
    });
}

/// The feed itself in both slots: `x + x` reads one fed buffer twice.
#[test]
fn test_an_add_of_the_feed_to_itself_doubles_it() {
    dotenv::dotenv().ok();
    let mut g = Graph::new();
    let shape = vec![Some(N), Some(N)];
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
    let y = g.add_node(Op::Add, vec![x, x], DtypeRepr::F32, shape);
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &g, N, LoweringMode::Inference);
    assert_eq!(model.feed_nodes().len(), 1, "x is one feed, read twice");
    let y = model.graph_to_dag()[y];
    let x = vals(N * N, 4);
    let got = model.run(&device, &[&x], &[y]).expect("run");
    let want: Vec<f32> = x.iter().map(|v| v + v).collect();
    assert_close(&got[0], &want, "output");
}

/// The gradients of every parameter slot, after one forward and backward pass of
/// `graph` from `out` with `dy`, the weights set from `vals`.
#[cfg(feature = "training")]
fn param_grads(graph: &Graph, x: &[f32], out: usize, dy: &[f32]) -> (Vec<f32>, Vec<Vec<f32>>) {
    dotenv::dotenv().ok();
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, graph, N, LoweringMode::Training);
    let out = model.graph_to_dag()[out];
    let mut nodes: Vec<usize> = (0..graph.nodes.len())
        .map(|g| model.graph_to_dag()[g])
        .collect();
    nodes.sort_unstable();
    nodes.dedup();
    let m = &model;
    let slots: Vec<(usize, usize)> = nodes
        .into_iter()
        .flat_map(|n| (0..).map_while(move |s| m.param_shape(n, s).map(|_| (n, s))))
        .collect();
    assert!(!slots.is_empty(), "the graph has nothing to train");
    for (i, &(node, slot)) in slots.iter().enumerate() {
        let n: usize = model
            .param_shape(node, slot)
            .expect("shape")
            .iter()
            .product();
        model
            .load_param_f32(node, slot, &vals(n, 11 + i))
            .expect("load");
    }
    model.zero_grad().expect("zero_grad");
    let y = model
        .forward_train(&device, &[x], &[out])
        .expect("forward")
        .remove(0);
    model.backward(&device, &[(out, dy)]).expect("backward");
    let grads = slots
        .iter()
        .map(|&(n, s)| model.read_param_grad_f32(n, s).expect("grad"))
        .collect();
    (y, grads)
}

/// `x [N, N] -> Linear N->N (y)`, and `op(y, y)` after it when `op` is given.
#[cfg(feature = "training")]
fn linear_then(op: Option<Op>) -> (Graph, usize) {
    let mut g = Graph::new();
    let shape = vec![Some(N), Some(N)];
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
    let y = g.add_node(
        Op::Linear {
            in_features: N,
            out_features: N,
            has_bias: true,
        },
        vec![x],
        DtypeRepr::F32,
        shape.clone(),
    );
    let out = match op {
        Some(op) => g.add_node(op, vec![y, y], DtypeRepr::F32, shape),
        None => y,
    };
    (g, out)
}

/// Both of an op's operand slots pass their gradient back to the node they read: `y + y`
/// gives the weights before it what `y` alone gives for twice the gradient.
#[cfg(feature = "training")]
#[test]
fn test_both_operands_of_an_add_of_a_node_to_itself_get_a_gradient() {
    let (x, dy) = (vals(N * N, 1), vals(N * N, 5));
    let (graph, out) = linear_then(Some(Op::Add));
    let (_, got) = param_grads(&graph, &x, out, &dy);

    let (graph, out) = linear_then(None);
    let twice: Vec<f32> = dy.iter().map(|v| 2.0 * v).collect();
    let (_, want) = param_grads(&graph, &x, out, &twice);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_close(g, w, &format!("gradient of parameter slot {i}"));
    }
}

/// `y * y` gives the weights before it what `y` alone gives for `2 y dy`.
#[cfg(feature = "training")]
#[test]
fn test_both_operands_of_a_mul_of_a_node_by_itself_get_a_gradient() {
    let (x, dy) = (vals(N * N, 2), vals(N * N, 6));
    let (graph, out) = linear_then(None);
    let (y, _) = param_grads(&graph, &x, out, &dy);
    let dy_of_y: Vec<f32> = y.iter().zip(&dy).map(|(y, d)| 2.0 * y * d).collect();
    let (_, want) = param_grads(&graph, &x, out, &dy_of_y);

    let (graph, out) = linear_then(Some(Op::Mul));
    let (squared, got) = param_grads(&graph, &x, out, &dy);
    let y_squared: Vec<f32> = y.iter().map(|v| v * v).collect();
    assert_close(&squared, &y_squared, "output");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_close(g, w, &format!("gradient of parameter slot {i}"));
    }
}
