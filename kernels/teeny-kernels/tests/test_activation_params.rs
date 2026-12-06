// The activations whose kernels take scalar arguments (LeakyReLU's slope, ELU's alpha,
// Hardtanh's bounds, ...) run through `RuntimeModel` with the op's values, forward and
// backward, at non-default values so a dropped or swapped scalar shows (teenygrad#158).
// They used to lower to a runtime op that panicked "not implemented" when run.
//
// Expected values are PyTorch's: `act_params` in tests/fixtures/generate.py.
//
//   cargo test -p teeny-kernels --features hardware --test test_activation_params
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_activation_params
//   cargo test -p teeny-kernels --no-default-features --features qemu,hardware,training \
//       --test test_activation_params

#![cfg(all(
    feature = "hardware",
    any(feature = "cuda", riscv_backend, x86_backend)
))]

use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::Target;
use teeny_runtime::model::RuntimeModel;
use teeny_test::load_fixture;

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

/// The fixtures' 1024 values as a `[ROWS, COLS]` batch.
const ROWS: usize = 32;
const COLS: usize = 32;

fn fixture(op: &str, file: &str) -> Vec<f32> {
    load_fixture(
        env!("CARGO_MANIFEST_DIR"),
        &format!("act_params/{op}/{file}.bin"),
    )
}

fn compile<'a>(
    device: &teeny_runtime::Device<'a>,
    target: &Target,
    graph: &Graph,
    mode: LoweringMode,
) -> RuntimeModel<'a> {
    RuntimeModel::compile(
        device,
        graph,
        &TritonLowering::new(),
        mode,
        target,
        ROWS,
        false,
    )
    .expect("compile")
}

fn assert_matches(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-5 * w.abs().max(1.0),
            "{what} at {i}: got {g}, PyTorch {w}"
        );
    }
}

/// `x [ROWS, COLS] -> op`, run on the fixture's x, against PyTorch's forward.
fn check_forward(op: Op, name: &str) {
    dotenv::dotenv().ok();
    let shape = vec![Some(ROWS), Some(COLS)];
    let mut g = Graph::new();
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
    let y = g.add_node(op, vec![x], DtypeRepr::F32, shape);
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &g, LoweringMode::Inference);
    let y = model.graph_to_dag()[y];
    let got = model
        .run(&device, &[&fixture(name, "x")], &[y])
        .expect("run");
    assert_matches(&got[0], &fixture(name, "expected_forward"), name);
}

/// `x -> Linear (identity weights, zero bias) -> op`, trained one step from the fixture's
/// dy. The Linear's output is x, so the gradient reaching it is PyTorch's backward of
/// the op, and the Linear's bias gradient is that summed over the rows.
#[cfg(feature = "training")]
fn check_backward(op: Op, name: &str) {
    dotenv::dotenv().ok();
    let shape = vec![Some(ROWS), Some(COLS)];
    let mut g = Graph::new();
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
    let l = g.add_node(
        Op::Linear {
            in_features: COLS,
            out_features: COLS,
            has_bias: true,
        },
        vec![x],
        DtypeRepr::F32,
        shape.clone(),
    );
    let y = g.add_node(op, vec![l], DtypeRepr::F32, shape);
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &g, LoweringMode::Training);
    let (l, y) = (model.graph_to_dag()[l], model.graph_to_dag()[y]);
    let mut identity = vec![0.0f32; COLS * COLS];
    for i in 0..COLS {
        identity[i * COLS + i] = 1.0;
    }
    model.load_param_f32(l, 0, &identity).expect("load weight");
    model.load_param_f32(l, 1, &[0.0; COLS]).expect("load bias");

    model.zero_grad().expect("zero_grad");
    let out = model
        .forward_train(&device, &[&fixture(name, "x")], &[y])
        .expect("forward");
    assert_matches(&out[0], &fixture(name, "expected_forward"), name);
    model
        .backward(&device, &[(y, &fixture(name, "dy"))])
        .expect("backward");

    let dx = fixture(name, "expected_backward");
    let want: Vec<f32> = (0..COLS)
        .map(|c| (0..ROWS).map(|r| dx[r * COLS + c]).sum())
        .collect();
    let got = model.read_param_grad_f32(l, 1).expect("bias gradient");
    assert_matches(&got, &want, &format!("{name} bias gradient"));
}

/// A forward test and, with `training`, a backward test for one op.
macro_rules! activation_tests {
    ($name:literal, $forward:ident, $backward:ident, $op:expr) => {
        #[test]
        fn $forward() {
            check_forward($op, $name);
        }

        #[cfg(feature = "training")]
        #[test]
        fn $backward() {
            check_backward($op, $name);
        }
    };
}

activation_tests!(
    "leaky_relu",
    test_leaky_relu_runs_with_its_slope,
    test_leaky_relu_passes_its_gradient_back,
    Op::LeakyRelu {
        negative_slope: 0.2
    }
);
activation_tests!(
    "elu",
    test_elu_runs_with_its_alpha,
    test_elu_passes_its_gradient_back,
    Op::Elu { alpha: 0.5 }
);
activation_tests!(
    "celu",
    test_celu_runs_with_its_alpha,
    test_celu_passes_its_gradient_back,
    Op::Celu { alpha: 0.7 }
);
activation_tests!(
    "hardtanh",
    test_hardtanh_runs_with_its_bounds,
    test_hardtanh_passes_its_gradient_back,
    Op::Hardtanh {
        min_val: -1.95,
        max_val: 2.9
    }
);
activation_tests!(
    "hardshrink",
    test_hardshrink_runs_with_its_lambda,
    test_hardshrink_passes_its_gradient_back,
    Op::Hardshrink { lambda: 0.8 }
);
activation_tests!(
    "threshold",
    test_threshold_runs_with_its_threshold_and_value,
    test_threshold_passes_its_gradient_back,
    Op::Threshold {
        threshold: 0.3,
        value: -1.5
    }
);
activation_tests!(
    "softshrink",
    test_softshrink_runs_with_its_lambda,
    test_softshrink_passes_its_gradient_back,
    Op::Softshrink { lambda: 0.8 }
);
activation_tests!(
    "softplus",
    test_softplus_runs_with_its_beta_and_threshold,
    test_softplus_passes_its_gradient_back,
    Op::Softplus {
        beta: 2.0,
        threshold: 5.0
    }
);
