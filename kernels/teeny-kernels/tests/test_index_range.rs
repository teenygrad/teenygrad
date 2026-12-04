// Launches too large for the i32 values kernels count and index with are refused.
//
//   cargo test -p teeny-kernels --test test_index_range

use teeny_core::graph::matmul_plan;
use teeny_core::model::RuntimeOp;
use teeny_kernels::math::gemm::{MatMulRowsRuntimeOp, MatMulRuntimeOp};
use teeny_kernels::nn::mlp::flatten::FlattenForward;
use teeny_kernels::nn::mlp::linear::LinearForward;

const MAX: usize = i32::MAX as usize;

fn error(op: &dyn RuntimeOp, inputs: &[&[usize]], output: &[usize]) -> Option<String> {
    let params = op.param_shapes(inputs, output);
    op.check_shapes(inputs, &params, output)
        .err()
        .map(|e| e.to_string())
}

/// The row kernel computes flat offsets, so 2^32 elements is too many.
#[test]
fn test_the_row_matmul_refuses_an_operand_beyond_i32() {
    let (a, b, c) = ([1 << 16, 1 << 16], [1 << 16, 1], [1 << 16, 1]);
    let op = MatMulRowsRuntimeOp::new(matmul_plan(&a, &b).expect("plan"), 64);
    let msg = error(&op, &[&a, &b], &c).expect("refused");
    assert!(
        msg.contains("input 0") && msg.contains("4294967296"),
        "{msg}"
    );
}

/// The tiled kernel indexes through descriptors, so the same operand is fine and only
/// its rows, extents and grid are limited.
#[test]
fn test_the_tiled_matmul_takes_more_elements_but_not_more_rows() {
    let (a, b) = ([1 << 16, 1 << 16], [1 << 16, 64]);
    let plan = matmul_plan(&a, &b).expect("plan");
    let op = MatMulRuntimeOp::<f32>::new(64, 64, 32, plan).expect("fits");
    assert_eq!(error(&op, &[&a, &b], &[1 << 16, 64]), None);

    let (a, b) = ([MAX + 1, 64], [64, 64]);
    let plan = matmul_plan(&a, &b).expect("plan");
    let op = MatMulRuntimeOp::<f32>::new(64, 64, 32, plan).expect("fits");
    let msg = error(&op, &[&a, &b], &[MAX + 1, 64]).expect("refused");
    assert!(msg.contains("rows"), "{msg}");
}

#[test]
fn test_descriptor_ops_are_limited_by_extent_not_by_elements() {
    let linear = LinearForward::<f32>::new(false, 64, 64, 32, 8);
    assert_eq!(error(&linear, &[&[1 << 16, 1 << 16]], &[1 << 16, 64]), None);
    let msg = error(&linear, &[&[4, MAX + 1]], &[4, 64]).expect("refused");
    assert!(msg.contains("linear: K"), "{msg}");

    let flatten = FlattenForward::<f32>::new(16, 64);
    assert_eq!(
        error(&flatten, &[&[1 << 16, 1 << 16]], &[1 << 16, 1 << 16]),
        None
    );
    let msg = error(&flatten, &[&[1, MAX + 1]], &[1, MAX + 1]).expect("refused");
    assert!(msg.contains("flatten: N"), "{msg}");
}

/// The forward launch fits; the backward one has far more blocks.
#[cfg(feature = "training")]
#[test]
fn test_backward_grids_are_checked() {
    let linear = LinearForward::<f32>::new(false, 64, 64, 32, 8);
    let (x, y): (&[usize], &[usize]) = (&[1 << 16, 1 << 16], &[1 << 16, 1 << 16]);
    assert_eq!(error(&linear, &[x], y), None);
    let e = linear.check_backward_shapes(&[x], y).expect_err("refused");
    assert!(e.to_string().contains("linear: the backward grid"), "{e}");
    assert!(
        linear
            .check_backward_shapes(&[&[64, 64]], &[64, 64])
            .is_ok()
    );

    let (a, b) = ([1 << 22, 1 << 22], [1 << 22, 64]);
    let plan = matmul_plan(&a, &b).expect("plan");
    let op = MatMulRuntimeOp::<f32>::new(64, 64, 32, plan).expect("fits");
    assert_eq!(error(&op, &[&a, &b], &[1 << 22, 64]), None);
    let e = op
        .check_backward_shapes(&[&a, &b], &[1 << 22, 64])
        .expect_err("refused");
    assert!(e.to_string().contains("matmul: the backward grid"), "{e}");
}

#[cfg(all(
    feature = "hardware",
    any(feature = "cuda", riscv_backend, x86_backend)
))]
mod execution {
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

    /// The executor refuses the node before it allocates the output. The small input
    /// with a huge declared output stands in for an op that grows its input.
    #[test]
    fn test_the_executor_refuses_an_output_beyond_i32() {
        let mut g = Graph::new();
        let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(4)]);
        g.add_node(Op::Relu, vec![x], DtypeRepr::F32, vec![Some(1 << 32)]);
        let (device, target) = device_and_target();
        let compiled = RuntimeModel::compile(
            &device,
            &g,
            &TritonLowering::new(),
            LoweringMode::Inference,
            &target,
            1,
            false,
        );
        let msg = match compiled {
            Ok(_) => panic!("a 2^32-element output cannot launch"),
            Err(e) => format!("{e:#}"),
        };
        assert!(
            msg.contains("the output") && msg.contains("4294967296"),
            "{msg}"
        );
    }
}
