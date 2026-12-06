// Training through `RuntimeModel`, on every backend (teenygrad#271).
//
// The checks teeny-vision's `autograd_debug` example makes, against gradients worked
// out by hand: a single Linear layer, then Linear -> ReLU -> Linear. Then a node whose
// output reaches the loss along two paths, whose gradients must be summed, and one
// AdamW step against the same update computed on the host. Then gradients through a
// Flatten and an average pool, through step functions (ceil, floor, sign), whose
// gradient is zero, and the refusal of any other op with no backward kernel
// (teenygrad#272).
//
//   cargo test -p teeny-kernels --features hardware --test test_runtime_training
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_runtime_training
//   cargo test -p teeny-kernels --no-default-features --features qemu,hardware,training \
//       --test test_runtime_training

#![cfg(all(
    feature = "hardware",
    feature = "training",
    any(feature = "cuda", riscv_backend, x86_backend)
))]

use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_kernels::nn::optim::adam::AdamwStep;
use teeny_runtime::Target;
use teeny_runtime::model::{AdamW, AdamwProgram, RuntimeModel};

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

const TOL: f32 = 1e-4;

/// `a [m, k] @ b [k, n]`, row-major.
fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            for l in 0..k {
                c[i * n + j] += a[i * k + l] * b[l * n + j];
            }
        }
    }
    c
}

fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            t[j * rows + i] = a[i * cols + j];
        }
    }
    t
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_close_to(got, want, TOL, what);
}

/// Relative to the larger of 1 and the expected value: for outputs of the tiled
/// Linear, which multiplies in TF32 on CUDA.
fn assert_close_to(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(
        worst < tol,
        "{what}: worst |got - want| = {worst}\n got {got:?}\nwant {want:?}"
    );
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

/// The DAG node of the `nth` op (in graph order) with parameter slots.
fn param_node(model: &RuntimeModel<'_>, graph_node: usize) -> usize {
    model.graph_to_dag()[graph_node]
}

/// Linear(4 -> 2), no bias: dW = dy^T @ x.
#[test]
fn test_a_linear_layers_weight_gradient() {
    dotenv::dotenv().ok();
    const B: usize = 2;
    const K: usize = 4;
    const N: usize = 2;
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    // Exact in TF32, which the tiled Linear multiplies in on CUDA.
    let w = vec![0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0];
    let dy = vec![1.0, 0.0, 0.0, 1.0];

    let mut g = Graph::new();
    let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(K)]);
    let l = linear(&mut g, input, B, K, N);
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &g, B, LoweringMode::Training);
    assert!(model.is_trainable());
    let l = param_node(&model, l);
    model.load_param_f32(l, 0, &w).expect("load w");

    model.zero_grad().expect("zero_grad");
    let y = model.forward_train(&device, &[&x], &[l]).expect("forward");
    assert_close(&y[0], &matmul(&x, &transpose(&w, N, K), B, K, N), "y");
    model.backward(&device, &[(l, &dy)]).expect("backward");

    let want = matmul(&transpose(&dy, B, N), &x, N, B, K);
    assert_close(&model.read_param_grad_f32(l, 0).expect("dW"), &want, "dW");
}

/// Linear(4 -> 4) -> ReLU -> Linear(4 -> 2): the gradient reaches the first layer
/// through the ReLU's mask.
#[test]
fn test_gradients_chain_through_a_relu() {
    dotenv::dotenv().ok();
    const B: usize = 2;
    const K: usize = 4;
    const H: usize = 4;
    const N: usize = 2;
    let w1: Vec<f32> = (0..H * K)
        .map(|i| if i % (K + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    let w2 = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    // Negatives, so the ReLU masks some of the gradient.
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, -6.0, 7.0, -8.0];
    let dy = vec![1.0f32; B * N];

    let h_pre = matmul(&x, &transpose(&w1, H, K), B, K, H);
    let h: Vec<f32> = h_pre.iter().map(|v| v.max(0.0)).collect();
    let want_dw2 = matmul(&transpose(&dy, B, N), &h, N, B, H);
    let dh = matmul(&dy, &w2, B, N, H);
    let dh_pre: Vec<f32> = dh
        .iter()
        .zip(&h_pre)
        .map(|(&g, &a)| if a > 0.0 { g } else { 0.0 })
        .collect();
    let want_dw1 = matmul(&transpose(&dh_pre, B, H), &x, H, B, K);

    let mut g = Graph::new();
    let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(K)]);
    let l1 = linear(&mut g, input, B, K, H);
    let r = g.add_node(Op::Relu, vec![l1], DtypeRepr::F32, vec![Some(B), Some(H)]);
    let l2 = linear(&mut g, r, B, H, N);
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &g, B, LoweringMode::Training);
    let (l1, l2) = (param_node(&model, l1), param_node(&model, l2));
    model.load_param_f32(l1, 0, &w1).expect("load w1");
    model.load_param_f32(l2, 0, &w2).expect("load w2");

    model.zero_grad().expect("zero_grad");
    model.forward_train(&device, &[&x], &[l2]).expect("forward");
    model.backward(&device, &[(l2, &dy)]).expect("backward");
    assert_close(
        &model.read_param_grad_f32(l2, 0).expect("dW2"),
        &want_dw2,
        "dW2",
    );
    assert_close(
        &model.read_param_grad_f32(l1, 0).expect("dW1"),
        &want_dw1,
        "dW1",
    );

    // zero_grad clears them.
    model.zero_grad().expect("zero_grad");
    assert!(
        model
            .read_param_grad_f32(l1, 0)
            .expect("dW1")
            .iter()
            .all(|&v| v == 0.0)
    );
}

/// `a = Linear(x)`, then `c = a + relu(a)`: `a`'s gradient comes back along both
/// paths and is their sum, dc + dc * (a > 0).
#[test]
fn test_a_fan_out_sums_its_gradients() {
    dotenv::dotenv().ok();
    const B: usize = 2;
    const K: usize = 4;
    const H: usize = 4;
    let w: Vec<f32> = (0..H * K).map(|i| (i as f32 - 7.5) * 0.125).collect();
    let x = vec![1.0, -2.0, 3.0, 0.5, -1.0, 2.0, 0.25, 4.0];
    let dc: Vec<f32> = (0..B * H).map(|i| 0.5 + i as f32 * 0.25).collect();

    let a_vals = matmul(&x, &transpose(&w, H, K), B, K, H);
    let da: Vec<f32> = dc
        .iter()
        .zip(&a_vals)
        .map(|(&g, &a)| g + if a > 0.0 { g } else { 0.0 })
        .collect();
    let want = matmul(&transpose(&da, B, H), &x, H, B, K);

    let mut g = Graph::new();
    let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(K)]);
    let a = linear(&mut g, input, B, K, H);
    let r = g.add_node(Op::Relu, vec![a], DtypeRepr::F32, vec![Some(B), Some(H)]);
    let c = g.add_node(Op::Add, vec![a, r], DtypeRepr::F32, vec![Some(B), Some(H)]);
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &g, B, LoweringMode::Training);
    let (a, c) = (param_node(&model, a), param_node(&model, c));
    model.load_param_f32(a, 0, &w).expect("load w");

    model.zero_grad().expect("zero_grad");
    model.forward_train(&device, &[&x], &[c]).expect("forward");
    model.backward(&device, &[(c, &dc)]).expect("backward");
    assert_close(&model.read_param_grad_f32(a, 0).expect("dW"), &want, "dW");
}

/// One AdamW step from the Linear layer's gradient, against the kernel's update
/// computed on the host; the second step's bias correction uses the model's count.
#[test]
fn test_an_adamw_step_updates_the_weights() {
    dotenv::dotenv().ok();
    const B: usize = 2;
    const K: usize = 4;
    const N: usize = 2;
    const BLOCK: i32 = 1024;
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let w = vec![0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0];
    let dy = vec![1.0, -0.5, 0.25, 1.0];
    let hyper = AdamW {
        lr: 0.01,
        ..AdamW::default()
    };

    let mut g = Graph::new();
    let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(K)]);
    let l = linear(&mut g, input, B, K, N);
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &g, B, LoweringMode::Training);
    let l = param_node(&model, l);
    model.load_param_f32(l, 0, &w).expect("load w");

    let path = teeny_runtime::compile_kernel(&AdamwStep::new(BLOCK), &target, false, false)
        .expect("compile AdamW");
    let adamw = AdamwProgram::load(&path, BLOCK as usize).expect("load AdamW");

    let (mut p, mut m, mut v) = (w.clone(), vec![0.0f32; N * K], vec![0.0f32; N * K]);
    for t in 1..=2 {
        model.zero_grad().expect("zero_grad");
        model.forward_train(&device, &[&x], &[l]).expect("forward");
        model.backward(&device, &[(l, &dy)]).expect("backward");
        let grad = model.read_param_grad_f32(l, 0).expect("dW");
        model.adamw_step(&device, &adamw, &hyper).expect("step");

        let bc1 = 1.0 - hyper.beta1.powi(t);
        let bc2_sqrt = (1.0 - hyper.beta2.powi(t)).sqrt();
        for i in 0..p.len() {
            m[i] = hyper.beta1 * m[i] + (1.0 - hyper.beta1) * grad[i];
            v[i] = hyper.beta2 * v[i] + (1.0 - hyper.beta2) * grad[i] * grad[i];
            let denom = v[i].sqrt() / bc2_sqrt + hyper.eps;
            p[i] = p[i] * (1.0 - hyper.lr * hyper.weight_decay) - hyper.lr / bc1 * m[i] / denom;
        }
        let y = model.run(&device, &[&x], &[l]).expect("run");
        // The updated weights are no longer exact in TF32.
        assert_close_to(
            &y[0],
            &matmul(&x, &transpose(&p, N, K), B, K, N),
            2e-3,
            &format!("y after step {t}"),
        );
    }
}

/// What backward needs, and when it refuses to run.
#[test]
fn test_backward_refuses_what_it_cannot_do() {
    dotenv::dotenv().ok();
    const B: usize = 2;
    let mut g = Graph::new();
    let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(4)]);
    let l = linear(&mut g, input, B, 4, 2);
    let (device, target) = device_and_target();
    let x = vec![1.0f32; B * 4];
    let dy = vec![1.0f32; B * 2];

    // An inference model has no backward.
    let mut inference = compile(&device, &target, &g, B, LoweringMode::Inference);
    let li = param_node(&inference, l);
    let err = inference
        .forward_train(&device, &[&x], &[li])
        .expect_err("inference model");
    assert!(err.to_string().contains("LoweringMode::Training"), "{err}");

    let mut model = compile(&device, &target, &g, B, LoweringMode::Training);
    let l = param_node(&model, l);
    // Nothing kept yet.
    let err = model
        .backward(&device, &[(l, &dy)])
        .expect_err("no forward");
    assert!(err.to_string().contains("forward_train first"), "{err}");
    // An ordinary run releases what forward_train kept.
    model.forward_train(&device, &[&x], &[l]).expect("forward");
    model.run(&device, &[&x], &[l]).expect("run");
    let err = model.backward(&device, &[(l, &dy)]).expect_err("released");
    assert!(err.to_string().contains("forward_train first"), "{err}");
    // A seed of the wrong size.
    model.forward_train(&device, &[&x], &[l]).expect("forward");
    let err = model
        .backward(&device, &[(l, &dy[..3])])
        .expect_err("short seed");
    assert!(err.to_string().contains("3 words"), "{err}");
}

/// Linear(4 -> 6) -> Flatten -> Linear(6 -> 2): the gradient reaches the first layer
/// through the Flatten, whose backward copies it (teenygrad#272; the Flatten lowering had
/// no backward kernel, so every layer before one got no gradient).
#[test]
fn test_gradients_chain_through_a_flatten() {
    dotenv::dotenv().ok();
    const B: usize = 2;
    const K: usize = 4;
    const H: usize = 6;
    const N: usize = 2;
    // Exact in TF32, which the tiled Linear multiplies in on CUDA.
    let w1: Vec<f32> = (0..H * K).map(|i| (i % 5) as f32 * 0.25 - 0.5).collect();
    let w2: Vec<f32> = (0..N * H).map(|i| (i % 3) as f32 * 0.5 - 0.5).collect();
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, -6.0, 7.0, -8.0];
    let dy = vec![1.0, -0.5, 0.25, 2.0];

    // Flatten of [B, H] at axis 1 is the identity on the elements.
    let h = matmul(&x, &transpose(&w1, H, K), B, K, H);
    let want_dw2 = matmul(&transpose(&dy, B, N), &h, N, B, H);
    let dh = matmul(&dy, &w2, B, N, H);
    let want_dw1 = matmul(&transpose(&dh, B, H), &x, H, B, K);

    let mut g = Graph::new();
    let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(K)]);
    let l1 = linear(&mut g, input, B, K, H);
    let f = g.add_node(
        Op::Flatten { axis: 1 },
        vec![l1],
        DtypeRepr::F32,
        vec![Some(B), Some(H)],
    );
    let l2 = linear(&mut g, f, B, H, N);
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &g, B, LoweringMode::Training);
    let (l1, l2) = (param_node(&model, l1), param_node(&model, l2));
    model.load_param_f32(l1, 0, &w1).expect("load w1");
    model.load_param_f32(l2, 0, &w2).expect("load w2");

    model.zero_grad().expect("zero_grad");
    model.forward_train(&device, &[&x], &[l2]).expect("forward");
    model.backward(&device, &[(l2, &dy)]).expect("backward");

    assert_close(
        &model.read_param_grad_f32(l2, 0).expect("dW2"),
        &want_dw2,
        "dW2",
    );
    assert_close(
        &model.read_param_grad_f32(l1, 0).expect("dW1"),
        &want_dw1,
        "dW1",
    );
}

/// A gradient reaching a float op with no backward kernel, with a parameter before it,
/// is refused rather than dropped: dropping it would leave that parameter untrained.
#[test]
fn test_backward_refuses_an_op_without_a_backward_kernel() {
    dotenv::dotenv().ok();
    const B: usize = 2;
    const K: usize = 4;
    const N: usize = 2;

    let mut g = Graph::new();
    let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(K)]);
    let l = linear(&mut g, input, B, K, N);
    // Softmax is lowered with no backward kernel.
    let softmax = g.add_node(
        Op::Softmax { dim: -1 },
        vec![l],
        DtypeRepr::F32,
        vec![Some(B), Some(N)],
    );
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &g, B, LoweringMode::Training);
    let (l, softmax) = (param_node(&model, l), param_node(&model, softmax));
    model.load_param_f32(l, 0, &[0.5; N * K]).expect("load w");

    let x = vec![1.0f32; B * K];
    model.zero_grad().expect("zero_grad");
    model
        .forward_train(&device, &[&x], &[softmax])
        .expect("forward");
    let err = model
        .backward(&device, &[(softmax, &[1.0; B * N])])
        .expect_err("a Softmax has no backward kernel");
    assert!(
        err.to_string().contains("has no backward kernel"),
        "unexpected error: {err}"
    );
}

/// Linear(4 -> 16) -> Reshape [B, 1, 4, 4] -> AvgPool2d(2, stride 2) -> Flatten: the
/// gradient reaches the Linear through the pool, which spreads each output's gradient
/// evenly over its 2x2 window (teenygrad#272; the pool's backward was never lowered, so
/// no convolution before one trained).
#[test]
fn test_gradients_chain_through_an_average_pool() {
    dotenv::dotenv().ok();
    const B: usize = 2;
    const K: usize = 4;
    const S: usize = 4; // pooled from S x S to S/2 x S/2
    const P: usize = S / 2;
    // Exact in TF32, which the tiled Linear multiplies in on CUDA.
    let w: Vec<f32> = (0..S * S * K)
        .map(|i| (i % 7) as f32 * 0.25 - 0.75)
        .collect();
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, -6.0, 7.0, -8.0];
    let dy: Vec<f32> = (0..B * P * P).map(|i| i as f32 - 3.0).collect();

    // dh[b, h, w] = dy[b, h / 2, w / 2] / 4.
    let dh: Vec<f32> = (0..B * S * S)
        .map(|i| {
            let (b, h, w) = (i / (S * S), i / S % S, i % S);
            dy[b * P * P + h / 2 * P + w / 2] / 4.0
        })
        .collect();
    let want = matmul(&transpose(&dh, B, S * S), &x, S * S, B, K);

    let mut g = Graph::new();
    let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(K)]);
    let l = linear(&mut g, input, B, K, S * S);
    let r = g.add_node(
        Op::Reshape,
        vec![l],
        DtypeRepr::F32,
        vec![Some(B), Some(1), Some(S), Some(S)],
    );
    let pool = g.add_node(
        Op::AvgPool2d {
            kernel_h: 2,
            kernel_w: 2,
            stride_h: 2,
            stride_w: 2,
            pad_h: 0,
            pad_w: 0,
            count_include_pad: false,
        },
        vec![r],
        DtypeRepr::F32,
        vec![Some(B), Some(1), Some(P), Some(P)],
    );
    let f = g.add_node(
        Op::Flatten { axis: 1 },
        vec![pool],
        DtypeRepr::F32,
        vec![Some(B), Some(P * P)],
    );
    let (device, target) = device_and_target();
    let mut model = compile(&device, &target, &g, B, LoweringMode::Training);
    let (l, f) = (param_node(&model, l), param_node(&model, f));
    model.load_param_f32(l, 0, &w).expect("load w");

    model.zero_grad().expect("zero_grad");
    model.forward_train(&device, &[&x], &[f]).expect("forward");
    model.backward(&device, &[(f, &dy)]).expect("backward");
    assert_close(&model.read_param_grad_f32(l, 0).expect("dW"), &want, "dW");
}

/// `c = a + step(a)`, with `a = Linear(x)` and `step` each of ceil, floor and sign: a step
/// function's gradient is zero, so backward passes through it without a backward kernel,
/// and the weight's gradient is the direct path's alone, `dW = dc^T @ x`.
#[test]
fn test_a_step_function_contributes_no_gradient() {
    dotenv::dotenv().ok();
    const B: usize = 2;
    const K: usize = 4;
    const N: usize = 3;
    // Exact in TF32, which the tiled Linear multiplies in on CUDA.
    let w: Vec<f32> = (0..N * K).map(|i| (i % 5) as f32 * 0.25 - 0.5).collect();
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, -6.0, 7.0, -8.0];
    let dc = vec![1.0, -0.5, 0.25, 2.0, 0.5, -1.0];
    let want = matmul(&transpose(&dc, B, N), &x, N, B, K);

    for step in [Op::Ceil, Op::Floor, Op::Sign] {
        let what = format!("{step:?}");
        let mut g = Graph::new();
        let input = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(B), Some(K)]);
        let a = linear(&mut g, input, B, K, N);
        let s = g.add_node(step, vec![a], DtypeRepr::F32, vec![Some(B), Some(N)]);
        let c = g.add_node(Op::Add, vec![a, s], DtypeRepr::F32, vec![Some(B), Some(N)]);
        let (device, target) = device_and_target();
        let mut model = compile(&device, &target, &g, B, LoweringMode::Training);
        let (a, c) = (param_node(&model, a), param_node(&model, c));
        model.load_param_f32(a, 0, &w).expect("load w");

        model.zero_grad().expect("zero_grad");
        model.forward_train(&device, &[&x], &[c]).expect("forward");
        model
            .backward(&device, &[(c, &dc)])
            .unwrap_or_else(|e| panic!("{what}: backward: {e}"));
        let got = model.read_param_grad_f32(a, 0).expect("dW");
        assert_close(&got, &want, &format!("{what}: dW"));
    }
}
