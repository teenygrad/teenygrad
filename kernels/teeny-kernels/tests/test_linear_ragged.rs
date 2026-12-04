// Linear layers whose `in_features` is not a multiple of 4 (teenygrad#264).
//
// The tiled `linear_forward` and `linear_backward` describe X, W, dX and dW with
// tensor descriptors whose row stride is `in_features` elements. A descriptor's row
// stride must be a multiple of 16 bytes, and on CUDA a ragged `in_features` gave wrong
// answers without any error. The lowering now sends those layers to
// `linear_rows_forward` / `linear_rows_backward`, which read through masked pointers.
// Every case is checked against a host reference, ragged and aligned alike, so the
// tiled kernels stay covered too.
//
//   cargo test -p teeny-kernels --features hardware --test test_linear_ragged
//   cargo test -p teeny-kernels --no-default-features --features x86,hardware,training \
//       --test test_linear_ragged
//   cargo test -p teeny-kernels --no-default-features --features qemu,hardware,training \
//       --test test_linear_ragged

use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::{Lowering, LoweringMode};
use teeny_kernels::graph::TritonLowering;

/// `x [m, k]` into a `Linear` of `k` inputs and `n` outputs.
fn linear_graph(m: usize, n: usize, k: usize, has_bias: bool) -> Graph {
    let mut g = Graph::new();
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(m), Some(k)]);
    g.add_node(
        Op::Linear {
            in_features: k,
            out_features: n,
            has_bias,
        },
        vec![x],
        DtypeRepr::F32,
        vec![Some(m), Some(n)],
    );
    g
}

fn lowered_kernel(k: usize, mode: LoweringMode) -> String {
    let dag = TritonLowering::new()
        .lower(&linear_graph(8, 8, k, true), mode)
        .expect("lower");
    dag.node(1).value.name().to_string()
}

/// A ragged `in_features` takes the row kernel, an aligned one keeps the tiled kernel.
#[test]
fn test_a_ragged_in_features_lowers_to_the_row_kernel() {
    for mode in [LoweringMode::Inference, LoweringMode::Training] {
        for k in [1, 3, 5, 6, 7, 9, 129] {
            let name = lowered_kernel(k, mode);
            assert!(
                name.starts_with("linear_rows_forward"),
                "in_features {k}: lowered to {name}"
            );
        }
        for k in [4, 8, 64] {
            let name = lowered_kernel(k, mode);
            assert!(
                name.starts_with("linear_forward"),
                "in_features {k}: lowered to {name}"
            );
        }
    }
}

/// Values that are exact in TF32, which the tiled kernel multiplies in on CUDA, so the
/// aligned cases can be held to the same tolerance as the ragged ones: multiples of
/// 1/16 below 1, distinct enough that a wrong index shows.
#[cfg_attr(not(feature = "hardware"), allow(dead_code))]
fn vals(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + salt) % 13) as f32 * 0.0625 - 0.375)
        .collect()
}

#[cfg_attr(not(feature = "hardware"), allow(dead_code))]
fn worst_error(got: &[f32], want: &[f32]) -> (f32, usize) {
    let mut worst = (0.0f32, 0usize);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let d = (g - w).abs() / w.abs().max(1.0);
        if d > worst.0 || d.is_nan() {
            worst = (d, i);
        }
    }
    worst
}

#[cfg(all(
    feature = "hardware",
    any(feature = "cuda", riscv_backend, x86_backend)
))]
mod execution {
    use super::*;
    use teeny_core::device::Device;
    use teeny_core::device::buffer::Buffer;
    use teeny_kernels::nn::mlp::linear::{LINEAR_ROWS_BLOCK, LinearRowsBackward};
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

    fn forward(m: usize, n: usize, k: usize, has_bias: bool) {
        let x = vals(m * k, 1);
        let w = vals(n * k, 5);
        let b = vals(n, 9);
        let mut want = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut s = if has_bias { b[ni] } else { 0.0 };
                for ki in 0..k {
                    s += x[mi * k + ki] * w[ni * k + ki];
                }
                want[mi * n + ni] = s;
            }
        }

        let (device, target) = device_and_target();
        let mut model = RuntimeModel::compile(
            &device,
            &linear_graph(m, n, k, has_bias),
            &TritonLowering::new(),
            LoweringMode::Inference,
            &target,
            1,
            false,
        )
        .expect("compile failed");
        let layer = (0..model.len())
            .find(|&i| model.param_shape(i, 0).is_some())
            .expect("a node with parameters");
        model.load_param_f32(layer, 0, &w).expect("weight");
        if has_bias {
            model.load_param_f32(layer, 1, &b).expect("bias");
        }

        let outputs = model.terminal_node_indices_sorted_by_size();
        let got = model.run(&device, &[&x], &outputs).expect("run failed");
        let out = got
            .iter()
            .find(|o| o.len() == want.len())
            .unwrap_or_else(|| panic!("no output of length {}", want.len()));
        let (worst, at) = worst_error(out, &want);
        assert!(
            worst <= 1e-4,
            "[{m}, {k}] -> {n} (bias {has_bias}): worst relative error {worst} at {at}, \
             got {} want {}",
            out[at],
            want[at]
        );
    }

    /// Every `in_features` from 1 to 9, both sides of the 64-lane tile, and a wide one,
    /// with and without a bias; ragged and aligned `out_features` too.
    #[test]
    fn test_forward_is_exact_for_every_in_features() {
        for has_bias in [false, true] {
            for k in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 63, 65, 129] {
                forward(8, 8, k, has_bias);
            }
            forward(33, 10, 5, has_bias);
            forward(70, 130, 6, has_bias);
            forward(17, 5, 12, has_bias);
        }
    }

    /// `linear_rows_backward`, launched the way the training executor launches it.
    fn backward(m: usize, n: usize, k: usize, has_bias: bool) {
        let x = vals(m * k, 1);
        let w = vals(n * k, 5);
        let dy = vals(m * n, 3);
        let mut want_dx = vec![0.0f32; m * k];
        let mut want_dw = vec![0.0f32; n * k];
        let mut want_db = vec![0.0f32; n];
        for mi in 0..m {
            for ni in 0..n {
                let g = dy[mi * n + ni];
                want_db[ni] += g;
                for ki in 0..k {
                    want_dx[mi * k + ki] += g * w[ni * k + ki];
                    want_dw[ni * k + ki] += g * x[mi * k + ki];
                }
            }
        }

        let (device, target) = device_and_target();
        let kernel = LinearRowsBackward::<f32>::new(has_bias, LINEAR_ROWS_BLOCK);
        let path = teeny_runtime::compile_kernel(&kernel, &target, true, false).expect("compile");
        let program = teeny_runtime::load_program::<LinearRowsBackward<f32>>(&path).expect("load");

        let upload = |data: &[f32]| {
            let mut buf = device.buffer::<f32>(data.len()).expect("buffer");
            buf.to_device(data).expect("upload");
            buf
        };
        let (xb, wb, dyb) = (upload(&x), upload(&w), upload(&dy));
        let dxb = upload(&vec![f32::NAN; m * k]);
        let dwb = upload(&vec![f32::NAN; n * k]);
        let dbb = upload(&vec![f32::NAN; n]);

        let tiles = k.div_ceil(LINEAR_ROWS_BLOCK as usize);
        let cfg = teeny_runtime::launch_config_grid([((m + n) * tiles) as u32, 1, 1], &program);
        device
            .launch(
                &program,
                &cfg,
                (
                    xb.as_device_ptr(),
                    wb.as_device_ptr(),
                    dyb.as_device_ptr(),
                    dxb.as_device_ptr(),
                    dwb.as_device_ptr(),
                    dbb.as_device_ptr(),
                    m as i32,
                    n as i32,
                    k as i32,
                    n as i32,
                ),
            )
            .expect("launch");

        macro_rules! download {
            ($buf:expr, $len:expr) => {{
                let mut out = vec![0.0f32; $len];
                $buf.to_host(&mut out).expect("download");
                out
            }};
        }
        let mut checks = vec![
            ("dx", download!(dxb, m * k), want_dx),
            ("dw", download!(dwb, n * k), want_dw),
        ];
        if has_bias {
            checks.push(("db", download!(dbb, n), want_db));
        }
        for (what, got, want) in checks {
            let (worst, at) = worst_error(&got, &want);
            assert!(
                worst <= 1e-4,
                "[{m}, {k}] -> {n} (bias {has_bias}) {what}: worst relative error {worst} \
                 at {at}, got {} want {}",
                got[at],
                want[at]
            );
        }
    }

    /// Ragged `in_features` on both sides of the 64-lane tile, so a program's lanes run
    /// past `K` and the next program's start inside it.
    #[test]
    fn test_backward_is_exact_for_a_ragged_in_features() {
        for has_bias in [false, true] {
            for (m, n, k) in [(8, 8, 5), (33, 10, 7), (5, 70, 65), (17, 3, 130)] {
                backward(m, n, k, has_bias);
            }
        }
    }
}
