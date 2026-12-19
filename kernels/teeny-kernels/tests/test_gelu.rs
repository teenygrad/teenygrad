/*
 * Copyright (c) 2026 teenygrad (https://teenygrad.org).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

use std::path::PathBuf;

use dotenv::dotenv;
use insta::assert_debug_snapshot;
use teeny_core::device::program::Kernel;

#[cfg(feature = "hardware")]
use teeny_core::device::{Device, buffer::Buffer};
#[cfg(feature = "hardware")]
use teeny_test::load_fixture;

#[cfg(feature = "hardware")]
const N: usize = 1024;
const BLOCK_SIZE: i32 = 128;

// ── ASM snapshots ────────────────────────────────────────────────────────────

#[test]
fn test_gelu_asm() -> anyhow::Result<()> {
    dotenv().ok();
    let kernel = teeny_kernels::nn::activation::gelu::GeluForward::<f32>::new(BLOCK_SIZE);
    let target = teeny_runtime::reference_target();
    let ptx_path = PathBuf::from(teeny_runtime::compile_kernel(
        &kernel, &target, true, false,
    )?);
    let asm = teeny_test::read_compiled_asm(ptx_path);
    assert_debug_snapshot!(
        format!("gelu_forward_source_{}", teeny_runtime::BACKEND_NAME),
        kernel.source()
    );
    assert_debug_snapshot!(
        format!("gelu_forward_asm_{}", teeny_runtime::BACKEND_NAME),
        asm
    );
    Ok(())
}

#[test]
fn test_mish_asm() -> anyhow::Result<()> {
    dotenv().ok();
    let kernel = teeny_kernels::nn::activation::gelu::MishForward::<f32>::new(BLOCK_SIZE);
    let target = teeny_runtime::reference_target();
    let ptx_path = PathBuf::from(teeny_runtime::compile_kernel(
        &kernel, &target, true, false,
    )?);
    let asm = teeny_test::read_compiled_asm(ptx_path);
    assert_debug_snapshot!(
        format!("mish_forward_source_{}", teeny_runtime::BACKEND_NAME),
        kernel.source()
    );
    assert_debug_snapshot!(
        format!("mish_forward_asm_{}", teeny_runtime::BACKEND_NAME),
        asm
    );
    Ok(())
}

// ── CUDA: GELU ────────────────────────────────────────────────────────────────

#[test]
#[cfg(feature = "hardware")]
fn test_gelu_forward() -> anyhow::Result<()> {
    dotenv().ok();
    let device = teeny_runtime::open()?;
    let x_host = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu/x.bin");
    let expected = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu/expected_forward.bin");
    let mut y_host = vec![0.0f32; N];

    let mut x_buf = device.buffer::<f32>(N)?;
    let y_buf = device.buffer::<f32>(N)?;
    x_buf.to_device(&x_host)?;

    let kernel = teeny_kernels::nn::activation::gelu::GeluForward::<f32>::new(BLOCK_SIZE);
    let ptx_path = teeny_runtime::compile_kernel(
        &kernel,
        &teeny_runtime::default_target(&device)?,
        true,
        false,
    )?;
    let program = teeny_runtime::load_program::<
        teeny_kernels::nn::activation::gelu::GeluForward<f32>,
    >(&ptx_path)?;
    device.launch(
        &program,
        &teeny_runtime::launch_config(N, &program),
        (x_buf.as_device_ptr(), y_buf.as_device_ptr(), N as i32),
    )?;
    y_buf.to_host(&mut y_host)?;

    for i in 0..N {
        assert!(
            (y_host[i] - expected[i]).abs() < 2e-5,
            "gelu_forward mismatch at {i}: got={} expected={}",
            y_host[i],
            expected[i]
        );
    }
    Ok(())
}

#[test]
#[cfg(feature = "hardware")]
fn test_gelu_backward() -> anyhow::Result<()> {
    dotenv().ok();
    let device = teeny_runtime::open()?;
    let x_host = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu/x.bin");
    let dy_host = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu/dy.bin");
    let expected = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu/expected_backward.bin");
    let mut dx_host = vec![0.0f32; N];

    let mut dy_buf = device.buffer::<f32>(N)?;
    let mut x_buf = device.buffer::<f32>(N)?;
    let dx_buf = device.buffer::<f32>(N)?;
    dy_buf.to_device(&dy_host)?;
    x_buf.to_device(&x_host)?;

    let kernel = teeny_kernels::nn::activation::gelu::GeluBackward::<f32>::new(BLOCK_SIZE);
    let ptx_path = teeny_runtime::compile_kernel(
        &kernel,
        &teeny_runtime::default_target(&device)?,
        true,
        false,
    )?;
    let program = teeny_runtime::load_program::<
        teeny_kernels::nn::activation::gelu::GeluBackward<f32>,
    >(&ptx_path)?;
    device.launch(
        &program,
        &teeny_runtime::launch_config(N, &program),
        (
            dy_buf.as_device_ptr(),
            x_buf.as_device_ptr(),
            dx_buf.as_device_ptr(),
            N as i32,
        ),
    )?;
    dx_buf.to_host(&mut dx_host)?;

    for i in 0..N {
        assert!(
            (dx_host[i] - expected[i]).abs() < 2e-5,
            "gelu_backward mismatch at {i}: got={} expected={}",
            dx_host[i],
            expected[i]
        );
    }
    Ok(())
}

// ── CUDA: Mish ────────────────────────────────────────────────────────────────

#[test]
#[cfg(feature = "hardware")]
fn test_mish_forward() -> anyhow::Result<()> {
    dotenv().ok();
    let device = teeny_runtime::open()?;
    let x_host = load_fixture(env!("CARGO_MANIFEST_DIR"), "mish/x.bin");
    let expected = load_fixture(env!("CARGO_MANIFEST_DIR"), "mish/expected_forward.bin");
    let mut y_host = vec![0.0f32; N];

    let mut x_buf = device.buffer::<f32>(N)?;
    let y_buf = device.buffer::<f32>(N)?;
    x_buf.to_device(&x_host)?;

    let kernel = teeny_kernels::nn::activation::gelu::MishForward::<f32>::new(BLOCK_SIZE);
    let ptx_path = teeny_runtime::compile_kernel(
        &kernel,
        &teeny_runtime::default_target(&device)?,
        true,
        false,
    )?;
    let program = teeny_runtime::load_program::<
        teeny_kernels::nn::activation::gelu::MishForward<f32>,
    >(&ptx_path)?;
    device.launch(
        &program,
        &teeny_runtime::launch_config(N, &program),
        (x_buf.as_device_ptr(), y_buf.as_device_ptr(), N as i32),
    )?;
    y_buf.to_host(&mut y_host)?;

    for i in 0..N {
        assert!(
            (y_host[i] - expected[i]).abs() < 2e-5,
            "mish_forward mismatch at {i}: got={} expected={}",
            y_host[i],
            expected[i]
        );
    }
    Ok(())
}

#[test]
#[cfg(feature = "hardware")]
fn test_mish_backward() -> anyhow::Result<()> {
    dotenv().ok();
    let device = teeny_runtime::open()?;
    let x_host = load_fixture(env!("CARGO_MANIFEST_DIR"), "mish/x.bin");
    let dy_host = load_fixture(env!("CARGO_MANIFEST_DIR"), "mish/dy.bin");
    let expected = load_fixture(env!("CARGO_MANIFEST_DIR"), "mish/expected_backward.bin");
    let mut dx_host = vec![0.0f32; N];

    let mut dy_buf = device.buffer::<f32>(N)?;
    let mut x_buf = device.buffer::<f32>(N)?;
    let dx_buf = device.buffer::<f32>(N)?;
    dy_buf.to_device(&dy_host)?;
    x_buf.to_device(&x_host)?;

    let kernel = teeny_kernels::nn::activation::gelu::MishBackward::<f32>::new(BLOCK_SIZE);
    let ptx_path = teeny_runtime::compile_kernel(
        &kernel,
        &teeny_runtime::default_target(&device)?,
        true,
        false,
    )?;
    let program = teeny_runtime::load_program::<
        teeny_kernels::nn::activation::gelu::MishBackward<f32>,
    >(&ptx_path)?;
    device.launch(
        &program,
        &teeny_runtime::launch_config(N, &program),
        (
            dy_buf.as_device_ptr(),
            x_buf.as_device_ptr(),
            dx_buf.as_device_ptr(),
            N as i32,
        ),
    )?;
    dx_buf.to_host(&mut dx_host)?;

    for i in 0..N {
        assert!(
            (dx_host[i] - expected[i]).abs() < 2e-5,
            "mish_backward mismatch at {i}: got={} expected={}",
            dx_host[i],
            expected[i]
        );
    }
    Ok(())
}

// ── Exact (erf) GELU (teenygrad#157) ─────────────────────────────────────────

#[test]
fn test_gelu_erf_asm() -> anyhow::Result<()> {
    dotenv().ok();
    let target = teeny_runtime::reference_target();
    let forward = teeny_kernels::nn::activation::gelu::GeluErfForward::<f32>::new(BLOCK_SIZE);
    let path = PathBuf::from(teeny_runtime::compile_kernel(
        &forward, &target, true, false,
    )?);
    assert_debug_snapshot!(
        format!("gelu_erf_forward_source_{}", teeny_runtime::BACKEND_NAME),
        forward.source()
    );
    assert_debug_snapshot!(
        format!("gelu_erf_forward_asm_{}", teeny_runtime::BACKEND_NAME),
        teeny_test::read_compiled_asm(path)
    );
    let backward = teeny_kernels::nn::activation::gelu::GeluErfBackward::<f32>::new(BLOCK_SIZE);
    let path = PathBuf::from(teeny_runtime::compile_kernel(
        &backward, &target, true, false,
    )?);
    assert_debug_snapshot!(
        format!("gelu_erf_backward_source_{}", teeny_runtime::BACKEND_NAME),
        backward.source()
    );
    assert_debug_snapshot!(
        format!("gelu_erf_backward_asm_{}", teeny_runtime::BACKEND_NAME),
        teeny_test::read_compiled_asm(path)
    );
    Ok(())
}

/// `got` within `tol` of PyTorch's `want`, relative to `want` where it exceeds 1.
#[cfg(feature = "hardware")]
fn assert_matches(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * w.abs().max(1.0),
            "{what} at {i}: got {g}, PyTorch {w}"
        );
    }
}

#[test]
#[cfg(feature = "hardware")]
fn test_gelu_erf_forward() -> anyhow::Result<()> {
    use teeny_kernels::nn::activation::gelu::GeluErfForward;
    dotenv().ok();
    let device = teeny_runtime::open()?;
    let x_host = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu_erf/x.bin");
    let expected = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu_erf/expected_forward.bin");
    let mut y_host = vec![0.0f32; N];

    let mut x_buf = device.buffer::<f32>(N)?;
    let y_buf = device.buffer::<f32>(N)?;
    x_buf.to_device(&x_host)?;

    let kernel = GeluErfForward::<f32>::new(BLOCK_SIZE);
    let path = teeny_runtime::compile_kernel(
        &kernel,
        &teeny_runtime::default_target(&device)?,
        true,
        false,
    )?;
    let program = teeny_runtime::load_program::<GeluErfForward<f32>>(&path)?;
    device.launch(
        &program,
        &teeny_runtime::launch_config(N, &program),
        (x_buf.as_device_ptr(), y_buf.as_device_ptr(), N as i32),
    )?;
    y_buf.to_host(&mut y_host)?;
    assert_matches(&y_host, &expected, 1e-6, "gelu_erf_forward");
    Ok(())
}

#[test]
#[cfg(feature = "hardware")]
fn test_gelu_erf_backward() -> anyhow::Result<()> {
    use teeny_kernels::nn::activation::gelu::GeluErfBackward;
    dotenv().ok();
    let device = teeny_runtime::open()?;
    let x_host = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu_erf/x.bin");
    let dy_host = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu_erf/dy.bin");
    let expected = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu_erf/expected_backward.bin");
    let mut dx_host = vec![0.0f32; N];

    let mut dy_buf = device.buffer::<f32>(N)?;
    let mut x_buf = device.buffer::<f32>(N)?;
    let dx_buf = device.buffer::<f32>(N)?;
    dy_buf.to_device(&dy_host)?;
    x_buf.to_device(&x_host)?;

    let kernel = GeluErfBackward::<f32>::new(BLOCK_SIZE);
    let path = teeny_runtime::compile_kernel(
        &kernel,
        &teeny_runtime::default_target(&device)?,
        true,
        false,
    )?;
    let program = teeny_runtime::load_program::<GeluErfBackward<f32>>(&path)?;
    device.launch(
        &program,
        &teeny_runtime::launch_config(N, &program),
        (
            dy_buf.as_device_ptr(),
            x_buf.as_device_ptr(),
            dx_buf.as_device_ptr(),
            N as i32,
        ),
    )?;
    dx_buf.to_host(&mut dx_host)?;
    assert_matches(&dx_host, &expected, 2e-6, "gelu_erf_backward");
    Ok(())
}

/// Rows and columns the 1024 fixture values are laid out in, for the model tests.
#[cfg(feature = "hardware")]
const ROWS: usize = 32;
#[cfg(feature = "hardware")]
const COLS: usize = N / ROWS;

/// `x [ROWS, COLS] -> Gelu { approximate }` through `RuntimeModel`, against PyTorch.
#[cfg(feature = "hardware")]
fn check_gelu_op(approximate: teeny_core::graph::GeluApproximate, fixture: &str) {
    use teeny_core::graph::{DtypeRepr, Graph, Op};
    use teeny_core::model::LoweringMode;
    use teeny_runtime::model::RuntimeModel;

    dotenv().ok();
    let shape = vec![Some(ROWS), Some(COLS)];
    let mut g = Graph::new();
    let x = g.add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
    let y = g.add_node(Op::Gelu { approximate }, vec![x], DtypeRepr::F32, shape);
    let device = teeny_runtime::open().expect("device");
    let target = teeny_runtime::default_target(&device).expect("target");
    let mut model = RuntimeModel::compile(
        &device,
        &g,
        &teeny_kernels::graph::TritonLowering::new(),
        LoweringMode::Inference,
        &target,
        ROWS,
        false,
    )
    .expect("compile");
    let y = model.graph_to_dag()[y];
    let x_host = load_fixture(env!("CARGO_MANIFEST_DIR"), &format!("{fixture}/x.bin"));
    let want = load_fixture(
        env!("CARGO_MANIFEST_DIR"),
        &format!("{fixture}/expected_forward.bin"),
    );
    let got = model.run(&device, &[&x_host], &[y]).expect("run");
    assert_matches(&got[0], &want, 2e-5, &format!("Gelu {approximate:?}"));
}

/// The default GELU is PyTorch's `F.gelu`, the exact one.
#[test]
#[cfg(feature = "hardware")]
fn test_the_default_gelu_op_runs_exact_gelu() {
    check_gelu_op(Default::default(), "gelu_erf");
}

#[test]
#[cfg(feature = "hardware")]
fn test_a_tanh_gelu_op_runs_the_tanh_approximation() {
    check_gelu_op(teeny_core::graph::GeluApproximate::Tanh, "gelu");
}

/// Training through an exact GELU: `x -> Linear (identity weights, zero bias) -> Gelu`.
/// The Linear's output is `x` (the fixture's x is exact in TF32, which the Linear
/// multiplies in on CUDA), so the gradient reaching it is PyTorch's GELU backward of the
/// fixture, and its bias gradient is that summed over the rows.
#[test]
#[cfg(all(feature = "hardware", feature = "training"))]
fn test_an_exact_gelu_passes_its_gradient_back() {
    use teeny_core::graph::{DtypeRepr, GeluApproximate, Graph, Op};
    use teeny_core::model::LoweringMode;
    use teeny_runtime::model::RuntimeModel;

    dotenv().ok();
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
    let y = g.add_node(
        Op::Gelu {
            approximate: GeluApproximate::None,
        },
        vec![l],
        DtypeRepr::F32,
        shape,
    );
    let device = teeny_runtime::open().expect("device");
    let target = teeny_runtime::default_target(&device).expect("target");
    let mut model = RuntimeModel::compile(
        &device,
        &g,
        &teeny_kernels::graph::TritonLowering::new(),
        LoweringMode::Training,
        &target,
        ROWS,
        false,
    )
    .expect("compile");
    let (l, y) = (model.graph_to_dag()[l], model.graph_to_dag()[y]);
    let mut identity = vec![0.0f32; COLS * COLS];
    for i in 0..COLS {
        identity[i * COLS + i] = 1.0;
    }
    model.load_param_f32(l, 0, &identity).expect("load weight");
    model.load_param_f32(l, 1, &[0.0; COLS]).expect("load bias");

    let x_host = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu_erf/x.bin");
    let dy_host = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu_erf/dy.bin");
    let dx = load_fixture(env!("CARGO_MANIFEST_DIR"), "gelu_erf/expected_backward.bin");
    model.zero_grad().expect("zero_grad");
    model
        .forward_train(&device, &[&x_host], &[y])
        .expect("forward");
    model.backward(&device, &[(y, &dy_host)]).expect("backward");

    let want: Vec<f32> = (0..COLS)
        .map(|c| (0..ROWS).map(|r| dx[r * COLS + c]).sum())
        .collect();
    let got = model.read_param_grad_f32(l, 1).expect("bias gradient");
    assert_matches(&got, &want, 1e-5, "bias gradient");
}
