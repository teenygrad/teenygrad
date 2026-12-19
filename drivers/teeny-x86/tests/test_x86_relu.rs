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

//! Compiles `ReluForward` through `teenyc`'s x86_64 path and runs it natively through
//! `X86Device::launch`, at every cpu level this host can run.

#![cfg(target_arch = "x86_64")]

use dotenv::dotenv;
use teeny_core::device::Device;
use teeny_core::device::buffer::Buffer;
use teeny_kernels::nn::activation::relu::ReluForward;
use teeny_x86::compiler::compile_kernel;
use teeny_x86::compiler::target::{Capability, Target};
use teeny_x86::device::context::X86DeviceInfo;
use teeny_x86::device::program::X86Program;
use teeny_x86::device::{X86Device, X86LaunchConfig};

const BLOCK_SIZE: i32 = 1024;

/// Two full blocks and part of a third, so the run exercises both the program id's block offset
/// and the mask on the last block.
const N_ELEMENTS: usize = 2 * BLOCK_SIZE as usize + 500;

/// Pre-fills the output past `N_ELEMENTS`; the kernel must leave it untouched.
const SENTINEL: f32 = 12345.0;

fn run_relu(capability: Capability) -> anyhow::Result<()> {
    let kernel = ReluForward::<f32>::new(BLOCK_SIZE);
    let so_path = compile_kernel(&kernel, &Target::new(capability.clone()), false, false)?;

    let device = X86Device::new(X86DeviceInfo::default());
    let x: Vec<f32> = (0..N_ELEMENTS + 100)
        .map(|i| {
            if i < N_ELEMENTS {
                (i % 17) as f32 - 8.25
            } else {
                -1.0
            }
        })
        .collect();
    let mut x_buf = device.buffer::<f32>(x.len())?;
    let mut y_buf = device.buffer::<f32>(x.len())?;
    x_buf.to_device(&x)?;
    y_buf.to_device(&vec![SENTINEL; x.len()])?;

    let program = X86Program::<ReluForward<f32>>::try_new(&so_path)?;
    let blocks = N_ELEMENTS.div_ceil(BLOCK_SIZE as usize) as u32;
    device.launch(
        &program,
        &X86LaunchConfig::new([blocks, 1, 1]),
        (
            x_buf.as_device_ptr(),
            y_buf.as_device_ptr(),
            N_ELEMENTS as i32,
        ),
    )?;

    let mut y = vec![0.0f32; x.len()];
    y_buf.to_host(&mut y)?;
    for (i, (&xi, &yi)) in x.iter().zip(&y).take(N_ELEMENTS).enumerate() {
        assert_eq!(yi, xi.max(0.0), "{capability}: y[{i}] for x[{i}] = {xi}");
    }
    assert!(
        y[N_ELEMENTS..].iter().all(|&v| v == SENTINEL),
        "{capability}: the kernel wrote past n_elements"
    );
    Ok(())
}

#[test]
fn test_relu_runs_at_the_baseline() -> anyhow::Result<()> {
    dotenv().ok();
    run_relu(Capability::X86_64V2)
}

#[test]
fn test_relu_runs_with_avx2() -> anyhow::Result<()> {
    dotenv().ok();
    if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
        eprintln!("skipped: this CPU has no AVX2");
        return Ok(());
    }
    run_relu(Capability::X86_64V3)
}

#[test]
fn test_relu_runs_with_avx512() -> anyhow::Result<()> {
    dotenv().ok();
    let avx512 = ["avx512f", "avx512bw", "avx512dq", "avx512vl"]
        .iter()
        .all(|f| teeny_x86::host::vector_features().contains(f));
    if !avx512 {
        eprintln!("skipped: this CPU has no AVX-512");
        return Ok(());
    }
    run_relu(Capability::X86_64V4)
}

#[test]
fn test_relu_runs_on_the_native_cpu() -> anyhow::Result<()> {
    dotenv().ok();
    run_relu(Capability::Native)
}
