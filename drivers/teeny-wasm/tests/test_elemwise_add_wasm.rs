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

//! Compiles the elementwise-add kernel to wasm32, runs it under Node, and checks the output
//! against the same kernel compiled for x86-64 and run natively. Needs `node` (or `$TEENY_NODE`)
//! and a `teenyc` with the wasm backend (`$TEENYC_PATH`).

use dotenv::dotenv;
use teeny_core::device::Device;
use teeny_core::device::buffer::Buffer;
use teeny_core::device::program::Kernel;
use teeny_kernels::nn::tensor::elemwise_add::ElemwiseAddForward;
use teeny_wasm::compiler::compile_kernel;
use teeny_wasm::compiler::target::{Capability, Target};
use teeny_wasm::runtime::{Arg, launch, to_f32s};
use teeny_x86::device::context::X86DeviceInfo;
use teeny_x86::device::program::X86Program;
use teeny_x86::device::{X86Device, X86LaunchConfig};

const BLOCK_SIZE: i32 = 128;
// Not a multiple of BLOCK_SIZE, so the last program's mask matters.
const N: usize = 1000;

#[test]
fn elemwise_add_wasm_matches_x86() -> anyhow::Result<()> {
    dotenv().ok();
    let kernel = ElemwiseAddForward::<f32>::new(BLOCK_SIZE);
    let a: Vec<f32> = (0..N).map(|i| i as f32 * 0.5 - 100.0).collect();
    let b: Vec<f32> = (0..N).map(|i| (i * 7 % 13) as f32 / 3.0).collect();
    let grid = [N.div_ceil(BLOCK_SIZE as usize) as u32, 1, 1];

    // ── wasm32 under Node ──────────────────────────────────────────────────
    let wasm_path = compile_kernel(&kernel, &Target::new(Capability::Simd128), true, false)?;
    let bytes = std::fs::read(&wasm_path)?;
    assert_eq!(&bytes[..4], b"\0asm", "{wasm_path} should be a wasm module");
    let asm = std::fs::read_to_string(wasm_path.replace(".wasm", ".s")).unwrap_or_default();
    eprintln!("wasm kernel: {} bytes, {} f32x4.add", bytes.len(), asm.matches("f32x4.add").count());

    let run = launch(
        wasm_path.as_ref(),
        &kernel.entry_point_name(),
        grid,
        &[Arg::f32s(&a), Arg::f32s(&b), Arg::f32_out(N), Arg::I32(N as i32)],
        1,
    )?;
    let wasm_out = to_f32s(&run.outputs[0]);

    // ── x86-64 natively ────────────────────────────────────────────────────
    let x86_path = teeny_x86::compiler::compile_kernel(
        &kernel,
        &teeny_x86::compiler::target::Target::new(teeny_x86::compiler::target::Capability::X86_64V3),
        true,
        false,
    )?;
    let device = X86Device::new(X86DeviceInfo::default());
    let mut a_buf = device.buffer::<f32>(N)?;
    let mut b_buf = device.buffer::<f32>(N)?;
    let out_buf = device.buffer::<f32>(N)?;
    a_buf.to_device(&a)?;
    b_buf.to_device(&b)?;
    let program = X86Program::<ElemwiseAddForward<f32>>::try_new(&x86_path)?;
    device.launch(
        &program,
        &X86LaunchConfig::new(grid),
        (a_buf.as_device_ptr(), b_buf.as_device_ptr(), out_buf.as_device_ptr(), N as i32),
    )?;
    let mut x86_out = vec![0f32; N];
    out_buf.to_host(&mut x86_out)?;

    for i in 0..N {
        assert_eq!(wasm_out[i].to_bits(), x86_out[i].to_bits(), "out[{i}]: wasm vs x86");
        assert_eq!(wasm_out[i], a[i] + b[i], "out[{i}]");
    }
    Ok(())
}
