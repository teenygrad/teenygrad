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

//! A small neural-SDF-shaped MLP (3 -> 48 -> 48 -> 48 -> 1, tanh between layers) run layer by
//! layer with teenygrad's `linear_forward` (a `tt.dot` matmul) and `tanh_forward` kernels
//! compiled to wasm32 and run under Node, checked against a plain-Rust f64 forward pass.

use dotenv::dotenv;
use teeny_core::device::program::Kernel;
use teeny_kernels::nn::activation::tanh::TanhForward;
use teeny_kernels::nn::mlp::linear::LinearForward;
use teeny_wasm::compiler::compile_kernel;
use teeny_wasm::compiler::target::{Capability, Target};
use teeny_wasm::runtime::{Arg, launch, to_f32s};

const BLOCK: i32 = 16;
const TANH_BLOCK: i32 = 256;
const POINTS: usize = 256;
const LAYERS: [usize; 5] = [3, 48, 48, 48, 1];

/// Deterministic pseudo-random values in [-scale, scale).
fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

#[test]
fn test_sdf_mlp_forward_on_wasm_matches_reference() -> anyhow::Result<()> {
    dotenv().ok();
    if let Some(why) = teeny_wasm::unavailable() {
        eprintln!("skipped: {why}");
        return Ok(());
    }
    let target = Target::new(Capability::Simd128);
    let linear = LinearForward::<f32>::new(true, BLOCK, BLOCK, BLOCK, 1);
    let tanh = TanhForward::<f32>::new(TANH_BLOCK);
    let linear_wasm = compile_kernel(&linear, &target, true, false)?;
    let tanh_wasm = compile_kernel(&tanh, &target, true, false)?;
    for path in [&linear_wasm, &tanh_wasm] {
        eprintln!("{path}: {} bytes", std::fs::metadata(path)?.len());
    }

    let x = values(POINTS * LAYERS[0], 1, 1.0);
    let params: Vec<(Vec<f32>, Vec<f32>)> = LAYERS
        .windows(2)
        .enumerate()
        .map(|(l, io)| {
            let scale = 1.0 / (io[0] as f32).sqrt();
            (
                values(io[1] * io[0], 10 + l as u64, scale),
                values(io[1], 20 + l as u64, 0.1),
            )
        })
        .collect();

    // Reference forward pass in f64.
    let mut want: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    for (l, (w, b)) in params.iter().enumerate() {
        let (k, n) = (LAYERS[l], LAYERS[l + 1]);
        let mut y = vec![0f64; POINTS * n];
        for m in 0..POINTS {
            for j in 0..n {
                let mut acc = f64::from(b[j]);
                for kk in 0..k {
                    acc += want[m * k + kk] * f64::from(w[j * k + kk]);
                }
                y[m * n + j] = if l + 2 < LAYERS.len() {
                    acc.tanh()
                } else {
                    acc
                };
            }
        }
        want = y;
    }

    // wasm forward pass, one kernel launch per step.
    let mut h = x;
    let mut millis = 0.0;
    for (l, (w, b)) in params.iter().enumerate() {
        let (k, n) = (LAYERS[l], LAYERS[l + 1]);
        let (m, n_i, k_i) = (POINTS as i32, n as i32, k as i32);
        let grid = [
            ((m as u32).div_ceil(BLOCK as u32) * (n_i as u32).div_ceil(BLOCK as u32)),
            1,
            1,
        ];
        let run = launch(
            linear_wasm.as_ref(),
            &linear.entry_point_name(),
            grid,
            &[
                Arg::f32s(&h),
                Arg::f32s(w),
                Arg::f32s(b),
                Arg::f32_out(POINTS * n),
                Arg::I32(m),
                Arg::I32(n_i),
                Arg::I32(k_i),
                Arg::I32(k_i), // stride_xm
                Arg::I32(1),   // stride_xk
                Arg::I32(k_i), // stride_wn
                Arg::I32(1),   // stride_wk
                Arg::I32(n_i), // stride_ym
                Arg::I32(1),   // stride_yn
            ],
            20,
        )?;
        millis += run.millis;
        h = to_f32s(&run.outputs[0]);
        if l + 2 < LAYERS.len() {
            let len = (POINTS * n) as i32;
            let run = launch(
                tanh_wasm.as_ref(),
                &tanh.entry_point_name(),
                [(len as u32).div_ceil(TANH_BLOCK as u32), 1, 1],
                &[Arg::f32s(&h), Arg::f32_out(POINTS * n), Arg::I32(len)],
                20,
            )?;
            millis += run.millis;
            h = to_f32s(&run.outputs[0]);
        }
    }
    eprintln!("wasm MLP forward, {POINTS} points: {millis:.3} ms of kernel time");

    let max_err = h
        .iter()
        .zip(&want)
        .map(|(&g, &w)| (f64::from(g) - w).abs())
        .fold(0.0, f64::max);
    eprintln!("max |wasm - reference| = {max_err:e}");
    assert!(max_err < 1e-4, "max error {max_err}");
    Ok(())
}

/// Zero-pads a `[n, k]` (output-major) weight matrix into a `[kp, np]` input-major tile.
fn pad_kn(w: &[f32], n: usize, k: usize, np: usize, kp: usize) -> Vec<f32> {
    let mut out = vec![0f32; kp * np];
    for j in 0..n {
        for kk in 0..k {
            out[kk * np + j] = w[j * k + kk];
        }
    }
    out
}

fn pad(v: &[f32], len: usize) -> Vec<f32> {
    let mut out = v.to_vec();
    out.resize(len, 0.0);
    out
}

#[test]
fn test_fused_sdf_mlp_on_wasm_matches_reference() -> anyhow::Result<()> {
    dotenv().ok();
    if let Some(why) = teeny_wasm::unavailable() {
        eprintln!("skipped: {why}");
        return Ok(());
    }
    use teeny_kernels::nn::mlp::fused_mlp::FusedMlp4TanhForward;
    const BM: i32 = 2;
    const IN: usize = 16;
    const HID: usize = 64;
    const OUT: usize = 16;
    dotenv().ok();
    let kernel = FusedMlp4TanhForward::new(BM, IN as i32, HID as i32, OUT as i32);
    let path = compile_kernel(&kernel, &Target::new(Capability::Simd128), true, false)?;
    eprintln!("{path}: {} bytes", std::fs::metadata(&path)?.len());

    let x = values(POINTS * LAYERS[0], 1, 1.0);
    let params: Vec<(Vec<f32>, Vec<f32>)> = LAYERS
        .windows(2)
        .enumerate()
        .map(|(l, io)| {
            let scale = 1.0 / (io[0] as f32).sqrt();
            (
                values(io[1] * io[0], 10 + l as u64, scale),
                values(io[1], 20 + l as u64, 0.1),
            )
        })
        .collect();
    let want = reference(&x, &params);

    let mut xp = vec![0f32; POINTS * IN];
    for m in 0..POINTS {
        xp[m * IN..m * IN + 3].copy_from_slice(&x[m * 3..m * 3 + 3]);
    }
    let dims = [(IN, HID), (HID, HID), (HID, HID), (HID, OUT)];
    let mut args = vec![Arg::f32s(&xp)];
    for (l, (w, b)) in params.iter().enumerate() {
        let (kp, np) = dims[l];
        args.push(Arg::f32s(&pad_kn(w, LAYERS[l + 1], LAYERS[l], np, kp)));
        args.push(Arg::f32s(&pad(b, np)));
    }
    args.push(Arg::f32_out(POINTS * OUT));
    args.push(Arg::I32(POINTS as i32));
    let grid = [(POINTS as u32).div_ceil(BM as u32), 1, 1];
    let run = launch(path.as_ref(), &kernel.entry_point_name(), grid, &args, 50)?;
    eprintln!(
        "fused wasm MLP, {POINTS} points: {:.3} ms per launch",
        run.millis
    );
    let y = to_f32s(&run.outputs[0]);
    let max_err = (0..POINTS)
        .map(|m| (f64::from(y[m * OUT]) - want[m]).abs())
        .fold(0.0, f64::max);
    eprintln!("max |fused wasm - reference| = {max_err:e}");
    assert!(max_err < 1e-4, "max error {max_err}");
    Ok(())
}

/// f64 forward pass of the MLP.
fn reference(x: &[f32], params: &[(Vec<f32>, Vec<f32>)]) -> Vec<f64> {
    let mut want: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    for (l, (w, b)) in params.iter().enumerate() {
        let (k, n) = (LAYERS[l], LAYERS[l + 1]);
        let mut y = vec![0f64; POINTS * n];
        for m in 0..POINTS {
            for j in 0..n {
                let mut acc = f64::from(b[j]);
                for kk in 0..k {
                    acc += want[m * k + kk] * f64::from(w[j * k + kk]);
                }
                y[m * n + j] = if l + 2 < LAYERS.len() {
                    acc.tanh()
                } else {
                    acc
                };
            }
        }
        want = y;
    }
    want
}
