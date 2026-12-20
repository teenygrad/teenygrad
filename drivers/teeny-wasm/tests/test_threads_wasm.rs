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

//! Runs the fused SDF MLP kernel, compiled with the threaded capability (shared memory), on a
//! `TeenyWasmPool` of Node worker threads and checks it against the same kernel on one thread.

use dotenv::dotenv;
use teeny_core::device::program::Kernel;
use teeny_kernels::nn::mlp::fused_mlp::FusedMlp4TanhForward;
use teeny_wasm::compiler::compile_kernel;
use teeny_wasm::compiler::target::{Capability, Target};
use teeny_wasm::runtime::{Arg, launch, launch_threaded};

const BM: i32 = 2;
const IN: usize = 16;
const HID: usize = 64;
const OUT: usize = 16;
const POINTS: usize = 65536;
const WORKERS: usize = 4;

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
fn test_fused_mlp_on_worker_pool_matches_one_thread() -> anyhow::Result<()> {
    dotenv().ok();
    if let Some(why) = teeny_wasm::unavailable() {
        eprintln!("skipped: {why}");
        return Ok(());
    }
    let kernel = FusedMlp4TanhForward::new(BM, IN as i32, HID as i32, OUT as i32);
    let path = compile_kernel(&kernel, &Target::new(Capability::Threads), true, false)?;
    let bytes = std::fs::read(&path)?;
    eprintln!("threaded kernel: {} bytes", bytes.len());

    let mut args = vec![Arg::f32s(&values(POINTS * IN, 1, 1.0))];
    for (l, (k, n)) in [(IN, HID), (HID, HID), (HID, HID), (HID, OUT)]
        .into_iter()
        .enumerate()
    {
        args.push(Arg::f32s(&values(
            k * n,
            10 + l as u64,
            1.0 / (k as f32).sqrt(),
        )));
        args.push(Arg::f32s(&values(n, 20 + l as u64, 0.1)));
    }
    args.push(Arg::f32_out(POINTS * OUT));
    args.push(Arg::I32(POINTS as i32));
    let grid = [(POINTS as u32).div_ceil(BM as u32), 1, 1];
    let entry = kernel.entry_point_name();

    let one = launch(path.as_ref(), &entry, grid, &args, 5)?;
    let pool = launch_threaded(path.as_ref(), &entry, grid, &args, 5, WORKERS)?;
    eprintln!(
        "{POINTS} points: 1 thread {:.2} ms, {WORKERS} workers {:.2} ms ({:.1}x)",
        one.millis,
        pool.millis,
        one.millis / pool.millis
    );
    assert!(
        one.outputs[0] == pool.outputs[0],
        "pool output differs from one thread"
    );
    assert!(
        one.outputs[0].iter().any(|&b| b != 0),
        "kernel wrote nothing"
    );
    Ok(())
}
