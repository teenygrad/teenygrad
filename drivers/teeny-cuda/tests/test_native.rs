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

//! Native (hand-written) CUDA kernels: loading one, launching it directly and into a
//! step graph, and the memory helpers a host engine uses around them.

use dotenv::dotenv;
use teeny_core::device::Device;
use teeny_core::device::buffer::Buffer;
use teeny_cuda::device::graph::StepGraph;
use teeny_cuda::device::{mem, synchronize};
use teeny_cuda::errors::Result;
use teeny_cuda::native::{Function, Module, launch_bytes};
use teeny_test::cuda as testing;

fn bytes<T: Copy>(v: T) -> Vec<u8> {
    // SAFETY: T is a plain value (a pointer or an int); its bytes are what the kernel reads.
    unsafe { std::slice::from_raw_parts((&v as *const T).cast::<u8>(), size_of::<T>()) }.to_vec()
}

/// `logits_argmax_native(x, n, out, scratch, scratch)`: the index of the largest
/// logit in out[0], the first on ties.
fn argmax_args(x: mem::DevicePtr, n: i32, out: mem::DevicePtr) -> Vec<Vec<u8>> {
    vec![bytes(x), bytes(n), bytes(out), bytes(0usize), bytes(0usize)]
}

fn argmax_grid(n: usize) -> [u32; 3] {
    [n.div_ceil(128 * 16).clamp(1, 256) as u32, 1, 1]
}

fn host_argmax(x: &[f32]) -> i32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as i32
}

fn load_argmax() -> Result<(Module, Function)> {
    let module = Module::load("logits_argmax")?;
    let f = module.function("logits_argmax_native")?;
    Ok((module, f))
}

#[test]
fn native_argmax_matches_the_host() -> Result<()> {
    dotenv().ok();
    let env = testing::setup_cuda_env()?;
    let device = env.device;
    let (_module, f) = load_argmax()?;

    for n in [1usize, 127, 128, 4096, 151_936] {
        // A pseudo-random row with its maximum duplicated later on: the first one wins.
        let mut x: Vec<f32> = (0..n)
            .map(|i| ((i as u64).wrapping_mul(2_654_435_761) % 10_007) as f32 * 1e-3 - 5.0)
            .collect();
        let peak = n / 3;
        x[peak] = 100.0;
        if n > 1 {
            x[n - 1] = 100.0;
        }
        let mut xs = device.buffer::<f32>(n)?;
        xs.to_device(&x)?;
        let out = device.buffer::<i32>(2)?;
        launch_bytes(
            f,
            argmax_grid(n),
            128,
            argmax_args(
                xs.as_device_ptr() as mem::DevicePtr,
                n as i32,
                out.as_device_ptr() as mem::DevicePtr,
            ),
        )?;
        let mut got = [0i32; 2];
        out.to_host(&mut got)?;
        assert_eq!(got[0], host_argmax(&x), "n = {n}");
        assert_eq!(got[0], peak as i32, "n = {n}");
    }
    Ok(())
}

#[test]
fn a_missing_kernel_is_an_error() {
    assert!(Module::load("no_such_native_kernel").is_err());
}

#[test]
fn step_graph_replays_and_patches_a_step() -> Result<()> {
    dotenv().ok();
    let env = testing::setup_cuda_env()?;
    let device = env.device;
    let (_module, f) = load_argmax()?;
    let n = 4096;
    let rows: Vec<Vec<f32>> = (0..4)
        .map(|r| {
            (0..n)
                .map(|i| if i == 100 * r + 7 { 1.0 } else { 0.0 })
                .collect()
        })
        .collect();
    let mut xs = Vec::new();
    for row in &rows {
        let mut b = device.buffer::<f32>(n)?;
        b.to_device(row)?;
        xs.push(b);
    }
    let staging = device.buffer::<f32>(n)?;
    let out = device.buffer::<i32>(2)?;

    let mut graph = StepGraph::new()?;
    for round in 0..3 {
        for (r, x) in xs.iter().enumerate() {
            // Each step copies its row into a staging buffer, then takes the argmax:
            // the copy's source changes from step to step, so replays must patch it.
            graph.begin()?;
            // SAFETY: both buffers hold n f32s.
            unsafe {
                mem::copy_d_to_d::<f32>(
                    staging.as_device_ptr() as mem::DevicePtr,
                    x.as_device_ptr() as mem::DevicePtr,
                    n,
                )?
            };
            launch_bytes(
                f,
                argmax_grid(n),
                128,
                argmax_args(
                    staging.as_device_ptr() as mem::DevicePtr,
                    n as i32,
                    out.as_device_ptr() as mem::DevicePtr,
                ),
            )?;
            graph.end_and_launch()?;
            graph.synchronize()?;
            let mut got = [0i32; 2];
            out.to_host(&mut got)?;
            assert_eq!(got[0], (100 * r + 7) as i32, "round {round}, row {r}");
        }
    }
    // Each row's step differs from the others in half its nodes, too many to patch
    // while there is room for more graphs: each is captured once, on the first round,
    // and the later rounds replay the kept graphs unchanged.
    assert_eq!(graph.instantiated, rows.len());
    Ok(())
}

#[test]
fn zero_and_2d_copies() -> Result<()> {
    dotenv().ok();
    let env = testing::setup_cuda_env()?;
    let device = env.device;
    // A 3x4 matrix of u32; copy its first two columns of each row into a packed 3x2.
    let src: Vec<u32> = (0..12).collect();
    let mut a = device.buffer::<u32>(12)?;
    a.to_device(&src)?;
    let b = device.buffer::<u32>(6)?;
    // SAFETY: a holds 3 rows of 16 bytes, b 3 rows of 8.
    unsafe {
        mem::copy_2d_d_to_d(
            b.as_device_ptr() as mem::DevicePtr,
            8,
            a.as_device_ptr() as mem::DevicePtr,
            16,
            8,
            3,
        )?
    };
    synchronize()?;
    let mut got = [0u32; 6];
    b.to_host(&mut got)?;
    assert_eq!(got, [0, 1, 4, 5, 8, 9]);

    // SAFETY: a holds 12 words.
    unsafe { mem::zero_words(a.as_device_ptr() as mem::DevicePtr, 12)? };
    synchronize()?;
    let mut zeros = [1u32; 12];
    a.to_host(&mut zeros)?;
    assert_eq!(zeros, [0; 12]);

    let (free, total) = mem::mem_info()?;
    assert!(free <= total && total > 0);
    Ok(())
}
