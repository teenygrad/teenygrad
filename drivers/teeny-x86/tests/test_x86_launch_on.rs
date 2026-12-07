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

//! `X86Device::launch_on`: unit 0 is today's launch, and each core group, here two fake groups
//! compiled for different cpu levels, runs only kernels compiled for its own.
//!
//! The groups come from `TEENY_X86_GROUPS`, read once per process, so every test here sets it
//! the same way first.

#![cfg(target_arch = "x86_64")]

use std::sync::Once;

use teeny_core::device::Device;
use teeny_core::device::backend::Backend;
use teeny_core::device::buffer::Buffer;
use teeny_core::device::topology::{MemoryDomain, UnitId};
use teeny_kernels::nn::activation::relu::ReluForward;
use teeny_x86::backend::X86Explicit;
use teeny_x86::compiler::compile_kernel;
use teeny_x86::compiler::target::{Capability, Target};
use teeny_x86::device::context::X86DeviceInfo;
use teeny_x86::device::program::X86Program;
use teeny_x86::device::{X86Device, X86LaunchConfig};

const BLOCK_SIZE: i32 = 1024;
const N_ELEMENTS: usize = 2 * BLOCK_SIZE as usize + 500;

/// Unit 1, a group compiled for `x86-64-v2`, and unit 2, one for `x86-64-v3`.
const V2: UnitId = UnitId(1);
const V3: UnitId = UnitId(2);

fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        dotenv::dotenv().ok();
        // Safety: every test calls this first, and `Once` runs it before any of them reads
        // the environment.
        unsafe { std::env::set_var("TEENY_X86_GROUPS", "v2:2:x86-64-v2,v3:3:x86-64-v3") };
    });
}

fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

/// `x`, and the device buffers for ReLU's input (holding `x`) and output.
struct Relu {
    device: X86Device<'static>,
    x: Vec<f32>,
    x_buf: <X86Device<'static> as Device<'static>>::Buffer<f32>,
    y_buf: <X86Device<'static> as Device<'static>>::Buffer<f32>,
}

impl Relu {
    fn new() -> anyhow::Result<Self> {
        let device = X86Device::new(X86DeviceInfo::default());
        let x: Vec<f32> = (0..N_ELEMENTS).map(|i| (i % 17) as f32 - 8.25).collect();
        let mut x_buf = device.buffer::<f32>(N_ELEMENTS)?;
        let y_buf = device.buffer::<f32>(N_ELEMENTS)?;
        x_buf.to_device(&x)?;
        Ok(Self {
            device,
            x,
            x_buf,
            y_buf,
        })
    }

    fn args(&self) -> (*mut f32, *mut f32, i32) {
        (
            self.x_buf.as_device_ptr(),
            self.y_buf.as_device_ptr(),
            N_ELEMENTS as i32,
        )
    }

    fn config() -> X86LaunchConfig {
        X86LaunchConfig::new([N_ELEMENTS.div_ceil(BLOCK_SIZE as usize) as u32, 1, 1])
    }

    /// Runs `program` on `unit`, and returns what it wrote.
    fn on(
        &mut self,
        unit: UnitId,
        program: &X86Program<'static, ReluForward<f32>>,
    ) -> anyhow::Result<Vec<f32>> {
        self.y_buf.to_device(&vec![f32::NAN; N_ELEMENTS])?;
        let event = self
            .device
            .launch_on(unit, program, &Self::config(), self.args(), &[])?;
        self.device.synchronize(&event)?;
        let mut y = vec![0.0f32; N_ELEMENTS];
        self.y_buf.to_host(&mut y)?;
        Ok(y)
    }

    fn expected(&self) -> Vec<f32> {
        self.x.iter().map(|x| x.max(0.0)).collect()
    }
}

/// ReLU compiled for `capability`, recording it as `load_program_for` does.
fn relu_for(capability: Capability) -> anyhow::Result<X86Program<'static, ReluForward<f32>>> {
    let target = Target::new(capability);
    let path = compile_kernel(&ReluForward::<f32>::new(BLOCK_SIZE), &target, false, false)?;
    X86Explicit::load_program_for(&path, &target)
}

#[test]
fn test_units_are_the_whole_device_then_each_group() -> anyhow::Result<()> {
    init();
    let units = X86Device::new(X86DeviceInfo::default()).units()?;
    let summary: Vec<_> = units
        .iter()
        .map(|u| (u.id, u.name.as_str(), u.capability.as_deref(), u.threads))
        .collect();
    assert_eq!(
        summary[1..],
        [
            (V2, "v2", Some("x86-64-v2"), 2),
            (V3, "v3", Some("x86-64-v3"), 3),
        ]
    );
    assert_eq!(summary[0].0, UnitId::WHOLE_DEVICE);
    assert!(units.iter().all(|u| u.domain == MemoryDomain::Host));
    Ok(())
}

#[test]
fn test_launch_on_default_unit_matches_launch() -> anyhow::Result<()> {
    init();
    let mut relu = Relu::new()?;
    let program = relu_for(Capability::X86_64V2)?;
    let on_unit = relu.on(UnitId::WHOLE_DEVICE, &program)?;
    relu.device.launch(&program, &Relu::config(), relu.args())?;
    let mut launched = vec![0.0f32; N_ELEMENTS];
    relu.y_buf.to_host(&mut launched)?;
    assert_eq!(on_unit, launched);
    assert_eq!(on_unit, relu.expected());
    Ok(())
}

#[test]
fn test_each_group_runs_its_own_capability() -> anyhow::Result<()> {
    init();
    let mut relu = Relu::new()?;
    assert_eq!(
        relu.on(V2, &relu_for(Capability::X86_64V2)?)?,
        relu.expected()
    );
    if !has_avx2() {
        eprintln!("skipped the v3 group: this CPU has no AVX2");
        return Ok(());
    }
    assert_eq!(
        relu.on(V3, &relu_for(Capability::X86_64V3)?)?,
        relu.expected()
    );
    Ok(())
}

#[test]
fn test_variant_for_another_capability_is_refused() -> anyhow::Result<()> {
    init();
    let mut relu = Relu::new()?;
    // This CPU could run the v3 kernel on any core, but the v2 group runs only v2 kernels.
    let v3 = relu_for(Capability::X86_64V3)?;
    let err = relu.on(V2, &v3).unwrap_err().to_string();
    assert!(err.contains("compiled for x86-64-v3"), "{err}");
    assert!(
        err.contains("core group `v2`") && err.contains("x86-64-v2"),
        "{err}"
    );

    // A program that doesn't record its capability can't be checked, so it is refused too.
    let target = Target::new(Capability::X86_64V3);
    let path = compile_kernel(&ReluForward::<f32>::new(BLOCK_SIZE), &target, false, false)?;
    let unrecorded = X86Program::<ReluForward<f32>>::try_new(&path)?;
    let err = relu.on(V3, &unrecorded).unwrap_err().to_string();
    assert!(err.contains("load_program_for"), "{err}");
    Ok(())
}

#[test]
fn test_launch_on_a_unit_that_does_not_exist_lists_the_units() -> anyhow::Result<()> {
    init();
    let mut relu = Relu::new()?;
    let err = relu
        .on(UnitId(9), &relu_for(Capability::X86_64V2)?)
        .unwrap_err()
        .to_string();
    assert!(err.contains("no unit 9"), "{err}");
    assert!(err.contains("1 (v2)") && err.contains("2 (v3)"), "{err}");
    Ok(())
}
