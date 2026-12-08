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

//! Helpers the kernel tests share: a test file pulls them in with `mod testing;` and
//! uses `crate::testing::...`.
//!
//! A directory, not `tests/testing.rs`, because Cargo builds every file directly under
//! `tests/` as a test binary of its own.

// Each test binary uses only some of these.
#![allow(dead_code)]

use teeny_core::graph::Graph;
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::Target;
use teeny_runtime::model::RuntimeModel;

/// The device of the compiled-in backend, and the target to compile for it: the GPU's
/// own capability on CUDA, a SpacemiT K3 on RISC-V, this CPU on x86.
#[cfg(feature = "cuda")]
pub fn device_and_target<'a>() -> (teeny_runtime::Device<'a>, Target) {
    let env = teeny_test::cuda::setup_cuda_env().expect("cuda env");
    let target = Target::new(env.capability);
    (env.device, target)
}

/// The device of the compiled-in backend, and the target to compile for it: the GPU's
/// own capability on CUDA, a SpacemiT K3 on RISC-V (or `TEENYC_CAPABILITY`'s chip, as
/// `spacemit-k3-a100`, which QEMU then runs with its 1024-bit vectors), this CPU on x86.
#[cfg(all(riscv_backend, not(feature = "cuda")))]
pub fn device_and_target<'a>() -> (teeny_runtime::Device<'a>, Target) {
    use teeny_riscv::compiler::target::Capability;
    let capability = match std::env::var("TEENYC_CAPABILITY") {
        Ok(name) => name
            .parse::<Capability>()
            .unwrap_or_else(|e| panic!("TEENYC_CAPABILITY={name:?}: {e}")),
        Err(_) => Capability::SpacemitK3,
    };
    (
        teeny_runtime::Device::new(Default::default()),
        Target::new(capability),
    )
}

/// The device of the compiled-in backend, and the target to compile for it: the GPU's
/// own capability on CUDA, a SpacemiT K3 on RISC-V, this CPU on x86.
#[cfg(all(x86_backend, not(any(feature = "cuda", riscv_backend))))]
pub fn device_and_target<'a>() -> (teeny_runtime::Device<'a>, Target) {
    use teeny_x86::compiler::target::Capability;
    (
        teeny_runtime::Device::new(Default::default()),
        Target::new(Capability::Native),
    )
}

/// Compiles `graph` with the Triton lowering for `rows` rows, panicking with the error
/// if it fails.
pub fn compile<'a>(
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
