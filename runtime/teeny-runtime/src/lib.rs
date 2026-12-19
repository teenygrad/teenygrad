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

//! Feature-selected [`teeny_core::device`]/[`teeny_core::compiler`] backend for
//! [teenygrad](https://teenygrad.org): [`Context`]/[`Device`]/[`LaunchConfig`]/[`Target`]/
//! [`Program`], plus [`compile_kernel`]/[`load_program`]/[`launch_config`]/[`open`], resolve to
//! `teeny-cuda`'s, `teeny-riscv`'s or `teeny-x86`'s concrete types depending on which of this
//! crate's `cuda`/`riscv`/`x86` features is enabled, so calling code can be written once against
//! `teeny_runtime::*` instead of hardcoding one backend.
//!
//! `host` picks the CPU backend for the architecture being built for -- `x86` on x86_64, `riscv`
//! (run natively) on riscv64 -- and [`open`] then checks that the CPU is one it supports (AVX2
//! and FMA on x86_64, the V extension on RISC-V), failing with what it lacks. Any other
//! architecture fails to build with `host`. The explicit backends take priority over it.
//!
//! Enable at least one of `cuda`/`riscv`/`x86`/`host` -- enabling none fails with the `compile_error!`
//! below. Enabling several is **not** an error: `cuda` takes priority, then `riscv` (this
//! matches `teeny-kernels`, whose `cuda` feature is on by default, so its CPU integration tests
//! don't have to also disable `cuda` to build).
//!
//! Not to be confused with `teeny_riscv::runtime` (a `dlopen` wrapper module inside the RISC-V
//! driver crate) -- this is a different, top-level crate.
//!
//! [`model::RuntimeModel`] runs a whole lowered graph on that backend, and [`ExecKernel`] adapts
//! one lowered op to [`teeny_core::device::program::Kernel`] for [`compile_kernel`].
//! [`model::GraphModel`] is how to run a model whatever the backend, including capturing a
//! forward pass once and replaying it: a CUDA graph on CUDA, through the [`capture`] hook, and
//! an ordinary run with its buffers fixed on RISC-V and x86.
//!
//! With the `training` feature (on by default), a model compiled in
//! `LoweringMode::Training` also trains, on every backend: `forward_train`, `backward`,
//! `zero_grad` and `adamw_step` on [`model::RuntimeModel`]. `capture_training_step` records
//! all four as one step, and `run_training_step` replays it: one CUDA graph launch per step on
//! CUDA, with the inputs, seed gradients and AdamW's per-step values written to device buffers
//! before each replay.
//!
//! `teeny-riscv`'s `Device::launch` runs kernels natively when built for a `riscv64` host;
//! elsewhere it runs them under `qemu-riscv64` with this crate's `qemu` feature, and panics
//! without it. `teeny-x86`'s runs them natively on an `x86_64` host.

#[cfg(not(any(feature = "cuda", feature = "riscv", feature = "x86", feature = "host")))]
compile_error!(
    "teeny-runtime needs at least one of the `cuda`, `riscv`, `x86` or `host` features enabled"
);

// `host` depends on both CPU drivers, and uses at most one: the backend for the architecture
// being built for, unless an explicit backend feature wins.
#[cfg(feature = "host")]
use {teeny_riscv as _, teeny_x86 as _};

#[cfg(all(
    feature = "host",
    not(any(feature = "cuda", feature = "riscv", feature = "x86")),
    not(any(target_arch = "x86_64", target_arch = "riscv64"))
))]
compile_error!(
    "the `host` backend runs kernels on x86_64 and riscv64 CPUs, and this build is for neither; \
     pick a backend explicitly (`cuda`, or `riscv`/`x86` to compile for another machine)"
);

/// Every enabled backend's type. Several backends can be enabled at once: [`Backend`] is the
/// first of `cuda`, `riscv`, `x86` and `host` that is, and the helpers in this crate's root
/// work on it. A model on any of these is a `model::BackendModel::<B>`.
pub mod backends {
    #[cfg(feature = "cuda")]
    pub use teeny_cuda::backend::CudaBackend as Cuda;
    #[cfg(feature = "riscv")]
    pub use teeny_riscv::backend::RiscvExplicit as Riscv;
    #[cfg(feature = "x86")]
    pub use teeny_x86::backend::X86Explicit as X86;
}

use teeny_core::device::backend::Backend as _;
use teeny_core::device::buffer::Buffer as _;
use teeny_core::device::program::{Kernel, Program as _};

/// The compiled-in backend: the driver's [`teeny_core::device::backend::Backend`], chosen by
/// this crate's features. Everything below is written against its traits, so no backend's
/// code lives in this crate.
#[cfg(feature = "cuda")]
pub type Backend = teeny_cuda::backend::CudaBackend;
/// The compiled-in backend: the driver's [`teeny_core::device::backend::Backend`], chosen by
/// this crate's features. Everything below is written against its traits, so no backend's
/// code lives in this crate.
#[cfg(all(not(feature = "cuda"), feature = "riscv"))]
pub type Backend = teeny_riscv::backend::RiscvExplicit;
/// The compiled-in backend: the driver's [`teeny_core::device::backend::Backend`], chosen by
/// this crate's features. Everything below is written against its traits, so no backend's
/// code lives in this crate.
#[cfg(all(
    not(any(feature = "cuda", feature = "riscv", feature = "x86")),
    feature = "host",
    target_arch = "riscv64"
))]
pub type Backend = teeny_riscv::backend::RiscvHost;
/// The compiled-in backend: the driver's [`teeny_core::device::backend::Backend`], chosen by
/// this crate's features. Everything below is written against its traits, so no backend's
/// code lives in this crate.
#[cfg(all(not(any(feature = "cuda", feature = "riscv")), feature = "x86"))]
pub type Backend = teeny_x86::backend::X86Explicit;
/// The compiled-in backend: the driver's [`teeny_core::device::backend::Backend`], chosen by
/// this crate's features. Everything below is written against its traits, so no backend's
/// code lives in this crate.
#[cfg(all(
    not(any(feature = "cuda", feature = "riscv", feature = "x86")),
    feature = "host",
    target_arch = "x86_64"
))]
pub type Backend = teeny_x86::backend::X86Host;

/// The compiled-in backend's [`teeny_core::device::context::Context`] type.
pub type Context<'a> = <Backend as teeny_core::device::backend::Backend>::Context<'a>;
/// The compiled-in backend's [`teeny_core::device::Device`] type.
pub type Device<'a> = <Backend as teeny_core::device::backend::Backend>::Device<'a>;
/// The compiled-in backend's [`teeny_core::device::buffer::Buffer`] type.
pub type Buffer<'a, N> = <Device<'a> as teeny_core::device::Device<'a>>::Buffer<N>;
/// The compiled-in backend's [`teeny_core::device::LaunchConfig`] type.
pub type LaunchConfig = <Device<'static> as teeny_core::device::Device<'static>>::LaunchConfig;
/// The compiled-in backend's [`teeny_core::compiler::Target`] type.
pub type Target = <Backend as teeny_core::device::backend::Backend>::Target;
/// The compiled-in backend's [`teeny_core::device::program::Program`] type.
pub type Program<'a, K> = <Device<'a> as teeny_core::device::Device<'a>>::Program<K>;

/// This backend's name, for disambiguating snapshot/fixture names that vary by compiled
/// target (e.g. `format!("relu_mlir_{BACKEND_NAME}")`).
pub const BACKEND_NAME: &str = <Backend as teeny_core::device::backend::Backend>::NAME;

/// Whether a kernel can read host memory through a plain pointer, so an input can be passed
/// in place rather than copied to the device.
pub const HOST_MEMORY: bool = <Backend as teeny_core::device::backend::Backend>::HOST_MEMORY;

/// Compiles `kernel` for `target`, returning the path of the artifact [`load_program`] loads.
pub fn compile_kernel(
    kernel: &impl Kernel,
    target: &Target,
    force: bool,
    debug: bool,
) -> anyhow::Result<String> {
    Backend::compile_kernel(kernel, target, force, debug)
}

/// What to compile for to run on `device`: detected from the device or the CPU, unless the
/// `TEENYC_CAPABILITY` environment variable names a target.
pub fn default_target(device: &Device<'_>) -> anyhow::Result<Target> {
    Backend::default_target(device)
}

/// What to compile for to run on each of `device`'s units, unit 0 first: on a CPU with core
/// groups, one target per group's capability.
pub fn unit_targets(
    device: &Device<'_>,
) -> anyhow::Result<Vec<(teeny_core::device::topology::UnitId, Target)>> {
    Backend::unit_targets(device)
}

/// A fixed [`Target`] for compile-only checks (e.g. snapshot tests) that don't need -- and
/// shouldn't require -- a real device to be present, and give the same output everywhere.
pub fn reference_target() -> Target {
    Backend::reference_target()
}

/// Loads a [`compile_kernel`]-produced artifact at `path` into a ready-to-run [`Program`].
pub fn load_program<K: Kernel>(path: &str) -> anyhow::Result<Program<'static, K>> {
    Backend::load_program(path)
}

/// As [`load_program`], recording the `target` the artifact was compiled for, which a unit
/// that runs only its own capability's kernels checks.
pub fn load_program_for<K: Kernel>(
    path: &str,
    target: &Target,
) -> anyhow::Result<Program<'static, K>> {
    Backend::load_program_for(path, target)
}

/// A buffer's storage as host memory, on a backend whose buffers are host memory (the CPU
/// backends), so a loader can fill it in place. `None` on CUDA.
pub fn host_slice<'b, N: teeny_core::dtype::Num>(
    buf: &'b mut Buffer<'_, N>,
) -> Option<&'b mut [N]> {
    buf.host_slice()
}

/// A launch that covers `n_elements` elements of a pointwise kernel.
pub fn launch_config<K: Kernel>(n_elements: usize, program: &Program<'_, K>) -> LaunchConfig {
    program.launch_config_for_elements(n_elements)
}

/// A launch over `grid_x` program ids along x, with the rest of the geometry from `program`.
pub fn launch_config_with_grid<K: Kernel>(grid_x: usize, program: &Program<'_, K>) -> LaunchConfig {
    program.launch_config([grid_x as u32, 1, 1])
}

/// A launch over a 3-D `grid`, with the rest of the geometry from `program` -- for ops whose
/// [`teeny_core::model::RuntimeOp::grid`] uses more than one axis.
pub fn launch_config_grid<K: Kernel>(grid: [u32; 3], program: &Program<'_, K>) -> LaunchConfig {
    program.launch_config(grid)
}

/// A launch with an explicit geometry; `block` and `cluster` mean something only on CUDA.
pub fn launch_config_custom(grid: [u32; 3], block: [u32; 3], cluster: [u32; 3]) -> LaunchConfig {
    teeny_core::device::LaunchConfig::from_geometry(grid, block, cluster)
}

pub mod aot;
pub mod capture;
mod exec_kernel;
pub mod memory;
mod memplan;
pub mod model;
pub mod offload;
pub mod place;
pub mod split;
pub mod state;
pub mod tune;
pub mod unit;

#[cfg(feature = "training")]
pub use exec_kernel::ExecBackwardKernel;
pub use exec_kernel::ExecKernel;

/// Opens the compiled-in backend's [`Context`], and opens its first listed device.
pub fn open<'a>() -> anyhow::Result<Device<'a>> {
    use teeny_core::device::context::{Context as _, DeviceInfo as _};

    let ctx = Backend::context()?;
    let devices = ctx.list_devices()?;
    let first = devices
        .first()
        .ok_or_else(|| anyhow::anyhow!("no devices found"))?;
    ctx.device(&first.id())
}
