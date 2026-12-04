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

#[cfg(feature = "cuda")]
mod backend {
    use teeny_core::device::program::Kernel;

    /// The compiled-in backend's [`teeny_core::device::context::Context`] type.
    pub type Context<'a> = teeny_cuda::device::context::Cuda<'a>;
    /// The compiled-in backend's [`teeny_core::device::Device`] type.
    pub type Device<'a> = teeny_cuda::device::CudaDevice<'a>;
    /// The compiled-in backend's [`teeny_core::device::buffer::Buffer`] type.
    pub type Buffer<'a, N> = teeny_cuda::device::buffer::CudaBuffer<'a, N>;

    /// A buffer's storage as host memory, which a CUDA buffer is not.
    pub fn host_slice<'b, N: teeny_core::dtype::Num>(
        _buf: &'b mut Buffer<'_, N>,
    ) -> Option<&'b mut [N]> {
        None
    }
    /// The compiled-in backend's [`teeny_core::device::LaunchConfig`] type.
    pub type LaunchConfig = teeny_cuda::device::CudaLaunchConfig;
    /// The compiled-in backend's [`teeny_core::compiler::Target`] type.
    pub type Target = teeny_cuda::compiler::target::Target;
    /// The compiled-in backend's [`teeny_core::device::program::Program`] type.
    pub type Program<'a, K> = teeny_cuda::device::program::CudaProgram<'a, K>;

    /// Compiles `kernel` for `target` (see `teeny_cuda::compiler::compile_kernel`).
    pub use teeny_cuda::compiler::compile_kernel;

    pub(crate) fn context<'a>() -> anyhow::Result<Context<'a>> {
        Context::try_new()
    }

    /// Resolves `device`'s compute capability into a compilation [`Target`] -- overridable via the
    /// `TEENYC_CAPABILITY` env var (e.g. `sm_90`), mirroring
    /// `teeny_test::cuda::setup_cuda_env`'s behavior.
    pub fn default_target(device: &Device<'_>) -> anyhow::Result<Target> {
        let device_capability =
            teeny_cuda::compiler::target::capability_from_device_info(&device.info)?;

        let capability = if let Ok(val) = std::env::var("TEENYC_CAPABILITY") {
            val.strip_prefix("sm_")
                .and_then(|s| s.parse::<i32>().ok())
                .and_then(|n| {
                    teeny_cuda::compiler::target::Capability::from_major_minor(n / 10, n % 10)
                })
                .ok_or_else(|| {
                    anyhow::anyhow!("TEENYC_CAPABILITY={val:?} is not a recognised sm version")
                })?
        } else {
            device_capability
        };

        Ok(Target::new(capability))
    }

    /// A fixed [`Target`] for compile-only checks (e.g. snapshot tests) that don't need -- and
    /// shouldn't require -- a real device to be present. Always `Capability::Sm89`.
    pub fn reference_target() -> Target {
        Target::new(teeny_cuda::compiler::target::Capability::Sm89)
    }

    /// This backend's name, for disambiguating snapshot/fixture names that vary by compiled
    /// target (e.g. `format!("relu_mlir_{BACKEND_NAME}")`).
    pub const BACKEND_NAME: &str = "cuda";

    /// Whether a kernel can read host memory through a plain pointer, so an input
    /// can be passed in place rather than copied to the device. Not on CUDA.
    pub const HOST_MEMORY: bool = false;

    /// Loads a [`compile_kernel`]-produced artifact at `path` (raw PTX text) into a ready-to-run
    /// [`Program`].
    pub fn load_program<K: Kernel>(path: &str) -> anyhow::Result<Program<'static, K>> {
        let ptx = std::fs::read(path)?;
        Program::<K>::try_from_ptx(&ptx)
    }

    /// Builds a launch config from `program`'s metadata and `n_elements`, mirroring
    /// `teeny_test::cuda::launch_config_from_program`.
    pub fn launch_config<K: Kernel>(n_elements: usize, program: &Program<'_, K>) -> LaunchConfig {
        let threads = program.threads_per_block().max(1);
        LaunchConfig {
            grid: [(n_elements as u32).div_ceil(threads), 1, 1],
            block: [threads, 1, 1],
            cluster: [program.num_ctas().max(1), 1, 1],
        }
    }

    /// Builds a launch config with a pre-computed grid and block/cluster from `program`'s
    /// metadata, mirroring `teeny_test::cuda::launch_config_with_grid`. Use when the grid (number
    /// of CTAs) is known independently of element count.
    pub fn launch_config_with_grid<K: Kernel>(
        grid_x: usize,
        program: &Program<'_, K>,
    ) -> LaunchConfig {
        let threads = program.threads_per_block().max(1);
        LaunchConfig {
            grid: [grid_x as u32, 1, 1],
            block: [threads, 1, 1],
            cluster: [program.num_ctas().max(1), 1, 1],
        }
    }

    /// Builds a launch config with a pre-computed 3-D grid and block/cluster from `program`'s
    /// metadata -- for ops whose [`teeny_core::model::RuntimeOp::grid`] uses more than one axis.
    pub fn launch_config_grid<K: Kernel>(grid: [u32; 3], program: &Program<'_, K>) -> LaunchConfig {
        LaunchConfig {
            grid,
            block: [program.threads_per_block().max(1), 1, 1],
            cluster: [program.num_ctas().max(1), 1, 1],
        }
    }

    /// Builds a launch config from an explicit grid/block/cluster, for call sites that compute
    /// their own launch geometry rather than deriving it from `n_elements` or program metadata.
    pub fn launch_config_custom(
        grid: [u32; 3],
        block: [u32; 3],
        cluster: [u32; 3],
    ) -> LaunchConfig {
        LaunchConfig {
            grid,
            block,
            cluster,
        }
    }
}

#[cfg(all(
    not(feature = "cuda"),
    any(
        feature = "riscv",
        all(feature = "host", target_arch = "riscv64", not(feature = "x86"))
    )
))]
mod backend {
    use teeny_core::device::program::Kernel;

    /// The compiled-in backend's [`teeny_core::device::context::Context`] type.
    pub type Context<'a> = teeny_riscv::device::context::Riscv<'a>;
    /// The compiled-in backend's [`teeny_core::device::Device`] type.
    pub type Device<'a> = teeny_riscv::device::RiscvDevice<'a>;
    /// The compiled-in backend's [`teeny_core::device::buffer::Buffer`] type.
    pub type Buffer<'a, N> = teeny_riscv::device::buffer::RiscvBuffer<'a, N>;

    /// A buffer's storage as host memory the caller can write: a RISC-V buffer is
    /// host memory whether the kernels run natively or under qemu.
    pub fn host_slice<'b, N: teeny_core::dtype::Num>(
        buf: &'b mut Buffer<'_, N>,
    ) -> Option<&'b mut [N]> {
        // Safety: the buffer owns `count()` contiguous elements at this pointer, and
        // the exclusive borrow of `buf` keeps anything else from touching them.
        Some(unsafe { std::slice::from_raw_parts_mut(buf.as_device_ptr(), buf.count()) })
    }
    /// The compiled-in backend's [`teeny_core::device::LaunchConfig`] type.
    pub type LaunchConfig = teeny_riscv::device::RiscvLaunchConfig;
    /// The compiled-in backend's [`teeny_core::compiler::Target`] type.
    pub type Target = teeny_riscv::compiler::target::Target;
    /// The compiled-in backend's [`teeny_core::device::program::Program`] type.
    pub type Program<'a, K> = teeny_riscv::device::program::RiscvProgram<'a, K>;

    /// Compiles `kernel` for `target` (see `teeny_riscv::compiler::compile_kernel`).
    pub use teeny_riscv::compiler::compile_kernel;

    /// Whether this backend was chosen by `host` rather than by the `riscv` feature.
    const VIA_HOST: bool = !cfg!(feature = "riscv");

    pub(crate) fn context<'a>() -> anyhow::Result<Context<'a>> {
        if VIA_HOST {
            teeny_riscv::host::detect().map_err(anyhow::Error::msg)?;
        }
        Context::try_new()
    }

    /// The chip [`teeny_riscv::host::detect`] finds when the backend came from `host`, and
    /// [`teeny_riscv::compiler::target::Capability::GenericRvv1_0`] otherwise, unless
    /// overridden via the `TEENYC_CAPABILITY` env var (e.g. `spacemit-k3`, or `host`) as for
    /// the `cuda` backend. `device` is accepted only for a signature matching the `cuda`
    /// backend's `default_target`.
    pub fn default_target(_device: &Device<'_>) -> anyhow::Result<Target> {
        let capability = match std::env::var("TEENYC_CAPABILITY") {
            Ok(val) => val
                .parse::<teeny_riscv::compiler::target::Capability>()
                .map_err(|e| anyhow::anyhow!("TEENYC_CAPABILITY={val:?}: {e}"))?,
            Err(_) if VIA_HOST => teeny_riscv::host::detect().map_err(anyhow::Error::msg)?,
            Err(_) => teeny_riscv::compiler::target::Capability::GenericRvv1_0,
        };
        Ok(Target::new(capability))
    }

    /// A fixed [`Target`] for compile-only checks (e.g. snapshot tests) that don't need -- and
    /// shouldn't require -- a real device to be present. Always
    /// `Capability::GenericRvv1_0` -- same value `default_target` uses, since RISC-V has no
    /// hardware-detected capability to fall back from.
    pub fn reference_target() -> Target {
        Target::new(teeny_riscv::compiler::target::Capability::GenericRvv1_0)
    }

    /// This backend's name, for disambiguating snapshot/fixture names that vary by compiled
    /// target (e.g. `format!("relu_mlir_{BACKEND_NAME}")`).
    pub const BACKEND_NAME: &str = "riscv";

    /// Whether a kernel can read host memory through a plain pointer, so an input
    /// can be passed in place rather than copied to the device. True where the
    /// kernels run in this process on riscv64; not under the QEMU launcher, which
    /// runs them in another process and copies the buffers it knows of.
    pub const HOST_MEMORY: bool = cfg!(target_arch = "riscv64");

    /// Opens a [`compile_kernel`]-produced artifact (a RISC-V ELF shared library) at `path` and
    /// finds its entry point. Nothing is loaded into this process -- see [`Program`].
    pub fn load_program<K: Kernel>(path: &str) -> anyhow::Result<Program<'static, K>> {
        Program::<K>::try_new(path)
    }

    /// One program id per element. The kernel's block size isn't known here, so this covers any
    /// block size; like the CUDA backend's grid it can exceed the kernel's block count, and a
    /// pointwise kernel masks out program ids past `n_elements`.
    pub fn launch_config<K: Kernel>(n_elements: usize, _program: &Program<'_, K>) -> LaunchConfig {
        LaunchConfig::new([n_elements as u32, 1, 1])
    }

    /// `grid_x` program ids along x.
    pub fn launch_config_with_grid<K: Kernel>(
        grid_x: usize,
        _program: &Program<'_, K>,
    ) -> LaunchConfig {
        LaunchConfig::new([grid_x as u32, 1, 1])
    }

    /// `grid` program ids, along all three axes.
    pub fn launch_config_grid<K: Kernel>(
        grid: [u32; 3],
        _program: &Program<'_, K>,
    ) -> LaunchConfig {
        LaunchConfig::new(grid)
    }

    /// `grid` program ids; `block` and `cluster` only mean something to the CUDA backend.
    pub fn launch_config_custom(
        grid: [u32; 3],
        _block: [u32; 3],
        _cluster: [u32; 3],
    ) -> LaunchConfig {
        LaunchConfig::new(grid)
    }
}

#[cfg(all(
    not(any(feature = "cuda", feature = "riscv")),
    any(feature = "x86", all(feature = "host", target_arch = "x86_64"))
))]
mod backend {
    use teeny_core::device::program::Kernel;

    /// The compiled-in backend's [`teeny_core::device::context::Context`] type.
    pub type Context<'a> = teeny_x86::device::context::X86<'a>;
    /// The compiled-in backend's [`teeny_core::device::Device`] type.
    pub type Device<'a> = teeny_x86::device::X86Device<'a>;
    /// The compiled-in backend's [`teeny_core::device::buffer::Buffer`] type.
    pub type Buffer<'a, N> = teeny_x86::device::buffer::X86Buffer<'a, N>;

    /// A buffer's storage as host memory the caller can write: an x86_64 buffer is host
    /// memory.
    pub fn host_slice<'b, N: teeny_core::dtype::Num>(
        buf: &'b mut Buffer<'_, N>,
    ) -> Option<&'b mut [N]> {
        // Safety: the buffer owns `count()` contiguous elements at this pointer, and
        // the exclusive borrow of `buf` keeps anything else from touching them.
        Some(unsafe { std::slice::from_raw_parts_mut(buf.as_device_ptr(), buf.count()) })
    }
    /// The compiled-in backend's [`teeny_core::device::LaunchConfig`] type.
    pub type LaunchConfig = teeny_x86::device::X86LaunchConfig;
    /// The compiled-in backend's [`teeny_core::compiler::Target`] type.
    pub type Target = teeny_x86::compiler::target::Target;
    /// The compiled-in backend's [`teeny_core::device::program::Program`] type.
    pub type Program<'a, K> = teeny_x86::device::program::X86Program<'a, K>;

    /// Compiles `kernel` for `target` (see `teeny_x86::compiler::compile_kernel`).
    pub use teeny_x86::compiler::compile_kernel;

    /// Whether this backend was chosen by `host` rather than by the `x86` feature.
    const VIA_HOST: bool = !cfg!(feature = "x86");

    pub(crate) fn context<'a>() -> anyhow::Result<Context<'a>> {
        if VIA_HOST {
            teeny_x86::host::check_host_cpu().map_err(anyhow::Error::msg)?;
        }
        Context::try_new()
    }

    /// [`teeny_x86::compiler::target::Capability::Native`] -- every vector feature of the CPU
    /// this process runs on -- unless overridden via the `TEENYC_CAPABILITY` env var (e.g.
    /// `x86-64-v3`, `znver4`, or `host`) as for the other backends. Under `host`, [`open`]
    /// has already checked the CPU has AVX2 and FMA.
    ///
    /// [`open`]: crate::open `device` is accepted only for a
    /// signature matching the `cuda` backend's `default_target`.
    pub fn default_target(_device: &Device<'_>) -> anyhow::Result<Target> {
        let capability = match std::env::var("TEENYC_CAPABILITY") {
            Ok(val) => val
                .parse::<teeny_x86::compiler::target::Capability>()
                .map_err(|e| anyhow::anyhow!("TEENYC_CAPABILITY={val:?}: {e}"))?,
            Err(_) => teeny_x86::compiler::target::Capability::Native,
        };
        Ok(Target::new(capability))
    }

    /// A fixed [`Target`] for compile-only checks (e.g. snapshot tests) that must give the same
    /// output on every machine: `Capability::X86_64V3` (AVX2), not the host-dependent `native`.
    pub fn reference_target() -> Target {
        Target::new(teeny_x86::compiler::target::Capability::X86_64V3)
    }

    /// This backend's name, for disambiguating snapshot/fixture names that vary by compiled
    /// target (e.g. `format!("relu_mlir_{BACKEND_NAME}")`).
    pub const BACKEND_NAME: &str = "x86";

    /// Whether a kernel can read host memory through a plain pointer, so an input can be passed
    /// in place rather than copied to the device. True on x86_64, where the kernels run in this
    /// process.
    pub const HOST_MEMORY: bool = cfg!(target_arch = "x86_64");

    /// Opens a [`compile_kernel`]-produced artifact (an x86_64 ELF shared library) at `path` and
    /// finds its entry point; the library is loaded at its first launch.
    pub fn load_program<K: Kernel>(path: &str) -> anyhow::Result<Program<'static, K>> {
        Program::<K>::try_new(path)
    }

    /// One program id per element. The kernel's block size isn't known here, so this covers any
    /// block size; a pointwise kernel masks out program ids past `n_elements`.
    pub fn launch_config<K: Kernel>(n_elements: usize, _program: &Program<'_, K>) -> LaunchConfig {
        LaunchConfig::new([n_elements as u32, 1, 1])
    }

    /// `grid_x` program ids along x.
    pub fn launch_config_with_grid<K: Kernel>(
        grid_x: usize,
        _program: &Program<'_, K>,
    ) -> LaunchConfig {
        LaunchConfig::new([grid_x as u32, 1, 1])
    }

    /// `grid` program ids, along all three axes.
    pub fn launch_config_grid<K: Kernel>(
        grid: [u32; 3],
        _program: &Program<'_, K>,
    ) -> LaunchConfig {
        LaunchConfig::new(grid)
    }

    /// `grid` program ids; `block` and `cluster` only mean something to the CUDA backend.
    pub fn launch_config_custom(
        grid: [u32; 3],
        _block: [u32; 3],
        _cluster: [u32; 3],
    ) -> LaunchConfig {
        LaunchConfig::new(grid)
    }
}

pub mod capture;
mod exec_kernel;
pub mod model;

pub use exec_kernel::ExecKernel;

pub use backend::{
    BACKEND_NAME, Buffer, Context, Device, HOST_MEMORY, LaunchConfig, Program, Target,
    compile_kernel, default_target, host_slice, launch_config, launch_config_custom,
    launch_config_grid, launch_config_with_grid, load_program, reference_target,
};

/// Opens the compiled-in backend's [`Context`], and opens its first listed device.
pub fn open<'a>() -> anyhow::Result<Device<'a>> {
    use teeny_core::device::context::{Context as _, DeviceInfo as _};

    let ctx = backend::context()?;
    let devices = ctx.list_devices()?;
    let first = devices
        .first()
        .ok_or_else(|| anyhow::anyhow!("no devices found"))?;
    ctx.device(&first.id())
}
