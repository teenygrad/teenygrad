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
//! `teeny-cuda`'s or `teeny-riscv`'s concrete types depending on which of this crate's
//! `cuda`/`riscv` features is enabled, so calling code can be written once against
//! `teeny_runtime::*` instead of hardcoding one backend.
//!
//! Enable at least one of `cuda`/`riscv` -- enabling neither fails with the `compile_error!`
//! below. Enabling both is **not** an error: `cuda` takes priority (this matches
//! `teeny-kernels`, whose `cuda` feature is on by default, so its `riscv` integration tests
//! don't have to also disable `cuda` to build).
//!
//! Not to be confused with `teeny_riscv::runtime` (a `dlopen` wrapper module inside the RISC-V
//! driver crate) -- this is a different, top-level crate.
//!
//! `teeny-riscv`'s `Device::launch` runs kernels natively when built for a `riscv64` host;
//! elsewhere it runs them under `qemu-riscv64` with this crate's `qemu` feature, and panics
//! without it.

#[cfg(not(any(feature = "cuda", feature = "riscv", feature = "x86", feature = "xpu")))]
compile_error!("teeny-runtime needs at least one of the `cuda`, `riscv`, `x86` or `xpu` features enabled");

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
    pub fn host_slice<'b, N: teeny_core::dtype::Num>(_buf: &'b mut Buffer<'_, N>) -> Option<&'b mut [N]> {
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

#[cfg(all(feature = "riscv", not(feature = "cuda")))]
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
    pub fn host_slice<'b, N: teeny_core::dtype::Num>(buf: &'b mut Buffer<'_, N>) -> Option<&'b mut [N]> {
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

    pub(crate) fn context<'a>() -> anyhow::Result<Context<'a>> {
        Context::try_new()
    }

    /// [`teeny_riscv::compiler::target::Capability::GenericRvv1_0`], unless overridden via the
    /// `TEENYC_CAPABILITY` env var (e.g. `spacemit-k3`) as for the `cuda` backend -- unlike CUDA
    /// there is no hardware to detect a capability from; `device` is accepted only for a
    /// signature matching the `cuda` backend's `default_target`.
    pub fn default_target(_device: &Device<'_>) -> anyhow::Result<Target> {
        let capability = match std::env::var("TEENYC_CAPABILITY") {
            Ok(val) => val
                .parse::<teeny_riscv::compiler::target::Capability>()
                .map_err(|e| anyhow::anyhow!("TEENYC_CAPABILITY={val:?}: {e}"))?,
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

#[cfg(all(feature = "x86", not(feature = "cuda"), not(feature = "riscv")))]
mod backend {
    use teeny_core::device::program::Kernel;

    /// The compiled-in backend's [`teeny_core::device::context::Context`] type.
    pub type Context<'a> = teeny_x86::device::context::X86<'a>;
    /// The compiled-in backend's [`teeny_core::device::Device`] type.
    pub type Device<'a> = teeny_x86::device::X86Device<'a>;
    /// The compiled-in backend's [`teeny_core::device::buffer::Buffer`] type.
    pub type Buffer<'a, N> = teeny_x86::device::buffer::X86Buffer<'a, N>;

    /// A buffer's storage as host memory: x86 buffers are host memory.
    pub fn host_slice<'b, N: teeny_core::dtype::Num>(buf: &'b mut Buffer<'_, N>) -> Option<&'b mut [N]> {
        // Safety: the buffer owns `count()` contiguous elements at this pointer, and the
        // exclusive borrow of `buf` keeps anything else from touching them.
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

    pub(crate) fn context<'a>() -> anyhow::Result<Context<'a>> {
        Context::try_new()
    }

    /// `native` (the host CPU as LLVM detects it), unless overridden via `TEENYC_CAPABILITY`
    /// (`x86-64-v3`, `x86-64-v3+avxvnni`, `x86-64-v4`, `native`).
    pub fn default_target(_device: &Device<'_>) -> anyhow::Result<Target> {
        let capability = match std::env::var("TEENYC_CAPABILITY") {
            Ok(val) => val
                .parse::<teeny_x86::compiler::target::Capability>()
                .map_err(|e| anyhow::anyhow!("TEENYC_CAPABILITY={val:?}: {e}"))?,
            Err(_) => teeny_x86::compiler::target::Capability::Native,
        };
        Ok(Target::new(capability))
    }

    /// A fixed [`Target`] for compile-only checks: always `x86-64-v3`, so snapshots don't
    /// depend on the machine they were taken on.
    pub fn reference_target() -> Target {
        Target::new(teeny_x86::compiler::target::Capability::X86_64V3)
    }

    /// This backend's name, for snapshot/fixture names that vary by compiled target.
    pub const BACKEND_NAME: &str = "x86";

    /// Kernels run in this process and read host memory directly.
    pub const HOST_MEMORY: bool = true;

    /// Opens a [`compile_kernel`]-produced ELF shared library at `path` and finds its entry
    /// point; the library is dlopened at first launch.
    pub fn load_program<K: Kernel>(path: &str) -> anyhow::Result<Program<'static, K>> {
        Program::<K>::try_new(path)
    }

    /// One program id per element (see the riscv backend's `launch_config`).
    pub fn launch_config<K: Kernel>(n_elements: usize, _program: &Program<'_, K>) -> LaunchConfig {
        LaunchConfig::new([n_elements as u32, 1, 1])
    }

    /// `grid_x` program ids along x.
    pub fn launch_config_with_grid<K: Kernel>(grid_x: usize, _program: &Program<'_, K>) -> LaunchConfig {
        LaunchConfig::new([grid_x as u32, 1, 1])
    }

    /// `grid` program ids, along all three axes.
    pub fn launch_config_grid<K: Kernel>(grid: [u32; 3], _program: &Program<'_, K>) -> LaunchConfig {
        LaunchConfig::new(grid)
    }

    /// `grid` program ids; `block` and `cluster` only mean something to the CUDA backend.
    pub fn launch_config_custom(grid: [u32; 3], _block: [u32; 3], _cluster: [u32; 3]) -> LaunchConfig {
        LaunchConfig::new(grid)
    }
}

#[cfg(all(feature = "xpu", not(feature = "cuda"), not(feature = "riscv"), not(feature = "x86")))]
mod backend {
    use teeny_core::device::program::Kernel;

    /// The compiled-in backend's [`teeny_core::device::context::Context`] type.
    pub type Context<'a> = teeny_xpu::device::Xpu<'a>;
    /// The compiled-in backend's [`teeny_core::device::Device`] type.
    pub type Device<'a> = teeny_xpu::device::XpuDevice<'a>;
    /// The compiled-in backend's [`teeny_core::device::buffer::Buffer`] type.
    pub type Buffer<'a, N> = teeny_xpu::device::XpuBuffer<'a, N>;

    /// A buffer's storage as host memory: XPU buffers are Level Zero shared memory, which
    /// the host reads and writes directly once queued launches have finished.
    pub fn host_slice<'b, N: teeny_core::dtype::Num>(buf: &'b mut Buffer<'_, N>) -> Option<&'b mut [N]> {
        teeny_xpu::sync().ok()?;
        // Safety: the buffer owns `count()` contiguous elements at this pointer, and the
        // exclusive borrow of `buf` keeps anything else from touching them.
        Some(unsafe { std::slice::from_raw_parts_mut(buf.as_device_ptr(), buf.count()) })
    }
    /// The compiled-in backend's [`teeny_core::device::LaunchConfig`] type.
    pub type LaunchConfig = teeny_xpu::device::XpuLaunchConfig;
    /// The compiled-in backend's [`teeny_core::compiler::Target`] type.
    pub type Target = teeny_xpu::compiler::Target;
    /// The compiled-in backend's [`teeny_core::device::program::Program`] type.
    pub type Program<'a, K> = teeny_xpu::device::XpuProgram<'a, K>;

    /// Compiles `kernel` for the GPU (see `teeny_xpu::compiler::compile_kernel`).
    pub use teeny_xpu::compiler::compile_kernel;

    pub(crate) fn context<'a>() -> anyhow::Result<Context<'a>> {
        Context::try_new()
    }

    /// The one target: kernels reach TTIR through teenyc's x86 path, pinned to x86-64-v3.
    pub fn default_target(_device: &Device<'_>) -> anyhow::Result<Target> {
        Ok(teeny_xpu::compiler::target())
    }

    /// The same, for compile-only checks.
    pub fn reference_target() -> Target {
        teeny_xpu::compiler::target()
    }

    /// This backend's name, for snapshot/fixture names that vary by compiled target.
    pub const BACKEND_NAME: &str = "xpu";

    /// Buffers are shared memory the host reads directly.
    pub const HOST_MEMORY: bool = true;

    /// Opens a [`compile_kernel`]-produced program directory; built for the GPU at first launch.
    pub fn load_program<K: Kernel>(path: &str) -> anyhow::Result<Program<'static, K>> {
        Program::<K>::try_new(path)
    }

    /// One program id per element.
    pub fn launch_config<K: Kernel>(n_elements: usize, _program: &Program<'_, K>) -> LaunchConfig {
        LaunchConfig::new([n_elements as u32, 1, 1])
    }

    /// `grid_x` program ids along x.
    pub fn launch_config_with_grid<K: Kernel>(grid_x: usize, _program: &Program<'_, K>) -> LaunchConfig {
        LaunchConfig::new([grid_x as u32, 1, 1])
    }

    /// `grid` program ids, along all three axes.
    pub fn launch_config_grid<K: Kernel>(grid: [u32; 3], _program: &Program<'_, K>) -> LaunchConfig {
        LaunchConfig::new(grid)
    }

    /// `grid` program ids; `block` and `cluster` only mean something to the CUDA backend.
    pub fn launch_config_custom(grid: [u32; 3], _block: [u32; 3], _cluster: [u32; 3]) -> LaunchConfig {
        LaunchConfig::new(grid)
    }
}

pub use backend::{
    BACKEND_NAME, Buffer, Context, Device, HOST_MEMORY, LaunchConfig, Program, Target,
    compile_kernel,
    default_target, host_slice, launch_config, launch_config_custom, launch_config_grid,
    launch_config_with_grid, load_program, reference_target,
};

/// Whether kernels can read any host memory, so an input can be passed by pointer where it
/// lies instead of copied into a device buffer. True where buffers are host memory, except
/// on the Intel GPU: its kernels read Level Zero shared allocations, not ordinary process
/// memory.
#[cfg(all(feature = "xpu", not(feature = "cuda"), not(feature = "riscv"), not(feature = "x86")))]
pub const KERNELS_READ_HOST_MEMORY: bool = false;
/// See the xpu definition.
#[cfg(not(all(feature = "xpu", not(feature = "cuda"), not(feature = "riscv"), not(feature = "x86"))))]
pub const KERNELS_READ_HOST_MEMORY: bool = HOST_MEMORY;

/// Zeroes the first `zeros.len()` words of `buf` before a kernel writes it. On the Intel
/// GPU this is a fill queued with the launches, so the host does not wait for the queue
/// to drain first; elsewhere it writes `zeros` in.
pub fn zero_fill(buf: &mut Buffer<'_, f32>, zeros: &[f32]) -> anyhow::Result<()> {
    #[cfg(all(feature = "xpu", not(feature = "cuda"), not(feature = "riscv"), not(feature = "x86")))]
    {
        buf.fill_zero(zeros.len())
    }
    #[cfg(feature = "cuda")]
    {
        // A memset queued with the launches: copying zeros from the host waited for
        // the GPU at every node of every graph.
        anyhow::ensure!(zeros.len() <= buf.count(), "zero_fill: {} words into {}", zeros.len(), buf.count());
        // Safety: the buffer holds at least `zeros.len()` words, checked above.
        unsafe { teeny_cuda::device::mem::zero_words(buf.as_device_ptr() as _, zeros.len())? };
        Ok(())
    }
    #[cfg(not(any(feature = "cuda", all(feature = "xpu", not(feature = "riscv"), not(feature = "x86")))))]
    {
        use teeny_core::device::buffer::Buffer as _;
        buf.to_device(zeros)
    }
}

/// Copies `words` f32s between two device allocations of this backend (they must not
/// overlap). On the Intel GPU the copy is queued with the launches; on the backends
/// whose memory is the host's it is done now, the kernels before it having finished.
pub fn copy_words(dst: *mut f32, src: *const f32, words: usize) -> anyhow::Result<()> {
    #[cfg(all(feature = "xpu", not(feature = "cuda"), not(feature = "riscv"), not(feature = "x86")))]
    {
        teeny_xpu::copy_words(dst, src, words)
    }
    #[cfg(feature = "cuda")]
    {
        // Safety: the caller passes live, non-overlapping allocations of `words`.
        unsafe {
            teeny_cuda::device::mem::copy_d_to_d::<f32>(dst as _, src as _, words)?;
        }
        Ok(())
    }
    #[cfg(not(any(feature = "cuda", all(feature = "xpu", not(feature = "riscv"), not(feature = "x86")))))]
    {
        anyhow::ensure!(HOST_MEMORY, "copy_words needs a backend whose memory the host can address");
        // Safety: the caller passes live, non-overlapping allocations of `words`.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, words) };
        Ok(())
    }
}

/// Copies `rows` rows of `words` f32s from `src`, rows `src_stride` apart, to `dst`,
/// rows `dst_stride` apart: one strided copy on CUDA, a copy a row elsewhere.
pub fn copy_rows(
    dst: *mut f32,
    dst_stride: usize,
    src: *const f32,
    src_stride: usize,
    words: usize,
    rows: usize,
) -> anyhow::Result<()> {
    #[cfg(feature = "cuda")]
    {
        // Safety: the caller passes allocations holding every row it names.
        unsafe {
            teeny_cuda::device::mem::copy_2d_d_to_d(dst as _, dst_stride * 4, src as _, src_stride * 4, words * 4, rows)?;
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            // Safety: as above, row by row.
            copy_words(unsafe { dst.add(r * dst_stride) }, unsafe { src.add(r * src_stride) }, words)?;
        }
        Ok(())
    }
}

/// Writes `values` to device memory at `dst`, after the queued work before it, and
/// before anything queued later reads it.
///
/// # Safety
/// `dst` must be a live allocation of at least `values.len()` f32s.
pub unsafe fn write_words(dst: *mut f32, values: &[f32]) -> anyhow::Result<()> {
    #[cfg(feature = "cuda")]
    {
        // Safety: the caller's contract; the copy is synchronous on the default stream.
        unsafe { teeny_cuda::device::mem::copy_h_to_d(dst as _, values.as_ptr(), values.len())? };
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        #[cfg(all(feature = "xpu", not(feature = "riscv"), not(feature = "x86")))]
        teeny_xpu::sync()?;
        anyhow::ensure!(HOST_MEMORY, "write_words needs a backend whose memory the host can address");
        // Safety: the caller's contract, and nothing reads it now.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), dst, values.len()) };
        Ok(())
    }
}

/// Reads `words` f32s of device memory at `src`, after the queued work that writes it.
pub fn read_words(src: *const f32, words: usize) -> anyhow::Result<Vec<f32>> {
    #[cfg(feature = "cuda")]
    {
        let mut out = vec![0.0f32; words];
        // Safety: the caller passes a live allocation of `words`; `out` holds as many.
        unsafe { teeny_cuda::device::mem::copy_d_to_h(out.as_mut_ptr(), src as _, words)? };
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        #[cfg(all(feature = "xpu", not(feature = "riscv"), not(feature = "x86")))]
        teeny_xpu::sync()?;
        anyhow::ensure!(HOST_MEMORY, "read_words needs a backend whose memory the host can address");
        // Safety: the caller passes a live allocation of `words`, and nothing writes it now.
        Ok(unsafe { std::slice::from_raw_parts(src, words) }.to_vec())
    }
}

/// How many devices the compiled-in backend lists.
pub fn device_count() -> anyhow::Result<usize> {
    use teeny_core::device::context::Context as _;
    Ok(backend::context()?.list_devices()?.len())
}

/// Opens the compiled-in backend's `n`th listed device.
pub fn open_nth<'a>(n: usize) -> anyhow::Result<Device<'a>> {
    use teeny_core::device::context::{Context as _, DeviceInfo as _};

    let ctx = backend::context()?;
    let devices = ctx.list_devices()?;
    let info = devices
        .get(n)
        .ok_or_else(|| anyhow::anyhow!("no device {n}: {} listed", devices.len()))?;
    ctx.device(&info.id())
}

/// Makes `device` the one later allocations, program loads and launches on this
/// thread go to. Only CUDA has a notion of a current device; elsewhere every buffer
/// and program names its device, and this does nothing.
pub fn make_current(device: &Device<'_>) -> anyhow::Result<()> {
    #[cfg(feature = "cuda")]
    device.make_current()?;
    let _ = device;
    Ok(())
}

/// Waits for the work queued on the current device. Before another device reads what
/// this one wrote, since nothing orders the two devices' queues; a no-op where every
/// launch has finished when it returns.
pub fn synchronize() -> anyhow::Result<()> {
    #[cfg(feature = "cuda")]
    teeny_cuda::device::synchronize()?;
    #[cfg(all(feature = "xpu", not(feature = "cuda"), not(feature = "riscv"), not(feature = "x86")))]
    teeny_xpu::sync()?;
    Ok(())
}

/// A step's work captured and launched as one graph, on CUDA
/// ([`teeny_cuda::device::graph::StepGraph`]); elsewhere there is nothing to capture.
#[cfg(feature = "cuda")]
pub use teeny_cuda::device::graph::StepGraph;

/// Whether the backend captures steps as graphs ([`StepGraph`]).
pub const STEP_GRAPHS: bool = cfg!(feature = "cuda");

/// Where steps are not captured: every call does nothing, and work runs as it is queued.
#[cfg(not(feature = "cuda"))]
pub struct StepGraph {
    /// Always 0.
    pub instantiated: usize,
}

#[cfg(not(feature = "cuda"))]
impl StepGraph {
    pub fn new() -> anyhow::Result<Self> {
        Ok(Self { instantiated: 0 })
    }
    pub fn begin(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
    pub fn end_and_launch(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
    pub fn abort(&mut self) {}
    pub fn synchronize(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

/// Free and total bytes of the current device's memory, where the backend can say.
pub fn memory() -> Option<(usize, usize)> {
    #[cfg(feature = "cuda")]
    return teeny_cuda::device::mem::mem_info().ok();
    #[cfg(not(feature = "cuda"))]
    None
}

/// A number naming the device programs load into now: [`make_current`]'s, on CUDA.
/// A cache of loaded programs keys on it, since a program loaded for one device
/// cannot run on another.
pub fn current_device_key() -> usize {
    #[cfg(feature = "cuda")]
    {
        teeny_cuda::device::current_context_key()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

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
