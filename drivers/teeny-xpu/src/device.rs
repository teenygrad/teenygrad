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

use std::marker::PhantomData;

use teeny_core::device::program::{ArgVisitor, Kernel};
use teeny_core::device::{Device, LaunchConfig};
use teeny_core::dtype::Num;

use crate::ze::Gpu;

pub use buffer::XpuBuffer;
pub use context::{Xpu, XpuDeviceInfo};
pub use program::XpuProgram;

/// A launch grid: one work-group per program id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XpuLaunchConfig {
    /// Program ids along x, y and z.
    pub grid: [u32; 3],
}

impl XpuLaunchConfig {
    /// A launch over `grid` program ids.
    pub fn new(grid: [u32; 3]) -> Self {
        Self { grid }
    }
}

impl LaunchConfig for XpuLaunchConfig {}

/// The GPU.
pub struct XpuDevice<'a> {
    /// What [`context::Xpu::list_devices`] reported.
    pub info: XpuDeviceInfo,
    _unused: PhantomData<&'a ()>,
}

/// A kernel argument as the launcher collects it, before it knows the parameter's width.
#[derive(Debug, Clone, Copy)]
enum Arg {
    Int(u64),
    F32(f32),
    F64(f64),
}

#[derive(Default)]
struct Collector(Vec<Arg>);

impl ArgVisitor for Collector {
    fn visit_ptr(&mut self, p: *mut core::ffi::c_void) {
        self.0.push(Arg::Int(p as u64));
    }
    fn visit_bool(&mut self, v: bool) {
        self.0.push(Arg::Int(u64::from(v)));
    }
    fn visit_i8(&mut self, v: i8) {
        self.0.push(Arg::Int(i64::from(v) as u64));
    }
    fn visit_i16(&mut self, v: i16) {
        self.0.push(Arg::Int(i64::from(v) as u64));
    }
    fn visit_i32(&mut self, v: i32) {
        self.0.push(Arg::Int(i64::from(v) as u64));
    }
    fn visit_i64(&mut self, v: i64) {
        self.0.push(Arg::Int(v as u64));
    }
    fn visit_u8(&mut self, v: u8) {
        self.0.push(Arg::Int(v.into()));
    }
    fn visit_u16(&mut self, v: u16) {
        self.0.push(Arg::Int(v.into()));
    }
    fn visit_u32(&mut self, v: u32) {
        self.0.push(Arg::Int(v.into()));
    }
    fn visit_u64(&mut self, v: u64) {
        self.0.push(Arg::Int(v));
    }
    fn visit_f32(&mut self, v: f32) {
        self.0.push(Arg::F32(v));
    }
    fn visit_f64(&mut self, v: f64) {
        self.0.push(Arg::F64(v));
    }
}

/// Encodes `arg` as the kernel parameter of Triton type `ty` (`*f32`, `i32`, `fp32`, ...).
fn encode(arg: Arg, ty: &str) -> anyhow::Result<Vec<u8>> {
    Ok(match (arg, ty) {
        (Arg::Int(v), t) if t.starts_with('*') => v.to_le_bytes().to_vec(),
        (Arg::Int(v), "i1" | "i8" | "u8") => vec![v as u8],
        (Arg::Int(v), "i16" | "u16") => (v as u16).to_le_bytes().to_vec(),
        (Arg::Int(v), "i32" | "u32") => (v as u32).to_le_bytes().to_vec(),
        (Arg::Int(v), "i64" | "u64") => v.to_le_bytes().to_vec(),
        // Triton spells float parameters `f32`/`f64` (older versions `fp32`/`fp64`).
        (Arg::F32(v), "f32" | "fp32") => v.to_le_bytes().to_vec(),
        (Arg::F64(v), "f64" | "fp64") => v.to_le_bytes().to_vec(),
        (Arg::F64(v), "f32" | "fp32") => (v as f32).to_le_bytes().to_vec(),
        (Arg::F32(v), "f64" | "fp64") => f64::from(v).to_le_bytes().to_vec(),
        (a, t) => anyhow::bail!("cannot pass {a:?} as a `{t}` kernel parameter"),
    })
}

impl<'a> Device<'a> for XpuDevice<'a> {
    type Buffer<N: Num> = XpuBuffer<'a, N>;
    type Program<K: Kernel> = XpuProgram<'a, K>;
    type LaunchConfig = XpuLaunchConfig;

    fn buffer<N: Num>(&self, count: usize) -> anyhow::Result<Self::Buffer<N>> {
        XpuBuffer::try_new(count)
    }

    fn launch<K: Kernel>(&self, program: &Self::Program<K>, cfg: &Self::LaunchConfig, args: K::Args<'a>) -> anyhow::Result<()> {
        use teeny_core::device::program::KernelArgs as _;
        let loaded = program.loaded()?;
        let mut collected = Collector::default();
        args.visit_args(&mut collected);
        anyhow::ensure!(
            collected.0.len() == loaded.signature.len(),
            "{}: {} arguments passed, the kernel takes {}",
            loaded.name,
            collected.0.len(),
            loaded.signature.len()
        );
        let encoded = collected
            .0
            .into_iter()
            .zip(&loaded.signature)
            .map(|(a, t)| encode(a, t))
            .collect::<anyhow::Result<Vec<_>>>()?;
        Gpu::get()?.launch(&loaded.kernel, loaded.group, cfg.grid, &encoded, loaded.scratch, loaded.shared)
    }
}

/// Shared-memory buffers.
pub mod buffer {
    use std::marker::PhantomData;

    use teeny_core::device::buffer::Buffer;
    use teeny_core::dtype::Num;

    use crate::ze::Gpu;

    /// `count` elements of Level Zero shared memory: the GPU and the host both read it.
    pub struct XpuBuffer<'a, N: Num> {
        ptr: *mut N,
        count: usize,
        _unused: PhantomData<&'a ()>,
    }

    // Safety: the memory is owned by the buffer; kernels and the host take turns with it.
    unsafe impl<N: Num> Send for XpuBuffer<'_, N> {}
    unsafe impl<N: Num> Sync for XpuBuffer<'_, N> {}

    impl<N: Num> XpuBuffer<'_, N> {
        /// `count` zeroed elements.
        pub fn try_new(count: usize) -> anyhow::Result<Self> {
            let bytes = count * std::mem::size_of::<N>();
            let ptr = if bytes == 0 { std::ptr::NonNull::dangling().as_ptr() } else { Gpu::get()?.alloc(bytes)?.cast() };
            Ok(Self { ptr, count, _unused: PhantomData })
        }

        /// Zeroes the first `count` elements on the GPU, in order with queued launches and
        /// without the host waiting for them (unlike `to_device`).
        pub fn fill_zero(&mut self, count: usize) -> anyhow::Result<()> {
            let n = count.min(self.count);
            Gpu::get()?.fill_zero(self.ptr.cast(), n * std::mem::size_of::<N>())
        }

        /// Elements in the buffer.
        pub fn count(&self) -> usize {
            self.count
        }

        /// The memory's address, valid on the GPU and the host.
        pub fn as_device_ptr(&self) -> *mut N {
            self.ptr
        }
    }

    impl<N: Num> Drop for XpuBuffer<'_, N> {
        fn drop(&mut self) {
            if self.count > 0 && std::mem::size_of::<N>() > 0 {
                if let Ok(gpu) = Gpu::get() {
                    gpu.free(self.ptr.cast());
                }
            }
        }
    }

    impl<'a, N: Num> Buffer<'a, N> for XpuBuffer<'a, N> {
        fn to_device(&mut self, src: &[N]) -> anyhow::Result<()> {
            anyhow::ensure!(src.len() <= self.count, "buffer overflow: {} into {}", src.len(), self.count);
            // Queued kernels may still read the old contents.
            Gpu::get()?.sync()?;
            // Safety: `src.len()` elements fit; the memory is host-visible.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr, src.len()) };
            Ok(())
        }

        fn to_host(&self, dst: &mut [N]) -> anyhow::Result<()> {
            let n = dst.len().min(self.count);
            Gpu::get()?.sync()?;
            // Safety: as above; the sync means the GPU is done with it.
            unsafe { std::ptr::copy_nonoverlapping(self.ptr, dst.as_mut_ptr(), n) };
            Ok(())
        }
    }
}

/// The context: one GPU.
pub mod context {
    use std::marker::PhantomData;

    use teeny_core::device::context::{Context, DeviceInfo};

    use super::XpuDevice;

    /// The GPU's identity.
    #[derive(Debug, Clone)]
    pub struct XpuDeviceInfo {
        id: i32,
        name: String,
    }

    impl DeviceInfo for XpuDeviceInfo {
        type Id = i32;
        fn id(&self) -> i32 {
            self.id
        }
        fn name(&self) -> &str {
            &self.name
        }
    }

    /// The Level Zero context.
    pub struct Xpu<'a> {
        _unused: PhantomData<&'a ()>,
    }

    impl Xpu<'_> {
        /// Opens Level Zero on the GPU. Restricts the loader to the GPU driver when the
        /// environment does not say otherwise: the NPU's driver crashes the SYCL runtime
        /// that shares this process.
        pub fn try_new() -> anyhow::Result<Self> {
            if std::env::var_os("ZE_ENABLE_ALT_DRIVERS").is_none() {
                // Safety: set before Level Zero is loaded, at start-up.
                unsafe { std::env::set_var("ZE_ENABLE_ALT_DRIVERS", "libze_intel_gpu.so.1") };
            }
            crate::ze::Gpu::get()?;
            Ok(Self { _unused: PhantomData })
        }
    }

    impl<'a> Context<'a> for Xpu<'a> {
        type Device = XpuDevice<'a>;
        type DeviceInfo = XpuDeviceInfo;

        fn list_devices(&self) -> anyhow::Result<Vec<XpuDeviceInfo>> {
            Ok(vec![XpuDeviceInfo { id: 0, name: "Intel GPU (Level Zero)".into() }])
        }

        fn device(&self, id: &i32) -> anyhow::Result<XpuDevice<'a>> {
            Ok(XpuDevice { info: XpuDeviceInfo { id: *id, name: "Intel GPU (Level Zero)".into() }, _unused: PhantomData })
        }
    }
}

/// A compiled kernel: the directory [`crate::compiler::compile_kernel`] wrote.
pub mod program {
    use std::marker::PhantomData;
    use std::path::PathBuf;
    use std::sync::OnceLock;

    use anyhow::Context as _;
    use teeny_core::device::program::{Kernel, Program};

    use crate::ze::{Gpu, Kernel as ZeKernel};

    pub(crate) struct Loaded {
        pub(crate) name: String,
        pub(crate) kernel: ZeKernel,
        pub(crate) group: u32,
        pub(crate) shared: usize,
        /// Whether a global-scratch pointer follows the parameters (Triton kernels).
        pub(crate) scratch: bool,
        /// Triton types of the kernel's own parameters, in order.
        pub(crate) signature: Vec<String>,
    }

    /// A kernel's SPIR-V and launch metadata, built for the GPU on first launch.
    pub struct XpuProgram<'a, K: Kernel> {
        dir: PathBuf,
        loaded: OnceLock<Result<Loaded, String>>,
        _unused: PhantomData<(&'a (), fn() -> K)>,
    }

    impl<K: Kernel> XpuProgram<'_, K> {
        /// The program in `dir` (`kernel.spv`, `kernel.json`).
        pub fn try_new(dir: impl Into<PathBuf>) -> anyhow::Result<Self> {
            let dir = dir.into();
            anyhow::ensure!(dir.join("kernel.spv").exists(), "{dir:?} holds no kernel.spv");
            Ok(Self { dir, loaded: OnceLock::new(), _unused: PhantomData })
        }

        pub(crate) fn loaded(&self) -> anyhow::Result<&Loaded> {
            self.loaded
                .get_or_init(|| self.load().map_err(|e| format!("{e:#}")))
                .as_ref()
                .map_err(|e| anyhow::anyhow!("{e}"))
        }

        fn load(&self) -> anyhow::Result<Loaded> {
            let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(self.dir.join("kernel.json"))?)
                .with_context(|| format!("{:?}/kernel.json", self.dir))?;
            let name = meta["name"].as_str().context("kernel.json: name")?.to_string();
            // A Triton kernel's work-group is its warps times threads per warp; a SYCL
            // kernel (crate::native) states its own.
            let group = match meta["group"].as_u64() {
                Some(g) => g,
                None => {
                    meta["num_warps"].as_u64().context("kernel.json: num_warps")?
                        * meta["threads_per_warp"].as_u64().context("kernel.json: threads_per_warp")?
                }
            };
            let shared = meta["shared"].as_u64().unwrap_or(0) as usize;
            let flags = meta["build_flags"].as_str().unwrap_or("").to_string();
            // Triton: {"index": "type"} with constexprs to skip; SYCL: ["type", ...].
            let signature: Vec<String> = match &meta["signature"] {
                serde_json::Value::Array(types) => types.iter().map(|t| t.as_str().unwrap_or("").to_string()).collect(),
                serde_json::Value::Object(sig) => {
                    let mut s: Vec<(usize, String)> = sig
                        .iter()
                        .filter(|(_, t)| t.as_str() != Some("constexpr"))
                        .map(|(i, t)| (i.parse().unwrap_or(0), t.as_str().unwrap_or("").to_string()))
                        .collect();
                    s.sort();
                    s.into_iter().map(|(_, t)| t).collect()
                }
                _ => anyhow::bail!("kernel.json: signature"),
            };
            let spirv = std::fs::read(self.dir.join("kernel.spv"))?;
            let kernel = Gpu::get()?.kernel(&spirv, &name, &flags)?;
            Ok(Loaded {
                name,
                kernel,
                group: group as u32,
                shared,
                // Triton appends a global-scratch pointer; SYCL kernels take none.
                scratch: meta["scratch"].as_bool().unwrap_or(true),
                signature,
            })
        }
    }

    impl<'a, K: Kernel> Program<'a, K> for XpuProgram<'a, K> {}
}
