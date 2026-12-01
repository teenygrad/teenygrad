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

use teeny_core::{
    device::{
        context::DeviceInfo,
        program::{ArgVisitor, Kernel, KernelArgs},
        {Device, LaunchConfig},
    },
    dtype::Num,
};

use crate::{
    cuda,
    device::buffer::CudaBuffer,
    device::program::CudaProgram,
    errors::{Error, Result},
};

/// Device memory buffers.
pub mod buffer;
/// Device/context management.
pub mod context;

pub mod graph;
/// Memory-related helpers.
pub mod mem;
/// Compiled kernel programs.
pub mod program;

/// The alignment, in bytes, every kernel pointer argument must have. teenyc declares each one
/// `tt.divisibility = 16`, and Triton then issues 16-byte vector loads and stores through it; a
/// less aligned pointer makes the kernel fault with "misaligned address", which also poisons the
/// CUDA context. `cuMemAlloc` returns 256-byte aligned memory, so only a pointer offset into a
/// buffer can fall short.
pub const KERNEL_POINTER_ALIGNMENT: usize = 16;

/// Packs kernel arguments into the `void**` array expected by `cuLaunchKernel`.
///
/// Each argument's value is stored as raw bytes in `values`. After visiting all
/// args, `as_ptrs()` returns a mutable slice of `*mut c_void` pointing into
/// those buffers — the slice lifetime is tied to `self`.
pub struct CudaArgPacker {
    values: Vec<Vec<u8>>,
    /// The first pointer argument that isn't [`KERNEL_POINTER_ALIGNMENT`]-aligned, as
    /// `(index, address)`; every launch path refuses to launch while this is set.
    misaligned: Option<(usize, usize)>,
}

impl Default for CudaArgPacker {
    fn default() -> Self {
        Self::new()
    }
}

impl CudaArgPacker {
    /// Creates an empty argument packer.
    pub fn new() -> Self {
        Self {
            values: Vec::new(),
            misaligned: None,
        }
    }

    /// Fails with [`Error::MisalignedPointerArg`] if any pointer argument isn't
    /// [`KERNEL_POINTER_ALIGNMENT`]-aligned, which must be checked before `cuLaunchKernel`.
    fn check_pointer_alignment(&self) -> Result<()> {
        match self.misaligned {
            Some((index, address)) => Err(Error::MisalignedPointerArg { index, address }.into()),
            None => Ok(()),
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        self.values.push(bytes.to_vec());
    }

    /// Returns a `Vec` of `*mut c_void` pointers, one per argument, each
    /// pointing at the argument's value buffer. The caller must not outlive
    /// `self`.
    fn as_ptrs(&mut self) -> Vec<*mut core::ffi::c_void> {
        self.values
            .iter_mut()
            .map(|v| v.as_mut_ptr().cast())
            .collect()
    }
}

impl ArgVisitor for CudaArgPacker {
    fn visit_ptr(&mut self, ptr: *mut core::ffi::c_void) {
        let address = ptr as usize;
        if self.misaligned.is_none() && !address.is_multiple_of(KERNEL_POINTER_ALIGNMENT) {
            self.misaligned = Some((self.values.len(), address));
        }
        self.push_bytes(&address.to_ne_bytes());
    }
    fn visit_bool(&mut self, val: bool) {
        self.push_bytes(&[val as u8]);
    }
    fn visit_i8(&mut self, val: i8) {
        self.push_bytes(&val.to_ne_bytes());
    }
    fn visit_i16(&mut self, val: i16) {
        self.push_bytes(&val.to_ne_bytes());
    }
    fn visit_i32(&mut self, val: i32) {
        self.push_bytes(&val.to_ne_bytes());
    }
    fn visit_i64(&mut self, val: i64) {
        self.push_bytes(&val.to_ne_bytes());
    }
    fn visit_u8(&mut self, val: u8) {
        self.push_bytes(&[val]);
    }
    fn visit_u16(&mut self, val: u16) {
        self.push_bytes(&val.to_ne_bytes());
    }
    fn visit_u32(&mut self, val: u32) {
        self.push_bytes(&val.to_ne_bytes());
    }
    fn visit_u64(&mut self, val: u64) {
        self.push_bytes(&val.to_ne_bytes());
    }
    fn visit_f32(&mut self, val: f32) {
        self.push_bytes(&val.to_ne_bytes());
    }
    fn visit_f64(&mut self, val: f64) {
        self.push_bytes(&val.to_ne_bytes());
    }
}

/// A kernel launch's grid/block/cluster dimensions (in `(x, y, z)` order).
pub struct CudaLaunchConfig {
    /// Grid dimensions (number of blocks per dimension).
    pub grid: [u32; 3],
    /// Block dimensions (number of threads per block, per dimension).
    pub block: [u32; 3],
    /// Thread-block-cluster dimensions.
    pub cluster: [u32; 3],
}

impl LaunchConfig for CudaLaunchConfig {}

/// A CUDA device's static properties, read from `cudaGetDeviceProperties` at
/// [`CudaDevice::try_new`] time.
#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    /// The device's ordinal ID.
    pub id: i32,
    /// The device's name (e.g. `"NVIDIA GeForce RTX 5070"`).
    pub name: String,
    /// Compute capability major version.
    pub major: i32,
    /// Compute capability minor version.
    pub minor: i32,
    /// Number of streaming multiprocessors.
    pub multi_processor_count: i32,
    /// Total global memory, in bytes.
    pub total_global_mem: usize,
    /// Shared memory available per block, in bytes.
    pub shared_mem_per_block: usize,
    /// Number of 32-bit registers available per block.
    pub regs_per_block: i32,
    /// Warp size in threads.
    pub warp_size: i32,
    /// Maximum threads per block.
    pub max_threads_per_block: i32,
    /// Maximum resident threads per multiprocessor.
    pub max_threads_per_multi_processor: i32,
    /// Maximum resident blocks per multiprocessor.
    pub max_blocks_per_multi_processor: i32,
    /// Maximum block size, per dimension.
    pub max_threads_dim: [i32; 3],
    /// Maximum grid size, per dimension.
    pub max_grid_size: [i32; 3],
    /// Global memory bus width, in bits.
    pub memory_bus_width: i32,
    /// L2 cache size, in bytes.
    pub l2_cache_size: i32,
    /// Whether the device supports executing multiple kernels concurrently.
    pub concurrent_kernels: i32,
}

impl CudaDeviceInfo {
    /// Builds a `CudaDeviceInfo` from a raw `cudaDeviceProp`.
    pub fn new(id: i32, props: cuda::cudaDeviceProp) -> Self {
        let name = unsafe { std::ffi::CStr::from_ptr(props.name.as_ptr()) };
        let name = name.to_string_lossy().to_string();

        CudaDeviceInfo {
            id,
            name,
            major: props.major,
            minor: props.minor,
            multi_processor_count: props.multiProcessorCount,
            total_global_mem: props.totalGlobalMem,
            shared_mem_per_block: props.sharedMemPerBlock,
            regs_per_block: props.regsPerBlock,
            warp_size: props.warpSize,
            max_threads_per_block: props.maxThreadsPerBlock,
            max_threads_per_multi_processor: props.maxThreadsPerMultiProcessor,
            max_blocks_per_multi_processor: props.maxBlocksPerMultiProcessor,
            max_threads_dim: props.maxThreadsDim,
            max_grid_size: props.maxGridSize,
            memory_bus_width: props.memoryBusWidth,
            l2_cache_size: props.l2CacheSize,
            concurrent_kernels: props.concurrentKernels,
        }
    }
}
impl DeviceInfo for CudaDeviceInfo {
    type Id = i32;

    fn id(&self) -> Self::Id {
        self.id
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// An open CUDA device and its context. Destroys the context on drop.
#[derive(Debug, Clone)]
pub struct CudaDevice<'a> {
    /// The device's static properties.
    pub info: CudaDeviceInfo,
    // Retained for future device-property queries; only `context` is currently used for CUDA
    // API calls.
    #[allow(dead_code)]
    device: cuda::CUdevice,
    context: cuda::CUcontext,
    _unused: PhantomData<&'a ()>,
}

impl<'a> CudaDevice<'a> {
    /// Opens device `id`, creating a new CUDA context for it.
    pub fn try_new(id: i32) -> Result<Self> {
        let device_id = id;
        let mut device = cuda::CUdevice::default();
        let status = unsafe { cuda::cuDeviceGet(&mut device, device_id) };
        if status != cuda::cudaError_enum_CUDA_SUCCESS {
            return Err(Error::from_cuda_error(status).into());
        }

        let mut props = cuda::cudaDeviceProp::default();
        #[cfg(cuda_props_v2)]
        let status = unsafe { cuda::cudaGetDeviceProperties_v2(&mut props, device_id) };
        #[cfg(not(cuda_props_v2))]
        let status = unsafe { cuda::cudaGetDeviceProperties(&mut props, device_id) };
        if status != cuda::cudaError_enum_CUDA_SUCCESS {
            return Err(Error::from_cuda_error(status).into());
        }

        let info = CudaDeviceInfo::new(device_id, props);

        let mut context = cuda::CUcontext::default();
        let mut params = cuda::CUctxCreateParams::default();
        let flags = 0;
        let status = unsafe { cuda::cuCtxCreate_v4(&mut context, &mut params, flags, device) };
        if status != cuda::cudaError_enum_CUDA_SUCCESS {
            return Err(Error::from_cuda_error(status).into());
        }

        Ok(Self {
            device,
            context,
            info,
            _unused: PhantomData,
        })
    }

    /// This device's static properties.
    pub fn info(&self) -> &CudaDeviceInfo {
        &self.info
    }

    /// Makes this device's context the calling thread's current one.
    ///
    /// Allocations, module loads and launches all go to the current context, which
    /// `try_new` left as the last device opened. A model split across devices must
    /// switch to each one before touching it.
    pub fn make_current(&self) -> Result<()> {
        let status = unsafe { cuda::cuCtxSetCurrent(self.context) };
        if status != cuda::cudaError_enum_CUDA_SUCCESS {
            return Err(Error::from_cuda_error(status).into());
        }
        Ok(())
    }
}

/// Whether launches are timed: `TEENY_CUDA_LAUNCH_TIMING=1` prints, every 20000
/// launches, the mean host time packing arguments, setting the shared-memory
/// attribute and in `cuLaunchKernel`.
fn launch_timing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TEENY_CUDA_LAUNCH_TIMING").is_ok_and(|v| v == "1"))
}

fn record_launch(pack: std::time::Duration, attr: std::time::Duration, launch: std::time::Duration) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static N: AtomicU64 = AtomicU64::new(0);
    static NS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    for (slot, d) in NS.iter().zip([pack, attr, launch]) {
        slot.fetch_add(d.as_nanos() as u64, Relaxed);
    }
    let n = N.fetch_add(1, Relaxed) + 1;
    if n.is_multiple_of(20_000) {
        let us = |i: usize| NS[i].swap(0, Relaxed) as f64 / 20_000.0 / 1e3;
        eprintln!("cuda launch: pack {:.2} us, attribute {:.2} us, cuLaunchKernel {:.2} us", us(0), us(1), us(2));
    }
}

/// Whether every launch waits for its kernel: `TEENY_CUDA_SYNC=1`, for debugging.
fn sync_every_launch() -> bool {
    static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SYNC.get_or_init(|| std::env::var("TEENY_CUDA_SYNC").is_ok_and(|v| v == "1"))
}

/// Waits for everything queued in the calling thread's current context.
///
/// Needed before work in another context reads what this one's kernels write: the
/// default stream orders a context's own launches and copies, not another's.
pub fn synchronize() -> Result<()> {
    let status = unsafe { cuda::cuCtxSynchronize() };
    if status != cuda::cudaError_enum_CUDA_SUCCESS {
        return Err(Error::from_cuda_error(status).into());
    }
    Ok(())
}

/// The calling thread's current context, as a number: what a cache of loaded
/// modules keys on, since a module loaded in one context cannot launch in another.
///
/// The context's unique id, not its handle: a context destroyed and another created
/// can share an address, and a module cached for the first then fails to launch in
/// the second with "invalid resource handle".
pub fn current_context_key() -> usize {
    let mut ctx = cuda::CUcontext::default();
    let mut id: u64 = 0;
    // A failure leaves the id 0, which keys the same as having no context.
    unsafe {
        if cuda::cuCtxGetCurrent(&mut ctx) == cuda::cudaError_enum_CUDA_SUCCESS && !ctx.is_null() {
            cuda::cuCtxGetId(ctx, &mut id);
        }
    }
    id as usize
}

impl<'a> Drop for CudaDevice<'a> {
    fn drop(&mut self) {
        let result = unsafe { cuda::cuCtxDestroy_v2(self.context) };
        if result != cuda::cudaError_enum_CUDA_SUCCESS {
            // just log, we can't do anything about it
            eprintln!("Failed to destroy CUDA context: {}", result);
        }
    }
}

impl CudaDevice<'_> {
    /// Raise the per-function dynamic shared-memory ceiling when Triton asks for
    /// more than the default 48 KiB carveout.
    ///
    /// Without this, `cuLaunchKernel` returns `CUDA_ERROR_INVALID_ARGUMENT` for
    /// kernels whose `meta:shared` is in (48 KiB, opt-in max] — e.g.
    /// `conv2d_bn_silu_gemm` at 128×128 tiles (~64 KiB) on sm_120. Tiles that
    /// still exceed the device opt-in max (~99 KiB on RTX 5070) must be capped
    /// at compile/dispatch time instead.
    pub(crate) fn ensure_dynamic_shared(
        function: cuda::CUfunction,
        shared_bytes: u32,
    ) -> Result<()> {
        if shared_bytes == 0 {
            return Ok(());
        }
        let status = unsafe {
            cuda::cuFuncSetAttribute(
                function,
                cuda::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                shared_bytes as i32,
            )
        };
        if status != cuda::cudaError_enum_CUDA_SUCCESS {
            return Err(Error::from_cuda_error(status).into());
        }
        Ok(())
    }
}

impl<'a> Device<'a> for CudaDevice<'a> {
    type Buffer<N: Num> = CudaBuffer<'a, N>;
    type Program<K: teeny_core::device::program::Kernel> = CudaProgram<'a, K>;
    type LaunchConfig = CudaLaunchConfig;

    fn buffer<N: Num>(&self, count: usize) -> teeny_core::errors::Result<Self::Buffer<N>> {
        CudaBuffer::try_new(count)
    }

    fn launch<K: Kernel>(
        &self,
        program: &Self::Program<K>,
        cfg: &Self::LaunchConfig,
        args: K::Args<'a>,
    ) -> teeny_core::errors::Result<()> {
        let timing = launch_timing();
        let t0 = timing.then(std::time::Instant::now);
        let mut packer = CudaArgPacker::new();
        args.visit_args(&mut packer);
        packer.check_pointer_alignment()?;

        // A step graph is recording: keep the launch as data for it.
        if graph::recording() {
            anyhow::ensure!(
                program.metadata.global_scratch_size == 0,
                "a kernel that needs a scratch pad cannot be part of a step graph"
            );
            Self::ensure_dynamic_shared(program.function, program.metadata.shared)?;
            packer.visit_ptr(std::ptr::null_mut());
            packer.visit_ptr(std::ptr::null_mut());
            graph::record(graph::Work::Kernel {
                func: program.function as usize,
                grid: cfg.grid,
                block: cfg.block,
                shared: program.metadata.shared,
                args: packer.values,
            });
            return Ok(());
        }

        // Allocate global scratch memory for TMA descriptors if the kernel requires it.
        // Total scratch = per-CTA scratch * number of CTAs in the launch grid.
        let num_ctas = (cfg.grid[0] * cfg.grid[1] * cfg.grid[2]) as u64;
        let scratch_total = program.metadata.global_scratch_size * num_ctas;
        let mut scratch_ptr: cuda::CUdeviceptr = 0;
        if scratch_total > 0 {
            // cuMemAlloc_v2 guarantees 256-byte alignment, which satisfies Triton's
            // scratch alignment requirement (typically 128 bytes).
            let alloc_status =
                unsafe { cuda::cuMemAlloc_v2(&mut scratch_ptr, scratch_total as usize) };
            if alloc_status != cuda::cudaError_enum_CUDA_SUCCESS {
                return Err(Error::from_cuda_error(alloc_status).into());
            }
            // Zero-initialize the scratch pad so TMA descriptors start in a clean state.
            unsafe { cuda::cuMemsetD8_v2(scratch_ptr, 0, scratch_total as usize) };
        }

        // Trailing Triton kernel parameters: global scratch pad + profile scratch pad.
        packer.visit_ptr(scratch_ptr as *mut std::ffi::c_void); // global scratch pad
        packer.visit_ptr(std::ptr::null_mut()); // profile scratch pad (unused)
        // Build the pointer array while `packer` is still alive — both must
        // remain live for the entire duration of `cuLaunchKernel`.
        let mut ptrs = packer.as_ptrs();

        let t1 = timing.then(std::time::Instant::now);
        Self::ensure_dynamic_shared(program.function, program.metadata.shared)?;
        let t2 = timing.then(std::time::Instant::now);

        let status = unsafe {
            cuda::cuLaunchKernel(
                program.function,
                cfg.grid[0],
                cfg.grid[1],
                cfg.grid[2],
                cfg.block[0],
                cfg.block[1],
                cfg.block[2],
                program.metadata.shared, // dynamic shared memory required by Triton kernel
                graph::current_stream(), // the default stream, or a step graph's capture
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(), // extra
            )
        };
        if let (Some(t0), Some(t1), Some(t2)) = (t0, t1, t2) {
            record_launch(t1 - t0, t2 - t1, t2.elapsed());
        }

        if status != cuda::cudaError_enum_CUDA_SUCCESS {
            return Err(Error::from_cuda_error(status).into());
        }

        // `cuLaunchKernel` returns immediately; the kernel runs asynchronously, in
        // order with everything else on the legacy default stream, and every copy to
        // the host waits for it. So waiting here is only needed before freeing the
        // launch's scratch pad, or with TEENY_CUDA_SYNC=1, which makes a GPU-side
        // fault (bad pointer, out-of-bounds access) surface at the launch that caused
        // it rather than at the next copy.
        //
        // A model of thousands of small launches a token spent most of its time in
        // these waits: the GPU idled while the host packed the next launch.
        if scratch_ptr != 0 || (sync_every_launch() && graph::current_stream().is_null()) {
            let sync_status = unsafe { cuda::cuCtxSynchronize() };
            if scratch_ptr != 0 {
                unsafe { cuda::cuMemFree_v2(scratch_ptr) };
            }
            if sync_status != cuda::cudaError_enum_CUDA_SUCCESS {
                return Err(Error::from_cuda_error(sync_status).into());
            }
        }

        Ok(())
    }
}

impl<'a> CudaDevice<'a> {
    /// Launch a kernel on the given stream without allocating scratch or
    /// synchronising. Used during CUDA graph capture: the caller must have
    /// already appended the global-scratch-pad and profile-scratch-pad pointers
    /// to `packer` before calling this.
    pub(crate) fn launch_on_stream<K: Kernel>(
        &self,
        program: &CudaProgram<'_, K>,
        cfg: &CudaLaunchConfig,
        packer: &mut CudaArgPacker,
        stream: cuda::CUstream,
    ) -> Result<()> {
        packer.check_pointer_alignment()?;
        let mut ptrs = packer.as_ptrs();
        Self::ensure_dynamic_shared(program.function, program.metadata.shared)?;
        let status = unsafe {
            cuda::cuLaunchKernel(
                program.function,
                cfg.grid[0],
                cfg.grid[1],
                cfg.grid[2],
                cfg.block[0],
                cfg.block[1],
                cfg.block[2],
                program.metadata.shared,
                stream,
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if status != cuda::cudaError_enum_CUDA_SUCCESS {
            Err(Error::from_cuda_error(status).into())
        } else {
            Ok(())
        }
    }

    /// Launch a pre-loaded kernel using a dynamically-built arg list.
    ///
    /// Use this instead of `launch` when the kernel type is erased (e.g. in
    /// `LoadedModel::forward`) and arguments are packed by `CudaArgPacker`
    /// via a `RuntimeOp` rather than a static `Kernel::Args` tuple.
    pub fn launch_with_packer<K: Kernel>(
        &self,
        program: &CudaProgram<'_, K>,
        cfg: &CudaLaunchConfig,
        packer: &mut CudaArgPacker,
    ) -> Result<()> {
        packer.check_pointer_alignment()?;
        let num_ctas = (cfg.grid[0] * cfg.grid[1] * cfg.grid[2]) as u64;
        let scratch_total = program.metadata.global_scratch_size * num_ctas;
        let mut scratch_ptr: cuda::CUdeviceptr = 0;
        if scratch_total > 0 {
            let alloc_status =
                unsafe { cuda::cuMemAlloc_v2(&mut scratch_ptr, scratch_total as usize) };
            if alloc_status != cuda::cudaError_enum_CUDA_SUCCESS {
                return Err(Error::from_cuda_error(alloc_status).into());
            }
            unsafe { cuda::cuMemsetD8_v2(scratch_ptr, 0, scratch_total as usize) };
        }

        packer.visit_ptr(scratch_ptr as *mut std::ffi::c_void);
        packer.visit_ptr(std::ptr::null_mut());
        let mut ptrs = packer.as_ptrs();

        Self::ensure_dynamic_shared(program.function, program.metadata.shared)?;

        let status = unsafe {
            cuda::cuLaunchKernel(
                program.function,
                cfg.grid[0],
                cfg.grid[1],
                cfg.grid[2],
                cfg.block[0],
                cfg.block[1],
                cfg.block[2],
                program.metadata.shared,
                std::ptr::null_mut(),
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };

        if status != cuda::cudaError_enum_CUDA_SUCCESS {
            if scratch_ptr != 0 {
                unsafe { cuda::cuMemFree_v2(scratch_ptr) };
            }
            return Err(Error::from_cuda_error(status).into());
        }

        let sync_status = unsafe { cuda::cuCtxSynchronize() };
        if scratch_ptr != 0 {
            unsafe { cuda::cuMemFree_v2(scratch_ptr) };
        }

        if sync_status != cuda::cudaError_enum_CUDA_SUCCESS {
            return Err(Error::from_cuda_error(sync_status).into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed(args: &[usize]) -> CudaArgPacker {
        let mut packer = CudaArgPacker::new();
        packer.visit_i32(7);
        for &address in args {
            packer.visit_ptr(address as *mut core::ffi::c_void);
        }
        packer
    }

    #[test]
    fn test_aligned_and_null_pointers_pass() {
        assert!(
            packed(&[0, 0x7f00_0000, 0x7f00_0010])
                .check_pointer_alignment()
                .is_ok()
        );
    }

    #[test]
    fn test_first_misaligned_pointer_is_reported_with_its_index() {
        let err = packed(&[0x7f00_0000, 0x7f00_0004, 0x7f00_0008])
            .check_pointer_alignment()
            .expect_err("0x7f000004 is not 16-byte aligned");
        match err.downcast_ref::<Error>() {
            Some(Error::MisalignedPointerArg { index, address }) => {
                assert_eq!((*index, *address), (2, 0x7f00_0004));
            }
            other => panic!("expected MisalignedPointerArg, got {other:?}"),
        }
    }
}
