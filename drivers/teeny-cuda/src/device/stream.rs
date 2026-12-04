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

//! A CUDA stream whose work can be recorded as a CUDA graph and replayed.
//!
//! Everything on a [`CudaStream`] is asynchronous: launches do not synchronise and
//! allocate nothing, so the same calls work while the stream is being captured. That is
//! the difference from [`crate::device::CudaDevice`]'s `launch`, which allocates the
//! kernel's global scratch and synchronises the context after every kernel, both of
//! which a capture refuses.

use teeny_core::device::program::{ArgVisitor, Kernel, KernelArgs};

use crate::{
    cuda,
    device::{CudaArgPacker, CudaDevice, CudaLaunchConfig, mem::DevicePtr, program::CudaProgram},
    errors::{Error, Result},
};

fn check(status: cuda::CUresult, what: &str) -> Result<()> {
    if status == cuda::cudaError_enum_CUDA_SUCCESS {
        Ok(())
    } else {
        Err(anyhow::Error::from(Error::from_cuda_error(status)).context(what.to_string()))
    }
}

/// A CUDA stream, owned: destroyed on drop.
pub struct CudaStream {
    stream: cuda::CUstream,
    capturing: bool,
}

impl CudaStream {
    /// Creates a stream in the current context.
    pub fn new() -> Result<Self> {
        let mut stream: cuda::CUstream = std::ptr::null_mut();
        check(
            unsafe { cuda::cuStreamCreate(&mut stream, 0) },
            "cuStreamCreate",
        )?;
        Ok(Self {
            stream,
            capturing: false,
        })
    }

    /// Global scratch, in bytes, that `program` needs for a launch over `cfg`'s grid:
    /// what [`Self::launch`] must be given. Zero for most kernels.
    pub fn scratch_bytes<K: Kernel>(program: &CudaProgram<'_, K>, cfg: &CudaLaunchConfig) -> usize {
        let ctas = cfg.grid.iter().map(|&g| g as u64).product::<u64>();
        (program.metadata.global_scratch_size * ctas) as usize
    }

    /// Starts recording everything issued on this stream into a graph, rather than
    /// running it. [`Self::end_capture`] returns the graph.
    ///
    /// The capture is thread-local: only this thread is barred from calls that are
    /// unsafe during a capture, such as allocating, so other threads (other tests, in
    /// one process) carry on.
    pub fn begin_capture(&mut self) -> Result<()> {
        check(
            unsafe {
                cuda::cuStreamBeginCapture_v2(
                    self.stream,
                    cuda::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            },
            "cuStreamBeginCapture",
        )?;
        self.capturing = true;
        Ok(())
    }

    /// Stops recording and instantiates what was recorded, ready to [`CudaGraphExec::launch`].
    pub fn end_capture(&mut self) -> Result<CudaGraphExec> {
        self.capturing = false;
        let mut graph: cuda::CUgraph = std::ptr::null_mut();
        let ended = unsafe { cuda::cuStreamEndCapture(self.stream, &mut graph) };
        if ended != cuda::cudaError_enum_CUDA_SUCCESS {
            if !graph.is_null() {
                unsafe { cuda::cuGraphDestroy(graph) };
            }
            check(ended, "cuStreamEndCapture")?;
        }
        let mut exec: cuda::CUgraphExec = std::ptr::null_mut();
        let instantiated = unsafe { cuda::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        unsafe { cuda::cuGraphDestroy(graph) };
        check(instantiated, "cuGraphInstantiateWithFlags")?;
        Ok(CudaGraphExec { exec })
    }

    /// Ends a capture that failed part-way, discarding what it recorded. A no-op when
    /// the stream is not capturing.
    pub fn abandon_capture(&mut self) {
        if !self.capturing {
            return;
        }
        self.capturing = false;
        let mut graph: cuda::CUgraph = std::ptr::null_mut();
        unsafe {
            cuda::cuStreamEndCapture(self.stream, &mut graph);
            if !graph.is_null() {
                cuda::cuGraphDestroy(graph);
            }
        }
    }

    /// Launches `program` on this stream without waiting for it.
    ///
    /// `scratch` is the kernel's global scratch, at least [`Self::scratch_bytes`] long,
    /// or null when that is zero; the caller zeroes it first (with [`Self::memset_d8`])
    /// if the kernel needs it clean, as Triton's TMA descriptors do.
    pub fn launch<K: Kernel>(
        &self,
        program: &CudaProgram<'_, K>,
        cfg: &CudaLaunchConfig,
        args: &impl KernelArgs,
        scratch: DevicePtr,
    ) -> Result<()> {
        let mut packer = CudaArgPacker::new();
        args.visit_args(&mut packer);
        // Triton's trailing parameters: the global scratch pad, then the profile one.
        packer.visit_ptr(scratch as *mut core::ffi::c_void);
        packer.visit_ptr(std::ptr::null_mut());
        CudaDevice::launch_on_stream_raw(program, cfg, &mut packer, self.stream)
    }

    /// Sets `bytes` bytes at `dst` to `value`, in stream order.
    pub fn memset_d8(&self, dst: DevicePtr, value: u8, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        check(
            unsafe { cuda::cuMemsetD8Async(dst, value, bytes, self.stream) },
            "cuMemsetD8Async",
        )
    }

    /// Copies `height` rows of `width` bytes from `src`, whose rows start `src_pitch`
    /// bytes apart, to `dst`, whose rows start `dst_pitch` bytes apart, in stream order.
    pub fn copy_2d(
        &self,
        src: DevicePtr,
        src_pitch: usize,
        dst: DevicePtr,
        dst_pitch: usize,
        width: usize,
        height: usize,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let params = cuda::CUDA_MEMCPY2D {
            srcMemoryType: cuda::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
            srcDevice: src,
            srcPitch: src_pitch,
            dstMemoryType: cuda::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
            dstDevice: dst,
            dstPitch: dst_pitch,
            WidthInBytes: width,
            Height: height,
            ..Default::default()
        };
        check(
            unsafe { cuda::cuMemcpy2DAsync_v2(&params, self.stream) },
            "cuMemcpy2DAsync",
        )
    }

    /// Waits for everything issued on this stream to finish.
    pub fn synchronize(&self) -> Result<()> {
        check(
            unsafe { cuda::cuStreamSynchronize(self.stream) },
            "cuStreamSynchronize",
        )
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        self.abandon_capture();
        unsafe { cuda::cuStreamDestroy_v2(self.stream) };
    }
}

/// A captured CUDA graph, instantiated: destroyed on drop.
pub struct CudaGraphExec {
    exec: cuda::CUgraphExec,
}

impl CudaGraphExec {
    /// Replays the graph on `stream`, without waiting for it.
    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        check(
            unsafe { cuda::cuGraphLaunch(self.exec, stream.stream) },
            "cuGraphLaunch",
        )
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        unsafe { cuda::cuGraphExecDestroy(self.exec) };
    }
}
