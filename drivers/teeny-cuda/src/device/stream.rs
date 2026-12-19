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

// ---------------------------------------------------------------------------
// Inline PTX for GPU-side f32 gradient accumulation: dst[i] += src[i]
// ---------------------------------------------------------------------------

#[cfg(feature = "training")]
const GRAD_ACCUM_F32_PTX: &[u8] = b"\
// meta:name=grad_accum_f32\n\
// meta:num_warps=4\n\
.version 7.0\n\
.target sm_60\n\
.address_size 64\n\
\n\
.visible .entry grad_accum_f32(\n\
    .param .u64 param0,\n\
    .param .u64 param1,\n\
    .param .u32 param2,\n\
    .param .u64 param3,\n\
    .param .u64 param4\n\
)\n\
{\n\
    .reg .pred %p0;\n\
    .reg .u32 %r<5>;\n\
    .reg .u64 %rd<5>;\n\
    .reg .f32 %f<3>;\n\
    ld.param.u64 %rd0, [param0];\n\
    ld.param.u64 %rd1, [param1];\n\
    ld.param.u32 %r0,  [param2];\n\
    mov.u32 %r1, %ctaid.x;\n\
    mov.u32 %r2, %ntid.x;\n\
    mov.u32 %r3, %tid.x;\n\
    mad.lo.u32 %r4, %r1, %r2, %r3;\n\
    setp.ge.u32 %p0, %r4, %r0;\n\
    @%p0 bra $L__return;\n\
    mul.wide.u32 %rd2, %r4, 4;\n\
    add.u64 %rd3, %rd0, %rd2;\n\
    add.u64 %rd4, %rd1, %rd2;\n\
    ld.global.f32 %f0, [%rd3];\n\
    ld.global.f32 %f1, [%rd4];\n\
    add.f32 %f2, %f0, %f1;\n\
    st.global.f32 [%rd3], %f2;\n\
$L__return:\n\
    ret;\n\
}\n\
";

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
    /// The graph node of each kernel launched through the [`Stream`] trait in the capture
    /// under way.
    ///
    /// [`Stream`]: teeny_core::device::stream::Stream
    launched: std::cell::RefCell<Vec<cuda::CUgraphNode>>,
    /// The `dst += src` kernel behind `add_f32`, loaded on first use.
    #[cfg(feature = "training")]
    accumulate: std::cell::OnceCell<CudaProgram<'static, crate::device::program::ErasedKernel>>,
}

impl CudaStream {
    /// A stream in the current context, which synchronises with the legacy default stream:
    /// a copy issued there is ordered before work issued here, and the reverse.
    pub fn try_new() -> Result<Self> {
        let mut stream: cuda::CUstream = std::ptr::null_mut();
        check(
            unsafe { cuda::cuStreamCreate(&mut stream, 0) },
            "cuStreamCreate",
        )?;
        Ok(Self {
            stream,
            capturing: false,
            launched: std::cell::RefCell::default(),
            #[cfg(feature = "training")]
            accumulate: std::cell::OnceCell::new(),
        })
    }

    /// The raw handle.
    pub(crate) fn raw(&self) -> cuda::CUstream {
        self.stream
    }

    /// Launches `program` on this stream, without scratch: for a launch recorded into a graph,
    /// which can't allocate. Refuses a kernel that needs global scratch (TMA descriptors).
    pub fn launch_unscratched<K: Kernel>(
        &self,
        program: &CudaProgram<'_, K>,
        cfg: &CudaLaunchConfig,
        args: K::Args<'_>,
    ) -> Result<()> {
        if program.metadata.global_scratch_size > 0 {
            return Err(anyhow::anyhow!(
                "the kernel needs {} bytes of global scratch per CTA, which a launch without \
                 scratch can't give",
                program.metadata.global_scratch_size
            ));
        }
        let mut packer = CudaArgPacker::new();
        args.visit_args(&mut packer);
        packer.visit_ptr(std::ptr::null_mut());
        packer.visit_ptr(std::ptr::null_mut());
        CudaDevice::launch_on_stream_raw(program, cfg, &mut packer, self.stream)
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
        self.launched.get_mut().clear();
        Ok(())
    }

    /// The graph node the last call on this stream recorded.
    fn last_recorded(&self) -> Result<cuda::CUgraphNode> {
        let mut status = 0;
        let mut nodes: *const cuda::CUgraphNode = std::ptr::null();
        let mut count = 0usize;
        // SAFETY: every out-pointer is live or null, as the call allows. The nodes belong to
        // the stream and are read before anything else is issued on it.
        let last = unsafe {
            #[cfg(cuda_capture_info_v3)]
            let found = cuda::cuStreamGetCaptureInfo_v3(
                self.stream,
                &mut status,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut nodes,
                std::ptr::null_mut(),
                &mut count,
            );
            #[cfg(not(cuda_capture_info_v3))]
            let found = cuda::cuStreamGetCaptureInfo_v2(
                self.stream,
                &mut status,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut nodes,
                &mut count,
            );
            check(found, "cuStreamGetCaptureInfo")?;
            (count == 1 && !nodes.is_null()).then(|| *nodes)
        };
        last.ok_or_else(|| {
            anyhow::anyhow!(
                "a launch recorded on a stream left {count} graph nodes for the next to follow, \
                 not its own"
            )
        })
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
        if instantiated != cuda::cudaError_enum_CUDA_SUCCESS {
            unsafe { cuda::cuGraphDestroy(graph) };
            check(instantiated, "cuGraphInstantiateWithFlags")?;
        }
        Ok(CudaGraphExec {
            exec,
            graph,
            launches: self.launched.take(),
        })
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
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        self.abandon_capture();
        unsafe { cuda::cuStreamDestroy_v2(self.stream) };
    }
}

impl<'a> teeny_core::device::stream::Stream<'a> for CudaStream {
    type Device = CudaDevice<'a>;
    type Recording = CudaGraphExec;
    const RECORDS: bool = true;

    /// A stream in the current context. It synchronises with the legacy default stream, so
    /// a plain host-to-device copy is ordered before work issued here.
    fn new(_device: &CudaDevice<'a>) -> Result<Self> {
        Self::try_new()
    }

    fn begin(&mut self) -> Result<()> {
        self.begin_capture()
    }

    fn end(&mut self) -> Result<CudaGraphExec> {
        self.end_capture()
    }

    fn abandon(&mut self) {
        self.abandon_capture();
    }

    fn launch<K: Kernel>(
        &self,
        _device: &CudaDevice<'a>,
        program: &CudaProgram<'a, K>,
        cfg: &CudaLaunchConfig,
        args: K::Args<'a>,
        scratch: teeny_core::model::RawPtr,
    ) -> Result<()> {
        let mut packer = CudaArgPacker::new();
        args.visit_args(&mut packer);
        // Triton's trailing parameters: the global scratch pad, then the profile one.
        packer.visit_ptr(scratch);
        packer.visit_ptr(std::ptr::null_mut());
        CudaDevice::launch_on_stream_raw(program, cfg, &mut packer, self.stream)?;
        if self.capturing {
            let node = self.last_recorded()?;
            self.launched.borrow_mut().push(node);
        }
        Ok(())
    }

    fn set_launch_args<K: Kernel>(
        &self,
        recording: &CudaGraphExec,
        launch: usize,
        program: &CudaProgram<'a, K>,
        cfg: &CudaLaunchConfig,
        args: K::Args<'a>,
        scratch: teeny_core::model::RawPtr,
    ) -> Result<()> {
        let &node = recording.launches.get(launch).ok_or_else(|| {
            anyhow::anyhow!(
                "the graph recorded {} launches, so it has no launch {launch}",
                recording.launches.len()
            )
        })?;
        let mut packer = CudaArgPacker::new();
        args.visit_args(&mut packer);
        packer.visit_ptr(scratch);
        packer.visit_ptr(std::ptr::null_mut());
        packer.check_pointer_alignment()?;
        let mut ptrs = packer.as_ptrs();
        let params = cuda::CUDA_KERNEL_NODE_PARAMS {
            func: program.function,
            gridDimX: cfg.grid[0],
            gridDimY: cfg.grid[1],
            gridDimZ: cfg.grid[2],
            blockDimX: cfg.block[0],
            blockDimY: cfg.block[1],
            blockDimZ: cfg.block[2],
            sharedMemBytes: program.metadata.shared,
            kernelParams: ptrs.as_mut_ptr(),
            extra: std::ptr::null_mut(),
            kern: std::ptr::null_mut(),
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: the node is one of the graph `exec` was instantiated from, which the
        // recording keeps, and CUDA copies the arguments before it returns.
        check(
            unsafe { cuda::cuGraphExecKernelNodeSetParams_v2(recording.exec, node, &params) },
            "cuGraphExecKernelNodeSetParams",
        )
    }

    fn zero(&self, dst: teeny_core::model::RawPtr, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        check(
            unsafe { cuda::cuMemsetD8Async(dst as DevicePtr, 0, bytes, self.stream) },
            "cuMemsetD8Async",
        )
    }

    fn copy_2d(
        &self,
        src: teeny_core::model::RawPtr,
        src_pitch: usize,
        dst: teeny_core::model::RawPtr,
        dst_pitch: usize,
        width: usize,
        height: usize,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let params = cuda::CUDA_MEMCPY2D {
            srcMemoryType: cuda::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
            srcDevice: src as DevicePtr,
            srcPitch: src_pitch,
            dstMemoryType: cuda::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
            dstDevice: dst as DevicePtr,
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

    /// Launches a `dst += src` kernel: how a gradient that reaches a node along two paths
    /// is summed.
    #[cfg(feature = "training")]
    fn add_f32(
        &self,
        dst: teeny_core::model::RawPtr,
        src: teeny_core::model::RawPtr,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let program = match self.accumulate.get() {
            Some(p) => p,
            None => {
                let p = CudaProgram::try_from_ptx(GRAD_ACCUM_F32_PTX)?;
                self.accumulate.get_or_init(|| p)
            }
        };
        let threads = program.metadata.threads_per_block();
        let cfg = CudaLaunchConfig {
            grid: [n.div_ceil(threads as usize) as u32, 1, 1],
            block: [threads, 1, 1],
            cluster: [1, 1, 1],
        };
        let mut packer = CudaArgPacker::new();
        packer.visit_ptr(dst);
        packer.visit_ptr(src);
        packer.visit_i32(n as i32);
        // The kernel's trailing scratch parameters, unused.
        packer.visit_ptr(std::ptr::null_mut());
        packer.visit_ptr(std::ptr::null_mut());
        CudaDevice::launch_on_stream_raw(program, &cfg, &mut packer, self.stream)
    }

    fn replay(&self, recording: &CudaGraphExec) -> Result<()> {
        recording.launch(self)
    }

    fn synchronize(&self) -> Result<()> {
        check(
            unsafe { cuda::cuStreamSynchronize(self.stream) },
            "cuStreamSynchronize",
        )
    }
}

/// A captured CUDA graph, instantiated: destroyed on drop.
pub struct CudaGraphExec {
    exec: cuda::CUgraphExec,
    /// The graph `exec` was instantiated from, whose nodes name the launches to change.
    graph: cuda::CUgraph,
    /// The node of each kernel launched through the [`Stream`] trait, in order.
    ///
    /// [`Stream`]: teeny_core::device::stream::Stream
    launches: Vec<cuda::CUgraphNode>,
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
        unsafe {
            cuda::cuGraphExecDestroy(self.exec);
            cuda::cuGraphDestroy(self.graph);
        }
    }
}
