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

//! A step's work kept as a CUDA graph and launched in one call.
//!
//! A decoded token is a couple of thousand small launches, copies and fills, each a
//! few microseconds of driver time on the host: more, on two consumer GPUs, than the
//! GPUs take to run them. [`StepGraph`] runs them as one graph instead.
//!
//! Between [`StepGraph::begin`] and [`StepGraph::end_and_launch`] this thread's
//! launches, device copies and fills are **recorded as data** ([`Work`]) rather than
//! sent to the driver. At the end the list is compared with the last step's: a step
//! differs from the one before only in some arguments (a cache offset, the sequence
//! length), so the nodes whose work changed are patched in the instantiated graph
//! and it is launched again. Only when the work has a different shape (another
//! kernel, another count) is it captured and instantiated afresh.
//!
//! Recapturing every step instead cost the host about as much as the GPUs' work: a
//! capture of every launch, then an update that compared every node.

use std::cell::{Cell, RefCell};

use crate::cuda;
use crate::errors::{Error, Result};

thread_local! {
    /// The stream this thread's launches, copies and fills go to: null, the default
    /// stream, unless a [`StepGraph`] is recording.
    static STREAM: Cell<cuda::CUstream> = const { Cell::new(std::ptr::null_mut()) };
    /// The stream work goes to outside a recording ([`use_stream`]): null, the default
    /// stream, unless the caller chose its own.
    static BASE: Cell<cuda::CUstream> = const { Cell::new(std::ptr::null_mut()) };
    /// The work a [`StepGraph`] is recording, if one is.
    static RECORD: RefCell<Option<Vec<Work>>> = const { RefCell::new(None) };
}

/// A CUDA stream handle, as [`new_stream`] makes.
pub type Stream = cuda::CUstream;

/// The stream this thread's work goes to now.
pub fn current_stream() -> cuda::CUstream {
    STREAM.with(Cell::get)
}

/// Sends this thread's work outside recordings to `stream` (null: the default stream),
/// which must be of the current context: a caller with a stream per device keeps each
/// device's work in issue order without the default stream's implicit waits.
pub fn use_stream(stream: cuda::CUstream) {
    BASE.with(|b| b.set(stream));
    if !recording() {
        STREAM.with(|s| s.set(stream));
    }
}

/// A new blocking stream (ordered with the default stream) in the current context.
pub fn new_stream() -> Result<cuda::CUstream> {
    let mut stream: cuda::CUstream = std::ptr::null_mut();
    check(unsafe { cuda::cuStreamCreate(&mut stream, 0) })?;
    Ok(stream)
}

/// Destroys a stream from [`new_stream`], its context current.
///
/// # Safety
/// Nothing may use `stream` afterwards.
pub unsafe fn destroy_stream(stream: cuda::CUstream) {
    unsafe { cuda::cuStreamDestroy_v2(stream) };
}

/// Whether this thread's launches, copies and fills are being recorded by a
/// [`StepGraph`] rather than run.
pub(crate) fn recording() -> bool {
    RECORD.with(|r| r.borrow().is_some())
}

/// Adds `work` to the recording; see [`recording`].
pub(crate) fn record(work: Work) {
    RECORD.with(|r| {
        if let Some(list) = r.borrow_mut().as_mut() {
            list.push(work);
        }
    });
}

/// One unit of a step's work, as the driver call that would run it.
#[derive(Clone, PartialEq)]
pub(crate) enum Work {
    /// `cuLaunchKernel`, with each argument's bytes.
    Kernel {
        func: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        args: Vec<Vec<u8>>,
    },
    /// `cuMemsetD32Async` of zeros.
    Fill {
        dst: cuda::CUdeviceptr,
        words: usize,
    },
    /// `cuMemcpyAsync` between device allocations.
    Copy {
        dst: cuda::CUdeviceptr,
        src: cuda::CUdeviceptr,
        bytes: usize,
    },
    /// `cuMemcpy2DAsync` between device allocations.
    Copy2d {
        dst: cuda::CUdeviceptr,
        dst_pitch: usize,
        src: cuda::CUdeviceptr,
        src_pitch: usize,
        width: usize,
        rows: usize,
    },
}

impl Work {
    /// Whether a node made for `self` can be patched to do `other`: the same kind of
    /// node, and for a kernel the same function.
    fn same_node(&self, other: &Work) -> bool {
        match (self, other) {
            (Work::Kernel { func: a, .. }, Work::Kernel { func: b, .. }) => a == b,
            (Work::Fill { .. }, Work::Fill { .. })
            | (Work::Copy { .. }, Work::Copy { .. })
            | (Work::Copy2d { .. }, Work::Copy2d { .. }) => true,
            _ => false,
        }
    }

    /// Queues the work on `stream`, as the call it was recorded from would have.
    fn issue(&self, stream: cuda::CUstream) -> Result<()> {
        match self {
            Work::Kernel {
                func,
                grid,
                block,
                shared,
                args,
            } => {
                let mut ptrs = arg_ptrs(args);
                check(unsafe {
                    cuda::cuLaunchKernel(
                        *func as cuda::CUfunction,
                        grid[0],
                        grid[1],
                        grid[2],
                        block[0],
                        block[1],
                        block[2],
                        *shared,
                        stream,
                        ptrs.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                })
            }
            Work::Fill { dst, words } => {
                check(unsafe { cuda::cuMemsetD32Async(*dst, 0, *words, stream) })
            }
            Work::Copy { dst, src, bytes } => {
                check(unsafe { cuda::cuMemcpyAsync(*dst, *src, *bytes, stream) })
            }
            Work::Copy2d { .. } => {
                let p = self.copy2d_params();
                check(unsafe { cuda::cuMemcpy2DAsync_v2(&p, stream) })
            }
        }
    }

    fn copy2d_params(&self) -> cuda::CUDA_MEMCPY2D {
        let Work::Copy2d {
            dst,
            dst_pitch,
            src,
            src_pitch,
            width,
            rows,
        } = *self
        else {
            unreachable!("copy2d_params of another kind of work")
        };
        cuda::CUDA_MEMCPY2D {
            srcMemoryType: cuda::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
            srcDevice: src,
            srcPitch: src_pitch,
            dstMemoryType: cuda::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
            dstDevice: dst,
            dstPitch: dst_pitch,
            WidthInBytes: width,
            Height: rows,
            ..Default::default()
        }
    }

    /// Patches `node` of `exec`, made for work of the same kind, to do this work.
    /// `copy` is the node's own copy parameters, for a copy: only the addresses and
    /// extents change, so whatever the capture chose for the rest stays.
    fn patch(
        &self,
        exec: cuda::CUgraphExec,
        node: cuda::CUgraphNode,
        copy: Option<&cuda::CUDA_MEMCPY3D>,
        ctx: cuda::CUcontext,
    ) -> Result<()> {
        match self {
            Work::Kernel {
                func,
                grid,
                block,
                shared,
                args,
            } => {
                let mut ptrs = arg_ptrs(args);
                let p = cuda::CUDA_KERNEL_NODE_PARAMS {
                    func: *func as cuda::CUfunction,
                    gridDimX: grid[0],
                    gridDimY: grid[1],
                    gridDimZ: grid[2],
                    blockDimX: block[0],
                    blockDimY: block[1],
                    blockDimZ: block[2],
                    sharedMemBytes: *shared,
                    kernelParams: ptrs.as_mut_ptr(),
                    ..Default::default()
                };
                check(unsafe { cuda::cuGraphExecKernelNodeSetParams_v2(exec, node, &p) })
            }
            Work::Fill { dst, words } => {
                let p = cuda::CUDA_MEMSET_NODE_PARAMS {
                    dst: *dst,
                    pitch: 0,
                    value: 0,
                    elementSize: 4,
                    width: *words,
                    height: 1,
                };
                check(unsafe { cuda::cuGraphExecMemsetNodeSetParams(exec, node, &p, ctx) })
            }
            Work::Copy { dst, src, bytes } => {
                let mut p =
                    *copy.ok_or_else(|| anyhow::anyhow!("a copy node without its parameters"))?;
                p.srcDevice = *src;
                p.dstDevice = *dst;
                p.WidthInBytes = *bytes;
                check(unsafe { cuda::cuGraphExecMemcpyNodeSetParams(exec, node, &p, ctx) })
            }
            Work::Copy2d {
                dst,
                dst_pitch,
                src,
                src_pitch,
                width,
                rows,
            } => {
                let mut p =
                    *copy.ok_or_else(|| anyhow::anyhow!("a copy node without its parameters"))?;
                p.srcDevice = *src;
                p.srcPitch = *src_pitch;
                p.dstDevice = *dst;
                p.dstPitch = *dst_pitch;
                p.WidthInBytes = *width;
                p.Height = *rows;
                check(unsafe { cuda::cuGraphExecMemcpyNodeSetParams(exec, node, &p, ctx) })
            }
        }
    }
}

/// `cuLaunchKernel`'s argument array: a pointer to each argument's bytes. The driver
/// copies the values before returning, so the pointers need not outlive the call.
fn arg_ptrs(args: &[Vec<u8>]) -> Vec<*mut core::ffi::c_void> {
    args.iter().map(|v| v.as_ptr().cast_mut().cast()).collect()
}

fn check(status: cuda::CUresult) -> Result<()> {
    if status == cuda::cudaError_enum_CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::from_cuda_error(status).into())
    }
}

/// The graph a [`StepGraph`] launches, with what each of its nodes does.
struct Built {
    graph: cuda::CUgraph,
    exec: cuda::CUgraphExec,
    /// Node `i` runs `work[i]`.
    nodes: Vec<cuda::CUgraphNode>,
    work: Vec<Work>,
    /// A copy node's parameters as captured, for patching.
    copies: Vec<Option<cuda::CUDA_MEMCPY3D>>,
}

impl Drop for Built {
    fn drop(&mut self) {
        unsafe {
            cuda::cuGraphExecDestroy(self.exec);
            cuda::cuGraphDestroy(self.graph);
        }
    }
}

/// Instantiated graphs a [`StepGraph`] keeps. A model's buffers alternate between
/// steps -- a run's outputs are still held while the next run takes its own -- so
/// one step's work matches the step before last far better than the last one, and a
/// speculative step's size changes with how many drafts it checks: with a graph for
/// each, a step patches only what really moved rather than capturing again.
const VARIANTS: usize = 8;

/// A step's graphs for one context: its stream and the graphs, reused from step to
/// step. Create, use and drop it with that context current.
pub struct StepGraph {
    stream: cuda::CUstream,
    /// Whether the stream is this graph's own, to destroy with it.
    owned: bool,
    /// The kept graphs of each segment of a step: a step may be launched in pieces
    /// ([`Self::cut`], [`Self::resume`]), each with graphs of its own, all on the one stream.
    segments: Vec<Vec<Built>>,
    /// The segment the next recording is.
    segment: usize,
    /// The event [`Self::mark`] records, made on first use.
    event: cuda::CUevent,
    /// How many times the graph was captured and instantiated, for diagnostics:
    /// once, and again whenever a step's work changed shape (a ring cache wrapping).
    pub instantiated: usize,
    /// Nodes patched in place over all steps, for diagnostics.
    pub patched: usize,
}

impl StepGraph {
    /// A step graph with a new stream in the current context.
    pub fn new() -> Result<Self> {
        let mut stream: cuda::CUstream = std::ptr::null_mut();
        // Flags 0: a blocking stream, ordered with the default stream.
        check(unsafe { cuda::cuStreamCreate(&mut stream, 0) })?;
        let mut g = Self::on(stream);
        g.owned = true;
        Ok(g)
    }

    /// A step graph launching on `stream` (of the current context), which the caller
    /// keeps: graphs sharing a stream run in the order they are launched.
    pub fn on(stream: cuda::CUstream) -> Self {
        Self {
            stream,
            owned: false,
            segments: Vec::new(),
            segment: 0,
            event: std::ptr::null_mut(),
            instantiated: 0,
            patched: 0,
        }
    }

    /// Starts recording a step's work on this thread, which from now on is kept
    /// rather than run, as the step's first segment.
    pub fn begin(&mut self) -> Result<()> {
        self.segment = 0;
        self.resume()
    }

    /// Starts recording the next segment of the step under way: after [`Self::cut`],
    /// or when a step comes back to this device after running on another.
    pub fn resume(&mut self) -> Result<()> {
        anyhow::ensure!(
            !recording(),
            "a step graph is already recording on this thread"
        );
        if self.segments.len() <= self.segment {
            self.segments.resize_with(self.segment + 1, Vec::new);
        }
        let capacity = self.segments[self.segment]
            .first()
            .map_or(0, |b| b.work.len());
        RECORD.with(|r| *r.borrow_mut() = Some(Vec::with_capacity(capacity)));
        STREAM.with(|s| s.set(self.stream));
        Ok(())
    }

    /// Ends the recording and launches it: patching whichever kept graph is closest
    /// to it, or capturing a new one when none is close.
    pub fn end_and_launch(&mut self) -> Result<()> {
        let work = self.take()?;
        let segment = self.segment;
        self.segment += 1;
        let mut built = std::mem::take(&mut self.segments[segment]);
        let launched = self.launch_in(&mut built, work);
        self.segments[segment] = built;
        launched
    }

    /// Ends the recording, launches it as the current segment, and starts recording
    /// the next: the GPU starts on the step's first part while the host records the
    /// rest, rather than waiting for the whole step to be recorded.
    pub fn cut(&mut self) -> Result<()> {
        self.end_and_launch()?;
        self.resume()
    }

    /// [`Self::end_and_launch`] with `built` the segment's kept graphs.
    fn launch_in(&mut self, built: &mut Vec<Built>, work: Vec<Work>) -> Result<()> {
        // The kept graph needing the fewest patches, if any has this shape.
        let best = built
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b.work.len() == work.len() && b.work.iter().zip(&work).all(|(a, w)| a.same_node(w))
            })
            .map(|(i, b)| (i, b.work.iter().zip(&work).filter(|(a, w)| a != w).count()))
            .min_by_key(|&(_, n)| n);
        // Heavy patching while there is room for another graph builds one instead:
        // the cost is paid once, where patching would be paid every other step.
        let roomy = built.len() < VARIANTS;
        let index = match best {
            Some((i, n)) if !(roomy && n * 8 > work.len()) => {
                match Self::patch(&mut built[i], &work) {
                    Ok(n) => {
                        self.patched += n;
                        built[i].work = work;
                        Some(i)
                    }
                    Err(_) => {
                        built.remove(i);
                        self.install(built, work)?
                    }
                }
            }
            _ => self.install(built, work)?,
        };
        let exec = built[index.expect("a graph to launch")].exec;
        check(unsafe { cuda::cuGraphLaunch(exec, self.stream) })
    }

    /// Captures `work` as a new kept graph, making room by dropping the oldest.
    fn install(&mut self, built: &mut Vec<Built>, work: Vec<Work>) -> Result<Option<usize>> {
        if built.len() >= VARIANTS {
            built.remove(0);
        }
        let new = self.build(work)?;
        built.push(new);
        self.instantiated += 1;
        Ok(Some(built.len() - 1))
    }

    /// Ends a recording and throws away what it kept, after an error part way.
    pub fn abort(&mut self) {
        let _ = self.take();
    }

    fn take(&mut self) -> Result<Vec<Work>> {
        STREAM.with(|s| s.set(BASE.with(Cell::get)));
        RECORD
            .with(|r| r.borrow_mut().take())
            .ok_or_else(|| anyhow::anyhow!("no recording to end"))
    }

    /// Patches the nodes of `b` whose work differs from `work`, returning how many.
    fn patch(b: &mut Built, work: &[Work]) -> Result<usize> {
        let mut ctx: cuda::CUcontext = std::ptr::null_mut();
        check(unsafe { cuda::cuCtxGetCurrent(&mut ctx) })?;
        let mut n = 0;
        let diff = std::env::var_os("TEENY_CUDA_GRAPH_DIFF").is_some();
        for (i, w) in work.iter().enumerate() {
            if *w != b.work[i] {
                if diff {
                    if let (Work::Kernel { func, args, .. }, Work::Kernel { args: old, .. }) =
                        (w, &b.work[i])
                    {
                        let changed: Vec<String> = args
                            .iter()
                            .zip(old)
                            .enumerate()
                            .filter(|(_, (a, o))| a != o)
                            .map(|(j, (a, o))| {
                                format!(
                                    "{j}:{:x?}->{:x?}",
                                    &o[..o.len().min(8)],
                                    &a[..a.len().min(8)]
                                )
                            })
                            .collect();
                        eprintln!("graph diff node {i} kernel {func:x}: {}", changed.join(" "));
                    } else {
                        eprintln!("graph diff node {i}: non-kernel");
                    }
                }
                w.patch(b.exec, b.nodes[i], b.copies[i].as_ref(), ctx)?;
                n += 1;
            }
        }
        Ok(n)
    }

    /// Captures `work` on the stream, node by node, and instantiates it.
    fn build(&mut self, work: Vec<Work>) -> Result<Built> {
        check(unsafe {
            cuda::cuStreamBeginCapture_v2(
                self.stream,
                cuda::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        })?;
        let nodes = work.iter().map(|w| {
            w.issue(self.stream)?;
            self.last_node()
        });
        let nodes: Result<Vec<_>> = nodes.collect();
        let mut graph: cuda::CUgraph = std::ptr::null_mut();
        let ended = check(unsafe { cuda::cuStreamEndCapture(self.stream, &mut graph) });
        let nodes = match (nodes, ended) {
            (Ok(n), Ok(())) => n,
            (Err(e), _) | (_, Err(e)) => {
                if !graph.is_null() {
                    unsafe { cuda::cuGraphDestroy(graph) };
                }
                return Err(e);
            }
        };
        let mut exec: cuda::CUgraphExec = std::ptr::null_mut();
        if let Err(e) = check(unsafe { cuda::cuGraphInstantiateWithFlags(&mut exec, graph, 0) }) {
            unsafe { cuda::cuGraphDestroy(graph) };
            return Err(e);
        }
        let mut built = Built {
            graph,
            exec,
            nodes,
            work,
            copies: Vec::new(),
        };
        built.copies = built
            .work
            .iter()
            .zip(&built.nodes)
            .map(|(w, &node)| match w {
                Work::Copy { .. } | Work::Copy2d { .. } => {
                    let mut p = cuda::CUDA_MEMCPY3D::default();
                    check(unsafe { cuda::cuGraphMemcpyNodeGetParams(node, &mut p) })
                        .map(|()| Some(p))
                }
                _ => Ok(None),
            })
            .collect::<Result<_>>()?;
        Ok(built)
    }

    /// The node the capture on the stream added last.
    fn last_node(&self) -> Result<cuda::CUgraphNode> {
        let mut status: cuda::CUstreamCaptureStatus = 0;
        let mut deps: *const cuda::CUgraphNode = std::ptr::null();
        let mut n: usize = 0;
        check(unsafe {
            cuda::cuStreamGetCaptureInfo_v3(
                self.stream,
                &mut status,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut deps,
                std::ptr::null_mut(),
                &mut n,
            )
        })?;
        anyhow::ensure!(
            n == 1 && !deps.is_null(),
            "a captured step is not one chain ({n} ends)"
        );
        Ok(unsafe { *deps })
    }

    /// Waits for the launched graph.
    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { cuda::cuStreamSynchronize(self.stream) })
    }

    /// Marks the stream after what has been launched so far, for
    /// [`Self::wait_mark`]: a host waits for one segment while those launched after
    /// it run on.
    pub fn mark(&mut self) -> Result<()> {
        if self.event.is_null() {
            check(unsafe {
                cuda::cuEventCreate(
                    &mut self.event,
                    cuda::CUevent_flags_enum_CU_EVENT_DISABLE_TIMING,
                )
            })?;
        }
        check(unsafe { cuda::cuEventRecord(self.event, self.stream) })
    }

    /// Waits for the work launched before the last [`Self::mark`].
    pub fn wait_mark(&self) -> Result<()> {
        anyhow::ensure!(!self.event.is_null(), "no mark to wait for");
        check(unsafe { cuda::cuEventSynchronize(self.event) })
    }
}

impl Drop for StepGraph {
    fn drop(&mut self) {
        if recording() && current_stream() == self.stream {
            self.abort();
        }
        self.segments.clear();
        if !self.event.is_null() {
            unsafe { cuda::cuEventDestroy_v2(self.event) };
        }
        if self.owned {
            unsafe { cuda::cuStreamDestroy_v2(self.stream) };
        }
    }
}

/// A point in the current stream's work, for ordering streams of different devices
/// without the host waiting: record it on one device, make another wait for it.
pub struct Event {
    event: cuda::CUevent,
}

// Safety: a CUevent is a driver handle, usable from any thread.
unsafe impl Send for Event {}

impl Event {
    /// An event of the current context.
    pub fn new() -> Result<Self> {
        let mut event = std::ptr::null_mut();
        check(unsafe {
            cuda::cuEventCreate(&mut event, cuda::CUevent_flags_enum_CU_EVENT_DISABLE_TIMING)
        })?;
        Ok(Self { event })
    }

    /// Marks the current stream after the work queued on it so far (the event's context
    /// must be current).
    pub fn record(&self) -> Result<()> {
        check(unsafe { cuda::cuEventRecord(self.event, current_stream()) })
    }

    /// Makes the current stream, of any context, wait for the last [`Self::record`].
    pub fn wait(&self) -> Result<()> {
        check(unsafe { cuda::cuStreamWaitEvent(current_stream(), self.event, 0) })
    }

    /// Blocks the host until the work before the last [`Self::record`] has run (at
    /// once if it was never recorded).
    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { cuda::cuEventSynchronize(self.event) })
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe { cuda::cuEventDestroy_v2(self.event) };
    }
}
