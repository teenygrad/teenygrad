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

//! A step's work captured as a CUDA graph and launched in one call.
//!
//! A decoded token is a couple of thousand small launches, copies and fills, each a
//! few microseconds of driver time on the host: more, on two consumer GPUs, than the
//! GPUs take to run them. [`StepGraph`] captures them on a stream of its own instead
//! of the default stream, and launches the result as one graph. The next step's
//! capture differs only in arguments (a cache offset, the sequence length), so it
//! updates the instantiated graph in place rather than instantiating it again.
//!
//! While a capture runs, [`current_stream`] is its stream, and every launch, device
//! copy and fill this crate makes goes there. The stream is a blocking one, so work
//! on the default stream before and after it stays in order with it.

use std::cell::Cell;

use crate::cuda;
use crate::errors::{Error, Result};

thread_local! {
    /// The stream this thread's launches, copies and fills go to: null, the default
    /// stream, unless a [`StepGraph`] is capturing.
    static STREAM: Cell<cuda::CUstream> = const { Cell::new(std::ptr::null_mut()) };
}

/// The stream this thread's work goes to now.
pub fn current_stream() -> cuda::CUstream {
    STREAM.with(Cell::get)
}

fn check(status: cuda::CUresult) -> Result<()> {
    if status == cuda::cudaError_enum_CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::from_cuda_error(status).into())
    }
}

/// A captured step for one context: its stream and the instantiated graph, reused
/// from step to step. Create, use and drop it with that context current.
pub struct StepGraph {
    stream: cuda::CUstream,
    exec: Option<cuda::CUgraphExec>,
    capturing: bool,
    /// How many times the graph was instantiated afresh, for diagnostics: once, and
    /// again whenever a step's work changed shape (a ring cache wrapping).
    pub instantiated: usize,
}

impl StepGraph {
    /// A step graph with a new stream in the current context.
    pub fn new() -> Result<Self> {
        let mut stream: cuda::CUstream = std::ptr::null_mut();
        // Flags 0: a blocking stream, ordered with the default stream.
        check(unsafe { cuda::cuStreamCreate(&mut stream, 0) })?;
        Ok(Self {
            stream,
            exec: None,
            capturing: false,
            instantiated: 0,
        })
    }

    /// Starts capturing this thread's work, which from now on is recorded rather
    /// than run.
    pub fn begin(&mut self) -> Result<()> {
        check(unsafe {
            cuda::cuStreamBeginCapture_v2(
                self.stream,
                cuda::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        })?;
        STREAM.with(|s| s.set(self.stream));
        self.capturing = true;
        Ok(())
    }

    /// Ends the capture and launches what it recorded: updating the graph of the last
    /// step when the work has the same shape, instantiating it again when not.
    pub fn end_and_launch(&mut self) -> Result<()> {
        let graph = self.end()?;
        let result = self
            .install(graph)
            .and_then(|exec| check(unsafe { cuda::cuGraphLaunch(exec, self.stream) }));
        unsafe { cuda::cuGraphDestroy(graph) };
        result
    }

    /// Ends a capture and throws away what it recorded, after an error part way.
    pub fn abort(&mut self) {
        if let Ok(graph) = self.end() {
            unsafe { cuda::cuGraphDestroy(graph) };
        }
    }

    fn end(&mut self) -> Result<cuda::CUgraph> {
        STREAM.with(|s| s.set(std::ptr::null_mut()));
        anyhow::ensure!(self.capturing, "no capture to end");
        self.capturing = false;
        let mut graph: cuda::CUgraph = std::ptr::null_mut();
        check(unsafe { cuda::cuStreamEndCapture(self.stream, &mut graph) })?;
        Ok(graph)
    }

    fn install(&mut self, graph: cuda::CUgraph) -> Result<cuda::CUgraphExec> {
        if let Some(exec) = self.exec {
            let mut info = cuda::CUgraphExecUpdateResultInfo_st::default();
            if unsafe { cuda::cuGraphExecUpdate_v2(exec, graph, &mut info) }
                == cuda::cudaError_enum_CUDA_SUCCESS
            {
                return Ok(exec);
            }
            unsafe { cuda::cuGraphExecDestroy(exec) };
            self.exec = None;
        }
        let mut exec: cuda::CUgraphExec = std::ptr::null_mut();
        check(unsafe { cuda::cuGraphInstantiateWithFlags(&mut exec, graph, 0) })?;
        self.exec = Some(exec);
        self.instantiated += 1;
        Ok(exec)
    }

    /// Waits for the launched graph.
    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { cuda::cuStreamSynchronize(self.stream) })
    }
}

impl Drop for StepGraph {
    fn drop(&mut self) {
        if self.capturing {
            self.abort();
        }
        if let Some(exec) = self.exec.take() {
            unsafe { cuda::cuGraphExecDestroy(exec) };
        }
        unsafe { cuda::cuStreamDestroy_v2(self.stream) };
    }
}
