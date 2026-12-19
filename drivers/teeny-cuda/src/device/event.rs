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

//! Events and plain streams: how work on one stream waits for another's, and how the host
//! waits for a stream (teenygrad#391).
//!
//! An event recorded on a stream is signalled when the stream reaches it. Another stream can
//! wait for it without the host ([`stream_wait_event`]); the host either polls it
//! ([`CudaEvent::query`]) or blocks in [`CudaEvent::synchronize`].

use crate::cuda;
use crate::errors::{Error, Result};

/// Turns a CUDA status into a result.
fn check(status: cuda::CUresult) -> Result<()> {
    if status == cuda::cudaError_enum_CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::from_cuda_error(status).into())
    }
}

/// A stream to issue work on.
#[derive(Clone, Copy)]
pub enum StreamRef<'s> {
    /// The default (null) stream, which every launch of [`crate::device::CudaDevice`] uses.
    Default,
    /// A stream of its own.
    Plain(&'s PlainStream),
    /// A stream that can capture a graph.
    Capture(&'s crate::device::stream::CudaStream),
}

impl StreamRef<'_> {
    /// The raw handle.
    pub(crate) fn raw(self) -> cuda::CUstream {
        match self {
            StreamRef::Default => std::ptr::null_mut(),
            StreamRef::Plain(stream) => stream.raw,
            StreamRef::Capture(stream) => stream.raw(),
        }
    }
}

/// A CUDA event, without timing. Destroyed on drop.
pub struct CudaEvent {
    raw: cuda::CUevent,
}

impl CudaEvent {
    /// A new event, in the current context. Until it is recorded, it counts as signalled.
    pub fn new() -> Result<Self> {
        let mut raw: cuda::CUevent = std::ptr::null_mut();
        check(unsafe {
            cuda::cuEventCreate(&mut raw, cuda::CUevent_flags_enum_CU_EVENT_DISABLE_TIMING)
        })?;
        Ok(Self { raw })
    }

    /// Records the event on `stream`: it is signalled once the stream has done everything
    /// issued to it before this call.
    pub fn record(&self, stream: StreamRef<'_>) -> Result<()> {
        check(unsafe { cuda::cuEventRecord(self.raw, stream.raw()) })
    }

    /// Whether the event has been signalled, without waiting.
    pub fn query(&self) -> Result<bool> {
        match unsafe { cuda::cuEventQuery(self.raw) } {
            cuda::cudaError_enum_CUDA_SUCCESS => Ok(true),
            cuda::cudaError_enum_CUDA_ERROR_NOT_READY => Ok(false),
            status => Err(Error::from_cuda_error(status).into()),
        }
    }

    /// Blocks the calling thread until the event is signalled.
    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { cuda::cuEventSynchronize(self.raw) })
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        let status = unsafe { cuda::cuEventDestroy_v2(self.raw) };
        if status != cuda::cudaError_enum_CUDA_SUCCESS {
            eprintln!(
                "failed to destroy a CUDA event: {}",
                Error::from_cuda_error(status)
            );
        }
    }
}

/// Makes `stream` wait, on the GPU, until `event` is signalled: work issued to `stream` after
/// this call starts only once the work `event` was recorded after has finished.
pub fn stream_wait_event(stream: StreamRef<'_>, event: &CudaEvent) -> Result<()> {
    check(unsafe { cuda::cuStreamWaitEvent(stream.raw(), event.raw, 0) })
}

/// A stream of its own, not capturing anything. Destroyed on drop, after its work finishes.
pub struct PlainStream {
    raw: cuda::CUstream,
}

impl PlainStream {
    /// A new stream, in the current context, that doesn't synchronize with the default one.
    pub fn new() -> Result<Self> {
        let mut raw: cuda::CUstream = std::ptr::null_mut();
        check(unsafe {
            cuda::cuStreamCreate(&mut raw, cuda::CUstream_flags_enum_CU_STREAM_NON_BLOCKING)
        })?;
        Ok(Self { raw })
    }

    /// Blocks the calling thread until everything issued to the stream has finished.
    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { cuda::cuStreamSynchronize(self.raw) })
    }
}

impl Drop for PlainStream {
    fn drop(&mut self) {
        let status = unsafe { cuda::cuStreamDestroy_v2(self.raw) };
        if status != cuda::cudaError_enum_CUDA_SUCCESS {
            eprintln!(
                "failed to destroy a CUDA stream: {}",
                Error::from_cuda_error(status)
            );
        }
    }
}
