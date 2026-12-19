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

use teeny_core::{device::buffer::Buffer, dtype::Num};

use crate::device::mem::{self, DevicePtr};
use crate::errors::{Error, Result};

/// A device-side buffer holding `count` elements of type `N`.
///
/// The allocation size is derived from `N::BITS`: `count * N::BITS / 8` bytes.
/// Memory is freed automatically on drop.
pub struct CudaBuffer<'a, N: Num> {
    ptr: DevicePtr,
    count: usize,
    _unused: PhantomData<&'a ()>,
    _num: PhantomData<N>,
}

impl<'a, N: Num> CudaBuffer<'a, N> {
    /// Allocates a new device buffer for `count` elements of `N`.
    pub fn try_new(count: usize) -> Result<Self> {
        let byte_size = count * N::BITS as usize / 8;
        let ptr = mem::alloc(byte_size)?;
        Ok(Self {
            ptr,
            count,
            _unused: PhantomData,
            _num: PhantomData,
        })
    }

    /// The underlying device pointer, reinterpreted as `*mut N` -- matches
    /// `RiscvBuffer::as_device_ptr`'s return type so generic call sites (kernel-argument tuples
    /// written once against either backend) don't need a backend-specific cast.
    pub fn as_device_ptr(&self) -> *mut N {
        self.ptr as *mut N
    }

    /// The number of elements this buffer holds.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Copies `src` in, from the start of the buffer, on `stream` after the work issued to it
    /// before, without waiting for the copy (`cuMemcpyHtoDAsync`).
    ///
    /// # Safety
    /// `src` must stay valid and unchanged until `stream` has done the copy: until a
    /// synchronize of the stream, or of an event recorded on it after this call, returns.
    pub unsafe fn to_device_async(
        &mut self,
        src: &[N],
        stream: crate::device::event::StreamRef<'_>,
    ) -> teeny_core::errors::Result<()> {
        if src.len() > self.count {
            return Err(Error::BufferOverflow {
                src: src.len(),
                buf: self.count,
            }
            .into());
        }
        // SAFETY: `src` is valid for its length, and the caller keeps it so until the copy.
        unsafe { mem::copy_h_to_d_async(self.ptr, src.as_ptr(), src.len(), stream.raw()) }
    }

    /// Copies the buffer's first `dst.len()` elements out, on `stream` after the work issued
    /// to it before, and waits for the copy.
    pub fn to_host_on(
        &self,
        dst: &mut [N],
        stream: crate::device::event::StreamRef<'_>,
    ) -> teeny_core::errors::Result<()> {
        if dst.len() > self.count {
            return Err(Error::BufferOverflow {
                src: dst.len(),
                buf: self.count,
            }
            .into());
        }
        // SAFETY: `dst` is valid for its length, and the copy is done before this returns.
        unsafe { mem::copy_d_to_h_on(dst.as_mut_ptr(), self.ptr, dst.len(), stream.raw()) }
    }
}

impl<'a, N: Num> Drop for CudaBuffer<'a, N> {
    fn drop(&mut self) {
        if let Err(e) = mem::free(self.ptr) {
            eprintln!("Failed to free CUDA buffer: {e}");
        }
    }
}

impl<'a, N: Num> Buffer<'a, N> for CudaBuffer<'a, N> {
    fn as_raw_ptr(&self) -> teeny_core::model::RawPtr {
        self.ptr as teeny_core::model::RawPtr
    }

    fn to_device(&mut self, src: &[N]) -> teeny_core::errors::Result<()> {
        if src.len() > self.count {
            return Err(Error::BufferOverflow {
                src: src.len(),
                buf: self.count,
            }
            .into());
        }
        // SAFETY: src slice is valid for src.len() reads by construction.
        unsafe { mem::copy_h_to_d(self.ptr, src.as_ptr(), src.len()) }
    }

    /// A device-to-device copy, a peer copy where `src` is in another context
    /// ([`mem::copy_d_to_d`]).
    unsafe fn copy_from_device(
        &mut self,
        src: teeny_core::model::RawPtr,
        count: usize,
    ) -> teeny_core::errors::Result<()> {
        if count > self.count {
            return Err(Error::BufferOverflow {
                src: count,
                buf: self.count,
            }
            .into());
        }
        let bytes = count * usize::from(N::BITS) / 8;
        // SAFETY: this buffer holds `count` elements, checked above; the caller vouches
        // for `src`.
        unsafe { mem::copy_d_to_d(self.ptr, src as DevicePtr, bytes) }
    }

    fn to_host(&self, dst: &mut [N]) -> teeny_core::errors::Result<()> {
        // SAFETY: dst slice is valid for dst.len() writes by construction.
        unsafe { mem::copy_d_to_h(dst.as_mut_ptr(), self.ptr, dst.len()) }
    }

    fn to_host_at(&self, offset: usize, dst: &mut [N]) -> teeny_core::errors::Result<()> {
        if offset + dst.len() > self.count {
            return Err(Error::BufferOverflow {
                src: offset + dst.len(),
                buf: self.count,
            }
            .into());
        }
        let src = self.ptr + (offset * usize::from(N::BITS) / 8) as DevicePtr;
        // SAFETY: dst slice is valid for dst.len() writes, and the range read lies within
        // this buffer's allocation, checked above.
        unsafe { mem::copy_d_to_h(dst.as_mut_ptr(), src, dst.len()) }
    }
}
