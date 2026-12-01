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

use std::cell::UnsafeCell;
use std::marker::PhantomData;

use teeny_core::device::buffer::Buffer;
use teeny_core::dtype::Num;

use crate::errors::{Error, Result};

/// A host-memory buffer holding `count` elements of type `N`.
///
/// Unlike `teeny-cuda`'s `CudaBuffer`, there is no separate device address space to allocate in
/// or copy across. A launched kernel reads and writes this memory through the pointer from
/// [`Self::as_device_ptr`], so each element sits in an `UnsafeCell`.
pub struct X86Buffer<'a, N: Num> {
    data: Vec<UnsafeCell<N>>,
    _unused: PhantomData<&'a ()>,
}

impl<'a, N: Num> X86Buffer<'a, N> {
    /// Allocates a zero-initialized host buffer for `count` elements of `N`.
    pub fn try_new(count: usize) -> Result<Self> {
        Ok(Self {
            data: zeroed_cells::<N>(count),
            _unused: PhantomData,
        })
    }

    /// The number of elements this buffer holds.
    pub fn count(&self) -> usize {
        self.data.len()
    }

    /// A raw pointer to this buffer's storage, for building a kernel's argument tuple.
    ///
    /// Named to match `CudaBuffer::as_device_ptr` so generic call sites (e.g. building a
    /// [`teeny_core::device::program::Kernel::Args`] tuple) compile the same way against either
    /// buffer type. A launched kernel may write through it.
    pub fn as_device_ptr(&self) -> *mut N {
        UnsafeCell::raw_get(self.data.as_ptr())
    }
}

/// `count` zeroed cells straight from the allocator. For a large buffer that is fresh
/// pages the kernel zeroes as they are first touched, so a model's gigabytes of
/// parameters cost nothing until they are written; writing a zero into each element
/// first touched every page twice.
fn zeroed_cells<N: Num>(count: usize) -> Vec<UnsafeCell<N>> {
    let layout = match std::alloc::Layout::array::<UnsafeCell<N>>(count) {
        Ok(layout) if layout.size() > 0 => layout,
        _ => return Vec::new(),
    };
    // Safety: the layout has a non-zero size. Every `Num` impl in this codebase is a
    // plain numeric type whose all-zero bit pattern is a valid value, and
    // `UnsafeCell<N>` has `N`'s layout, so the zeroed block is `count` valid cells,
    // allocated by the global allocator with the layout `Vec` will free it with.
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout).cast::<UnsafeCell<N>>();
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Vec::from_raw_parts(ptr, count, count)
    }
}

impl<'a, N: Num> Buffer<'a, N> for X86Buffer<'a, N> {
    fn to_device(&mut self, src: &[N]) -> Result<()> {
        if src.len() > self.data.len() {
            return Err(Error::BufferOverflow {
                src: src.len(),
                buf: self.data.len(),
            }
            .into());
        }
        for (cell, &value) in self.data.iter_mut().zip(src) {
            *cell.get_mut() = value;
        }
        Ok(())
    }

    fn to_host(&self, dst: &mut [N]) -> Result<()> {
        for (value, cell) in dst.iter_mut().zip(&self.data) {
            // Safety: nothing writes to the buffer concurrently -- a launch's kernels finish
            // before `launch` returns, and it can't run while this shared borrow is used to read.
            *value = unsafe { *cell.get() };
        }
        Ok(())
    }
}
