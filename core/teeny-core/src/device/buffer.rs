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

use crate::{dtype::Num, errors::Result, model::RawPtr};

/// A device-side memory buffer holding elements of dtype `N`.
pub trait Buffer<'a, N: Num>: Sized {
    /// Copy elements from a host slice into this device buffer.
    /// The slice length must not exceed the buffer's allocated element count.
    fn to_device(&mut self, src: &[N]) -> Result<()>;

    /// Copy elements from this device buffer into a host slice.
    /// The slice length must not exceed the buffer's allocated element count.
    fn to_host(&self, dst: &mut [N]) -> Result<()>;

    /// Copy `dst.len()` elements, starting `offset` elements into this buffer, into a host
    /// slice: one buffer's part of an arena. `offset + dst.len()` must not exceed the
    /// buffer's allocated element count.
    ///
    /// The default reads everything up to the end of the part and keeps the part.
    fn to_host_at(&self, offset: usize, dst: &mut [N]) -> Result<()> {
        let Some(&fill) = dst.first() else {
            return Ok(());
        };
        if offset == 0 {
            return self.to_host(dst);
        }
        let mut whole = alloc::vec![fill; offset + dst.len()];
        self.to_host(&mut whole)?;
        dst.copy_from_slice(&whole[offset..]);
        Ok(())
    }

    /// The buffer's address as the device sees it, for a kernel's arguments.
    fn as_raw_ptr(&self) -> RawPtr;

    /// The buffer's storage as host memory, where it is host memory (the CPU backends), so a
    /// loader can fill it in place. `None` where it isn't.
    fn host_slice(&mut self) -> Option<&mut [N]> {
        None
    }

    /// Copies `count` elements from `src`, another buffer of the same backend, into the
    /// start of this one, and waits for the copy. `src` may be on another device of the
    /// backend (another GPU), or on this one. Fails where the backend can't (the default).
    ///
    /// # Safety
    ///
    /// `src` must address at least `count` elements of a live buffer of this backend.
    unsafe fn copy_from_device(&mut self, src: RawPtr, count: usize) -> Result<()> {
        let _ = (src, count);
        anyhow::bail!("this backend's buffers can't copy from another buffer of its devices")
    }
}
