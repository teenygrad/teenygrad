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

//! Recording a sequence of device work once and replaying it: the backend hook behind
//! [`crate::model::RuntimeModel::capture`].
//!
//! Work is issued on a [`Stream`]: kernel launches, clearing memory, and strided copies.
//! Between [`Stream::begin`] and [`Stream::end`] the stream records rather than runs,
//! and [`Stream::replay`] runs the [`Recording`] again.
//!
//! - **CUDA** records a CUDA graph (`cuStreamBeginCapture` / `cuStreamEndCapture`) and
//!   replays it with one `cuGraphLaunch`. Nothing runs while recording.
//! - **RISC-V and x86** have nothing to record: the stream runs work as it is issued,
//!   [`CAPTURES`] is `false`, and a caller replays by issuing the work again.

use teeny_core::device::program::Kernel;
use teeny_core::model::RawPtr;

use crate::{Device, LaunchConfig, Program};

#[cfg(feature = "cuda")]
mod imp {
    use super::*;
    use anyhow::Result;
    use teeny_cuda::device::stream::{CudaGraphExec, CudaStream};

    /// Whether [`Stream::begin`] records work for [`Stream::replay`]. When `false`, work
    /// runs as it is issued and replaying means issuing it again.
    pub const CAPTURES: bool = true;

    /// Where device work is issued.
    pub struct Stream(CudaStream);

    /// What a [`Stream`] recorded between [`Stream::begin`] and [`Stream::end`].
    pub struct Recording(CudaGraphExec);

    /// Global scratch, in bytes, that a launch of `program` over `cfg` needs; a launch
    /// is given a cleared buffer at least this long.
    pub fn scratch_bytes<K: Kernel>(program: &Program<'_, K>, cfg: &LaunchConfig) -> usize {
        CudaStream::scratch_bytes(program, cfg)
    }

    impl Stream {
        /// A stream on `device`.
        pub fn new(_device: &Device<'_>) -> Result<Self> {
            Ok(Self(CudaStream::new()?))
        }

        /// Starts recording.
        pub fn begin(&mut self) -> Result<()> {
            self.0.begin_capture()
        }

        /// Stops recording, returning what was recorded.
        pub fn end(&mut self) -> Result<Recording> {
            Ok(Recording(self.0.end_capture()?))
        }

        /// Stops a recording that failed part-way, discarding it.
        pub fn abandon(&mut self) {
            self.0.abandon_capture();
        }

        /// Launches `program`; `scratch` is its global scratch, or null.
        pub fn launch<'a, K: Kernel>(
            &self,
            _device: &Device<'a>,
            program: &Program<'_, K>,
            cfg: &LaunchConfig,
            args: K::Args<'a>,
            scratch: RawPtr,
        ) -> Result<()> {
            self.0.launch(program, cfg, &args, scratch as u64)
        }

        /// Sets `bytes` bytes at `dst` to zero.
        pub fn zero(&self, dst: RawPtr, bytes: usize) -> Result<()> {
            self.0.memset_d8(dst as u64, 0, bytes)
        }

        /// Copies `height` rows of `width` bytes from `src` to `dst`, whose rows start
        /// `src_pitch` and `dst_pitch` bytes apart.
        pub fn copy_2d(
            &self,
            src: RawPtr,
            src_pitch: usize,
            dst: RawPtr,
            dst_pitch: usize,
            width: usize,
            height: usize,
        ) -> Result<()> {
            self.0
                .copy_2d(src as u64, src_pitch, dst as u64, dst_pitch, width, height)
        }

        /// Runs `recording` again.
        pub fn replay(&self, recording: &Recording) -> Result<()> {
            recording.0.launch(&self.0)
        }

        /// Waits for everything issued so far.
        pub fn synchronize(&self) -> Result<()> {
            self.0.synchronize()
        }
    }
}

#[cfg(not(feature = "cuda"))]
mod imp {
    use super::*;
    use anyhow::Result;
    use teeny_core::device::Device as _;

    /// Whether [`Stream::begin`] records work for [`Stream::replay`]. When `false`, work
    /// runs as it is issued and replaying means issuing it again.
    pub const CAPTURES: bool = false;

    /// Where device work is issued. On the CPU backends it runs straight away.
    pub struct Stream;

    /// What a [`Stream`] recorded: nothing, on the CPU backends.
    pub struct Recording;

    /// Global scratch, in bytes, that a launch needs. None on the CPU backends.
    pub fn scratch_bytes<K: Kernel>(_program: &Program<'_, K>, _cfg: &LaunchConfig) -> usize {
        0
    }

    impl Stream {
        /// A stream on `device`.
        pub fn new(_device: &Device<'_>) -> Result<Self> {
            Ok(Self)
        }

        /// Starts recording: nothing to do.
        pub fn begin(&mut self) -> Result<()> {
            Ok(())
        }

        /// Stops recording: nothing was recorded.
        pub fn end(&mut self) -> Result<Recording> {
            Ok(Recording)
        }

        /// Stops a failed recording: nothing to discard.
        pub fn abandon(&mut self) {}

        /// Launches `program` and waits for it.
        pub fn launch<'a, K: Kernel>(
            &self,
            device: &Device<'a>,
            program: &Program<'a, K>,
            cfg: &LaunchConfig,
            args: K::Args<'a>,
            _scratch: RawPtr,
        ) -> Result<()> {
            device.launch(program, cfg, args)
        }

        /// Sets `bytes` bytes at `dst` to zero.
        pub fn zero(&self, dst: RawPtr, bytes: usize) -> Result<()> {
            // SAFETY: a CPU backend's buffers are host memory, and the caller passes a
            // buffer at least `bytes` long.
            unsafe { core::ptr::write_bytes(dst.cast::<u8>(), 0, bytes) };
            Ok(())
        }

        /// Copies `height` rows of `width` bytes from `src` to `dst`, whose rows start
        /// `src_pitch` and `dst_pitch` bytes apart.
        pub fn copy_2d(
            &self,
            src: RawPtr,
            src_pitch: usize,
            dst: RawPtr,
            dst_pitch: usize,
            width: usize,
            height: usize,
        ) -> Result<()> {
            for row in 0..height {
                // SAFETY: host memory, as above; the caller sizes both buffers for
                // `height` rows at their pitch, and they do not overlap.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        src.cast::<u8>().add(row * src_pitch),
                        dst.cast::<u8>().add(row * dst_pitch),
                        width,
                    );
                }
            }
            Ok(())
        }

        /// Runs a recording again: there is none, so the caller issues the work again.
        pub fn replay(&self, _recording: &Recording) -> Result<()> {
            Ok(())
        }

        /// Waits for everything issued so far: it has all run already.
        pub fn synchronize(&self) -> Result<()> {
            Ok(())
        }
    }
}

pub use imp::{CAPTURES, Recording, Stream, scratch_bytes};
