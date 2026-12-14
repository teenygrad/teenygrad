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

use crate::{
    device::{Device, program::Kernel},
    errors::Result,
    model::RawPtr,
};

/// Where a device's work is issued, in order: kernel launches, clearing memory, and strided
/// copies. Between [`Self::begin`] and [`Self::end`] a stream that [`Self::RECORDS`] records
/// the work rather than running it, and [`Self::replay`] runs the recording again.
///
/// - **CUDA** records a CUDA graph and replays it with one graph launch.
/// - **The CPU backends** have nothing to record: work runs as it is issued, `RECORDS` is
///   `false`, and a caller replays by issuing the work again.
pub trait Stream<'a>: Sized {
    /// The device this stream issues work to.
    type Device: Device<'a>;
    /// What [`Self::end`] returns, for [`Self::replay`].
    type Recording;
    /// Whether [`Self::begin`] records work for [`Self::replay`]. When `false`, work runs as
    /// it is issued and replaying means issuing it again.
    const RECORDS: bool;

    /// A stream on `device`.
    fn new(device: &Self::Device) -> Result<Self>;

    /// Starts recording.
    fn begin(&mut self) -> Result<()>;

    /// Stops recording, returning what was recorded.
    fn end(&mut self) -> Result<Self::Recording>;

    /// Stops a recording that failed part-way, discarding it.
    fn abandon(&mut self);

    /// Launches `program` over `cfg`. `scratch` is the kernel's global scratch, at least
    /// [`crate::device::program::Program::scratch_bytes`] long, or null when that is zero.
    fn launch<K: Kernel>(
        &self,
        device: &Self::Device,
        program: &<Self::Device as Device<'a>>::Program<K>,
        cfg: &<Self::Device as Device<'a>>::LaunchConfig,
        args: K::Args<'a>,
        scratch: RawPtr,
    ) -> Result<()>;

    /// Sets `bytes` bytes at `dst` to zero.
    fn zero(&self, dst: RawPtr, bytes: usize) -> Result<()>;

    /// Copies `height` rows of `width` bytes from `src` to `dst`, whose rows start
    /// `src_pitch` and `dst_pitch` bytes apart.
    fn copy_2d(
        &self,
        src: RawPtr,
        src_pitch: usize,
        dst: RawPtr,
        dst_pitch: usize,
        width: usize,
        height: usize,
    ) -> Result<()>;

    /// Adds `n` `f32`s at `src` into those at `dst`, in stream order: how training sums a
    /// gradient that reaches a node along two paths. A stream that can't refuses, which by
    /// default every stream does.
    fn add_f32(&self, dst: RawPtr, src: RawPtr, n: usize) -> Result<()> {
        let _ = (dst, src);
        Err(anyhow::anyhow!(
            "this backend's stream cannot add {n} f32s: build its driver with the `training` feature"
        ))
    }

    /// Runs `recording` again. On a stream that doesn't record, does nothing: the caller
    /// issues the work again.
    fn replay(&self, recording: &Self::Recording) -> Result<()>;

    /// Changes the arguments of one kernel launch of `recording`, for its replays from now
    /// on: the `launch`-th issued with [`Self::launch`] while it was recorded, counting from
    /// 0. The program, `cfg` and `scratch` are the ones it was recorded with.
    ///
    /// A recording fixes every argument, so this is how a step whose arguments change, such
    /// as an attention op's past length, is replayed. A stream that doesn't record refuses,
    /// as by default every stream does: the caller issues its work again.
    fn set_launch_args<K: Kernel>(
        &self,
        recording: &Self::Recording,
        launch: usize,
        program: &<Self::Device as Device<'a>>::Program<K>,
        cfg: &<Self::Device as Device<'a>>::LaunchConfig,
        args: K::Args<'a>,
        scratch: RawPtr,
    ) -> Result<()> {
        let _ = (recording, program, cfg, args, scratch);
        Err(anyhow::anyhow!(
            "this backend's stream records nothing, so launch {launch} has no arguments to change"
        ))
    }

    /// Waits for everything issued so far.
    fn synchronize(&self) -> Result<()>;
}
