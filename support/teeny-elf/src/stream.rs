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

//! The CPU drivers' [`Stream`]: work runs as it is issued, on buffers that are host memory.

use std::marker::PhantomData;

use teeny_core::device::Device;
use teeny_core::device::program::Kernel;
use teeny_core::device::stream::Stream;
use teeny_core::model::RawPtr;

use crate::errors::Result;

/// A stream on a CPU device `D`. There is nothing to record: each piece of work runs as it is
/// issued, and a replay is the caller issuing the work again.
pub struct HostStream<D>(PhantomData<fn() -> D>);

impl<'a, D: Device<'a>> Stream<'a> for HostStream<D> {
    type Device = D;
    /// Nothing is recorded.
    type Recording = ();
    const RECORDS: bool = false;

    fn new(_device: &D) -> Result<Self> {
        Ok(Self(PhantomData))
    }

    fn begin(&mut self) -> Result<()> {
        Ok(())
    }

    fn end(&mut self) -> Result<()> {
        Ok(())
    }

    fn abandon(&mut self) {}

    /// Launches `program` and waits for it. CPU kernels use no global scratch.
    fn launch<K: Kernel>(
        &self,
        device: &D,
        program: &D::Program<K>,
        cfg: &D::LaunchConfig,
        args: K::Args<'a>,
        _scratch: RawPtr,
    ) -> Result<()> {
        device.launch(program, cfg, args)
    }

    fn zero(&self, dst: RawPtr, bytes: usize) -> Result<()> {
        // Safety: a CPU device's buffers are host memory, and the caller passes a buffer at
        // least `bytes` long.
        unsafe { core::ptr::write_bytes(dst.cast::<u8>(), 0, bytes) };
        Ok(())
    }

    fn copy_2d(
        &self,
        src: RawPtr,
        src_pitch: usize,
        dst: RawPtr,
        dst_pitch: usize,
        width: usize,
        height: usize,
    ) -> Result<()> {
        for row in 0..height {
            // Safety: host memory, as above; the caller sizes both buffers for `height` rows
            // at their pitch, and they do not overlap.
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

    fn add_f32(&self, dst: RawPtr, src: RawPtr, n: usize) -> Result<()> {
        // Safety: host memory, as above; the caller passes `n` floats at each, in buffers
        // that do not overlap.
        let (dst, src) = unsafe {
            (
                core::slice::from_raw_parts_mut(dst.cast::<f32>(), n),
                core::slice::from_raw_parts(src.cast::<f32>(), n),
            )
        };
        for (d, s) in dst.iter_mut().zip(src) {
            *d += *s;
        }
        Ok(())
    }

    /// Nothing was recorded, so there is nothing to run: the caller issues the work again.
    fn replay(&self, _recording: &()) -> Result<()> {
        Ok(())
    }

    /// Everything issued has already run.
    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}
