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

use alloc::vec::Vec;

use crate::{
    device::{
        buffer::Buffer,
        program::{Kernel, Program},
    },
    dtype::Num,
    errors::Result,
};

/// A backend as a whole: its device types, targets and kernel compiler.
pub mod backend;
/// Device-side memory buffers.
pub mod buffer;
/// Device/context management.
pub mod context;
/// Compiled kernel programs.
pub mod program;
/// Issuing device work in order, and recording it to replay.
pub mod stream;
pub mod topology;

/// A device-specific kernel launch configuration (grid/block dimensions, etc).
pub trait LaunchConfig: Sized {
    /// A launch with an explicit geometry. `block` and `cluster` mean something only to a
    /// device that has them (CUDA); the others take `grid` alone.
    fn from_geometry(grid: [u32; 3], block: [u32; 3], cluster: [u32; 3]) -> Self;
}

/// A device capable of allocating buffers and launching kernels.
pub trait Device<'a>: Sized {
    /// This device's buffer type for elements of dtype `N`.
    type Buffer<N: Num>: Buffer<'a, N>;
    /// This device's compiled-program type for kernel `K`.
    type Program<K: Kernel>: Program<'a, K, LaunchConfig = Self::LaunchConfig>;
    /// This device's launch configuration type.
    type LaunchConfig: LaunchConfig;
    /// Where this device's work is issued in order, and recorded for replay.
    type Stream: stream::Stream<'a, Device = Self>;

    /// Allocates a buffer for `count` elements of `N`.
    fn buffer<N: Num>(&self, count: usize) -> Result<Self::Buffer<N>>;

    /// Launches `program` with the given launch `cfg` and `args`.
    fn launch<K: Kernel>(
        &self,
        program: &Self::Program<K>,
        cfg: &Self::LaunchConfig,
        args: K::Args<'a>,
    ) -> Result<()>;

    /// Signaled when a [`Self::launch_on`] has finished. A device that launches synchronously
    /// uses [`topology::Finished`]; any event can stand for a launch already finished.
    type Event: From<topology::Finished>;

    /// The units this device launches on, unit 0 first. Default: one unit, the whole device.
    /// Fails when the device's units are misconfigured, such as a core group setting naming
    /// a group the CPU doesn't have.
    fn units(&self) -> Result<Vec<topology::UnitInfo>> {
        Ok(alloc::vec![topology::UnitInfo::whole_device(
            1,
            topology::MemoryDomain::Host
        )])
    }

    /// Launches `program` on `unit`, after the launches `wait` stands for, and returns its
    /// event without necessarily waiting for it. A unit runs only kernels compiled for its own
    /// capability ([`topology::UnitInfo::capability`]), and refuses others.
    ///
    /// Default, for a device of one unit: [`Self::launch`] on unit 0, which has finished by
    /// the time it returns. Fails for any other unit.
    fn launch_on<K: Kernel>(
        &self,
        unit: topology::UnitId,
        program: &Self::Program<K>,
        cfg: &Self::LaunchConfig,
        args: K::Args<'a>,
        wait: &[Self::Event],
    ) -> Result<Self::Event> {
        let _ = wait;
        if unit != topology::UnitId::WHOLE_DEVICE {
            anyhow::bail!("this device has one unit, unit 0, so it can't launch on {unit}");
        }
        self.launch(program, cfg, args)?;
        Ok(topology::Finished.into())
    }

    /// Blocks until `event` is signaled. Default: returns at once, for a device whose
    /// launches finish before [`Self::launch_on`] returns.
    fn synchronize(&self, event: &Self::Event) -> Result<()> {
        let _ = event;
        Ok(())
    }

    /// Makes this device the one the calling thread's work goes to, for a backend that keeps
    /// such state per thread: CUDA's current context, which allocations, kernel loads and
    /// streams use. With several such devices open, each model's calls make its own device
    /// current first. Default: nothing to do.
    fn make_current(&self) -> Result<()> {
        Ok(())
    }
}
