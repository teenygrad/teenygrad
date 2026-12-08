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

use teeny_core::device::Device;
use teeny_core::device::program::Kernel;
#[cfg(target_arch = "x86_64")]
use teeny_core::device::topology::UnitId;
use teeny_core::device::topology::{Finished, UnitInfo};
use teeny_core::dtype::Num;

use crate::device::buffer::X86Buffer;
use crate::device::context::X86DeviceInfo;
use crate::device::program::X86Program;
use crate::errors::Result;

/// Device-side memory buffers (host memory -- x86_64 kernels run in this process, against
/// host-owned memory, so there is no separate device address space to copy across).
pub mod buffer;
/// Device/context management.
pub mod context;
/// Compiled kernel programs.
pub mod program;

/// An x86_64 kernel launch's configuration: the Triton launch grid.
///
/// [`X86Device`]'s `launch` calls the kernel once for every program id in `grid`, the same
/// program ids a Triton launcher would pass.
pub type X86LaunchConfig = teeny_elf::GridLaunchConfig;

/// How many launches core group `group` has run to completion in this process, through
/// [`Device::launch_on`]: where a placed kernel ran.
pub fn group_launches(group: &str) -> u64 {
    teeny_elf::launcher::group_launches(group)
}

/// An x86_64 "device": there is no discrete accelerator to open, so this just represents the
/// local machine, whose cores run the kernels.
pub struct X86Device<'a> {
    /// This device's (synthetic) static properties.
    pub info: X86DeviceInfo,
    /// The kernel libraries launches have loaded.
    #[cfg(target_arch = "x86_64")]
    libraries: teeny_elf::launcher::Libraries,
    _unused: PhantomData<&'a ()>,
}

impl<'a> X86Device<'a> {
    /// Opens the (sole, synthetic) x86_64 device.
    pub fn new(info: X86DeviceInfo) -> Self {
        Self {
            info,
            #[cfg(target_arch = "x86_64")]
            libraries: Default::default(),
            _unused: PhantomData,
        }
    }

    /// This device's static properties.
    pub fn info(&self) -> &X86DeviceInfo {
        &self.info
    }
}

impl<'a> Device<'a> for X86Device<'a> {
    type Buffer<N: Num> = X86Buffer<'a, N>;
    type Program<K: Kernel> = X86Program<'a, K>;
    type LaunchConfig = X86LaunchConfig;
    type Stream = teeny_elf::stream::HostStream<Self>;
    type Event = Finished;

    /// Allocates a zero-initialized host buffer -- host memory *is* the device memory here.
    fn buffer<N: Num>(&self, count: usize) -> Result<Self::Buffer<N>> {
        X86Buffer::try_new(count)
    }

    /// Runs `program` once for every program id in `cfg.grid`, natively in this process --
    /// spread over every core, or `TEENY_X86_THREADS` threads.
    ///
    /// Every pointer in `args` must address memory that stays valid for the whole launch, e.g.
    /// a buffer allocated by this device.
    #[cfg(target_arch = "x86_64")]
    fn launch<K: Kernel>(
        &self,
        program: &Self::Program<K>,
        cfg: &Self::LaunchConfig,
        args: K::Args<'a>,
    ) -> Result<()> {
        teeny_elf::launcher::launch::<crate::compiler::target::X86Arch, _>(
            &self.libraries,
            program.path(),
            program.entry_point(),
            cfg.grid,
            &args,
        )
    }

    /// Unit 0, the launcher's pool, then a unit per core group: `TEENY_X86_GROUPS`'s fake
    /// groups, or one group of every core.
    fn units(&self) -> Result<Vec<UnitInfo>> {
        teeny_elf::launcher::units::<crate::compiler::target::X86Arch>()
    }

    /// Runs `program` on `unit`, as [`Self::launch`] for unit 0 and on a core group's workers
    /// for the others, and returns once it has finished. A group refuses a program compiled
    /// for another capability, even one this CPU could run; `wait` is empty or finished.
    #[cfg(target_arch = "x86_64")]
    fn launch_on<K: Kernel>(
        &self,
        unit: UnitId,
        program: &Self::Program<K>,
        cfg: &Self::LaunchConfig,
        args: K::Args<'a>,
        _wait: &[Finished],
    ) -> Result<Finished> {
        teeny_elf::launcher::launch_on::<crate::compiler::target::X86Arch, _>(
            &self.libraries,
            unit,
            program.path(),
            program.entry_point(),
            program.capability(),
            cfg.grid,
            &args,
        )?;
        Ok(Finished)
    }

    /// Always panics: an x86_64 kernel can only run on an x86_64 host.
    #[cfg(not(target_arch = "x86_64"))]
    fn launch<K: Kernel>(
        &self,
        _program: &Self::Program<K>,
        _cfg: &Self::LaunchConfig,
        _args: K::Args<'a>,
    ) -> Result<()> {
        panic!("x86_64 kernels can only be launched on an x86_64 host")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::context::X86;
    use teeny_core::device::buffer::Buffer;
    use teeny_core::device::context::Context;

    #[test]
    fn test_buffer_round_trips_to_device_and_to_host() {
        let device = X86Device::new(X86DeviceInfo::default());
        let mut buf = device.buffer::<f32>(4).unwrap();

        let input = [1.0f32, 2.0, 3.0, 4.0];
        buf.to_device(&input).unwrap();

        let mut output = [0.0f32; 4];
        buf.to_host(&mut output).unwrap();

        assert_eq!(input, output);
    }

    #[test]
    fn test_writing_past_the_end_is_refused() {
        let device = X86Device::new(X86DeviceInfo::default());
        let mut buf = device.buffer::<f32>(2).unwrap();
        assert!(buf.to_device(&[1.0, 2.0, 3.0]).is_err());
    }

    #[test]
    fn test_context_lists_exactly_one_synthetic_device() {
        let ctx = X86::try_new().unwrap();
        let devices = ctx.list_devices().unwrap();
        assert_eq!(devices.len(), 1);
    }
}
