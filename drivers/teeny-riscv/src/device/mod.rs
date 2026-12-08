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
use std::sync::Arc;

use teeny_core::device::Device;
use teeny_core::device::program::Kernel;
#[cfg(not(target_arch = "riscv64"))]
use teeny_core::device::topology::MemoryDomain;
#[cfg(target_arch = "riscv64")]
use teeny_core::device::topology::UnitId;
use teeny_core::device::topology::{Finished, UnitInfo};
use teeny_core::dtype::Num;

use crate::device::buffer::{BufferRegistry, RiscvBuffer};
use crate::device::context::RiscvDeviceInfo;
use crate::device::program::RiscvProgram;
use crate::errors::Result;

/// Device-side memory buffers (host memory -- RISC-V kernels run against host-owned memory,
/// there is no separate device address space to copy across).
pub mod buffer;
/// Device/context management.
pub mod context;
/// Compiled kernel programs.
pub mod program;

/// A RISC-V kernel launch's configuration: the Triton launch grid.
///
/// [`RiscvDevice`]'s `launch` calls the kernel once for every program id in `grid`, the same
/// program ids a Triton launcher would pass.
pub type RiscvLaunchConfig = teeny_elf::GridLaunchConfig;

/// A RISC-V "device": there is no discrete accelerator to open, so this just represents the
/// local `riscv64` machine or the `qemu-riscv64` user-mode emulation environment kernels run
/// under.
pub struct RiscvDevice<'a> {
    /// This device's (synthetic) static properties.
    pub info: RiscvDeviceInfo,
    /// The buffers this device has allocated, so `launch` can resolve pointer arguments.
    buffers: Arc<BufferRegistry>,
    /// The kernel libraries native launches have loaded.
    #[cfg(target_arch = "riscv64")]
    libraries: teeny_elf::launcher::Libraries,
    _unused: PhantomData<&'a ()>,
}

impl<'a> RiscvDevice<'a> {
    /// Opens the (sole, synthetic) RISC-V device.
    pub fn new(info: RiscvDeviceInfo) -> Self {
        Self {
            info,
            buffers: Arc::default(),
            #[cfg(target_arch = "riscv64")]
            libraries: Default::default(),
            _unused: PhantomData,
        }
    }

    /// This device's static properties.
    pub fn info(&self) -> &RiscvDeviceInfo {
        &self.info
    }
}

impl<'a> Device<'a> for RiscvDevice<'a> {
    type Buffer<N: Num> = RiscvBuffer<'a, N>;
    type Program<K: Kernel> = RiscvProgram<'a, K>;
    type LaunchConfig = RiscvLaunchConfig;
    type Stream = teeny_elf::stream::HostStream<Self>;
    type Event = Finished;

    /// Allocates a zero-initialized host buffer -- host memory *is* the device memory here.
    fn buffer<N: Num>(&self, count: usize) -> Result<Self::Buffer<N>> {
        Ok(RiscvBuffer::with_registry(count, Arc::clone(&self.buffers)))
    }

    /// Runs `program` once for every program id in `cfg.grid`, natively in this process --
    /// spread over every core, or `TEENY_RISCV_THREADS` threads.
    ///
    /// Every pointer in `args` must address memory that stays valid for the whole launch, e.g.
    /// a buffer allocated by this device.
    #[cfg(target_arch = "riscv64")]
    fn launch<K: Kernel>(
        &self,
        program: &Self::Program<K>,
        cfg: &Self::LaunchConfig,
        args: K::Args<'a>,
    ) -> Result<()> {
        teeny_elf::launcher::launch::<crate::compiler::target::RiscvArch, _>(
            &self.libraries,
            program.path(),
            program.entry_point(),
            cfg.grid,
            &args,
        )
    }

    /// Unit 0, the launcher's pool, then on a riscv64 host a unit per core group: on a chip
    /// [`crate::chips`] knows, one per kind of core, such as the K3's `x100` and `a100`.
    /// Under QEMU, unit 0 alone.
    fn units(&self) -> Result<Vec<UnitInfo>> {
        #[cfg(target_arch = "riscv64")]
        {
            teeny_elf::launcher::units::<crate::compiler::target::RiscvArch>()
        }
        #[cfg(not(target_arch = "riscv64"))]
        {
            Ok(vec![UnitInfo::whole_device(1, MemoryDomain::Host)])
        }
    }

    /// Runs `program` on `unit`, as [`Self::launch`] for unit 0 and on a core group's workers
    /// for the others, and returns once it has finished. A group refuses a program compiled
    /// for another capability; `wait` is empty or finished.
    #[cfg(target_arch = "riscv64")]
    fn launch_on<K: Kernel>(
        &self,
        unit: UnitId,
        program: &Self::Program<K>,
        cfg: &Self::LaunchConfig,
        args: K::Args<'a>,
        _wait: &[Finished],
    ) -> Result<Finished> {
        teeny_elf::launcher::launch_on::<crate::compiler::target::RiscvArch, _>(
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

    /// Runs `program` once for every program id in `cfg.grid`, under `qemu-riscv64`.
    ///
    /// Every pointer in `args` must point into a buffer allocated by this device; whatever the
    /// kernel writes to those buffers is copied back before this returns.
    #[cfg(all(feature = "qemu", not(target_arch = "riscv64")))]
    fn launch<K: Kernel>(
        &self,
        program: &Self::Program<K>,
        cfg: &Self::LaunchConfig,
        args: K::Args<'a>,
    ) -> Result<()> {
        let vlen = crate::qemu::vlen_for(program.capability())?;
        crate::qemu::launch(
            &self.buffers,
            program.path(),
            program.entry_point(),
            vlen,
            cfg.grid,
            &args,
        )
    }

    /// Always panics: this host isn't RISC-V, and without the `qemu` feature there is nothing
    /// else to run the kernel on.
    #[cfg(not(any(feature = "qemu", target_arch = "riscv64")))]
    fn launch<K: Kernel>(
        &self,
        _program: &Self::Program<K>,
        _cfg: &Self::LaunchConfig,
        _args: K::Args<'a>,
    ) -> Result<()> {
        panic!(
            "no RISC-V hardware to launch kernels on; run on a riscv64 host, or enable \
             teeny-riscv's `qemu` feature to run them under qemu-riscv64"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::buffer::Region;
    use crate::device::context::Riscv;
    use teeny_core::device::buffer::Buffer;
    use teeny_core::device::context::Context;

    #[cfg(not(any(feature = "qemu", target_arch = "riscv64")))]
    struct TestKernel;

    #[cfg(not(any(feature = "qemu", target_arch = "riscv64")))]
    impl Kernel for TestKernel {
        type Args<'a> = ();

        fn name(&self) -> &str {
            "test_kernel"
        }

        fn source(&self) -> &str {
            ""
        }

        fn kernel_source(&self) -> &str {
            ""
        }

        fn entry_point_source(&self) -> &str {
            ""
        }
    }

    #[test]
    fn test_buffer_round_trips_to_device_and_to_host() {
        let device = RiscvDevice::new(RiscvDeviceInfo::default());
        let mut buf = device.buffer::<f32>(4).unwrap();

        let input = [1.0f32, 2.0, 3.0, 4.0];
        buf.to_device(&input).unwrap();

        let mut output = [0.0f32; 4];
        buf.to_host(&mut output).unwrap();

        assert_eq!(input, output);
    }

    #[test]
    fn test_device_buffers_are_registered_until_dropped() {
        let device = RiscvDevice::new(RiscvDeviceInfo::default());
        let buf = device.buffer::<f32>(4).unwrap();
        let addr = buf.as_device_ptr() as usize;
        let region = Region { addr, bytes: 16 };

        assert_eq!(device.buffers.find(addr), Some(region));
        assert_eq!(device.buffers.find(addr + 12), Some(region));
        assert_eq!(device.buffers.find(addr + 16), None);

        drop(buf);
        assert_eq!(device.buffers.find(addr), None);
    }

    #[test]
    fn test_context_lists_exactly_one_synthetic_device() {
        let ctx = Riscv::try_new().unwrap();
        let devices = ctx.list_devices().unwrap();
        assert_eq!(devices.len(), 1);
    }

    #[test]
    #[cfg(not(any(feature = "qemu", target_arch = "riscv64")))]
    #[should_panic(expected = "no RISC-V hardware")]
    fn test_launch_without_qemu_panics() {
        let program =
            RiscvProgram::<TestKernel>::from_parts("kernel.so", "test_kernel_entry_point");
        let device = RiscvDevice::new(RiscvDeviceInfo::default());
        let _ = device.launch(&program, &RiscvLaunchConfig::default(), ());
    }
}
