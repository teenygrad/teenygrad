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
    /// A kernel whose vectors are wider than this process's cores' (`spacemit-k3-a100`'s, on
    /// the K3's X100 cores) would return wrong results there, so it runs on the core group
    /// compiled for its capability instead (the K3's `a100`), and fails if there is none.
    /// The program's capability is the one it records, else `TEENYC_CAPABILITY`'s.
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
        use crate::compiler::target::RiscvArch;
        let unit = match program_capability(program.capability())? {
            Some(capability) => whole_device_unit(
                capability,
                crate::host::vlen_bits(),
                teeny_elf::launcher::units::<RiscvArch>,
            )?,
            None => UnitId::WHOLE_DEVICE,
        };
        if unit == UnitId::WHOLE_DEVICE {
            return teeny_elf::launcher::launch::<RiscvArch, _>(
                &self.libraries,
                program.path(),
                program.entry_point(),
                cfg.grid,
                &args,
            );
        }
        let capability = program_capability(program.capability())?.map(|c| c.to_string());
        teeny_elf::launcher::launch_on::<RiscvArch, _>(
            &self.libraries,
            unit,
            program.path(),
            program.entry_point(),
            capability.as_deref(),
            cfg.grid,
            &args,
        )
    }

    /// Unit 0, the launcher's pool, then on a riscv64 host a unit per core group: on a chip
    /// [`crate::chips`] knows, one per kind of core, such as the K3's `x100` and `a100`.
    ///
    /// Under QEMU, unit 0 alone, unless `TEENY_RISCV_GROUPS` names groups: then a fake unit
    /// per group, as x86's are, which QEMU runs at the vector width of the group's capability.
    /// `TEENY_RISCV_GROUPS=x100:1,a100:1` tests the K3's groups without the board.
    fn units(&self) -> Result<Vec<UnitInfo>> {
        #[cfg(target_arch = "riscv64")]
        {
            teeny_elf::launcher::units::<crate::compiler::target::RiscvArch>()
        }
        #[cfg(not(target_arch = "riscv64"))]
        {
            if std::env::var_os("TEENY_RISCV_GROUPS").is_none() {
                return Ok(vec![UnitInfo::whole_device(1, MemoryDomain::Host)]);
            }
            teeny_elf::launcher::units::<crate::compiler::target::RiscvArch>()
        }
    }

    /// Under QEMU, runs `program` as [`Self::launch`] does, on any unit [`Self::units`] lists.
    /// A fake group refuses a program compiled for another capability, as a real one does.
    #[cfg(all(feature = "qemu", not(target_arch = "riscv64")))]
    fn launch_on<K: Kernel>(
        &self,
        unit: UnitId,
        program: &Self::Program<K>,
        cfg: &Self::LaunchConfig,
        args: K::Args<'a>,
        _wait: &[Finished],
    ) -> Result<Finished> {
        let units = self.units()?;
        let Some(info) = units.iter().find(|u| u.id == unit) else {
            anyhow::bail!(
                "this device has no {unit}; it has units 0 to {}",
                units.len() - 1
            );
        };
        if unit != UnitId::WHOLE_DEVICE && program.capability() != info.capability.as_deref() {
            anyhow::bail!(
                "core group `{}` runs kernels compiled for {}, and this one was compiled for {}",
                info.name,
                info.capability.as_deref().unwrap_or("the process's target"),
                program.capability().unwrap_or("the process's target")
            );
        }
        self.launch(program, cfg, args)?;
        Ok(Finished)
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

/// The capability a program was compiled for: the one it records, else `TEENYC_CAPABILITY`'s,
/// else unknown (`None`).
#[cfg_attr(not(target_arch = "riscv64"), allow(dead_code))]
fn program_capability(
    recorded: Option<&str>,
) -> Result<Option<crate::compiler::target::Capability>> {
    let env = std::env::var("TEENYC_CAPABILITY").ok();
    let Some(name) = recorded.or(env.as_deref()) else {
        return Ok(None);
    };
    name.parse()
        .map(Some)
        .map_err(|e| anyhow::anyhow!("capability `{name}`: {e}"))
}

/// The unit a whole-device launch of a kernel compiled for `capability` runs on, from a
/// thread whose core has `vlen`-bit vectors: unit 0, unless the kernel assumes wider vectors
/// than that core's, which would give wrong results there (#348). Then the unit whose core
/// group runs `capability`, such as the K3's `a100` for `spacemit-k3-a100`; and an error,
/// naming both widths, when no group does.
///
/// `units` lists the device's units, and is called only for a kernel too wide for unit 0:
/// listing them reads the process's CPU limits from the system, about 70 us on a K3, and a
/// model makes thousands of launches a token.
#[cfg_attr(not(target_arch = "riscv64"), allow(dead_code))]
fn whole_device_unit(
    capability: crate::compiler::target::Capability,
    vlen: usize,
    units: impl FnOnce() -> Result<Vec<UnitInfo>>,
) -> Result<UnitId> {
    let min = capability.min_vlen_bits();
    if min <= vlen {
        return Ok(UnitId::WHOLE_DEVICE);
    }
    let name = capability.to_string();
    match units()?
        .iter()
        .find(|u| u.id != UnitId::WHOLE_DEVICE && u.capability.as_deref() == Some(name.as_str()))
    {
        Some(unit) => Ok(unit.id),
        None => anyhow::bail!(
            "kernels compiled for {name} assume {min}-bit vectors, but this process's cores \
             have {vlen}-bit vectors and no core group runs {name}, so they would return wrong \
             results here; compile for this CPU's capability instead (TEENYC_CAPABILITY=host)"
        ),
    }
}

#[cfg(test)]
mod tests {
    use crate::compiler::target::Capability;
    use teeny_core::device::topology::MemoryDomain as Domain;

    /// A K3's units: the whole device, `x100` and `a100`.
    fn k3_units() -> Vec<UnitInfo> {
        let group = |id, name: &str, capability: &str| UnitInfo {
            id: UnitId(id),
            name: name.to_string(),
            capability: Some(capability.to_string()),
            threads: 8,
            domain: Domain::Host,
        };
        vec![
            UnitInfo::whole_device(8, Domain::Host),
            group(1, "x100", "spacemit-k3-x100"),
            group(2, "a100", "spacemit-k3-a100"),
        ]
    }

    #[test]
    fn test_a100_kernels_launched_from_x100_cores_run_on_the_a100_group() {
        let unit = super::whole_device_unit(Capability::SpacemitK3A100, 256, || Ok(k3_units()));
        assert_eq!(unit.unwrap(), UnitId(2));
        // From an A100 core (a process moved with /proc/set_ai_thread) they run where they are.
        let unit = super::whole_device_unit(Capability::SpacemitK3A100, 1024, || Ok(k3_units()));
        assert_eq!(unit.unwrap(), UnitId::WHOLE_DEVICE);
    }

    /// Without listing the units, which a launch can't afford (teenygrad#506).
    #[test]
    fn test_kernels_any_core_runs_stay_on_the_whole_device() {
        for capability in [Capability::SpacemitK3, Capability::SpacemitK3X100] {
            let unit = super::whole_device_unit(capability, 256, || panic!("listed the units"));
            let unit = unit.unwrap();
            assert_eq!(unit, UnitId::WHOLE_DEVICE);
        }
    }

    #[test]
    fn test_wide_kernels_without_a_group_name_both_widths() {
        let units = vec![UnitInfo::whole_device(8, Domain::Host)];
        let err = super::whole_device_unit(Capability::SpacemitK3A100, 256, || Ok(units))
            .unwrap_err()
            .to_string();
        assert!(err.contains("1024-bit") && err.contains("256-bit"), "{err}");
        assert!(err.contains("spacemit-k3-a100"), "{err}");
    }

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
