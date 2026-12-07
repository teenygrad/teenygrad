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

use teeny_core::device::Device;
use teeny_core::device::backend::Backend;
use teeny_core::device::program::Kernel;
use teeny_core::device::topology::UnitId;

use crate::compiler::target::{Capability, Target};
use crate::device::{RiscvDevice, context::Riscv, program::RiscvProgram};
use crate::errors::Result;

/// The RISC-V backend. `HOST` is whether teeny-runtime chose it through its `host` feature:
/// opening it then checks this CPU has the V extension, and the default target is the chip
/// [`crate::host::detect`] finds.
pub struct RiscvBackend<const HOST: bool>;

/// The backend teeny-runtime's `riscv` feature selects.
pub type RiscvExplicit = RiscvBackend<false>;
/// The backend teeny-runtime's `host` feature selects on a riscv64 build.
pub type RiscvHost = RiscvBackend<true>;

impl<const HOST: bool> Backend for RiscvBackend<HOST> {
    const NAME: &'static str = "riscv";
    /// True where the kernels run in this process, on riscv64; not under the QEMU launcher,
    /// which runs them in another process and copies the buffers it knows of.
    const HOST_MEMORY: bool = cfg!(target_arch = "riscv64");

    type Context<'a> = Riscv<'a>;
    type Device<'a> = RiscvDevice<'a>;
    type Target = Target;

    fn context<'a>() -> Result<Riscv<'a>> {
        if HOST {
            crate::host::detect().map_err(anyhow::Error::msg)?;
        }
        Riscv::try_new()
    }

    /// `TEENYC_CAPABILITY` if set (`spacemit-k3`, say, or `host`); otherwise the detected chip
    /// under `host`, and `generic-rvv1.0` without it.
    fn default_target(_device: &RiscvDevice<'_>) -> Result<Target> {
        let capability = match std::env::var("TEENYC_CAPABILITY") {
            Ok(val) => val
                .parse::<Capability>()
                .map_err(|e| anyhow::anyhow!("TEENYC_CAPABILITY={val:?}: {e}"))?,
            Err(_) if HOST => crate::host::detect().map_err(anyhow::Error::msg)?,
            Err(_) => Capability::GenericRvv1_0,
        };
        Ok(Target::new(capability))
    }

    /// [`Self::default_target`] for unit 0, and for each core group the capability it runs
    /// (the default target for a group that names none).
    fn unit_targets(device: &RiscvDevice<'_>) -> Result<Vec<(UnitId, Target)>> {
        let default = Self::default_target(device)?;
        device
            .units()?
            .into_iter()
            .map(|unit| {
                let target = match &unit.capability {
                    Some(c) if unit.id != UnitId::WHOLE_DEVICE => {
                        Target::new(c.parse::<Capability>().map_err(|e| {
                            anyhow::anyhow!(
                                "{} ({}) runs kernels for {c:?}, which isn't a capability: {e}",
                                unit.id,
                                unit.name
                            )
                        })?)
                    }
                    _ => default.clone(),
                };
                Ok((unit.id, target))
            })
            .collect()
    }

    /// `generic-rvv1.0`.
    fn reference_target() -> Target {
        Target::new(Capability::GenericRvv1_0)
    }

    fn compile_kernel(
        kernel: &impl Kernel,
        target: &Target,
        force: bool,
        debug: bool,
    ) -> Result<String> {
        crate::compiler::compile_kernel(kernel, target, force, debug)
    }

    /// Opens the RISC-V ELF shared library at `path` and finds its entry point. Nothing is
    /// loaded into this process.
    fn load_program<'a, K: Kernel>(path: &str) -> Result<RiscvProgram<'a, K>> {
        RiscvProgram::<K>::try_new(path)
    }

    /// As [`Self::load_program`], recording the capability `target` compiled it for, which a
    /// core group checks before running it.
    fn load_program_for<'a, K: Kernel>(path: &str, target: &Target) -> Result<RiscvProgram<'a, K>> {
        Ok(RiscvProgram::<K>::try_new(path)?.with_capability(target.capability.to_string()))
    }

    fn narrow_program<'a, K: Kernel>(
        program: std::sync::Arc<RiscvProgram<'static, K>>,
    ) -> std::sync::Arc<RiscvProgram<'a, K>> {
        program
    }

    /// Loaded once per process and shared; see [`teeny_elf::program::shared_program`].
    fn shared_program<'a, K: Kernel + Send + Sync + 'static>(
        path: &str,
        target: &Target,
    ) -> Result<(std::sync::Arc<RiscvProgram<'a, K>>, bool)> {
        teeny_elf::program::shared_program(path, || Self::load_program_for(path, target))
    }
}
