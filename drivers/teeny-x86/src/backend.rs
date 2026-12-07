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
use crate::device::{X86Device, context::X86, program::X86Program};
use crate::errors::Result;

/// The x86_64 backend. `HOST` is whether teeny-runtime chose it through its `host` feature:
/// opening it then checks this CPU has what the backend needs (AVX2 and FMA), and fails with
/// what it lacks.
pub struct X86Backend<const HOST: bool>;

/// The backend teeny-runtime's `x86` feature selects.
pub type X86Explicit = X86Backend<false>;
/// The backend teeny-runtime's `host` feature selects on an x86_64 build.
pub type X86Host = X86Backend<true>;

impl<const HOST: bool> Backend for X86Backend<HOST> {
    const NAME: &'static str = "x86";
    /// True on x86_64, where the kernels run in this process.
    const HOST_MEMORY: bool = cfg!(target_arch = "x86_64");

    type Context<'a> = X86<'a>;
    type Device<'a> = X86Device<'a>;
    type Target = Target;

    fn context<'a>() -> Result<X86<'a>> {
        if HOST {
            crate::host::check_host_cpu().map_err(anyhow::Error::msg)?;
        }
        X86::try_new()
    }

    /// Every vector feature of the CPU this process runs on (`native`), unless
    /// `TEENYC_CAPABILITY` names a target (`x86-64-v3`, `znver4`, or `host`).
    fn default_target(_device: &X86Device<'_>) -> Result<Target> {
        let capability = match std::env::var("TEENYC_CAPABILITY") {
            Ok(val) => val
                .parse::<Capability>()
                .map_err(|e| anyhow::anyhow!("TEENYC_CAPABILITY={val:?}: {e}"))?,
            Err(_) => Capability::Native,
        };
        Ok(Target::new(capability))
    }

    /// [`Self::default_target`] for unit 0, and for each core group the capability it runs
    /// (the default target for a group that names none).
    fn unit_targets(device: &X86Device<'_>) -> Result<Vec<(UnitId, Target)>> {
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

    /// `x86-64-v3` (AVX2), not the machine-dependent `native`, so snapshots match everywhere.
    fn reference_target() -> Target {
        Target::new(Capability::X86_64V3)
    }

    fn compile_kernel(
        kernel: &impl Kernel,
        target: &Target,
        force: bool,
        debug: bool,
    ) -> Result<String> {
        crate::compiler::compile_kernel(kernel, target, force, debug)
    }

    /// Opens the x86_64 ELF shared library at `path` and finds its entry point; the library
    /// is loaded at its first launch.
    fn load_program<'a, K: Kernel>(path: &str) -> Result<X86Program<'a, K>> {
        X86Program::<K>::try_new(path)
    }

    /// As [`Self::load_program`], recording the capability `target` compiled it for, which a
    /// core group checks before running it.
    fn load_program_for<'a, K: Kernel>(path: &str, target: &Target) -> Result<X86Program<'a, K>> {
        Ok(X86Program::<K>::try_new(path)?.with_capability(target.capability.to_string()))
    }

    fn narrow_program<'a, K: Kernel>(
        program: std::sync::Arc<X86Program<'static, K>>,
    ) -> std::sync::Arc<X86Program<'a, K>> {
        program
    }

    /// Loaded once per process and shared; see [`teeny_elf::program::shared_program`].
    fn shared_program<'a, K: Kernel + Send + Sync + 'static>(
        path: &str,
        target: &Target,
    ) -> Result<(std::sync::Arc<X86Program<'a, K>>, bool)> {
        teeny_elf::program::shared_program(path, || Self::load_program_for(path, target))
    }
}
