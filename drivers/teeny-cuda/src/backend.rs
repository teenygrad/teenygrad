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

use teeny_core::device::backend::Backend;
use teeny_core::device::program::Kernel;

use crate::compiler::target::{Capability, Target, capability_from_device_info};
use crate::device::{CudaDevice, context::Cuda, program::CudaProgram};
use crate::errors::Result;

/// The CUDA backend, as teeny-runtime selects it with its `cuda` feature.
pub struct CudaBackend;

impl Backend for CudaBackend {
    const NAME: &'static str = "cuda";
    /// A CUDA kernel reads device memory, never the host's.
    const HOST_MEMORY: bool = false;

    type Context<'a> = Cuda<'a>;
    type Device<'a> = CudaDevice<'a>;
    type Target = Target;

    fn context<'a>() -> Result<Cuda<'a>> {
        Cuda::try_new()
    }

    /// `device`'s compute capability, unless `TEENYC_CAPABILITY` names an `sm_` version
    /// (`sm_90`, say).
    fn default_target(device: &CudaDevice<'_>) -> Result<Target> {
        let capability = match std::env::var("TEENYC_CAPABILITY") {
            Ok(val) => val
                .strip_prefix("sm_")
                .and_then(|s| s.parse::<i32>().ok())
                .and_then(|n| Capability::from_major_minor(n / 10, n % 10))
                .ok_or_else(|| {
                    anyhow::anyhow!("TEENYC_CAPABILITY={val:?} is not a recognised sm version")
                })?,
            Err(_) => capability_from_device_info(&device.info)?,
        };
        Ok(Target::new(capability))
    }

    /// `sm_89`.
    fn reference_target() -> Target {
        Target::new(Capability::Sm89)
    }

    fn compile_kernel(
        kernel: &impl Kernel,
        target: &Target,
        force: bool,
        debug: bool,
    ) -> Result<String> {
        crate::compiler::compile_kernel(kernel, target, force, debug)
    }

    fn narrow_program<'a, K: Kernel>(
        program: std::sync::Arc<CudaProgram<'static, K>>,
    ) -> std::sync::Arc<CudaProgram<'a, K>> {
        program
    }

    /// Reads the PTX at `path` and loads it.
    fn load_program<'a, K: Kernel>(path: &str) -> Result<CudaProgram<'a, K>> {
        let ptx = std::fs::read(path)?;
        CudaProgram::<K>::try_from_ptx(&ptx)
    }
}
