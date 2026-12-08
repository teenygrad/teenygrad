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

use alloc::string::String;
use alloc::vec::Vec;

use crate::{
    compiler::Target,
    device::{Device, context::Context, program::Kernel, topology::UnitId},
    errors::Result,
};

/// A backend as a whole: what code written once against any backend needs beyond a
/// [`Device`] -- opening one, choosing what to compile for, compiling a kernel and loading
/// the result.
///
/// Each driver implements it on a type of its own (teeny-cuda's `CudaBackend`, say), and
/// teeny-runtime selects one at build time, so nothing backend-specific lives there.
pub trait Backend: 'static {
    /// The backend's name, for telling apart snapshots and fixtures that differ by backend.
    const NAME: &'static str;
    /// Whether a kernel can read host memory through a plain pointer, so an input can be
    /// passed in place rather than copied to the device.
    const HOST_MEMORY: bool;

    /// The backend's context, which lists and opens its devices.
    type Context<'a>: Context<'a, Device = Self::Device<'a>>;
    /// The backend's device.
    type Device<'a>: Device<'a>;
    /// What the backend's kernels are compiled for.
    type Target: Target;

    /// Opens the backend's context. Fails if the backend can't run here (no CUDA driver, a
    /// CPU without the vector features the backend needs).
    fn context<'a>() -> Result<Self::Context<'a>>;

    /// What to compile for to run on `device`: detected from the device or this machine's
    /// CPU, unless the `TEENYC_CAPABILITY` environment variable names one.
    fn default_target(device: &Self::Device<'_>) -> Result<Self::Target>;

    /// What to compile for to run on each of `device`'s units ([`Device::units`]), unit 0
    /// first. Units whose kernels need the same capability get equal targets, and so share
    /// one artifact. Default: unit 0 alone, on [`Self::default_target`].
    fn unit_targets(device: &Self::Device<'_>) -> Result<Vec<(UnitId, Self::Target)>> {
        Ok(alloc::vec![(
            UnitId::WHOLE_DEVICE,
            Self::default_target(device)?
        )])
    }

    /// A fixed target for compile-only checks (snapshot tests), the same on every machine and
    /// needing no device.
    fn reference_target() -> Self::Target;

    /// Compiles `kernel` for `target`, returning the path of the artifact
    /// [`Self::load_program`] loads. `force` recompiles even when the cache holds it.
    fn compile_kernel(
        kernel: &impl Kernel,
        target: &Self::Target,
        force: bool,
        debug: bool,
    ) -> Result<String>;

    /// Loads the artifact [`Self::compile_kernel`] wrote at `path`, ready to launch.
    fn load_program<K: Kernel>(
        path: &str,
    ) -> Result<<Self::Device<'static> as Device<'static>>::Program<K>>;

    /// Loads the artifact [`Self::compile_kernel`] wrote at `path` for `target`, recording the
    /// target, so a unit that runs only kernels for its own capability can check it
    /// ([`Device::launch_on`]). Default: [`Self::load_program`], for a backend of one unit.
    fn load_program_for<K: Kernel>(
        path: &str,
        target: &Self::Target,
    ) -> Result<<Self::Device<'static> as Device<'static>>::Program<K>> {
        let _ = target;
        Self::load_program(path)
    }
}
