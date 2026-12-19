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
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::{
    compiler::Target,
    device::{Device, context::Context, program::Kernel, topology::UnitId},
    errors::Result,
};

/// Kernel `K` loaded on a device of backend `B` that lives for `'a`.
pub type ProgramOf<'a, B, K> = <<B as Backend>::Device<'a> as Device<'a>>::Program<K>;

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
    ///
    /// Generic over the device's lifetime, so code generic over the backend can launch it on
    /// a `Device<'a>`.
    fn load_program<'a, K: Kernel>(
        path: &str,
    ) -> Result<<Self::Device<'a> as Device<'a>>::Program<K>>;

    /// Loads the artifact [`Self::compile_kernel`] wrote at `path` for `target`, recording the
    /// target, so a unit that runs only kernels for its own capability can check it
    /// ([`Device::launch_on`]). Default: [`Self::load_program`], for a backend of one unit.
    fn load_program_for<'a, K: Kernel>(
        path: &str,
        target: &Self::Target,
    ) -> Result<<Self::Device<'a> as Device<'a>>::Program<K>> {
        let _ = target;
        Self::load_program(path)
    }

    /// `program`, loaded for no device in particular, as a program of a device that lives for
    /// `'a`: every driver's program type is covariant in its lifetime, which code generic over
    /// the backend can't see.
    fn narrow_program<'a, K: Kernel>(
        program: Arc<ProgramOf<'static, Self, K>>,
    ) -> Arc<ProgramOf<'a, Self, K>>;

    /// The program at `path` for `target`, and whether this call loaded it from disk.
    ///
    /// Default: loaded afresh by every call, for a backend whose programs belong to one
    /// context (a CUDA module dies with its device, so a program cached for one device is an
    /// invalid handle on the next). The CPU backends override it to load each path once per
    /// process and share it between every thread, model and device: a model built as one
    /// graph per layer has the same kernels in every layer.
    fn shared_program<'a, K: Kernel + Send + Sync + 'static>(
        path: &str,
        target: &Self::Target,
    ) -> Result<(Arc<ProgramOf<'a, Self, K>>, bool)> {
        #[allow(
            clippy::arc_with_non_send_sync,
            reason = "a program of this default never leaves its context's thread"
        )]
        let program = Arc::new(Self::load_program_for(path, target)?);
        Ok((program, true))
    }
}
