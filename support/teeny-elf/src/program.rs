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

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use teeny_core::device::program::{Kernel, Program};

use crate::elf;
use crate::errors::Result;

/// A kernel `K` compiled for a CPU: the ELF shared library `compile_kernel` produced and the
/// entry point it exports.
///
/// Opening one reads the library's symbol table without loading it, so it works on any host.
/// The library is loaded on the first native launch (see [`crate::launcher::Libraries`]) and
/// stays loaded.
pub struct ElfProgram<'a, K: Kernel> {
    path: PathBuf,
    entry_point: String,
    capability: Option<String>,
    _unused: PhantomData<&'a ()>,
    _kernel: PhantomData<K>,
}

impl<'a, K: Kernel> ElfProgram<'a, K> {
    /// Opens the kernel shared library at `path` and finds its entry point, the one exported
    /// function named `*_entry_point`.
    pub fn try_new(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        let entry_point = elf::find_entry_point(&path)?;
        Ok(Self::from_parts(path, entry_point))
    }

    /// A program for the library at `path` whose entry point is `entry_point`, without reading
    /// the library.
    pub fn from_parts(path: impl Into<PathBuf>, entry_point: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            entry_point: entry_point.into(),
            capability: None,
            _unused: PhantomData,
            _kernel: PhantomData,
        }
    }

    /// Path to this program's shared library.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The name of the kernel's entry point in the shared library.
    pub fn entry_point(&self) -> &str {
        &self.entry_point
    }

    /// This program, recorded as compiled for `capability` (the target's cpu name). A core
    /// group runs only programs compiled for its own capability, and a library's path and
    /// entry point can't say which extensions it uses.
    pub fn with_capability(mut self, capability: impl Into<String>) -> Self {
        self.capability = Some(capability.into());
        self
    }

    /// The capability this program was compiled for, if it was recorded
    /// ([`Self::with_capability`]).
    pub fn capability(&self) -> Option<&str> {
        self.capability.as_deref()
    }
}

impl<'a, K: Kernel> Program<'a, K> for ElfProgram<'a, K> {
    type LaunchConfig = crate::GridLaunchConfig;

    fn launch_config(&self, grid: [u32; 3]) -> crate::GridLaunchConfig {
        crate::GridLaunchConfig::new(grid)
    }

    /// The kernel cache file, as plans name it: its path under the cache root
    /// (`riscv/spacemit-k3-x100/<kernel>_<hash>.so`).
    fn binary_name(&self) -> Option<String> {
        Some(teeny_compiler::compiler::cache_name(&self.path))
    }

    /// One program id per element. The kernel's block size isn't known here, so this covers
    /// any block size; the kernel masks out program ids past `n_elements`.
    fn launch_config_for_elements(&self, n_elements: usize) -> crate::GridLaunchConfig {
        crate::GridLaunchConfig::new([n_elements as u32, 1, 1])
    }
}

/// The program at `path`, loaded by `load` on its first use by any thread of the process, and
/// whether this call loaded it. A program is a library path and an entry point, so one is
/// shared by every thread, model, device and core group.
///
/// The first load's capability is the one every later call gets: a path is one target's
/// artifact.
pub fn shared_program<'a, K: Kernel + Send + Sync + 'static>(
    path: &str,
    load: impl FnOnce() -> Result<ElfProgram<'static, K>>,
) -> Result<(Arc<ElfProgram<'a, K>>, bool)> {
    type Programs = HashMap<(String, TypeId), Box<dyn Any + Send + Sync>>;
    static PROGRAMS: OnceLock<Mutex<Programs>> = OnceLock::new();
    // A poisoned map only means a load panicked; the programs in it are still sound.
    let mut programs = PROGRAMS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let key = (path.to_string(), TypeId::of::<K>());
    if let Some(program) = programs
        .get(&key)
        .and_then(|program| program.downcast_ref::<Arc<ElfProgram<'static, K>>>())
    {
        return Ok((Arc::clone(program), false));
    }
    // Loaded while holding the lock, so two threads compiling the same model load each
    // program once.
    let program = Arc::new(load()?);
    programs.insert(key, Box::new(Arc::clone(&program)));
    Ok((program, true))
}
