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

//! The code [teenygrad](https://teenygrad.org)'s CPU drivers share: kernels compiled by
//! `teenyc` into ELF shared libraries, and run in-process over a pool of threads.
//!
//! [`teeny-x86`](https://docs.rs/teeny-x86) and [`teeny-riscv`](https://docs.rs/teeny-riscv)
//! each implement [`CpuArch`] for their architecture -- its triple, capability type, and what
//! a thread needs before it runs a kernel -- and build their devices from what is here:
//!
//! - [`compiler`]: compiling a kernel or a graph's kernels for a [`compiler::Target`], and the
//!   AOT `--options` parser;
//! - [`program::ElfProgram`]: a compiled kernel, found in its library without loading it;
//! - [`buffer::HostBuffer`]: host memory a kernel reads and writes in place;
//! - [`launcher`]: the native launcher, which lays the arguments out in the host's calling
//!   convention and spreads program ids over a thread pool (x86_64 and riscv64 hosts only);
//! - [`library::KernelLibrary`]: a `dlopen`ed kernel library;
//! - [`groups`]: core groups, each running kernels for its own capability on its own threads.

#![warn(missing_docs)]

use std::fmt::{Debug, Display};
use std::str::FromStr;

mod abi;
/// Setting and reading a thread's CPU affinity.
pub mod affinity;
/// Host-memory buffers.
pub mod buffer;
/// Compiling kernels for a CPU target.
pub mod compiler;
mod elf;
/// Error types.
pub mod errors;
pub mod groups;
/// Running a compiled kernel in this process.
#[cfg(any(target_arch = "x86_64", target_arch = "riscv64"))]
pub mod launcher;
/// Loading a compiled kernel's shared library.
pub mod library;
/// Compiled kernel programs.
pub mod program;
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "riscv64")),
    allow(dead_code)
)]
mod spin_pool;
/// The CPU drivers' stream: work runs as it is issued.
pub mod stream;

pub use groups::{CoreGroup, Placement};

/// A CPU architecture a driver compiles and runs kernels for.
///
/// Implemented by a unit type in each CPU driver; everything generic in this crate takes it as
/// a type parameter.
pub trait CpuArch: Sized + Send + Sync + 'static {
    /// The architecture's name in messages, such as `x86_64` or `RISC-V`.
    const NAME: &'static str;
    /// The `--target` triple `teenyc` compiles its kernels for.
    const TARGET_TRIPLE: &'static str;
    /// The prefix of the launcher's environment variables: `<prefix>_THREADS` sets its thread
    /// count, `<prefix>_SPIN_US` how long an idle thread spins before it sleeps.
    const ENV_PREFIX: &'static str;
    /// The prefix of the launcher's thread names.
    const THREAD_NAME: &'static str;
    /// A capability to suggest when the AOT options omit one.
    const EXAMPLE_CAPABILITY: &'static str;

    /// The chip or CPU level kernels are compiled for, passed to `teenyc` as `-C target-cpu`.
    type Capability: Clone
        + Debug
        + PartialEq
        + Eq
        + Display
        + FromStr<Err = String>
        + Send
        + Sync
        + 'static;

    /// LLVM target features for `capability`, beyond what the cpu name implies.
    fn target_features(capability: &Self::Capability) -> Vec<&'static str>;

    /// Runs first on each launcher worker thread, with its index among `workers`.
    fn on_worker_start(_worker: usize, _workers: usize) {}

    /// Runs on the launching thread before each launch.
    fn on_launch() {}

    /// Runs first on each thread of core group `group`, worker or lead, once it is on the
    /// group's cores: prepares the thread, and checks the cores can run the group's kernels.
    /// An error stops the group from starting.
    fn on_group_thread_start(group: &CoreGroup) -> Result<(), String> {
        let _ = group;
        Ok(())
    }

    /// The core groups on this machine, used when `<ENV_PREFIX>_GROUPS` is unset. Default:
    /// one group, `all`, of every core ([`CoreGroup::all_cores`]).
    fn core_groups() -> Vec<CoreGroup> {
        vec![CoreGroup::all_cores()]
    }

    /// The group `name` names in `<ENV_PREFIX>_GROUPS`, before that setting's worker count and
    /// capability are applied. Default: the [`CpuArch::core_groups`] entry of that name.
    fn group(name: &str) -> Result<CoreGroup, String> {
        let groups = Self::core_groups();
        groups
            .iter()
            .find(|g| g.name == name)
            .cloned()
            .ok_or_else(|| {
                let names: Vec<&str> = groups.iter().map(|g| g.name.as_str()).collect();
                format!(
                    "{} has no core group `{name}`; it has {}",
                    Self::NAME,
                    names.join(", ")
                )
            })
    }
}

/// A CPU kernel launch's configuration: the Triton launch grid.
///
/// A launch calls the kernel once for every program id in `grid`, the same program ids a
/// Triton launcher would pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridLaunchConfig {
    /// The number of program ids along the x, y and z axes.
    pub grid: [u32; 3],
}

impl GridLaunchConfig {
    /// A launch over `grid` program ids.
    pub fn new(grid: [u32; 3]) -> Self {
        Self { grid }
    }
}

impl Default for GridLaunchConfig {
    /// A single program id.
    fn default() -> Self {
        Self::new([1, 1, 1])
    }
}

impl teeny_core::device::LaunchConfig for GridLaunchConfig {
    /// A launch over `grid`; a CPU launch has no blocks or clusters.
    fn from_geometry(grid: [u32; 3], _block: [u32; 3], _cluster: [u32; 3]) -> Self {
        Self::new(grid)
    }
}
