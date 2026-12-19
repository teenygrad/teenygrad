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

//! The native launcher: runs a kernel's program ids in this process, over a pool of threads.
//!
//! Built only for x86_64 and riscv64 hosts, and only ever runs kernels compiled for the host's
//! own architecture: the arguments are laid out in its calling convention ([`crate::abi`])
//! and the entry point is called through one fixed signature that fills every argument
//! register and the stack slots.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use teeny_core::device::program::KernelArgs;
use teeny_core::device::topology::{MemoryDomain, UnitId, UnitInfo};

use crate::CpuArch;
use crate::abi::{Abi, Frame, ProgramIdSlots, STACK_SLOTS, SlotCollector};
use crate::library::KernelLibrary;
use crate::spin_pool::SpinPool;

/// This host's calling convention.
#[cfg(target_arch = "x86_64")]
const ABI: Abi = Abi::SYSV_X86_64;
#[cfg(target_arch = "riscv64")]
const ABI: Abi = Abi::LP64D;

/// Every kernel entry point, called with all six integer registers, all eight `xmm` registers
/// and [`STACK_SLOTS`] stack slots filled from a [`Frame`].
#[cfg(target_arch = "x86_64")]
#[rustfmt::skip]
type Entry = unsafe extern "C" fn(
    u64, u64, u64, u64, u64, u64,
    f64, f64, f64, f64, f64, f64, f64, f64,
    u64, u64, u64, u64, u64, u64, u64, u64,
    u64, u64, u64, u64, u64, u64, u64, u64,
    u64, u64, u64, u64, u64, u64, u64, u64,
    u64, u64, u64, u64, u64, u64, u64, u64,
);
#[cfg(target_arch = "x86_64")]
const _: () = assert!(ABI.int_regs == 6 && ABI.float_regs == 8 && STACK_SLOTS == 32);

/// Every kernel entry point, called with all eight `a` registers, all eight `fa` registers
/// and [`STACK_SLOTS`] stack slots filled from a [`Frame`].
#[cfg(target_arch = "riscv64")]
#[rustfmt::skip]
type Entry = unsafe extern "C" fn(
    u64, u64, u64, u64, u64, u64, u64, u64,
    f64, f64, f64, f64, f64, f64, f64, f64,
    u64, u64, u64, u64, u64, u64, u64, u64,
    u64, u64, u64, u64, u64, u64, u64, u64,
    u64, u64, u64, u64, u64, u64, u64, u64,
    u64, u64, u64, u64, u64, u64, u64, u64,
);
#[cfg(target_arch = "riscv64")]
const _: () = assert!(ABI.int_regs == 8 && ABI.float_regs == 8 && STACK_SLOTS == 32);

/// Calls `frame`'s entry point. The float registers are passed as `f64`s carrying the frame's
/// raw bits: an `f32` argument is read from the low 32 bits of its register, and moving a value
/// between registers never changes its bits (NaN-boxed `f32`s included).
///
/// # Safety
/// `entry` must be a kernel entry point whose arguments `frame` was laid out for.
#[rustfmt::skip]
unsafe fn call(entry: Entry, frame: &Frame) {
    let a = &frame.int_regs;
    let f = frame.float_regs.map(f64::from_bits);
    let s = &frame.stack;
    #[cfg(target_arch = "x86_64")]
    unsafe {
        entry(
            a[0], a[1], a[2], a[3], a[4], a[5],
            f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7],
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15],
            s[16], s[17], s[18], s[19], s[20], s[21], s[22], s[23],
            s[24], s[25], s[26], s[27], s[28], s[29], s[30], s[31],
        )
    }
    #[cfg(target_arch = "riscv64")]
    unsafe {
        entry(
            a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
            f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7],
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15],
            s[16], s[17], s[18], s[19], s[20], s[21], s[22], s[23],
            s[24], s[25], s[26], s[27], s[28], s[29], s[30], s[31],
        )
    }
}

/// Kernel libraries this process has loaded, by path. A library stays loaded for the rest of
/// the process, so every launch after the first is just a lookup.
///
/// Resolved entry points are cached too, so a launch after the first costs one map lookup
/// rather than a `dlsym` string search.
#[derive(Default)]
pub struct Libraries(Mutex<LoadedLibraries>);

#[derive(Default)]
struct LoadedLibraries {
    libraries: HashMap<PathBuf, Arc<KernelLibrary>>,
    entries: HashMap<(PathBuf, String), Entry>,
}

impl Libraries {
    /// The entry point `name` of the kernel library at `path`, loading the library on first
    /// use.
    fn entry(&self, path: &Path, name: &str) -> Result<Entry> {
        let key = (path.to_path_buf(), name.to_string());
        if let Some(entry) = self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entries
            .get(&key)
        {
            return Ok(*entry);
        }
        let library = self.get(path)?;
        // Safety: the entry point TritonCPU generated takes the kernel's own arguments, then
        // the program id and grid, which is what the launcher's frame lays out. The library
        // stays loaded for the rest of the process (it is never removed from the map), so the
        // pointer stays valid.
        let entry: Entry = unsafe { std::mem::transmute(library.symbol(name)?) };
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entries
            .insert(key, entry);
        Ok(entry)
    }

    fn get(&self, path: &Path) -> Result<Arc<KernelLibrary>> {
        let mut loaded = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(library) = loaded.libraries.get(path) {
            return Ok(Arc::clone(library));
        }
        load_libm()?;
        let library = Arc::new(KernelLibrary::load(path)?);
        loaded
            .libraries
            .insert(path.to_path_buf(), Arc::clone(&library));
        Ok(library)
    }
}

/// Kernels call libm (e.g. `expf`) without listing it as a dependency, so make its symbols
/// globally available before loading one -- as teeny-riscv's QEMU trampoline does.
fn load_libm() -> Result<()> {
    static LIBM: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    LIBM.get_or_init(|| {
        use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};
        // Safety: libm's initializers are the system's own.
        let libm = unsafe { Library::open(Some("libm.so.6"), RTLD_NOW | RTLD_GLOBAL) }
            .map_err(|e| format!("dlopen(libm.so.6) failed: {e}"))?;
        std::mem::forget(libm);
        Ok(())
    })
    .clone()
    .map_err(|e| anyhow!(e))
}

/// The threads launches spread their program ids over, created once on the first launch:
/// [`pool_threads`] of them counting the launching thread.
///
/// Workers spin for `<prefix>_SPIN_US` microseconds (default 200) after a job before sleeping,
/// so the thousands of short launches a model step makes reach awake threads instead of paying
/// an OS wake-up each; see [`SpinPool`]. Each worker runs [`CpuArch::on_worker_start`] first.
///
/// There is one pool per process. Only the host's own architecture launches natively, so it is
/// only ever created for one `A`.
fn pool<A: CpuArch>() -> &'static SpinPool {
    static POOL: OnceLock<SpinPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = pool_threads::<A>();
        let spin = Duration::from_micros(env_usize::<A>("SPIN_US").unwrap_or(200) as u64);
        let workers = threads - 1;
        SpinPool::new(A::THREAD_NAME, threads, spin, move |i| {
            A::on_worker_start(i, workers)
        })
    })
}

/// `<prefix>_<name>` as a number, where `<prefix>` is `A`'s [`CpuArch::ENV_PREFIX`].
fn env_usize<A: CpuArch>(name: &str) -> Option<usize> {
    std::env::var(format!("{}_{name}", A::ENV_PREFIX))
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
}

/// The launcher pool's thread count, counting the launching thread: `<prefix>_THREADS`, or
/// every core the process may use.
fn pool_threads<A: CpuArch>() -> usize {
    env_usize::<A>("THREADS")
        .or_else(|| std::thread::available_parallelism().ok().map(Into::into))
        .unwrap_or(1)
        .max(1)
}

/// The units a CPU device of architecture `A` launches on: unit 0, the whole device, which is
/// the launcher's pool ([`launch`]); then one per core group ([`crate::groups`]), in their
/// configured order, each running kernels compiled for its group's capability.
pub fn units<A: CpuArch>() -> Result<Vec<UnitInfo>> {
    let mut units = vec![UnitInfo::whole_device(
        pool_threads::<A>(),
        MemoryDomain::Host,
    )];
    let groups = crate::groups::groups::<A>().map_err(anyhow::Error::msg)?;
    for (i, group) in groups.configured().enumerate() {
        units.push(UnitInfo {
            id: UnitId(u16::try_from(i + 1)?),
            name: group.name.clone(),
            capability: group.capability.clone(),
            threads: group.workers,
            domain: MemoryDomain::Host,
        });
    }
    Ok(units)
}

/// A launch ready to run: the entry point, the argument frame, where the program id goes in
/// it, and the grid.
struct Prepared {
    entry: Entry,
    frame: Frame,
    pid_slots: ProgramIdSlots,
    grid: [u32; 3],
}

impl Prepared {
    /// Checks `A` is this host's architecture, and lays out `args` for `entry_point` from
    /// `library`.
    fn new<A: CpuArch, Args: KernelArgs>(
        libraries: &Libraries,
        library: &Path,
        entry_point: &str,
        grid: [u32; 3],
        args: &Args,
    ) -> Result<Self> {
        if !A::TARGET_TRIPLE.starts_with(std::env::consts::ARCH) {
            bail!(
                "{entry_point} is an {} kernel ({}), which can't run natively on this {} host",
                A::NAME,
                A::TARGET_TRIPLE,
                std::env::consts::ARCH
            );
        }
        let slots = SlotCollector::collect(args);
        let Some((frame, pid_slots)) = Frame::new(&ABI, &slots, grid) else {
            bail!(
                "{entry_point} takes {} arguments, more than the {} launcher passes on the stack \
                 ({STACK_SLOTS} slots)",
                slots.len(),
                A::NAME
            );
        };
        let entry = libraries.entry(library, entry_point)?;
        Ok(Self {
            entry,
            frame,
            pid_slots,
            grid,
        })
    }

    /// How many program ids the launch has.
    fn total(&self) -> u64 {
        self.grid.iter().map(|&n| u64::from(n)).product()
    }

    /// What every thread of a launch spread over `threads` threads runs: pull small chunks of
    /// program ids until none are left, so uneven per-id costs, and slower threads, still
    /// balance.
    fn job(self, threads: u64) -> impl Fn() + Send + Sync + 'static {
        let total = self.total();
        let [gx, gy, _] = self.grid.map(u64::from);
        let chunk = (total / (threads * 8)).max(1);
        let next = AtomicU64::new(0);
        move || {
            let mut frame = self.frame.clone();
            loop {
                let start = next.fetch_add(chunk, Ordering::Relaxed);
                if start >= total {
                    break;
                }
                for id in start..(start + chunk).min(total) {
                    let pid = [id % gx, (id / gx) % gy, id / (gx * gy)].map(|n| n as u32);
                    frame.set_program_id(&self.pid_slots, pid);
                    // Safety: see `Libraries::entry`.
                    unsafe { call(self.entry, &frame) };
                }
            }
        }
    }
}

/// Runs the kernel `entry_point` from `library` once for every program id in `grid`, with
/// `args`, in this process.
///
/// Program ids are independent (as on a GPU), so they run in parallel on the pool's threads.
/// Every pointer in `args` addresses host memory the kernel reads and writes directly. Fails
/// if `A` isn't this host's architecture, whose calling convention the launcher uses.
pub fn launch<A: CpuArch, Args: KernelArgs>(
    libraries: &Libraries,
    library: &Path,
    entry_point: &str,
    grid: [u32; 3],
    args: &Args,
) -> Result<()> {
    let prepared = Prepared::new::<A, Args>(libraries, library, entry_point, grid, args)?;
    A::on_launch();
    let pool = pool::<A>();
    let threads = (pool.threads() as u64).min(prepared.total()).max(1);
    let job = prepared.job(threads);
    if threads == 1 {
        job();
    } else {
        // Every pool thread pulls chunks until none are left, so slower threads (an efficiency
        // core, or a K3's A100 cores next to its X100 ones) simply take fewer.
        pool.run(&job);
    }
    Ok(())
}

/// Runs the kernel `entry_point` from `library`, compiled for `capability`, on `unit` of
/// [`units`], and returns once it has finished: as [`launch`] for unit 0; on a core group's
/// workers, handed to them by its lead, for the others. The calling thread runs none of it.
///
/// A group runs only kernels compiled for its own capability: a kernel for another, or one
/// whose capability wasn't recorded, is refused, even where this CPU could run it.
#[allow(clippy::too_many_arguments)]
pub fn launch_on<A: CpuArch, Args: KernelArgs>(
    libraries: &Libraries,
    unit: UnitId,
    library: &Path,
    entry_point: &str,
    capability: Option<&str>,
    grid: [u32; 3],
    args: &Args,
) -> Result<()> {
    if unit == UnitId::WHOLE_DEVICE {
        return launch::<A, Args>(libraries, library, entry_point, grid, args);
    }
    let groups = crate::groups::groups::<A>().map_err(anyhow::Error::msg)?;
    let Some(config) = groups.configured().nth(usize::from(unit.0) - 1) else {
        let names: Vec<String> = units::<A>()?
            .iter()
            .map(|u| format!("{} ({})", u.id.0, u.name))
            .collect();
        bail!(
            "there is no {unit} to launch {entry_point} on; the units are {}",
            names.join(", ")
        );
    };
    check_capability::<A>(
        &config.name,
        config.capability.as_deref(),
        entry_point,
        capability,
    )?;
    let group = groups.get(&config.name).map_err(anyhow::Error::msg)?;
    let prepared = Prepared::new::<A, Args>(libraries, library, entry_point, grid, args)?;
    let threads = (group.workers() as u64).min(prepared.total()).max(1);
    let job = prepared.job(threads);
    group
        .on_lead(move |workers| workers.run(&job))
        .map_err(anyhow::Error::msg)?;
    *GROUP_LAUNCHES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .entry(config.name.clone())
        .or_default() += 1;
    Ok(())
}

/// Launches each core group has finished, by group name.
static GROUP_LAUNCHES: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());

/// How many launches core group `group` has run to completion in this process ([`launch_on`]),
/// which shows where a placed kernel ran.
pub fn group_launches(group: &str) -> u64 {
    GROUP_LAUNCHES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(group)
        .copied()
        .unwrap_or(0)
}

/// Fails unless a kernel compiled for `program` may run on core group `group`, whose kernels
/// are compiled for `group_capability` (`None`: the process's target, which takes any).
fn check_capability<A: CpuArch>(
    group: &str,
    group_capability: Option<&str>,
    entry_point: &str,
    program: Option<&str>,
) -> Result<()> {
    let Some(wanted) = group_capability else {
        return Ok(());
    };
    let Some(have) = program else {
        bail!(
            "{entry_point} doesn't record the capability it was compiled for, so it can't run on \
             core group `{group}`, whose kernels are compiled for {wanted}; load it with \
             Backend::load_program_for"
        );
    };
    let parse = |c: &str| {
        c.parse::<A::Capability>()
            .map_err(|e| anyhow!("capability `{c}`: {e}"))
    };
    if parse(have)? != parse(wanted)? {
        bail!(
            "{entry_point} was compiled for {have}, but core group `{group}` runs kernels \
             compiled for {wanted}; compile it for {wanted} to run it there"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groups::tests::DefaultArch;

    #[test]
    fn test_unset_groups_keeps_the_caller_share() {
        assert!(std::env::var("TEENY_TEST_DEFAULT_GROUPS").is_err());
        let pool = pool::<DefaultArch>();
        assert_eq!(pool.threads(), pool.workers() + 1);
        let caller = std::thread::current().id();
        let ran_on_caller = std::sync::atomic::AtomicBool::new(false);
        pool.run(&|| {
            if std::thread::current().id() == caller {
                ran_on_caller.store(true, Ordering::SeqCst);
            }
        });
        assert!(ran_on_caller.load(Ordering::SeqCst));
    }
}
