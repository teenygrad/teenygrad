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

//! Detects the RISC-V CPU this process runs on, for the `host` target: it must have the V
//! (vector) extension, and a SpacemiT K1 or K3 gets its own [`Capability`] (and with it the
//! 256-bit vector width) rather than the generic one.
//!
//! Also finds a K3's two kinds of core, for its core groups ([`k3_core_groups`]), and moves
//! threads onto them.
//!
//! On the K3 (measured on a Pico-ITX board, kernel 6.18):
//! - CPUs 0-7 are X100s and 8-15 A100s, in clusters of four. `/proc/cpuinfo`'s `model name`
//!   says which each is; the device tree's `cpu-ai` property marks the A100s too, but
//!   `cpu_capacity` and `cluster_id` don't tell them apart.
//! - A process starts allowed on the X100s only, and `sched_setaffinity` refuses an A100.
//!   Writing a thread id to `/proc/set_ai_thread` moves that thread to all eight A100s.
//! - The move is one-way: the thread can then narrow its affinity among the A100s, but
//!   `sched_setaffinity` back to an X100 fails with `EINVAL`, and threads it starts inherit
//!   the A100 mask. So only threads made for the `a100` group are ever moved; the thread that
//!   starts a group never is.

use crate::compiler::target::Capability;

/// `AT_HWCAP`'s bit for an ISA extension: bit `n` is the `n`th letter.
const HWCAP_V: u64 = 1 << (b'V' - b'A');

/// SpacemiT's JEDEC vendor id, as `/proc/cpuinfo` prints it.
const SPACEMIT_VENDOR: &str = "0x710";

/// The [`Capability`] of the RISC-V CPU this process runs on, or why the `host` target can't
/// use it: it isn't riscv64, it lacks the V extension, or its vectors are narrower than the
/// detected chip's capability assumes.
pub fn detect() -> Result<Capability, String> {
    if !cfg!(target_arch = "riscv64") {
        return Err(format!(
            "the RISC-V `host` target needs a riscv64 CPU, but this process runs on {}",
            std::env::consts::ARCH
        ));
    }
    let hwcap = hwcap().ok_or_else(|| {
        "the RISC-V `host` target could not read this CPU's extensions from /proc/self/auxv"
            .to_string()
    })?;
    if hwcap & HWCAP_V == 0 {
        return Err(format!(
            "this RISC-V CPU is not supported by the `host` target: it has no V (vector) \
             extension (AT_HWCAP {hwcap:#x}), and every teenygrad RISC-V kernel uses RVV 1.0"
        ));
    }
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let capability = capability_from_cpuinfo(&cpuinfo);
    check_vlen(capability, vlen_bits())?;
    Ok(capability)
}

/// The chip `/proc/cpuinfo` describes: a SpacemiT part by its cores' model name (X60 cores
/// are a K1; X100 and A100 cores are a K3), and [`Capability::GenericRvv1_0`] for anything
/// else. Never [`Capability::SpacemitK3Ai`]: `host` kernels run on whichever cores the
/// launcher's threads land on, and that capability's run on the A100 cores only.
pub(crate) fn capability_from_cpuinfo(cpuinfo: &str) -> Capability {
    let field = |name: &str| {
        cpuinfo.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            (key.trim() == name).then(|| value.trim())
        })
    };
    if field("mvendorid") != Some(SPACEMIT_VENDOR) {
        return Capability::GenericRvv1_0;
    }
    let model = field("model name").unwrap_or_default();
    if model.contains("X100") || model.contains("A100") {
        Capability::SpacemitK3
    } else if model.contains("X60") {
        Capability::SpacemitK1
    } else {
        Capability::GenericRvv1_0
    }
}

/// Fails when this CPU's vectors (`vlen` bits) are narrower than `capability` assumes, so a
/// kernel would compute with lanes that don't exist.
fn check_vlen(capability: Capability, vlen: usize) -> Result<(), String> {
    let min = capability.min_vlen_bits();
    if vlen < min {
        return Err(format!(
            "this RISC-V CPU is not supported by the `host` target: it looks like a \
             {capability} from /proc/cpuinfo, whose kernels assume {min}-bit vectors, but its \
             vectors are {vlen} bits; set TEENYC_CAPABILITY=generic-rvv1.0 to compile for it \
             anyway"
        ));
    }
    Ok(())
}

/// `AT_HWCAP` from the process's auxiliary vector: pairs of native-endian words, a type then
/// a value, ending at `AT_NULL`.
fn hwcap() -> Option<u64> {
    const AT_HWCAP: u64 = 16;
    let auxv = std::fs::read("/proc/self/auxv").ok()?;
    auxv.as_chunks::<16>().0.iter().find_map(|pair| {
        let (kind, value) = pair.split_at(8);
        let word = |bytes: &[u8]| u64::from_ne_bytes(bytes.try_into().unwrap_or_default());
        (word(kind) == AT_HWCAP).then(|| word(value))
    })
}

/// This CPU's vector register width in bits (`vlenb` × 8). Only called once `AT_HWCAP`
/// shows the V extension, without which reading `vlenb` traps.
fn vlen_bits() -> usize {
    #[cfg(target_arch = "riscv64")]
    {
        let vlenb: usize;
        // Safety: reading the read-only `vlenb` CSR has no side effects, and the caller has
        // checked the V extension that defines it is present.
        unsafe {
            std::arch::asm!(
                ".option push",
                ".option arch, +v",
                "csrr {0}, vlenb",
                ".option pop",
                out(reg) vlenb,
                options(nomem, nostack),
            );
        }
        vlenb * 8
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        0
    }
}

/// Moves the calling thread to the K3's A100 cores for `TEENY_RISCV_AI_THREADS`. Warns once
/// and stays put where that fails.
pub(crate) fn move_to_ai_cores() {
    static WARNED: std::sync::Once = std::sync::Once::new();
    if let Err(e) = move_to_a100() {
        WARNED.call_once(|| {
            eprintln!("TEENY_RISCV_AI_THREADS: {e}; the thread runs where it is");
        });
    }
}

/// What `TEENY_RISCV_AI_THREADS` (its value `value`) asks of a launcher pool of `workers`
/// workers: how many of them move to the A100 cores, and the deprecation warning to print.
pub(crate) fn ai_threads(value: Option<&str>, workers: usize) -> (usize, Option<String>) {
    let Some(value) = value else {
        return (0, None);
    };
    let ai = value.trim().parse::<usize>().unwrap_or(0).min(workers);
    let warning = format!(
        "TEENY_RISCV_AI_THREADS is deprecated and will be removed: it mixes X100 and A100 \
         cores in one launcher pool ({ai} of {workers} workers on the A100s). Name the K3's \
         core groups instead, as in TEENY_RISCV_GROUPS=x100:6,a100:7"
    );
    (ai, Some(warning))
}

/// The K3's CPUs by kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct K3Cpus {
    /// The X100 cores.
    pub x100: Vec<usize>,
    /// The A100 cores.
    pub a100: Vec<usize>,
}

/// The X100 and A100 CPUs `/proc/cpuinfo` lists, or `None` unless it describes a SpacemiT
/// chip with both.
pub(crate) fn k3_cpus_from_cpuinfo(cpuinfo: &str) -> Option<K3Cpus> {
    let mut cpus = K3Cpus {
        x100: Vec::new(),
        a100: Vec::new(),
    };
    for block in cpuinfo.split("\n\n") {
        let field = |name: &str| {
            block.lines().find_map(|line| {
                let (key, value) = line.split_once(':')?;
                (key.trim() == name).then(|| value.trim())
            })
        };
        let Some(cpu) = field("processor").and_then(|p| p.parse::<usize>().ok()) else {
            continue;
        };
        if field("mvendorid") != Some(SPACEMIT_VENDOR) {
            return None;
        }
        let model = field("model name").unwrap_or_default();
        if model.contains("X100") {
            cpus.x100.push(cpu);
        } else if model.contains("A100") {
            cpus.a100.push(cpu);
        }
    }
    (!cpus.x100.is_empty() && !cpus.a100.is_empty()).then_some(cpus)
}

/// This machine's K3 CPUs, read once; `None` when it isn't a K3.
fn k3_cpus() -> Option<&'static K3Cpus> {
    static CPUS: std::sync::OnceLock<Option<K3Cpus>> = std::sync::OnceLock::new();
    CPUS.get_or_init(|| k3_cpus_from_cpuinfo(&std::fs::read_to_string("/proc/cpuinfo").ok()?))
        .as_ref()
}

/// A CPU list as Linux prints one, such as `0-3,8,10-11`.
pub(crate) fn parse_cpu_list(list: &str) -> Vec<usize> {
    list.trim()
        .split(',')
        .filter(|r| !r.is_empty())
        .filter_map(|range| {
            let (lo, hi) = range.split_once('-').unwrap_or((range, range));
            Some(lo.trim().parse::<usize>().ok()?..=hi.trim().parse::<usize>().ok()?)
        })
        .flatten()
        .collect()
}

/// The CPUs the process's main thread may run on: what it was started with, such as a
/// `taskset` mask, whichever thread asks.
fn process_cpus() -> Vec<usize> {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .map(parse_cpu_list)
        .unwrap_or_default()
}

/// The K3's core groups, for CPUs `cpus` in a process allowed on `allowed`:
///
/// - `x100`: the X100s the process may use, one worker each. Kernels are compiled for
///   `spacemit-k3`, which runs on either kind of core, until the X100's own capability
///   exists (#360). Omitted when the process may use no X100.
/// - `a100`: every A100, one worker each, for `spacemit-k3-ai`. A process is never allowed
///   on them at start, so its mask doesn't limit them.
pub(crate) fn k3_groups(cpus: &K3Cpus, allowed: &[usize]) -> Vec<teeny_elf::CoreGroup> {
    let x100 = cpus.x100.iter().filter(|c| allowed.contains(c)).count();
    let mut groups = Vec::new();
    if x100 > 0 {
        groups.push(teeny_elf::CoreGroup {
            name: "x100".to_string(),
            capability: Some(Capability::SpacemitK3.to_string()),
            workers: x100,
            enter: enter_x100,
        });
    }
    groups.push(teeny_elf::CoreGroup {
        name: "a100".to_string(),
        capability: Some(Capability::SpacemitK3Ai.to_string()),
        workers: cpus.a100.len(),
        enter: move_to_a100,
    });
    groups
}

/// This machine's core groups if it is a K3 ([`k3_groups`]), or `None`.
pub(crate) fn k3_core_groups() -> Option<Vec<teeny_elf::CoreGroup>> {
    Some(k3_groups(k3_cpus()?, &process_cpus()))
}

/// [`teeny_elf::CoreGroup::enter`] for `x100`: limits the calling thread to the X100s the
/// process may use.
fn enter_x100() -> Result<(), String> {
    let cpus = k3_cpus().ok_or("this machine is not a SpacemiT K3")?;
    let allowed = process_cpus();
    let x100: Vec<usize> = cpus
        .x100
        .iter()
        .copied()
        .filter(|c| allowed.contains(c))
        .collect();
    affinity::set(&x100).map_err(|e| {
        format!(
            "could not move a thread to the X100 cores {x100:?}: {e}. A thread on the A100 \
             cores cannot come back, nor can the threads it starts: start the x100 group \
             from a thread that was never moved"
        )
    })
}

/// Moves the calling thread to the K3's A100 cores, through SpacemiT's `/proc/set_ai_thread`
/// (which takes a thread id), and checks that it is only allowed on them afterwards. The
/// `a100` group's [`teeny_elf::CoreGroup::enter`]. There is no way back (see the module docs).
fn move_to_a100() -> Result<(), String> {
    let tid = std::fs::read_link("/proc/thread-self")
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .ok_or("could not read this thread's id from /proc/thread-self")?;
    std::fs::write("/proc/set_ai_thread", &tid).map_err(|e| {
        format!("could not move thread {tid} to the AI cores: /proc/set_ai_thread: {e}")
    })?;
    let now = affinity::get().map_err(|e| format!("thread {tid}: {e}"))?;
    let a100 = k3_cpus().map(|c| c.a100.as_slice()).unwrap_or_default();
    if now.is_empty() || now.iter().any(|c| !a100.contains(c)) {
        return Err(format!(
            "/proc/set_ai_thread accepted thread {tid}, but it may still run on CPUs {now:?}, \
             not only the A100s {a100:?}"
        ));
    }
    Ok(())
}

/// The calling thread's CPU affinity, through glibc.
mod affinity {
    /// Linux's `cpu_set_t`: 1024 CPUs.
    type CpuSet = [u64; 16];

    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const CpuSet) -> i32;
        fn sched_getaffinity(pid: i32, size: usize, mask: *mut CpuSet) -> i32;
    }

    /// Allows the calling thread on `cpus` only.
    pub(super) fn set(cpus: &[usize]) -> Result<(), String> {
        let mut mask: CpuSet = [0; 16];
        for &cpu in cpus {
            if cpu >= 1024 {
                return Err(format!("CPU {cpu} is past the 1024 a cpu_set_t holds"));
            }
            mask[cpu / 64] |= 1 << (cpu % 64);
        }
        // Safety: `mask` is a `cpu_set_t`-sized buffer that outlives the call; pid 0 is the
        // calling thread.
        if unsafe { sched_setaffinity(0, size_of::<CpuSet>(), &mask) } != 0 {
            return Err(format!(
                "sched_setaffinity({cpus:?}): {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(())
    }

    /// The CPUs the calling thread may run on.
    pub(super) fn get() -> Result<Vec<usize>, String> {
        let mut mask: CpuSet = [0; 16];
        // Safety: as for `set`; the kernel writes at most `size` bytes.
        if unsafe { sched_getaffinity(0, size_of::<CpuSet>(), &mut mask) } != 0 {
            return Err(format!(
                "sched_getaffinity: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok((0..1024)
            .filter(|&c| mask[c / 64] & (1 << (c % 64)) != 0)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Capability, K3Cpus, ai_threads, capability_from_cpuinfo, check_vlen, k3_cpus,
        k3_cpus_from_cpuinfo, k3_groups, parse_cpu_list,
    };
    use crate::compiler::target::RiscvArch;
    use std::time::Duration;
    use teeny_elf::groups::{Groups, configure};

    /// A K3's `/proc/cpuinfo`, trimmed: CPUs 0-7 X100, 8-15 A100.
    fn k3_cpuinfo() -> String {
        (0..16)
            .map(|cpu| {
                let model = if cpu < 8 { "X100" } else { "A100" };
                format!(
                    "processor\t: {cpu}\nhart\t\t: {cpu}\nmodel name\t: Spacemit(R) {model}\n\
                     mvendorid\t: 0x710\n"
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn test_k3_cpus_come_from_each_processors_model() {
        let cpus = k3_cpus_from_cpuinfo(&k3_cpuinfo()).unwrap();
        assert_eq!(cpus.x100, (0..8).collect::<Vec<_>>());
        assert_eq!(cpus.a100, (8..16).collect::<Vec<_>>());
    }

    #[test]
    fn test_k1_and_other_cpus_have_no_k3_groups() {
        let k1 = k3_cpuinfo().replace("X100", "X60").replace("A100", "X60");
        assert_eq!(k3_cpus_from_cpuinfo(&k1), None);
        let only_x100 = k3_cpuinfo().replace("A100", "X100");
        assert_eq!(k3_cpus_from_cpuinfo(&only_x100), None);
        let other_vendor = k3_cpuinfo().replace("0x710", "0x5b7");
        assert_eq!(k3_cpus_from_cpuinfo(&other_vendor), None);
        assert_eq!(k3_cpus_from_cpuinfo(""), None);
    }

    #[test]
    fn test_cpu_lists_parse_ranges_and_singles() {
        assert_eq!(parse_cpu_list("0-3,8,10-11\n"), vec![0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(parse_cpu_list("5"), vec![5]);
        assert_eq!(parse_cpu_list(""), Vec::<usize>::new());
    }

    #[test]
    fn test_k3_groups_are_x100_and_a100() {
        let cpus = K3Cpus {
            x100: (0..8).collect(),
            a100: (8..16).collect(),
        };
        let groups = k3_groups(&cpus, &(0..8).collect::<Vec<_>>());
        let summary: Vec<_> = groups
            .iter()
            .map(|g| (g.name.as_str(), g.workers, g.capability.as_deref()))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("x100", 8, Some("spacemit-k3")),
                ("a100", 8, Some("spacemit-k3-ai"))
            ]
        );
        // A `taskset` mask limits the X100s, not the A100s, which no mask can name.
        let groups = k3_groups(&cpus, &[0, 1, 2]);
        assert_eq!((groups[0].workers, groups[1].workers), (3, 8));
        let groups = k3_groups(&cpus, &[]);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].name, "a100");
    }

    #[test]
    fn test_riscv_groups_unset_matches_single_pool() {
        if k3_cpus().is_some() {
            eprintln!("skipped: this machine is a K3, whose groups are x100 and a100");
            return;
        }
        let configured = configure::<RiscvArch>(None, None).unwrap();
        assert_eq!(configured.len(), 1);
        let (all, delay) = &configured[0];
        assert_eq!(all.name, "all");
        assert_eq!(all.capability, None);
        assert_eq!(
            all.workers,
            std::thread::available_parallelism().map_or(1, Into::into)
        );
        assert_eq!(*delay, Duration::ZERO);
        let err = configure::<RiscvArch>(Some("x100:6,a100:7"), None).unwrap_err();
        assert!(err.contains("no core group `x100`"), "{err}");
    }

    #[test]
    fn test_ai_threads_env_warns_and_builds_one_pool() {
        assert_eq!(ai_threads(None, 15), (0, None));
        let (ai, warning) = ai_threads(Some("7"), 15);
        assert_eq!(ai, 7);
        let warning = warning.unwrap();
        assert!(warning.contains("deprecated"), "{warning}");
        assert!(warning.contains("one launcher pool"), "{warning}");
        assert!(
            warning.contains("TEENY_RISCV_GROUPS=x100:6,a100:7"),
            "{warning}"
        );
        assert_eq!(ai_threads(Some("99"), 15).0, 15);
    }

    /// On a K3: every thread of the `name` group, lead included, may run only on `expected`.
    fn group_threads_stay_on(name: &str, expected: &[usize]) {
        let groups = Groups::new(
            "teeny-test",
            configure::<RiscvArch>(None, None).unwrap(),
            Duration::from_micros(50),
        );
        let (lead, workers) = groups
            .get(name)
            .unwrap()
            .on_lead(|w| {
                let masks = std::sync::Mutex::new(Vec::new());
                w.run(&|| masks.lock().unwrap().push(super::affinity::get().unwrap()));
                (super::affinity::get().unwrap(), masks.into_inner().unwrap())
            })
            .unwrap();
        assert_eq!(workers.len(), groups.get(name).unwrap().workers());
        for mask in workers.iter().chain([&lead]) {
            assert!(
                !mask.is_empty() && mask.iter().all(|c| expected.contains(c)),
                "a {name} thread may run on {mask:?}, outside {expected:?}"
            );
        }
        // The thread that started the group stays where it was.
        let here = super::affinity::get().unwrap();
        assert!(here.iter().all(|c| !k3_cpus().unwrap().a100.contains(c)));
    }

    #[test]
    fn test_a100_group_threads_are_on_ai_cpus() {
        let Some(cpus) = k3_cpus() else {
            eprintln!("skipped: needs a SpacemiT K3");
            return;
        };
        group_threads_stay_on("a100", &cpus.a100);
    }

    #[test]
    fn test_x100_group_threads_are_on_x100_cpus() {
        let Some(cpus) = k3_cpus() else {
            eprintln!("skipped: needs a SpacemiT K3");
            return;
        };
        group_threads_stay_on("x100", &cpus.x100);
    }

    /// The first hart of a SpacemiT K3 (a Pico-ITX board), trimmed.
    const K3: &str = "processor\t: 0\nhart\t\t: 0\nmodel name\t: Spacemit(R) X100\n\
                      isa\t\t: rv64imafdcvh_zicbom\nmmu\t\t: sv39\nmvendorid\t: 0x710\n\
                      marchid\t\t: 0x8000000058000002\n";

    #[test]
    fn test_spacemit_chips_are_recognised_by_their_cores() {
        assert_eq!(capability_from_cpuinfo(K3), Capability::SpacemitK3);
        let a100 = K3.replace("X100", "A100");
        assert_eq!(capability_from_cpuinfo(&a100), Capability::SpacemitK3);
        let k1 = K3.replace("X100", "X60");
        assert_eq!(capability_from_cpuinfo(&k1), Capability::SpacemitK1);
    }

    #[test]
    fn test_other_cpus_are_generic() {
        let other_vendor = K3.replace("0x710", "0x5b7");
        assert_eq!(
            capability_from_cpuinfo(&other_vendor),
            Capability::GenericRvv1_0
        );
        let other_core = K3.replace("X100", "X200");
        assert_eq!(
            capability_from_cpuinfo(&other_core),
            Capability::GenericRvv1_0
        );
        assert_eq!(capability_from_cpuinfo(""), Capability::GenericRvv1_0);
    }

    #[test]
    fn test_vectors_narrower_than_the_chip_assumes_are_refused() {
        assert!(check_vlen(Capability::SpacemitK3, 256).is_ok());
        assert!(check_vlen(Capability::SpacemitK3, 1024).is_ok());
        assert!(check_vlen(Capability::GenericRvv1_0, 128).is_ok());
        let err = check_vlen(Capability::SpacemitK3, 128).unwrap_err();
        assert!(
            err.contains("assume 256-bit vectors, but its vectors are 128 bits"),
            "{err}"
        );
    }

    #[test]
    #[cfg(not(target_arch = "riscv64"))]
    fn test_another_architecture_is_refused() {
        let err = super::detect().unwrap_err();
        assert!(err.contains("needs a riscv64 CPU"), "{err}");
    }
}
