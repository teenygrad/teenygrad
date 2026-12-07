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

//! The RISC-V chips teenygrad knows, in one table ([`CHIPS`]): each chip's kinds of core,
//! how to recognise them, the capability each runs, and how a thread gets onto them.
//!
//! One table answers three questions:
//!
//! - **Which chip is this?** [`detect`] reads every processor's `mvendorid` and `marchid` from
//!   `/proc/cpuinfo` and finds the chip whose cores account for all of them. The `host`
//!   target compiles for that chip's [`Chip::portable`] capability.
//! - **What are its core groups?** One per kind of core present ([`core_groups`]), named and
//!   compiled as the table says, each worker on its own core.
//! - **What does a build for it compile?** [`Chip::units`]: every kind of core with its
//!   capability, from the chip's name alone, so a build host that isn't the chip can compile
//!   for every group.
//!
//! The ids are the cores' own (`marchid` is read from a CSR, not set by a device tree), and
//! are the ones LLVM's processor definitions record (`RISCVProcessors.td`).
//!
//! A chip that isn't in the table runs as one group, `all`, compiled for `generic-rvv1.0`.
//! If its processors report different `marchid`s it has cores teenygrad can't tell apart,
//! which is warned about once. To add a chip: its capabilities (one per kind of core whose
//! kernels differ, and one that runs on all of them) in [`Capability`], and a [`Chip`] here.

use std::sync::{Arc, OnceLock};

use teeny_elf::{CoreGroup, Placement, affinity};

use crate::compiler::target::Capability;

/// A RISC-V chip: one or more kinds of core.
#[derive(Debug, PartialEq, Eq)]
pub struct Chip {
    /// The chip's name, as `cargo teeny`'s targets spell it: `spacemit-k3`.
    pub name: &'static str,
    /// The vendor's JEDEC id, as every core reports it in `mvendorid`.
    pub vendor: u64,
    /// What every kind of core can run: the `host` target's capability on this chip.
    pub portable: Capability,
    /// The kinds of core, each a core group.
    pub cores: &'static [CoreType],
}

/// One kind of core on a [`Chip`].
#[derive(Debug, PartialEq, Eq)]
pub struct CoreType {
    /// Its core group's name: `x100`.
    pub group: &'static str,
    /// The `marchid` these cores report.
    pub marchid: u64,
    /// The capability its group's kernels are compiled for.
    pub capability: Capability,
    /// How a thread gets onto these cores.
    pub placement: PlacementKind,
}

/// How a thread gets onto a kind of core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementKind {
    /// `sched_setaffinity` to the cores of this kind the process may use.
    Affinity,
    /// SpacemiT's `/proc/set_ai_thread`, for cores a process is never allowed on at start.
    /// The move is one-way: the thread can't come back, and the threads it starts can't
    /// leave (measured on a K3).
    SpacemitAiThread,
}

/// SpacemiT's JEDEC vendor id.
const SPACEMIT: u64 = 0x710;

/// The chips teenygrad knows. See the module docs.
pub static CHIPS: &[Chip] = &[
    Chip {
        name: "spacemit-k1",
        vendor: SPACEMIT,
        portable: Capability::SpacemitK1,
        cores: &[CoreType {
            group: "x60",
            marchid: 0x8000_0000_5800_0001,
            capability: Capability::SpacemitK1,
            placement: PlacementKind::Affinity,
        }],
    },
    Chip {
        name: "spacemit-k3",
        vendor: SPACEMIT,
        portable: Capability::SpacemitK3,
        cores: &[
            CoreType {
                group: "x100",
                marchid: 0x8000_0000_5800_0002,
                capability: Capability::SpacemitK3X100,
                placement: PlacementKind::Affinity,
            },
            CoreType {
                group: "a100",
                marchid: 0x8000_0000_4100_0002,
                capability: Capability::SpacemitK3A100,
                placement: PlacementKind::SpacemitAiThread,
            },
        ],
    },
];

impl Chip {
    /// The chip called `name` in [`CHIPS`].
    pub fn by_name(name: &str) -> Option<&'static Chip> {
        CHIPS
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(name.trim()))
    }

    /// Every kind of core, as a group name and the capability its kernels are compiled for:
    /// what a build for this chip compiles, without running on it.
    pub fn units(&self) -> impl Iterator<Item = (&'static str, Capability)> + '_ {
        self.cores.iter().map(|c| (c.group, c.capability))
    }
}

/// One processor in `/proc/cpuinfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Processor {
    /// Its CPU number.
    pub cpu: usize,
    /// Its `mvendorid`, if listed.
    pub vendor: Option<u64>,
    /// Its `marchid`, if listed.
    pub marchid: Option<u64>,
}

/// The processors `/proc/cpuinfo` (its text `cpuinfo`) lists.
pub fn processors(cpuinfo: &str) -> Vec<Processor> {
    cpuinfo
        .split("\n\n")
        .filter_map(|block| {
            let field = |name: &str| {
                block.lines().find_map(|line| {
                    let (key, value) = line.split_once(':')?;
                    (key.trim() == name).then(|| value.trim())
                })
            };
            let hex = |name: &str| {
                let value = field(name)?;
                u64::from_str_radix(value.strip_prefix("0x").unwrap_or(value), 16).ok()
            };
            Some(Processor {
                cpu: field("processor")?.parse().ok()?,
                vendor: hex("mvendorid"),
                marchid: hex("marchid"),
            })
        })
        .collect()
}

/// A known chip, and the CPUs of each of its kinds of core.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Detected {
    /// The chip.
    pub chip: &'static Chip,
    /// The CPUs of each of `chip.cores`, in the same order; empty for a kind not present.
    pub cpus: Vec<Vec<usize>>,
}

/// The chip in [`CHIPS`] whose cores account for every one of `processors`, or `None`.
pub fn identify(processors: &[Processor]) -> Option<Detected> {
    if processors.is_empty() {
        return None;
    }
    CHIPS.iter().find_map(|chip| {
        let mut cpus = vec![Vec::new(); chip.cores.len()];
        for p in processors {
            if p.vendor != Some(chip.vendor) {
                return None;
            }
            let kind = chip
                .cores
                .iter()
                .position(|c| Some(c.marchid) == p.marchid)?;
            cpus[kind].push(p.cpu);
        }
        Some(Detected { chip, cpus })
    })
}

/// This machine's processors and chip, read once.
fn this_machine() -> &'static (Vec<Processor>, Option<Detected>) {
    static MACHINE: OnceLock<(Vec<Processor>, Option<Detected>)> = OnceLock::new();
    MACHINE.get_or_init(|| {
        let processors = processors(&std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default());
        let detected = identify(&processors);
        (processors, detected)
    })
}

/// The chip this process runs on, if [`CHIPS`] has it.
pub fn detect() -> Option<&'static Detected> {
    this_machine().1.as_ref()
}

/// The core groups of `detected`, for a process allowed on CPUs `allowed`: one per kind of
/// core with a CPU the process can reach, one worker per CPU.
///
/// An [`PlacementKind::Affinity`] kind gets the CPUs of it in `allowed`, so a `taskset` mask
/// shrinks it. A [`PlacementKind::SpacemitAiThread`] kind gets all of its CPUs: no mask can
/// name them before the move.
pub fn groups(detected: &Detected, allowed: &[usize]) -> Vec<CoreGroup> {
    detected
        .chip
        .cores
        .iter()
        .zip(&detected.cpus)
        .filter_map(|(core, cpus)| {
            let (cpus, placement) = match core.placement {
                PlacementKind::Affinity => {
                    let cpus: Vec<usize> = cpus
                        .iter()
                        .copied()
                        .filter(|c| allowed.contains(c))
                        .collect();
                    (cpus.clone(), Placement::Affinity(cpus))
                }
                PlacementKind::SpacemitAiThread => {
                    let expected = cpus.clone();
                    (
                        cpus.clone(),
                        Placement::Custom(Arc::new(move || spacemit_ai_thread(Some(&expected)))),
                    )
                }
            };
            (!cpus.is_empty()).then(|| CoreGroup {
                name: core.group.to_string(),
                capability: Some(core.capability.to_string()),
                workers: cpus.len(),
                placement,
            })
        })
        .collect()
}

/// [`teeny_elf::CpuArch::core_groups`] for RISC-V: the groups of the chip this process runs
/// on ([`groups`]), or one group, `all`, of every core on a chip [`CHIPS`] doesn't have.
pub fn core_groups() -> Vec<CoreGroup> {
    let (processors, detected) = this_machine();
    if let Some(detected) = detected {
        return groups(detected, &affinity::process_cpus());
    }
    if let Some(warning) = unknown_mixed_cores(processors) {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| eprintln!("warning: {warning}"));
    }
    vec![CoreGroup::all_cores()]
}

/// The warning for `processors` of a chip [`CHIPS`] doesn't have when they are of more than
/// one kind, or `None`.
pub fn unknown_mixed_cores(processors: &[Processor]) -> Option<String> {
    let mut kinds: Vec<(Option<u64>, Option<u64>)> =
        processors.iter().map(|p| (p.vendor, p.marchid)).collect();
    kinds.sort_unstable();
    kinds.dedup();
    if kinds.len() < 2 {
        return None;
    }
    let kinds: Vec<String> = kinds
        .iter()
        .map(|(vendor, marchid)| {
            let hex = |v: &Option<u64>| v.map_or("?".to_string(), |v| format!("{v:#x}"));
            format!("mvendorid {} marchid {}", hex(vendor), hex(marchid))
        })
        .collect();
    Some(format!(
        "this RISC-V chip has {} kinds of core ({}) that teenygrad doesn't know, so they run \
         as one core group, `all`, with kernels for generic-rvv1.0. Add the chip to \
         teeny_riscv::chips::CHIPS to give each kind its own group and kernels",
        kinds.len(),
        kinds.join("; ")
    ))
}

/// Moves the calling thread through SpacemiT's `/proc/set_ai_thread` (which takes a thread
/// id). With `expected`, also checks that the thread may then run on those CPUs only. There is
/// no way back (see [`PlacementKind::SpacemitAiThread`]).
pub(crate) fn spacemit_ai_thread(expected: Option<&[usize]>) -> Result<(), String> {
    let tid = std::fs::read_link("/proc/thread-self")
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .ok_or("could not read this thread's id from /proc/thread-self")?;
    std::fs::write("/proc/set_ai_thread", &tid).map_err(|e| {
        format!("could not move thread {tid} to the AI cores: /proc/set_ai_thread: {e}")
    })?;
    let Some(expected) = expected else {
        return Ok(());
    };
    let now = affinity::get().map_err(|e| format!("thread {tid}: {e}"))?;
    if now.is_empty() || now.iter().any(|c| !expected.contains(c)) {
        return Err(format!(
            "/proc/set_ai_thread accepted thread {tid}, but it may run on CPUs {}, not only \
             the AI cores {}",
            affinity::format_cpu_list(&now),
            affinity::format_cpu_list(expected)
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::target::RiscvArch;
    use std::time::Duration;
    use teeny_elf::groups::{Groups, configure};

    /// A `/proc/cpuinfo` with one processor per `(vendor, marchid)`, CPU numbers in order.
    fn cpuinfo(cores: &[(u64, u64)]) -> String {
        cores
            .iter()
            .enumerate()
            .map(|(cpu, (vendor, marchid))| {
                format!(
                    "processor\t: {cpu}\nhart\t\t: {cpu}\nmodel name\t: Some core\n\
                     mvendorid\t: {vendor:#x}\nmarchid\t\t: {marchid:#x}\n"
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    const X100: (u64, u64) = (SPACEMIT, 0x8000_0000_5800_0002);
    const A100: (u64, u64) = (SPACEMIT, 0x8000_0000_4100_0002);
    const X60: (u64, u64) = (SPACEMIT, 0x8000_0000_5800_0001);

    fn k3() -> String {
        cpuinfo(&[[X100; 8], [A100; 8]].concat())
    }

    #[test]
    fn test_k3_is_identified_by_each_cores_marchid() {
        let detected = identify(&processors(&k3())).unwrap();
        assert_eq!(detected.chip.name, "spacemit-k3");
        assert_eq!(detected.cpus[0], (0..8).collect::<Vec<_>>());
        assert_eq!(detected.cpus[1], (8..16).collect::<Vec<_>>());
    }

    #[test]
    fn test_k1_is_one_kind_of_core() {
        let detected = identify(&processors(&cpuinfo(&[X60; 8]))).unwrap();
        assert_eq!(detected.chip.name, "spacemit-k1");
        assert_eq!(detected.cpus, vec![(0..8).collect::<Vec<_>>()]);
    }

    #[test]
    fn test_a_chip_with_an_unknown_core_is_not_identified() {
        let unknown = (SPACEMIT, 0x8000_0000_9900_0001);
        assert_eq!(identify(&processors(&cpuinfo(&[X100, unknown]))), None);
        // A known core of another chip doesn't make a K3 a K1, nor the reverse.
        assert_eq!(identify(&processors(&cpuinfo(&[X100, X60]))), None);
        assert_eq!(identify(&processors(&cpuinfo(&[(0x5b7, X100.1)]))), None);
        assert_eq!(identify(&processors("")), None);
    }

    #[test]
    fn test_processors_without_ids_are_not_identified() {
        let no_ids = "processor\t: 0\nmodel name\t: Spacemit(R) X100\n";
        let ps = processors(no_ids);
        assert_eq!(
            ps,
            vec![Processor {
                cpu: 0,
                vendor: None,
                marchid: None
            }]
        );
        assert_eq!(identify(&ps), None);
    }

    #[test]
    fn test_k3_groups_are_x100_and_a100() {
        let detected = identify(&processors(&k3())).unwrap();
        let groups = groups(&detected, &(0..8).collect::<Vec<_>>());
        let summary: Vec<_> = groups
            .iter()
            .map(|g| (g.name.as_str(), g.workers, g.capability.as_deref()))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("x100", 8, Some("spacemit-k3-x100")),
                ("a100", 8, Some("spacemit-k3-a100"))
            ]
        );
        assert!(matches!(&groups[0].placement, Placement::Affinity(c) if c.len() == 8));
        assert!(matches!(groups[1].placement, Placement::Custom(_)));
        // A `taskset` mask limits the X100s, not the A100s, which no mask can name.
        let groups = super::groups(&detected, &[0, 1, 2]);
        assert_eq!((groups[0].workers, groups[1].workers), (3, 8));
        let groups = super::groups(&detected, &[]);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].name, "a100");
    }

    #[test]
    fn test_k3_units_need_no_board() {
        let units: Vec<_> = Chip::by_name("SpacemiT-K3").unwrap().units().collect();
        assert_eq!(
            units,
            vec![
                ("x100", Capability::SpacemitK3X100),
                ("a100", Capability::SpacemitK3A100)
            ]
        );
        assert!(Chip::by_name("spacemit-k9").is_none());
    }

    #[test]
    fn test_every_chip_is_consistent() {
        for chip in CHIPS {
            assert!(!chip.cores.is_empty(), "{}", chip.name);
            let mut groups: Vec<_> = chip.cores.iter().map(|c| c.group).collect();
            groups.sort_unstable();
            groups.dedup();
            assert_eq!(
                groups.len(),
                chip.cores.len(),
                "{}: a group name twice",
                chip.name
            );
            for core in chip.cores {
                // The portable capability's kernels must fit every core's vectors.
                assert!(
                    chip.portable.min_vlen_bits() <= core.capability.min_vlen_bits(),
                    "{}: {} assumes wider vectors than {}",
                    chip.name,
                    chip.portable,
                    core.group
                );
            }
        }
    }

    #[test]
    fn test_unknown_chip_with_mixed_cores_is_warned_about() {
        let mixed = processors(&cpuinfo(&[(0x5b7, 1), (0x5b7, 1), (0x5b7, 2)]));
        let warning = unknown_mixed_cores(&mixed).unwrap();
        assert!(warning.contains("2 kinds of core"), "{warning}");
        assert!(warning.contains("marchid 0x1") && warning.contains("marchid 0x2"));
        assert!(warning.contains("teeny_riscv::chips::CHIPS"), "{warning}");
        assert_eq!(
            unknown_mixed_cores(&processors(&cpuinfo(&[(0x5b7, 1); 4]))),
            None
        );
    }

    #[test]
    fn test_riscv_groups_unset_matches_single_pool() {
        if detect().is_some() {
            eprintln!("skipped: this machine is a chip with its own core groups");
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

    /// On a K3: every thread of the `name` group, lead included, may run only on `expected`,
    /// and the thread that started it hasn't moved.
    fn group_threads_stay_on(name: &str, expected: &[usize]) {
        let groups = Groups::new(
            "teeny-test",
            configure::<RiscvArch>(None, None).unwrap(),
            Duration::from_micros(50),
            || {},
        );
        let here = affinity::get().unwrap();
        let group = groups.get(name).unwrap();
        let (lead, workers) = group
            .on_lead(|w| {
                let masks = std::sync::Mutex::new(Vec::new());
                w.run(&|| masks.lock().unwrap().push(affinity::get().unwrap()));
                (affinity::get().unwrap(), masks.into_inner().unwrap())
            })
            .unwrap();
        assert_eq!(workers.len(), group.workers());
        for mask in workers.iter().chain([&lead]) {
            assert!(
                !mask.is_empty() && mask.iter().all(|c| expected.contains(c)),
                "a {name} thread may run on {mask:?}, outside {expected:?}"
            );
        }
        assert_eq!(affinity::get().unwrap(), here);
    }

    fn k3_cpus(group: &str) -> Option<Vec<usize>> {
        let detected = detect().filter(|d| d.chip.name == "spacemit-k3")?;
        let kind = detected.chip.cores.iter().position(|c| c.group == group)?;
        Some(detected.cpus[kind].clone())
    }

    #[test]
    fn test_a100_group_threads_are_on_ai_cpus() {
        let Some(cpus) = k3_cpus("a100") else {
            eprintln!("skipped: needs a SpacemiT K3");
            return;
        };
        group_threads_stay_on("a100", &cpus);
    }

    #[test]
    fn test_x100_group_threads_are_on_x100_cpus() {
        let Some(cpus) = k3_cpus("x100") else {
            eprintln!("skipped: needs a SpacemiT K3");
            return;
        };
        group_threads_stay_on("x100", &cpus);
    }
}
