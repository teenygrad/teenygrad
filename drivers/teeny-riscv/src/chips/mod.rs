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
//! which is warned about once.
//!
//! Each vendor's chips, and what else is particular to them (feature lists, a vendor's own
//! way of moving a thread onto its cores), are in the vendor's module, such as [`spacemit`].
//! To add a chip: its capabilities in [`Capability`] (one per kind of core whose kernels
//! differ, and one that runs on all of them), a [`Chip`] in its vendor's module, and the chip
//! in [`CHIPS`].

pub mod spacemit;

use std::sync::{Arc, OnceLock};

use teeny_elf::{CoreGroup, Placement, affinity};

use crate::compiler::target::Capability;

/// A RISC-V chip: one or more kinds of core. Chips are equal when their names are.
#[derive(Debug)]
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

impl PartialEq for Chip {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl Eq for Chip {}

/// One kind of core on a [`Chip`].
#[derive(Debug)]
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
#[derive(Debug, Clone, Copy)]
pub enum PlacementKind {
    /// `sched_setaffinity` to the cores of this kind the process may use.
    Affinity,
    /// A mechanism of the chip's own, for cores a process can't name in an affinity mask,
    /// such as [`spacemit::move_to_a100`]. It runs on the thread to be moved, is given every
    /// CPU of the kind, and fails unless the thread may then run on those only.
    Custom(fn(&[usize]) -> Result<(), String>),
}

/// The chips teenygrad knows. See the module docs.
pub static CHIPS: &[&Chip] = &[&spacemit::K1, &spacemit::K3];

impl Chip {
    /// The chip called `name` in [`CHIPS`].
    pub fn by_name(name: &str) -> Option<&'static Chip> {
        CHIPS
            .iter()
            .copied()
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
    CHIPS.iter().copied().find_map(|chip| {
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
/// A [`PlacementKind::Affinity`] kind gets its CPUs in `allowed`, so a `taskset` mask shrinks
/// it. A [`PlacementKind::Custom`] kind gets all of its CPUs: it is for cores no mask can
/// name.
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
                PlacementKind::Custom(enter) => {
                    let expected = cpus.clone();
                    (
                        cpus.clone(),
                        Placement::Custom(Arc::new(move || enter(&expected))),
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::compiler::target::RiscvArch;
    use std::time::Duration;
    use teeny_elf::groups::configure;

    /// A `/proc/cpuinfo` with one processor per `(vendor, marchid)`, CPU numbers in order.
    pub(crate) fn cpuinfo(cores: &[(u64, u64)]) -> String {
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

    #[test]
    fn test_a_chip_with_an_unknown_core_is_not_identified() {
        let x100 = (spacemit::VENDOR, spacemit::X100);
        let unknown = (spacemit::VENDOR, 0x8000_0000_9900_0001);
        assert_eq!(identify(&processors(&cpuinfo(&[x100, unknown]))), None);
        assert_eq!(identify(&processors(&cpuinfo(&[(0x5b7, x100.1)]))), None);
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
    fn test_unknown_chip_name_has_no_units() {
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
        // No two kinds of core, on any chips, share an id: identifying one chip must not
        // depend on the table's order.
        let mut ids: Vec<_> = CHIPS
            .iter()
            .flat_map(|c| c.cores.iter().map(move |k| (c.vendor, k.marchid)))
            .collect();
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), n, "a (vendor, marchid) on two kinds of core");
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
        // Off a RISC-V board, a group may be named after any known chip's (QEMU's fake
        // groups); a name no chip has is still refused.
        let fake = configure::<RiscvArch>(Some("x100:6,a100:7"), None).unwrap();
        assert_eq!(fake.len(), 2);
        assert_eq!(fake[0].0.capability.as_deref(), Some("spacemit-k3-x100"));
        let err = configure::<RiscvArch>(Some("big:2"), None).unwrap_err();
        assert!(err.contains("no core group `big`"), "{err}");
    }
}
