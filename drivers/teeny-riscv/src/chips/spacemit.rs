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

//! SpacemiT's chips: the K1 and the K3.
//!
//! - **K1** (Banana Pi BPI-F3, Milk-V Jupiter): eight X60 cores, 256-bit vectors and the IME1
//!   matrix extension. One kind of core, so one group, `x60`.
//! - **K3**: eight X100 cores (256-bit vectors, IME1) and eight A100 "AI" cores (1024-bit
//!   vectors, IME2). Groups `x100` and `a100`, each with its own capability, and
//!   `spacemit-k3` for what both share.
//!
//! Measured on a K3 (a Pico-ITX board, kernel 6.18):
//! - CPUs 0-7 are X100s and 8-15 A100s, in clusters of four. Their `marchid`s tell them apart;
//!   `cpu_capacity` and `cluster_id` don't.
//! - A process starts allowed on the X100s only, and `sched_setaffinity` refuses an A100.
//!   Writing a thread id to `/proc/set_ai_thread` moves that thread to all eight A100s
//!   ([`move_to_a100`]).
//! - The move is one-way: the thread can then narrow its affinity among the A100s, but
//!   `sched_setaffinity` back to an X100 fails with `EINVAL`, and threads it starts inherit
//!   the A100 mask. So only threads made for the `a100` group are ever moved, and a group must
//!   be started from a thread that never was.
//!
//! The ids are those LLVM's processor definitions record (`RISCVProcessors.td`), and the
//! feature lists are taken from the same definitions, keeping what kernels can use.

use super::{Chip, CoreType, PlacementKind};
use crate::compiler::target::Capability;

/// SpacemiT's JEDEC vendor id (`mvendorid`).
pub const VENDOR: u64 = 0x710;

/// The X60's `marchid`.
pub const X60: u64 = 0x8000_0000_5800_0001;
/// The X100's `marchid`.
pub const X100: u64 = 0x8000_0000_5800_0002;
/// The A100's `marchid`.
pub const A100: u64 = 0x8000_0000_4100_0002;

/// The SpacemiT K1: eight X60 cores.
pub static K1: Chip = Chip {
    name: "spacemit-k1",
    vendor: VENDOR,
    portable: Capability::SpacemitK1,
    cores: &[CoreType {
        group: "x60",
        marchid: X60,
        capability: Capability::SpacemitK1,
        placement: PlacementKind::Affinity,
    }],
};

/// The SpacemiT K3: eight X100 cores and eight A100 cores.
pub static K3: Chip = Chip {
    name: "spacemit-k3",
    vendor: VENDOR,
    portable: Capability::SpacemitK3,
    cores: &[
        CoreType {
            group: "x100",
            marchid: X100,
            capability: Capability::SpacemitK3X100,
            placement: PlacementKind::Affinity,
        },
        CoreType {
            group: "a100",
            marchid: A100,
            capability: Capability::SpacemitK3A100,
            placement: PlacementKind::Custom(move_to_a100),
        },
    ],
};

/// [`Capability::SpacemitK1`]'s features: RVA22, 256-bit vectors, half precision, and IME1
/// (`xsmtvdot`), which every X60 core has.
pub const K1_FEATURES: &[&str] = &[
    "rva22u64", "v", "zvl256b", "zfh", "zvfh", "zicond", "xsmtvdot",
];

/// What the K3's X100 and A100 cores share, beyond RVA23 (which brings V, Zba/Zbb/Zbs,
/// Zicond, Zfa, Zvfhmin and Zvbb): half and bfloat16 scalar and vector arithmetic.
/// LLVM's `spacemit-x100` and `spacemit-a100` both list these.
macro_rules! k3_common {
    ($($extra:literal),*) => {
        &["rva23u64", "zfh", "zfbfmin", "zvfh", "zvfbfwma", $($extra),*]
    };
}

/// [`Capability::SpacemitK3`]'s features: the X100's 256-bit vectors, the narrower of the two
/// core types, and neither matrix extension, since the X100 has IME1 and the A100 IME2.
pub const K3_FEATURES: &[&str] = k3_common!("zvl256b");

/// [`Capability::SpacemitK3X100`]'s features: 256-bit vectors and IME1.
///
/// LLVM's `spacemit-x100` also lists scalar and vector crypto (Zbc, Zbkc, Zvbc, Zvkng, Zvksc,
/// ...), supervisor extensions and unaligned scalar access. None of them is in kernels' code,
/// so they are left out.
pub const K3_X100_FEATURES: &[&str] = k3_common!("zvl256b", "xsmtvdot");

/// [`Capability::SpacemitK3A100`]'s features: 1024-bit vectors and IME2.
pub const K3_A100_FEATURES: &[&str] = k3_common!("zvl1024b", "xsmtvdotii");

/// Moves the calling thread to the K3's A100 cores through `/proc/set_ai_thread` (which takes
/// a thread id), then checks it may run on `expected` only: the `a100` group's placement.
/// There is no way back (see the module docs).
pub fn move_to_a100(expected: &[usize]) -> Result<(), String> {
    let tid = set_ai_thread()?;
    let now = teeny_elf::affinity::get().map_err(|e| format!("thread {tid}: {e}"))?;
    if now.is_empty() || now.iter().any(|c| !expected.contains(c)) {
        return Err(format!(
            "/proc/set_ai_thread accepted thread {tid}, but it may run on CPUs {}, not only \
             the A100s {}",
            teeny_elf::affinity::format_cpu_list(&now),
            teeny_elf::affinity::format_cpu_list(expected)
        ));
    }
    Ok(())
}

/// Writes the calling thread's id to `/proc/set_ai_thread`, and returns it.
fn set_ai_thread() -> Result<String, String> {
    let tid = std::fs::read_link("/proc/thread-self")
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .ok_or("could not read this thread's id from /proc/thread-self")?;
    std::fs::write("/proc/set_ai_thread", &tid).map_err(|e| {
        format!("could not move thread {tid} to the A100 cores: /proc/set_ai_thread: {e}")
    })?;
    Ok(tid)
}

/// Moves the calling thread to the A100 cores for `TEENY_RISCV_AI_THREADS`. Warns once and
/// stays put where that fails.
pub(crate) fn move_to_ai_cores() {
    static WARNED: std::sync::Once = std::sync::Once::new();
    if let Err(e) = set_ai_thread() {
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

#[cfg(test)]
mod tests {
    use super::super::tests::cpuinfo;
    use super::super::{Chip, detect, groups, identify, processors};
    use super::*;
    use crate::compiler::target::RiscvArch;
    use std::time::Duration;
    use teeny_elf::Placement;
    use teeny_elf::affinity;
    use teeny_elf::groups::{Groups, configure};

    fn k3() -> String {
        cpuinfo(&[[(VENDOR, X100); 8], [(VENDOR, A100); 8]].concat())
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
        let detected = identify(&processors(&cpuinfo(&[(VENDOR, X60); 8]))).unwrap();
        assert_eq!(detected.chip.name, "spacemit-k1");
        assert_eq!(detected.cpus, vec![(0..8).collect::<Vec<_>>()]);
    }

    #[test]
    fn test_cores_of_two_spacemit_chips_are_not_one_chip() {
        let mixed = cpuinfo(&[(VENDOR, X100), (VENDOR, X60)]);
        assert_eq!(identify(&processors(&mixed)), None);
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
        let groups = super::super::groups(&detected, &[0, 1, 2]);
        assert_eq!((groups[0].workers, groups[1].workers), (3, 8));
        let groups = super::super::groups(&detected, &[]);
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

    /// On a K3: every thread of the `name` group, lead included, may run only on `expected`,
    /// and the thread that started it hasn't moved.
    fn group_threads_stay_on(name: &str, expected: &[usize]) {
        let groups = Groups::new(
            "teeny-test",
            configure::<RiscvArch>(None, None).unwrap(),
            Duration::from_micros(50),
            <RiscvArch as teeny_elf::CpuArch>::on_group_thread_start,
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

    /// This K3's CPUs of the kind `group`, or `None` when this machine isn't a K3.
    fn k3_cpus(group: &str) -> Option<Vec<usize>> {
        let detected = detect().filter(|d| d.chip == &K3)?;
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
