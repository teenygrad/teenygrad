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

/// The RISC-V chip kernels are compiled for: passed to `teenyc` as `-C target-cpu` when
/// compiling for the `riscv64-generic` target, and mapped to LLVM target features by
/// [`Capability::target_features`].
///
/// These are chip names, not LLVM `-mcpu` names. teenyc's RISC-V backend compiles every
/// chip for LLVM's `generic-rv64` CPU, so a chip's extensions and vector width reach LLVM
/// only through its target features.
///
/// The SpacemiT K3 has two core types, and a capability for each, plus one for both. Its
/// eight X100 cores have 256-bit vectors and the IME1 matrix extension; its eight A100 "AI"
/// cores have 1024-bit vectors and IME2. [`Self::SpacemitK3`] is what both have in common, so
/// its kernels run on either. [`Self::SpacemitK3X100`] and [`Self::SpacemitK3A100`] are one
/// core type each: an A100 kernel computes wrong results on an X100, whose vectors are
/// narrower than it assumes, and an X100 kernel's IME1 tiles have the wrong shape on an A100.
/// Which cores a chip has, and which capability each runs, is [`crate::chips`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Capability {
    /// Generic RVV 1.0-capable core: no specific chip, just "has the V extension".
    GenericRvv1_0,
    /// SpacemiT K1 (e.g. Banana Pi BPI-F3, Milk-V Jupiter): eight X60 cores, LLVM's
    /// `spacemit-x60`.
    SpacemitK1,
    /// SpacemiT K3, any of its cores: what its X100 (LLVM's `spacemit-x100`) and A100
    /// (`spacemit-a100`) cores have in common, without either matrix extension.
    SpacemitK3,
    /// SpacemiT K3's X100 cores only (LLVM's `spacemit-x100`): 256-bit vectors and the IME1
    /// matrix extension.
    SpacemitK3X100,
    /// SpacemiT K3's A100 "AI" cores only (LLVM's `spacemit-a100`): 1024-bit vectors and
    /// the IME2 matrix extension.
    SpacemitK3A100,
}

impl std::fmt::Display for Capability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::GenericRvv1_0 => "generic-rvv1.0",
            Self::SpacemitK1 => "spacemit-k1",
            Self::SpacemitK3 => "spacemit-k3",
            Self::SpacemitK3X100 => "spacemit-k3-x100",
            Self::SpacemitK3A100 => "spacemit-k3-a100",
        };
        f.write_str(s)
    }
}

impl std::str::FromStr for Capability {
    type Err = String;

    /// Accepts the canonical hyphenated form, case-insensitively, or `host`: the chip this
    /// process runs on (see [`crate::host::detect`]), which fails on a CPU `host` can't use.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "host" => crate::host::detect(),
            "generic-rvv1.0" | "generic-rvv1_0" => Ok(Self::GenericRvv1_0),
            "spacemit-k1" => Ok(Self::SpacemitK1),
            "spacemit-k3" => Ok(Self::SpacemitK3),
            "spacemit-k3-x100" => Ok(Self::SpacemitK3X100),
            "spacemit-k3-a100" => Ok(Self::SpacemitK3A100),
            other => Err(format!(
                "unknown RISC-V capability '{other}'; expected one of generic-rvv1.0, spacemit-k1, spacemit-k3, spacemit-k3-x100, spacemit-k3-a100, host"
            )),
        }
    }
}

/// A RISC-V compilation target: a single chip [`Capability`].
pub type Target = teeny_elf::compiler::Target<RiscvArch>;

/// RISC-V, for [`teeny_elf`]'s generic compiler and launcher.
///
/// `TEENY_RISCV_THREADS` and `TEENY_RISCV_SPIN_US` size the launcher's pool; the last
/// `TEENY_RISCV_AI_THREADS` (default 0) of its workers move to the SpacemiT K3's A100 "AI"
/// cores at startup, so one process can use both core types: on a K3, 16 and 8 put threads on
/// all 16 cores. That variable is deprecated, and warns: a chip's core groups
/// ([`crate::chips`], sized with `TEENY_RISCV_GROUPS`, as in `x100:6,a100:7` on a K3) each run
/// on one kind of core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RiscvArch;

impl teeny_elf::CpuArch for RiscvArch {
    const NAME: &'static str = "RISC-V";
    /// A dedicated triple (not one of the general-purpose `riscv64gc-*` targets) that exists
    /// purely to be compiled through the `mlir` codegen backend's RISC-V path -- see
    /// `rustc_target::spec::targets::riscv64_generic` in the `teeny` compiler fork.
    const TARGET_TRIPLE: &'static str = "riscv64-generic";
    const ENV_PREFIX: &'static str = "TEENY_RISCV";
    const THREAD_NAME: &'static str = "teeny-riscv";
    const EXAMPLE_CAPABILITY: &'static str = "spacemit-k3";
    type Capability = Capability;

    fn target_features(capability: &Capability) -> Vec<&'static str> {
        capability.target_features().to_vec()
    }

    fn on_worker_start(worker: usize, workers: usize) {
        let value = std::env::var("TEENY_RISCV_AI_THREADS").ok();
        let (ai, warning) = crate::chips::spacemit::ai_threads(value.as_deref(), workers);
        if let Some(warning) = warning {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| eprintln!("warning: {warning}"));
        }
        if worker >= workers - ai {
            crate::chips::spacemit::move_to_ai_cores();
        }
    }

    /// A group per kind of core on a chip [`crate::chips::CHIPS`] knows; elsewhere one group,
    /// `all`, of every core.
    fn core_groups() -> Vec<teeny_elf::CoreGroup> {
        crate::chips::core_groups()
    }

    /// The group `name` of this machine's chip. Off a riscv64 host, where kernels run under
    /// QEMU, also any known chip's group of that name, on every core with its capability: a
    /// fake group, as x86's are, so the K3's `x100` and `a100` can be tested without the board.
    fn group(name: &str) -> Result<teeny_elf::CoreGroup, String> {
        let groups = Self::core_groups();
        if let Some(group) = groups.iter().find(|g| g.name == name) {
            return Ok(group.clone());
        }
        if !cfg!(target_arch = "riscv64")
            && let Some(core) = crate::chips::CHIPS
                .iter()
                .flat_map(|chip| chip.cores)
                .find(|core| core.group == name)
        {
            return Ok(teeny_elf::CoreGroup {
                name: name.to_string(),
                capability: Some(core.capability.to_string()),
                ..teeny_elf::CoreGroup::all_cores()
            });
        }
        let names: Vec<&str> = groups.iter().map(|g| g.name.as_str()).collect();
        Err(format!(
            "{} has no core group `{name}`; it has {}",
            Self::NAME,
            names.join(", ")
        ))
    }

    /// Checks the core this group thread landed on has vectors at least as wide as the
    /// group's capability assumes (see [`crate::host::check_group_vlen`]). Only on a riscv64
    /// host, where group threads run kernels.
    fn on_group_thread_start(group: &teeny_elf::CoreGroup) -> Result<(), String> {
        let Some(capability) = &group.capability else {
            return Ok(());
        };
        if !cfg!(target_arch = "riscv64") {
            return Ok(());
        }
        let capability: Capability = capability.parse()?;
        crate::host::check_group_vlen(&group.name, capability, crate::host::vlen_bits())
    }
}

impl Capability {
    /// LLVM target features for this chip, beyond what the `riscv64-generic` target spec
    /// enables (`+m,+a,+f,+d,+c,+v,+zicsr,+zifencei`).
    ///
    /// Taken from LLVM's processor definition for each chip's cores (`RISCVProcessors.td`),
    /// keeping what kernels can use: the profile, the vector width, half and bfloat16
    /// support, and the matrix extension of chips where every core has the same one.
    ///
    /// RVV's ISA string does not carry the vector width, so without `zvl###b` LLVM has to
    /// assume the 128-bit minimum the spec guarantees and halves every vector operation on
    /// a wider part.
    pub fn target_features(&self) -> &'static [&'static str] {
        match self {
            // Conservative: a generic RVV 1.0 target may be any width at all.
            Self::GenericRvv1_0 => &[],
            // SpacemiT's chips: see `crate::chips::spacemit`.
            Self::SpacemitK1 => crate::chips::spacemit::K1_FEATURES,
            Self::SpacemitK3 => crate::chips::spacemit::K3_FEATURES,
            Self::SpacemitK3X100 => crate::chips::spacemit::K3_X100_FEATURES,
            Self::SpacemitK3A100 => crate::chips::spacemit::K3_A100_FEATURES,
        }
    }

    /// The narrowest vector register, in bits, this chip's kernels assume: its `zvl###b`
    /// feature, or the 128 bits RVV 1.0 guarantees without one.
    pub fn min_vlen_bits(&self) -> usize {
        self.target_features()
            .iter()
            .filter_map(|f| f.strip_prefix("zvl")?.strip_suffix('b')?.parse().ok())
            .max()
            .unwrap_or(128)
    }
}

#[cfg(test)]
mod tests {
    use super::Capability;

    #[test]
    fn test_spacemit_k3_x100_features_include_xsmtvdot_and_zvl256b() {
        let x100: Capability = "spacemit-k3-x100".parse().unwrap();
        assert_eq!(x100, Capability::SpacemitK3X100);
        assert_eq!(x100.to_string(), "spacemit-k3-x100");
        let features = x100.target_features();
        assert!(features.contains(&"xsmtvdot") && features.contains(&"zvl256b"));
        assert!(!features.contains(&"xsmtvdotii") && !features.contains(&"zvl1024b"));
        assert_eq!(x100.min_vlen_bits(), 256);
        let err = "spacemit-k9".parse::<Capability>().unwrap_err();
        assert!(err.contains("spacemit-k3-x100"), "{err}");
    }

    #[test]
    fn test_accepts_canonical_forms() {
        assert_eq!(
            "generic-rvv1.0".parse::<Capability>().unwrap(),
            Capability::GenericRvv1_0
        );
        assert_eq!(
            "spacemit-k1".parse::<Capability>().unwrap(),
            Capability::SpacemitK1
        );
        assert_eq!(
            "SPACEMIT-K3".parse::<Capability>().unwrap(),
            Capability::SpacemitK3
        );
    }

    #[test]
    fn test_rejects_unknown_capability() {
        assert!("spacemit-k9".parse::<Capability>().is_err());
    }

    #[test]
    fn test_k3_a100_parses_and_is_its_own_capability() {
        assert_eq!(
            "spacemit-k3-a100".parse::<Capability>().unwrap(),
            Capability::SpacemitK3A100
        );
    }

    #[test]
    fn test_min_vlen_follows_the_zvl_feature() {
        assert_eq!(Capability::GenericRvv1_0.min_vlen_bits(), 128);
        assert_eq!(Capability::SpacemitK1.min_vlen_bits(), 256);
        assert_eq!(Capability::SpacemitK3.min_vlen_bits(), 256);
        assert_eq!(Capability::SpacemitK3A100.min_vlen_bits(), 1024);
    }

    #[test]
    fn test_k3_kernels_use_neither_matrix_extension() {
        // A K3 kernel runs on X100 (IME1) and A100 (IME2) cores alike, so it can use
        // neither; only the A100-only capability has IME2.
        let k3 = Capability::SpacemitK3.target_features();
        assert!(!k3.iter().any(|f| f.starts_with("xsmt")), "{k3:?}");
        assert!(
            Capability::SpacemitK3A100
                .target_features()
                .contains(&"xsmtvdotii")
        );
    }

    #[test]
    fn test_display_round_trips_through_from_str() {
        for cap in [
            Capability::GenericRvv1_0,
            Capability::SpacemitK1,
            Capability::SpacemitK3,
            Capability::SpacemitK3A100,
        ] {
            assert_eq!(cap.to_string().parse::<Capability>().unwrap(), cap);
        }
    }
}
