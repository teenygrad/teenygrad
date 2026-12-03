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

/// RISC-V chip identifier passed to `teenyc` as `-C target-cpu` when compiling for the
/// `riscv64-generic` target (see `rustc_target::spec::targets::riscv64_generic` and
/// `rustc_codegen_llvm::mlir::target::resolve` in the `teeny` compiler fork).
///
/// Unlike [`teeny_cuda::compiler::target::Capability`]'s `sm_NN` values, these are **not** LLVM
/// `-mcpu` names: the RISC-V backend (`RiscvBackend`) doesn't yet map them to real LLVM
/// cpu/feature strings, so codegen currently always targets a fixed generic RV64GC baseline
/// regardless of which variant is requested here. Once that mapping exists, this is the type
/// that should carry it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Capability {
    /// Generic RVV 1.0-capable core: no specific chip, just "has the V extension".
    GenericRvv1_0,
    /// SpacemiT K1 (e.g. Milk-V Duo, early SpacemiT boards).
    SpacemitK1,
    /// SpacemiT K3 (e.g. Milk-V Jupiter, Banana Pi BPI-F3).
    SpacemitK3,
}

impl std::fmt::Display for Capability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::GenericRvv1_0 => "generic-rvv1.0",
            Self::SpacemitK1 => "spacemit-k1",
            Self::SpacemitK3 => "spacemit-k3",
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
            other => Err(format!(
                "unknown RISC-V capability '{other}'; expected one of generic-rvv1.0, spacemit-k1, spacemit-k3, host"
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
/// all 16 cores.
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
        let ai = std::env::var("TEENY_RISCV_AI_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0)
            .min(workers);
        if worker >= workers - ai {
            crate::host::move_to_ai_cores();
        }
    }
}

impl Capability {
    /// LLVM target features for this chip, beyond what the base triple implies.
    ///
    /// RVV's ISA string does not carry the vector width, so without `zvl###b` LLVM has
    /// to assume the 128-bit minimum the spec guarantees and halves every vector
    /// operation on a wider part. Both Spacemit parts here are 256-bit (`vlenb` reads
    /// 32 on a K3/X100), which is worth telling the backend.
    pub fn target_features(&self) -> &'static [&'static str] {
        match self {
            // Conservative: a generic RVV 1.0 target may be any width at all.
            Self::GenericRvv1_0 => &[],
            Self::SpacemitK1 | Self::SpacemitK3 => &["zvl256b"],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Capability;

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
    fn test_display_round_trips_through_from_str() {
        for cap in [
            Capability::GenericRvv1_0,
            Capability::SpacemitK1,
            Capability::SpacemitK3,
        ] {
            assert_eq!(cap.to_string().parse::<Capability>().unwrap(), cap);
        }
    }
}
