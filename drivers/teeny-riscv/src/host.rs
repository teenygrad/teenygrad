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
//! (vector) extension, and a chip [`crate::chips`] knows, such as a SpacemiT K1 or K3, gets
//! its own [`Capability`](crate::compiler::target::Capability) (and with it the 256-bit vector width) rather than the generic one.

use crate::compiler::target::Capability;

/// `AT_HWCAP`'s bit for an ISA extension: bit `n` is the `n`th letter.
const HWCAP_V: u64 = 1 << (b'V' - b'A');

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

/// The chip `/proc/cpuinfo` describes: the portable capability of a chip [`crate::chips`]
/// knows by its cores' ids, and [`Capability::GenericRvv1_0`] for anything else. Never one
/// kind of core's capability, such as [`Capability::SpacemitK3A100`]: `host` kernels run on
/// whichever cores the launcher's threads land on.
pub(crate) fn capability_from_cpuinfo(cpuinfo: &str) -> Capability {
    crate::chips::identify(&crate::chips::processors(cpuinfo))
        .map_or(Capability::GenericRvv1_0, |d| d.chip.portable)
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
    if let Err(e) = crate::chips::spacemit_ai_thread(None) {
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
    use super::{Capability, ai_threads, capability_from_cpuinfo, check_vlen};

    /// The first hart of a SpacemiT K3 (a Pico-ITX board), trimmed.
    const K3: &str = "processor\t: 0\nhart\t\t: 0\nmodel name\t: Spacemit(R) X100\n\
                      isa\t\t: rv64imafdcvh_zicbom\nmmu\t\t: sv39\nmvendorid\t: 0x710\n\
                      marchid\t\t: 0x8000000058000002\n";

    #[test]
    fn test_spacemit_chips_are_recognised_by_their_cores() {
        assert_eq!(capability_from_cpuinfo(K3), Capability::SpacemitK3);
        let a100 = K3.replace("0x8000000058000002", "0x8000000041000002");
        assert_eq!(capability_from_cpuinfo(&a100), Capability::SpacemitK3);
        let k1 = K3.replace("0x8000000058000002", "0x8000000058000001");
        assert_eq!(capability_from_cpuinfo(&k1), Capability::SpacemitK1);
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

    #[test]
    fn test_other_cpus_are_generic() {
        let other_vendor = K3.replace("0x710", "0x5b7");
        assert_eq!(
            capability_from_cpuinfo(&other_vendor),
            Capability::GenericRvv1_0
        );
        let other_core = K3.replace("0x8000000058000002", "0x8000000058000009");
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
