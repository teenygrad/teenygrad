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
/// else.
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

/// The narrowest vector register, in bits, kernels compiled for `capability` assume.
fn min_vlen_bits(capability: Capability) -> usize {
    if capability.target_features().contains(&"zvl256b") {
        256
    } else {
        128
    }
}

/// Fails when this CPU's vectors (`vlen` bits) are narrower than `capability` assumes, so a
/// kernel would compute with lanes that don't exist.
fn check_vlen(capability: Capability, vlen: usize) -> Result<(), String> {
    let min = min_vlen_bits(capability);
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

/// Moves the calling thread to the K3's A100 cores, through SpacemiT's `/proc/set_ai_thread`
/// (which takes a thread id). Warns once and stays put where that is missing.
pub(crate) fn move_to_ai_cores() {
    static WARNED: std::sync::Once = std::sync::Once::new();
    let tid = std::fs::read_link("/proc/thread-self")
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));
    let moved = tid.map(|tid| std::fs::write("/proc/set_ai_thread", tid));
    if !matches!(moved, Some(Ok(()))) {
        WARNED.call_once(|| {
            eprintln!(
                "TEENY_RISCV_AI_THREADS: could not move a thread to the AI cores \
                 (/proc/set_ai_thread: {moved:?}); it runs where it is"
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{Capability, capability_from_cpuinfo, check_vlen, detect};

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
        let err = detect().unwrap_err();
        assert!(err.contains("needs a riscv64 CPU"), "{err}");
    }
}
