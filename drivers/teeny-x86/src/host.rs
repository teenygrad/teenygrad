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

//! What the x86_64 CPU this process runs on supports, for [`Capability::Native`] and the
//! `host` target, and the permission Linux requires before a thread may use AMX.
//!
//! [`Capability::Native`]: crate::compiler::target::Capability::Native

/// The vector features the `host` target requires: AVX2 and FMA, the vector half of
/// `x86-64-v3`. Kernels compile for less, but `host` promises vector code, so a CPU without
/// them is refused rather than given 128-bit kernels.
pub const HOST_MINIMUM: &[&str] = &["avx2", "fma"];

/// Checks that this process runs on an x86_64 CPU that `host` supports: one with every
/// [`HOST_MINIMUM`] feature. The error names what is missing and what the CPU has.
pub fn check_host_cpu() -> Result<(), String> {
    if !cfg!(target_arch = "x86_64") {
        return Err(format!(
            "the x86 `host` target needs an x86_64 CPU, but this process runs on {}",
            std::env::consts::ARCH
        ));
    }
    check_features(&vector_features())
}

/// [`check_host_cpu`]'s test on a given feature list.
fn check_features(found: &[&str]) -> Result<(), String> {
    let missing: Vec<&str> = HOST_MINIMUM
        .iter()
        .copied()
        .filter(|f| !found.contains(f))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let found = if found.is_empty() {
        "no vector extensions".to_string()
    } else {
        found.join(", ")
    };
    Err(format!(
        "this CPU is not supported by the `host` target: it lacks {} (AVX2 and FMA, as in \
         x86-64-v3, are the minimum); it has {found}. Pick a lower level explicitly with \
         TEENYC_CAPABILITY=x86-64-v2 and the `x86` backend if 128-bit kernels will do",
        missing.join(" and ")
    ))
}

/// The vector features of this CPU (and OS) that choose a kernel's code: what `native`
/// compiles for, beyond its cpu name. Empty on a host that isn't x86_64.
///
/// They are LLVM feature names, passed to `teenyc` and folded into the kernel cache key, so
/// kernels compiled on one machine are never reused on another that lacks a feature.
pub fn vector_features() -> Vec<&'static str> {
    #[cfg(target_arch = "x86_64")]
    {
        detect::features()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Vec::new()
    }
}

/// Asks Linux for permission to use AMX on the calling thread, once per thread. Linux
/// enables AMX's tile state per process on request (`arch_prctl(ARCH_REQ_XCOMP_PERM)`), and
/// a thread that executes an AMX instruction without it dies with `SIGILL`. A no-op where
/// AMX is missing.
pub(crate) fn request_amx() {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        thread_local! {
            static REQUESTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        if REQUESTED.with(|r| r.replace(true)) || !detect::features().contains(&"amx-tile") {
            return;
        }
        const SYS_ARCH_PRCTL: i64 = 158;
        const ARCH_REQ_XCOMP_PERM: u64 = 0x1023;
        const XFEATURE_XTILEDATA: u64 = 18;
        let ret: i64;
        // Safety: arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) only changes which
        // register state the kernel saves for this process; `syscall` clobbers rcx and r11.
        unsafe {
            std::arch::asm!(
                "syscall",
                inlateout("rax") SYS_ARCH_PRCTL => ret,
                in("rdi") ARCH_REQ_XCOMP_PERM,
                in("rsi") XFEATURE_XTILEDATA,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        if ret != 0 {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                eprintln!(
                    "teeny-x86: Linux refused AMX (arch_prctl returned {ret}); kernels compiled \
                     with AMX will crash with SIGILL -- compile for a cpu without it"
                );
            });
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod detect {
    use std::arch::x86_64::{__cpuid_count, _xgetbv};
    use std::sync::OnceLock;

    /// CPUID bits that matter to kernel code, gated on the OS saving the register state they
    /// need (XCR0), as LLVM's own host detection does.
    pub(super) fn features() -> Vec<&'static str> {
        static FEATURES: OnceLock<Vec<&'static str>> = OnceLock::new();
        FEATURES.get_or_init(detect).clone()
    }

    fn detect() -> Vec<&'static str> {
        let bit = |reg: u32, n: u32| reg & (1 << n) != 0;
        // Leaves 1 and 7 are read only when leaf 0 reports them.
        let max_leaf = __cpuid_count(0, 0).eax;
        let leaf1 = __cpuid_count(1, 0);
        let mut out = Vec::new();
        let osxsave = bit(leaf1.ecx, 27);
        // Safety: XGETBV is available when CPUID reports OSXSAVE.
        let xcr0 = if osxsave { unsafe { _xgetbv(0) } } else { 0 };
        let avx_state = xcr0 & 0x6 == 0x6;
        let avx512_state = avx_state && xcr0 & 0xe0 == 0xe0;
        let amx_state = xcr0 & 0x60000 == 0x60000;
        if bit(leaf1.ecx, 19) {
            out.push("sse4.1");
        }
        if bit(leaf1.ecx, 20) {
            out.push("sse4.2");
        }
        if avx_state && bit(leaf1.ecx, 28) {
            out.push("avx");
            if bit(leaf1.ecx, 12) {
                out.push("fma");
            }
            if bit(leaf1.ecx, 29) {
                out.push("f16c");
            }
        }
        if max_leaf < 7 {
            return out;
        }
        let leaf7 = __cpuid_count(7, 0);
        let leaf7_1 = __cpuid_count(7, 1);
        if avx_state && bit(leaf7.ebx, 5) {
            out.push("avx2");
        }
        if avx_state && bit(leaf7_1.eax, 4) {
            out.push("avxvnni");
        }
        if avx512_state && bit(leaf7.ebx, 16) {
            out.push("avx512f");
            for (on, name) in [
                (bit(leaf7.ebx, 17), "avx512dq"),
                (bit(leaf7.ebx, 30), "avx512bw"),
                (bit(leaf7.ebx, 31), "avx512vl"),
                (bit(leaf7.ecx, 11), "avx512vnni"),
                (bit(leaf7_1.eax, 5), "avx512bf16"),
                (bit(leaf7.edx, 23), "avx512fp16"),
            ] {
                if on {
                    out.push(name);
                }
            }
        }
        if amx_state && bit(leaf7.edx, 24) {
            out.push("amx-tile");
            if bit(leaf7.edx, 25) {
                out.push("amx-int8");
            }
            if bit(leaf7.edx, 22) {
                out.push("amx-bf16");
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::check_features;

    #[test]
    fn test_host_needs_avx2_and_fma() {
        assert!(check_features(&["sse4.2", "avx", "fma", "avx2"]).is_ok());
        let err = check_features(&["sse4.1", "sse4.2", "avx"]).unwrap_err();
        assert!(err.contains("lacks avx2 and fma"), "{err}");
        assert!(err.contains("it has sse4.1, sse4.2, avx"), "{err}");
        let err = check_features(&[]).unwrap_err();
        assert!(err.contains("no vector extensions"), "{err}");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_this_cpu_is_checked_against_std() {
        let has = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        assert_eq!(super::check_host_cpu().is_ok(), has);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_detection_agrees_with_std() {
        let features = super::vector_features();
        assert_eq!(
            features.contains(&"avx2"),
            std::is_x86_feature_detected!("avx2")
        );
        assert_eq!(
            features.contains(&"fma"),
            std::is_x86_feature_detected!("fma")
        );
        assert_eq!(
            features.contains(&"avx512f"),
            std::is_x86_feature_detected!("avx512f")
        );
    }

    #[test]
    fn test_requesting_amx_twice_is_harmless() {
        super::request_amx();
        super::request_amx();
    }
}
