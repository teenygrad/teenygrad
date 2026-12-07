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

use crate::errors::Error;

/// The x86_64 CPU kernels are compiled for, passed to `teenyc` as `-C target-cpu`: an LLVM cpu
/// name, which decides the vector instructions the kernels use.
///
/// `teenyc`'s x86 backend expands the cpu into every feature it implies and picks its
/// lowerings from them: AVX2 vectors at `x86-64-v3`, AVX-512 at `x86-64-v4` (and AVX-512 FMA
/// for `tt.dot`), AMX for `tt.dot` on a cpu with it, such as `sapphirerapids`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Capability {
    /// SSE4.2 and POPCNT: any x86_64 CPU from the last fifteen years.
    X86_64V2,
    /// AVX2, FMA, F16C and BMI: Haswell, Zen 1 and later. The usual choice for a portable
    /// build.
    X86_64V3,
    /// AVX-512 (F, BW, CD, DQ, VL): Skylake-SP, Zen 4 and later.
    X86_64V4,
    /// The CPU this process runs on, with every vector feature it (and the OS) supports --
    /// see [`crate::host::vector_features`]. Kernels compiled for it may not run elsewhere,
    /// and are cached apart from other machines'.
    Native,
    /// Any other LLVM x86 cpu name, such as `znver4` or `sapphirerapids`; `teenyc` refuses
    /// one LLVM doesn't know.
    Cpu(String),
}

impl Capability {
    /// LLVM target features beyond what the cpu name implies: [`Self::Native`]'s detected
    /// vector features, which also keep its kernels apart in the cache. None for the others.
    pub fn target_features(&self) -> Vec<&'static str> {
        match self {
            Self::Native => crate::host::vector_features(),
            _ => Vec::new(),
        }
    }
}

impl std::fmt::Display for Capability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::X86_64V2 => "x86-64-v2",
            Self::X86_64V3 => "x86-64-v3",
            Self::X86_64V4 => "x86-64-v4",
            Self::Native => "native",
            Self::Cpu(name) => name,
        };
        f.write_str(s)
    }
}

impl std::str::FromStr for Capability {
    type Err = String;

    /// Accepts `x86-64-v2`/`v3`/`v4`, `native`, `host`, or another LLVM cpu name,
    /// case-insensitively. `host` is `native` after checking that this CPU is one the `host`
    /// target supports (see [`crate::host::check_host_cpu`]), so it fails on another one.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let name = s.trim().to_ascii_lowercase();
        match name.as_str() {
            "host" => crate::host::check_host_cpu().map(|()| Self::Native),
            "x86-64-v2" => Ok(Self::X86_64V2),
            "x86-64-v3" => Ok(Self::X86_64V3),
            "x86-64-v4" => Ok(Self::X86_64V4),
            "native" => Ok(Self::Native),
            level if level.starts_with("x86-64-v") => Err(format!(
                "unknown x86-64 level '{level}'; expected x86-64-v2, x86-64-v3 or x86-64-v4"
            )),
            cpu if !cpu.is_empty()
                && cpu
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b)) =>
            {
                Ok(Self::Cpu(cpu.to_string()))
            }
            other => Err(Error::UnknownCapability {
                arch: "x86_64",
                detail: format!(
                    "'{other}' is not an LLVM cpu name; expected x86-64-v2, x86-64-v3, \
                     x86-64-v4, native, host, or a name such as znver4"
                ),
            }
            .to_string()),
        }
    }
}

/// An x86_64 compilation target: a single CPU [`Capability`].
pub type Target = teeny_elf::compiler::Target<X86Arch>;

/// x86_64, for [`teeny_elf`]'s generic compiler and launcher.
///
/// The standard Linux triple: `teenyc`'s `mlir` codegen backend (chosen with
/// `-Zcodegen-backend=mlir`) sends every `x86_64` target to its x86 backend, so no dedicated
/// target spec is needed, unlike RISC-V's `riscv64-generic`. Launcher threads, and the launching
/// thread, ask Linux for AMX first (see [`crate::host`]); `TEENY_X86_THREADS` and
/// `TEENY_X86_SPIN_US` size the launcher's pool.
///
/// Core groups ([`teeny_elf::groups`]) on x86 are for testing: `TEENY_X86_GROUPS` accepts any
/// group names, as in `a:2,b:2:x86-64-v3`, and every group runs on the same cores. Only the
/// capability each group names keeps their kernels apart, where on the K3 the cores differ too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct X86Arch;

impl teeny_elf::CpuArch for X86Arch {
    const NAME: &'static str = "x86_64";
    const TARGET_TRIPLE: &'static str = "x86_64-unknown-linux-gnu";
    const ENV_PREFIX: &'static str = "TEENY_X86";
    const THREAD_NAME: &'static str = "teeny-x86";
    const EXAMPLE_CAPABILITY: &'static str = "x86-64-v3";
    type Capability = Capability;

    fn target_features(capability: &Capability) -> Vec<&'static str> {
        capability.target_features()
    }

    fn on_worker_start(_worker: usize, _workers: usize) {
        crate::host::request_amx();
    }

    fn on_launch() {
        crate::host::request_amx();
    }

    fn core_groups() -> Vec<teeny_elf::CoreGroup> {
        vec![teeny_elf::CoreGroup::all_cores(enter_group)]
    }

    /// Any name: a fake group of every core, for testing what runs across groups.
    fn group(name: &str) -> Result<teeny_elf::CoreGroup, String> {
        Ok(teeny_elf::CoreGroup {
            name: name.to_string(),
            ..teeny_elf::CoreGroup::all_cores(enter_group)
        })
    }
}

/// [`teeny_elf::CoreGroup::enter`] on x86: the cores are all alike, so a group thread only
/// asks for AMX, as a launcher thread does.
fn enter_group() -> Result<(), String> {
    crate::host::request_amx();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Capability, X86Arch};
    use std::time::Duration;
    use teeny_elf::groups::{Groups, configure};

    fn fake_groups(spec: &str) -> Groups {
        let configured = configure::<X86Arch>(Some(spec), None).unwrap();
        Groups::new("teeny-x86", configured, Duration::from_micros(50))
    }

    #[test]
    fn test_fake_group_lead_is_not_a_worker() {
        let groups = fake_groups("a:2,b:2");
        let caller = std::thread::current().id();
        let mut seen = Vec::new();
        for name in ["a", "b"] {
            let (lead, workers) = groups
                .get(name)
                .unwrap()
                .on_lead(|w| {
                    let ids = std::sync::Mutex::new(Vec::new());
                    w.run(&|| ids.lock().unwrap().push(std::thread::current().id()));
                    (std::thread::current().id(), ids.into_inner().unwrap())
                })
                .unwrap();
            assert_eq!(workers.len(), 2, "group {name}");
            assert!(!workers.contains(&lead), "group {name}'s lead ran a share");
            assert!(
                !workers.contains(&caller),
                "the caller ran a share on {name}"
            );
            assert_ne!(workers[0], workers[1]);
            assert!(workers.iter().all(|id| !seen.contains(id)));
            seen.extend(workers);
            seen.push(lead);
        }
    }

    #[test]
    fn test_fake_groups_take_a_capability_each() {
        let groups = fake_groups("a:1:x86-64-v2,b:1:x86-64-v3,c:1");
        let capability = |name| groups.get(name).unwrap().capability().map(str::to_string);
        assert_eq!(capability("a").as_deref(), Some("x86-64-v2"));
        assert_eq!(capability("b").as_deref(), Some("x86-64-v3"));
        assert_eq!(capability("c"), None);
    }

    #[test]
    fn test_fake_group_with_an_unknown_capability_is_refused() {
        let err = configure::<X86Arch>(Some("a:1:not-a-cpu-at-all!"), None).unwrap_err();
        assert!(err.contains("TEENY_X86_GROUPS"), "{err}");
        assert!(err.contains("`not-a-cpu-at-all!`"), "{err}");
    }

    #[test]
    fn test_default_x86_core_groups_is_one_group() {
        let configured = configure::<X86Arch>(None, None).unwrap();
        assert_eq!(configured.len(), 1);
        assert_eq!(configured[0].0.name, "all");
    }

    #[test]
    fn test_accepts_levels_native_and_cpu_names() {
        assert_eq!(
            "x86-64-v3".parse::<Capability>().unwrap(),
            Capability::X86_64V3
        );
        assert_eq!(
            "X86-64-V4".parse::<Capability>().unwrap(),
            Capability::X86_64V4
        );
        assert_eq!("native".parse::<Capability>().unwrap(), Capability::Native);
        assert_eq!(
            "znver4".parse::<Capability>().unwrap(),
            Capability::Cpu("znver4".to_string())
        );
    }

    #[test]
    fn test_host_is_native_on_a_supported_cpu_and_an_error_otherwise() {
        match crate::host::check_host_cpu() {
            Ok(()) => assert_eq!("host".parse::<Capability>().unwrap(), Capability::Native),
            Err(e) => assert_eq!("HOST".parse::<Capability>().unwrap_err(), e),
        }
    }

    #[test]
    fn test_rejects_unknown_levels_and_bad_names() {
        assert!("x86-64-v9".parse::<Capability>().is_err());
        assert!("".parse::<Capability>().is_err());
        assert!("zen 4".parse::<Capability>().is_err());
        assert!("-Cfoo=bar".parse::<Capability>().is_err());
    }

    #[test]
    fn test_display_round_trips_through_from_str() {
        for cap in [
            Capability::X86_64V2,
            Capability::X86_64V3,
            Capability::X86_64V4,
            Capability::Native,
            Capability::Cpu("sapphirerapids".to_string()),
        ] {
            assert_eq!(cap.to_string().parse::<Capability>().unwrap(), cap);
        }
    }

    #[test]
    fn test_only_native_adds_features() {
        assert!(Capability::X86_64V4.target_features().is_empty());
        assert_eq!(
            Capability::Native.target_features(),
            crate::host::vector_features()
        );
    }
}
