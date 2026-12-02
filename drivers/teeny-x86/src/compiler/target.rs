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
            other => Err(Error::UnknownCapability(format!(
                "'{other}' is not an LLVM cpu name; expected x86-64-v2, x86-64-v3, x86-64-v4, \
                 native, host, or a name such as znver4"
            ))
            .to_string()),
        }
    }
}

/// An x86_64 compilation target: a single CPU [`Capability`].
///
/// Mirrors `teeny_riscv::compiler::target::Target`'s shape so call sites that are generic over
/// [`teeny_core::compiler::Target`] work the same way for every backend.
pub struct Target {
    /// The target CPU.
    pub capability: Capability,
}

impl Target {
    /// Creates a target for the given CPU `capability`.
    pub fn new(capability: Capability) -> Self {
        Self { capability }
    }
}

impl teeny_core::compiler::Target for Target {
    fn target_cpu(&self) -> Option<String> {
        Some(self.capability.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::Capability;

    #[test]
    fn accepts_levels_native_and_cpu_names() {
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
    fn host_is_native_on_a_supported_cpu_and_an_error_otherwise() {
        match crate::host::check_host_cpu() {
            Ok(()) => assert_eq!("host".parse::<Capability>().unwrap(), Capability::Native),
            Err(e) => assert_eq!("HOST".parse::<Capability>().unwrap_err(), e),
        }
    }

    #[test]
    fn rejects_unknown_levels_and_bad_names() {
        assert!("x86-64-v9".parse::<Capability>().is_err());
        assert!("".parse::<Capability>().is_err());
        assert!("zen 4".parse::<Capability>().is_err());
        assert!("-Cfoo=bar".parse::<Capability>().is_err());
    }

    #[test]
    fn display_round_trips_through_from_str() {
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
    fn only_native_adds_features() {
        assert!(Capability::X86_64V4.target_features().is_empty());
        assert_eq!(
            Capability::Native.target_features(),
            crate::host::vector_features()
        );
    }
}
