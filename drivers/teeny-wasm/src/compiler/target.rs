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

/// WebAssembly feature level passed to `teenyc` for the `wasm32-teeny-kernel` target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Capability {
    /// 128-bit SIMD (`simd128`): every current browser engine and Node 16+.
    Simd128,
    /// `simd128` plus relaxed SIMD (`relaxed-simd`: FMA, relaxed lane ops). Chrome 114+ and
    /// Firefox 145+; not Safari as of 2026.
    RelaxedSimd,
    /// `simd128` plus `atomics` and `bulk-memory`: the kernel imports a *shared* memory, so
    /// `TeenyWasmPool` can run its program ids on several Web Workers. Browsers allow shared
    /// memory only on cross-origin isolated pages (COOP + COEP headers).
    Threads,
}

impl std::fmt::Display for Capability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Simd128 => "simd128",
            Self::RelaxedSimd => "relaxed-simd",
            Self::Threads => "threads",
        })
    }
}

impl std::str::FromStr for Capability {
    type Err = crate::errors::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "simd128" => Ok(Self::Simd128),
            "relaxed-simd" => Ok(Self::RelaxedSimd),
            "threads" => Ok(Self::Threads),
            other => Err(crate::errors::Error::UnknownCapability(other.to_string())),
        }
    }
}

impl Capability {
    /// The LLVM cpu name for `-C target-cpu`.
    pub fn llvm_cpu(&self) -> &'static str {
        "generic"
    }

    /// `-C target-feature` entries (without the leading `+`/`-`) added to the target spec's
    /// `+simd128`.
    pub fn target_features(&self) -> &'static [&'static str] {
        match self {
            Self::RelaxedSimd => &["relaxed-simd"],
            Self::Threads => &["atomics", "bulk-memory"],
            _ => &[],
        }
    }
}

/// A WebAssembly compilation target: a single [`Capability`].
pub struct Target {
    /// The feature level.
    pub capability: Capability,
}

impl Target {
    /// Creates a target for the given `capability`.
    pub fn new(capability: Capability) -> Self {
        Self { capability }
    }
}

impl teeny_core::compiler::Target for Target {
    fn target_cpu(&self) -> Option<String> {
        Some(self.capability.llvm_cpu().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::Capability;

    #[test]
    fn test_display_round_trips_through_from_str() {
        for cap in [
            Capability::Simd128,
            Capability::RelaxedSimd,
            Capability::Threads,
        ] {
            assert_eq!(cap.to_string().parse::<Capability>().unwrap(), cap);
        }
    }
}
