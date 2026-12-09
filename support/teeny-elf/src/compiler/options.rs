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

use teeny_compiler::compiler::backend::llvm::compiler::LogLevel;

use crate::CpuArch;
use crate::errors::{Error, Result};

/// A CPU driver's AOT compile options, parsed from the AOT compile CLI's `--options` string
/// (see [`Options::parse`]). The CPU counterpart of `teeny_cuda::compiler::options::Options`.
pub struct Options<A: CpuArch> {
    /// Target chip or CPU level, passed to `teenyc` as `-C target-cpu`: unit 0's, the whole
    /// device's.
    pub capability: A::Capability,
    /// The capabilities of the device's core groups, to compile for as well: `units=` (see
    /// [`Options::parse`]). Empty for a device of one unit.
    pub units: Vec<A::Capability>,
    /// `teenyc` pipeline-stage log level.
    pub log_level: Option<LogLevel>,
    /// `plans=<dir>`: a kernel cache (or its `plans/`) holding the plans a board's tune
    /// wrote. The groups' kernels are then only those the plans place; the device's
    /// (`capability`, the reference unit's) are all kept.
    pub plans: Option<std::path::PathBuf>,
}

impl<A: CpuArch> Clone for Options<A> {
    fn clone(&self) -> Self {
        Self {
            capability: self.capability.clone(),
            units: self.units.clone(),
            log_level: self.log_level,
            plans: self.plans.clone(),
        }
    }
}

impl<A: CpuArch> std::fmt::Debug for Options<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Options")
            .field("capability", &self.capability)
            .field("units", &self.units)
            .field("log_level", &self.log_level)
            .field("plans", &self.plans)
            .finish()
    }
}

impl<A: CpuArch> PartialEq for Options<A> {
    fn eq(&self, other: &Self) -> bool {
        self.capability == other.capability
            && self.units == other.units
            && self.log_level == other.log_level
            && self.plans == other.plans
    }
}

impl<A: CpuArch> Eq for Options<A> {}

impl<A: CpuArch> Options<A> {
    /// Parse a comma-separated `key=value` string (as passed via `--options` on the AOT compile
    /// CLI, e.g. `"capability=x86-64-v4"`) into `Options`.
    ///
    /// `capability` is required. Unknown keys are rejected outright rather than silently
    /// ignored, so typos and not-yet-supported knobs surface immediately.
    ///
    /// `units=<capability>,...` adds the capabilities of the core groups a device runs kernels
    /// on, as `capability=spacemit-k3,units=spacemit-k3-x100,spacemit-k3-a100`: every item
    /// after `units=`, up to the next `key=value`, is one. Kernels are then compiled for
    /// `capability` and for each of these, into one cache. Without `units=`, `capability` is
    /// the device's only unit. The groups' names are the device's own, so none are given here.
    pub fn parse(input: &str) -> Result<Self> {
        let invalid = |reason: String| Error::InvalidOptions {
            arch: A::NAME,
            input: input.to_string(),
            reason,
        };
        let mut capability: Option<A::Capability> = None;
        let mut units: Vec<A::Capability> = Vec::new();
        let mut log_level: Option<LogLevel> = None;
        let mut plans: Option<std::path::PathBuf> = None;
        // Whether the last key was `units`, whose list continues over the commas after it.
        let mut in_units = false;
        let parse_unit = |item: &str| -> std::result::Result<A::Capability, String> {
            if let Some((_, capability)) = item.split_once(':') {
                return Err(format!(
                    "units item '{item}' names a group; units lists only capabilities, as \
                     units={}, since a group's name is the device's own",
                    capability.trim()
                ));
            }
            item.trim().parse::<A::Capability>()
        };

        for pair in input.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if in_units && !pair.contains('=') {
                units.push(parse_unit(pair).map_err(invalid)?);
                continue;
            }
            in_units = false;
            let (raw_key, value) = match pair.split_once('=') {
                Some((k, v)) => (k.trim(), Some(v.trim())),
                None => (pair, None),
            };
            let key = raw_key.to_ascii_lowercase().replace('_', "-");
            let value = value
                .ok_or_else(|| invalid(format!("'{key}' requires a value, e.g. {key}=<value>")));

            match key.as_str() {
                "capability" => {
                    capability = Some(value?.parse::<A::Capability>().map_err(invalid)?)
                }
                "units" => {
                    units.push(parse_unit(value?).map_err(invalid)?);
                    in_units = true;
                }
                "log-level" => log_level = Some(value?.parse::<LogLevel>().map_err(invalid)?),
                "plans" => plans = Some(value?.into()),
                other => return Err(invalid(format!("unknown option '{other}'")).into()),
            }
        }

        let capability = capability.ok_or_else(|| {
            invalid(format!(
                "missing required 'capability' key, e.g. capability={}",
                A::EXAMPLE_CAPABILITY
            ))
        })?;
        Ok(Self {
            capability,
            units,
            log_level,
            plans,
        })
    }

    /// Every capability to compile kernels for, each once: [`Self::capability`], then each
    /// of [`Self::units`] that differs from those before it.
    pub fn capabilities(&self) -> Vec<A::Capability> {
        let mut capabilities = vec![self.capability.clone()];
        for capability in &self.units {
            if !capabilities.contains(capability) {
                capabilities.push(capability.clone());
            }
        }
        capabilities
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An architecture whose capabilities are any lowercase word.
    struct TestArch;

    impl CpuArch for TestArch {
        const NAME: &'static str = "test";
        const TARGET_TRIPLE: &'static str = "test-unknown-none";
        const ENV_PREFIX: &'static str = "TEENY_TEST";
        const THREAD_NAME: &'static str = "teeny-test";
        const EXAMPLE_CAPABILITY: &'static str = "generic";
        type Capability = Word;

        fn target_features(_: &Word) -> Vec<&'static str> {
            Vec::new()
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Word(String);

    impl std::fmt::Display for Word {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::str::FromStr for Word {
        type Err = String;
        fn from_str(s: &str) -> std::result::Result<Self, String> {
            if !s.is_empty() && s.bytes().all(|b| b.is_ascii_lowercase()) {
                Ok(Word(s.to_string()))
            } else {
                Err(format!("'{s}' is not a lowercase word"))
            }
        }
    }

    fn parse(input: &str) -> Result<Options<TestArch>> {
        Options::<TestArch>::parse(input)
    }

    #[test]
    fn test_parses_capability_and_log_level_with_normalized_keys() {
        let opts = parse(" Capability = fast , log_level=debug ").unwrap();
        assert_eq!(opts.capability, Word("fast".into()));
        assert_eq!(opts.log_level, Some(LogLevel::Debug));
        assert_eq!(parse("capability=fast").unwrap().log_level, None);
    }

    #[test]
    fn test_requires_capability_and_suggests_one() {
        let err = parse("log-level=debug").unwrap_err().to_string();
        assert!(err.contains("invalid test options"), "{err}");
        assert!(err.contains("e.g. capability=generic"), "{err}");
        assert!(parse("").is_err());
    }

    #[test]
    fn test_units_option_parses_two_capabilities() {
        let opts = parse("capability=chip,units=big,little,log-level=debug").unwrap();
        assert_eq!(opts.capability, Word("chip".into()));
        assert_eq!(opts.units, [Word("big".into()), Word("little".into())]);
        assert_eq!(opts.log_level, Some(LogLevel::Debug));
        assert_eq!(
            opts.capabilities(),
            [
                Word("chip".into()),
                Word("big".into()),
                Word("little".into())
            ]
        );
        // Groups of one capability, or of the device's, compile it once.
        let shared = parse("capability=big,units=big,little,little").unwrap();
        assert_eq!(
            shared.capabilities(),
            [Word("big".into()), Word("little".into())]
        );
    }

    #[test]
    fn test_capability_alone_is_one_unit() {
        let opts = parse("capability=chip").unwrap();
        assert!(opts.units.is_empty());
        assert_eq!(opts.capabilities(), [Word("chip".into())]);
    }

    #[test]
    fn test_units_rejects_group_names_and_bad_capabilities() {
        // The old `<group>:<capability>` form: the name was never used, so it's refused, with
        // the form to use instead.
        let err = parse("capability=chip,units=a:big")
            .unwrap_err()
            .to_string();
        assert!(err.contains("names a group"), "{err}");
        assert!(err.contains("units=big"), "{err}");
        assert!(parse("capability=chip,units=big,b:little").is_err());
        assert!(parse("capability=chip,units=Big").is_err());
        assert!(parse("capability=chip,units=").is_err());
        // An item without `=` outside a units list is still an error.
        assert!(parse("capability=chip,big").is_err());
    }

    #[test]
    fn test_rejects_bad_input() {
        assert!(parse("capability=Fast").is_err());
        assert!(parse("capability").is_err());
        assert!(parse("capability=fast,maxnreg=16").is_err());
        assert!(parse("capability=fast,log-level=verbose").is_err());
    }
}
