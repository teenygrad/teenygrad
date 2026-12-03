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
    /// Target chip or CPU level, passed to `teenyc` as `-C target-cpu`.
    pub capability: A::Capability,
    /// `teenyc` pipeline-stage log level.
    pub log_level: Option<LogLevel>,
}

impl<A: CpuArch> Clone for Options<A> {
    fn clone(&self) -> Self {
        Self {
            capability: self.capability.clone(),
            log_level: self.log_level,
        }
    }
}

impl<A: CpuArch> std::fmt::Debug for Options<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Options")
            .field("capability", &self.capability)
            .field("log_level", &self.log_level)
            .finish()
    }
}

impl<A: CpuArch> PartialEq for Options<A> {
    fn eq(&self, other: &Self) -> bool {
        self.capability == other.capability && self.log_level == other.log_level
    }
}

impl<A: CpuArch> Eq for Options<A> {}

impl<A: CpuArch> Options<A> {
    /// Parse a comma-separated `key=value` string (as passed via `--options` on the AOT compile
    /// CLI, e.g. `"capability=x86-64-v4"`) into `Options`.
    ///
    /// `capability` is required. Unknown keys are rejected outright rather than silently
    /// ignored, so typos and not-yet-supported knobs surface immediately.
    pub fn parse(input: &str) -> Result<Self> {
        let invalid = |reason: String| Error::InvalidOptions {
            arch: A::NAME,
            input: input.to_string(),
            reason,
        };
        let mut capability: Option<A::Capability> = None;
        let mut log_level: Option<LogLevel> = None;

        for pair in input.split(',').map(str::trim).filter(|s| !s.is_empty()) {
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
                "log-level" => log_level = Some(value?.parse::<LogLevel>().map_err(invalid)?),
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
            log_level,
        })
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
    fn test_rejects_bad_input() {
        assert!(parse("capability=Fast").is_err());
        assert!(parse("capability").is_err());
        assert!(parse("capability=fast,maxnreg=16").is_err());
        assert!(parse("capability=fast,log-level=verbose").is_err());
    }
}
