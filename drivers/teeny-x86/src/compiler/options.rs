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

use crate::compiler::target::X86Arch;

/// x86_64 AOT compile options, parsed from the AOT compile CLI's `--options` string, e.g.
/// `"capability=x86-64-v4,log-level=debug"` (see [`teeny_elf::compiler::options::Options::parse`]).
pub type Options = teeny_elf::compiler::options::Options<X86Arch>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::target::Capability;
    use teeny_compiler::compiler::backend::llvm::compiler::LogLevel;

    #[test]
    fn test_parses_capability() {
        let opts = Options::parse("capability=x86-64-v4").unwrap();
        assert_eq!(opts.capability, Capability::X86_64V4);
        assert_eq!(opts.log_level, None);
    }

    #[test]
    fn test_parses_log_level_and_normalizes_keys() {
        let opts = Options::parse(" Capability = x86-64-v3 , log_level=debug ").unwrap();
        assert_eq!(opts.capability, Capability::X86_64V3);
        assert_eq!(opts.log_level, Some(LogLevel::Debug));
    }

    #[test]
    fn test_requires_capability() {
        assert!(Options::parse("").is_err());
        assert!(Options::parse("log-level=debug").is_err());
    }

    #[test]
    fn test_rejects_bad_input() {
        assert!(Options::parse("capability=x86-64-v9").is_err());
        assert!(Options::parse("capability").is_err());
        assert!(Options::parse("capability=x86-64-v4,maxnreg=16").is_err());
        assert!(Options::parse("capability=x86-64-v4,log-level=verbose").is_err());
    }
}
