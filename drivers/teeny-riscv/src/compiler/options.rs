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

use crate::compiler::target::RiscvArch;

/// RISC-V AOT compile options, parsed from the AOT compile CLI's `--options` string, e.g.
/// `"capability=spacemit-k3,log-level=debug"` (see
/// [`teeny_elf::compiler::options::Options::parse`]).
pub type Options = teeny_elf::compiler::options::Options<RiscvArch>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::target::Capability;
    use teeny_compiler::compiler::backend::llvm::compiler::LogLevel;

    #[test]
    fn test_parses_capability() {
        let opts = Options::parse("capability=spacemit-k3").unwrap();
        assert_eq!(opts.capability, Capability::SpacemitK3);
        assert_eq!(opts.log_level, None);
    }

    #[test]
    fn test_parses_log_level_and_normalizes_keys() {
        let opts = Options::parse(" Capability = generic-rvv1.0 , log_level=debug ").unwrap();
        assert_eq!(opts.capability, Capability::GenericRvv1_0);
        assert_eq!(opts.log_level, Some(LogLevel::Debug));
    }

    #[test]
    fn test_requires_capability() {
        assert!(Options::parse("").is_err());
        assert!(Options::parse("log-level=debug").is_err());
    }

    #[test]
    fn test_rejects_bad_input() {
        assert!(Options::parse("capability=spacemit-k9").is_err());
        assert!(Options::parse("capability").is_err());
        assert!(Options::parse("capability=spacemit-k3,maxnreg=16").is_err());
        assert!(Options::parse("capability=spacemit-k3,log-level=verbose").is_err());
    }
}
