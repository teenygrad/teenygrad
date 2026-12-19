# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0](https://github.com/teenygrad/teenygrad/compare/teeny-riscv-v0.3.3...teeny-riscv-v0.4.0) - 2026-12-19

### Other

- merge release/0.3.3 into main ([#546](https://github.com/teenygrad/teenygrad/pull/546))

### Changed

- The code shared with teeny-x86 (compiler, launcher, thread pool, buffers, programs, errors)
  moved to the new teeny-elf crate. Public paths are unchanged: `Target`, `Options`,
  `RiscvProgram`, `RiscvBuffer`, `RiscvLaunchConfig` and `RiscvGraphCompiler` are now aliases of
  its generic types for `compiler::target::RiscvArch`, and `Error::UnknownCapability` and
  `Error::InvalidOptions` name the architecture. The `rayon`, `thiserror`, `libloading` and
  `tracing` dependencies went with it.

### Added

- `host::detect` and the `host` capability: the RISC-V chip this process runs on (V extension
  required; SpacemiT K1/K3 recognised from `/proc/cpuinfo`; vector width checked).

## [0.3.2](https://github.com/teenygrad/teenygrad/compare/teeny-riscv-v0.3.1...teeny-riscv-v0.3.2) - 2026-11-13

### Other

- add #134-#136 to the 0.3.1 changelogs ([#139](https://github.com/teenygrad/teenygrad/pull/139))

## [0.3.1](https://github.com/teenygrad/teenygrad/compare/teeny-riscv-v0.3.0...teeny-riscv-v0.3.1) - 2026-11-11

### Fixed

- *(teeny-compiler)* name the RISC-V kernel binary .so ([#136](https://github.com/teenygrad/teenygrad/pull/136))

### Other

- *(teeny-riscv)* drop the stale RiscvBackend-is-a-stub notes ([#125](https://github.com/teenygrad/teenygrad/pull/125))

## [0.3.0](https://github.com/teenygrad/teenygrad/compare/teeny-riscv-v0.2.1...teeny-riscv-v0.3.0) - 2026-11-10

### Other

- release 0.2.2 (RISC-V AOT re-land) ([#114](https://github.com/teenygrad/teenygrad/pull/114))

## [0.2.1](https://github.com/teenygrad/teenygrad/releases/tag/teeny-riscv-v0.2.1) - 2026-11-10

### Added

- *(release)* publish teeny-test and fix the release-order cycle ([#111](https://github.com/teenygrad/teenygrad/pull/111))

### Other

- [**breaking**] release v0.2.1 ([#110](https://github.com/teenygrad/teenygrad/pull/110))
