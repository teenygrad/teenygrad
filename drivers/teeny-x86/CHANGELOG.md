# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0](https://github.com/teenygrad/teenygrad/compare/teeny-x86-v0.3.3...teeny-x86-v0.4.0) - 2026-12-19

### Other

- merge release/0.3.3 into main ([#546](https://github.com/teenygrad/teenygrad/pull/546))

### Changed

- The code shared with teeny-riscv (compiler, launcher, thread pool, buffers, programs,
  errors) moved to the new teeny-elf crate. Public paths are unchanged: `Target`, `Options`,
  `X86Program`, `X86Buffer`, `X86LaunchConfig` and `X86GraphCompiler` are now aliases of its
  generic types for `compiler::target::X86Arch`, and `Error::UnknownCapability` and
  `Error::InvalidOptions` name the architecture.

### Added

- `host::check_host_cpu` and the `host` capability: `native`, refused on a CPU without AVX2
  and FMA.
- The x86_64 CPU backend: kernels compiled for `x86_64-unknown-linux-gnu` at an LLVM cpu level
  (`x86-64-v2`/`v3`/`v4`, `native`, or a cpu name), run natively over every core.
