# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- The code teeny-x86 and teeny-riscv shared as copies: the `CpuArch` trait, the generic
  compiler (`Target`, `compile_kernel`, `GraphCompiler`, `aot::compile_graph`, `Options`),
  `ElfProgram`, `HostBuffer` and `BufferRegistry`, `KernelLibrary`, `GridLaunchConfig`, the
  error type, and the native launcher with its spinning thread pool. The argument layout is
  plain data (`Abi::SYSV_X86_64`, `Abi::LP64D`), so both calling conventions are tested on
  every host.
