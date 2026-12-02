# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `host::check_host_cpu` and the `host` capability: `native`, refused on a CPU without AVX2
  and FMA.
- The x86_64 CPU backend: kernels compiled for `x86_64-unknown-linux-gnu` at an LLVM cpu level
  (`x86-64-v2`/`v3`/`v4`, `native`, or a cpu name), run natively over every core.
