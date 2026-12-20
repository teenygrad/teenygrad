# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Teenygrad is a high-performance, memory-safe Rust ML training and inference library. It targets devices from microcontrollers to data centers with statically-typed GPU kernels and full async support.

## Build Commands

```bash
# Build entire workspace
cargo build

# Build with release optimizations
cargo build --release

# Build specific package
cargo build -p teeny-core
cargo build -p teeny-compiler
cargo build -p teeny-torch

# Build a model into teeny-llm/teeny-api (a model feature plus a backend)
cargo build -p teeny-api --features functiongemma3,cuda
```

## Testing

```bash
# Run all tests
cargo test

# Run tests for specific package
cargo test -p teeny-core
cargo test -p teeny-macros

# Run a single test
cargo test -p teeny-core test_name
```

Name every test function `test_<what it checks>`, e.g. `test_u64_above_i64_max_is_out_of_range`.
This includes names passed to macros that generate tests.

Kernel-compiling tests share `$TEENYC_CACHE_DIR` (default `/tmp/teenyc_cache`) as a scratch
directory, and can race each other there under `cargo test`'s default parallelism, producing
spurious "could not copy ... No such file or directory" failures. Use `./scripts/test.sh` in
place of `cargo test` (same arguments) to start from a clean cache dir; if one of those tests
still fails, rerun it alone (`cargo test -p <pkg> --test <name> -- --test-threads=1`) before
assuming it's a real regression.

## System Setup (Ubuntu)

```bash
# Install build dependencies
sudo apt-get install build-essential z3 libz3-dev lld

# Or run the setup script
./setup_ubuntu.sh
```

## Rust Toolchain

Uses nightly Rust (`nightly-2025-12-05`) with components: rust-src, rustc-dev, llvm-tools-preview. The toolchain is pinned in `rust-toolchain.toml`.

## Architecture

### Workspace Structure

The codebase is organized as a Cargo workspace with resolver "3":

- **core/teeny-core** - Foundation: tensor types, computational graph, neural network layers, dtype system
- **compiler/** - LLVM backend compilation, FXGraph to optimized code transformation
- **kernels/** - Triton-based GPU kernels (teeny-kernels, teeny-triton)
- **drivers/** - Hardware backends: teeny-cuda, teeny-riscv (RISC-V RVV boards, or QEMU), teeny-x86 (x86_64 CPUs: AVX2/AVX-512/AMX, run natively)
- **torch/teeny-torch** - PyO3 Python bindings for PyTorch interoperability
- **models/** - teeny-hf (Hugging Face integration), teeny-samples
- **apps/** - Inference serving: teeny-llm (LLM models and API traits), teeny-audio (audio API traits, WAV/PCM codec), teeny-image (image API trait, PNG codec), teeny-api (OpenAI-compatible HTTP API, `teeny-api` bin, a feature per domain), teeny-webapp (browser UI binary; its build.rs runs npm in `ui/`, `TEENY_WEBAPP_UI=skip` builds without Node)
- **testing/** - teeny-test (kernel/model test harness), teeny-bench (llama-bench-style model benchmarks: `pp`/`tg` tests, in-process or via teeny-api's `timings`)
- **utilities/** - Helper crates: teeny-cli (AOT compilation helpers), teeny-data (model download from the Hugging Face hub, converted-checkpoint cache via the `Converter` trait, safetensors and dataset loading), teeny-quant (model quantization)
- **macros/teeny-macros** - Procedural macros (Edition 2021 for macro crate compatibility)
- **support/teeny-onnx** - ONNX model format support
- **support/teeny-kvcache** - Pluggable KV caches for the LLMs: the `KvCache` trait, `HostKvCache`, and `PrefixCache` (prefix reuse across turns); the cache owns the `PastLen` attention ops read
- **support/teeny-elf** - What the CPU drivers (teeny-x86, teeny-riscv) share: the `CpuArch` trait, the compiler generic over it, `ElfProgram`, `HostBuffer`, and the native launcher (per-ABI argument layout, spinning thread pool); each driver keeps its capability type, CPU detection and device

### Compilation Flow

```
FXGraph (traced computation) → Compiler → Backends (LLVM/ndarray/Triton)
                                           ↓
                                Device Drivers (CPU/CUDA/Vulkan)
```

### Key Feature Flags

- `teeny-core`: `std` (off by default, so the crate is `no_std`) and `training` (on by default)
- `teeny-compiler`: `ndarray` (on by default); its egg e-graph optimizer is always built
- `teeny-kernels` and `teeny-runtime`: a backend, `cuda` (default), `riscv` (`qemu` runs RISC-V under QEMU) or `x86` (x86_64, run natively); `teeny-kernels` also has `hardware`, for tests that run kernels on a device. `host` picks the CPU backend for the build's architecture (x86 on x86_64, riscv on riscv64, a compile error elsewhere) and refuses a CPU without AVX2+FMA or RISC-V's V extension when the device opens; the explicit backends win over it. x86 kernel snapshots are a fifth snapshot config: `-p teeny-kernels --no-default-features --features x86,training`
- `teeny-llm`, `teeny-api` and `teeny-bench`: a feature per model (`functiongemma3`, `inkling2`) plus a backend (`cuda`, `riscv`, `qemu`, `x86`, `host`); `teeny-api` also has a feature per domain (`llm` by default, `audio`, `image`)
- `teeny-audio`: `piper` (Piper/VITS voices on teenygrad's kernels; needs a backend, `x86` or `cuda`), `vosk` (Vosk's Russian TTS; its text front end alone, the voice with `piper`) and `espeak` (text to phonemes through libespeak-ng, which must be built from espeak-ng's master: releases up to 1.52.0 lack the call it uses); `teeny-api` has `piper` and `vosk` too
- `teeny-data`: `dataset` (CSV over HTTP, on by default) and `download` (hub downloads; builds C code, so off for boards); `teeny-llm` and `teeny-api` pass `download` through
- Multiple crates have optional `ndarray` support

### Dependencies

- **Async**: tokio (full features)
- **Compiler**: egg (e-graph optimization, in teeny-compiler, teeny-fxgraph and teeny-torch)
- **Python**: pyo3 with extension-module
- **Serialization**: safetensors, flatbuffers, protobuf
- **NLP**: tokenizers

## Rust Best Practices

### Ownership and Borrowing

- Pass complex types by reference (`&T` or `&mut T`) to avoid unnecessary cloning
- Use `&[T]` slices instead of `&Vec<T>` for function parameters to accept both arrays and vectors
- Use `&str` instead of `&String` for string parameters
- Prefer borrowing over cloning; only clone when ownership transfer is required

### Error Handling

- Use `thiserror` for library error types, `anyhow` for application error handling
- Error messages must be specific, actionable, and include relevant values
- Avoid `.unwrap()` in library code; use `?` operator or explicit error handling
- Use early returns for validation checks to reduce nesting

### Performance

- Avoid heap allocations in hot paths; prefer stack-allocated arrays or `SmallVec` for small collections
- Use `#[inline]` judiciously for small, frequently-called functions
- Prefer iterators over indexed loops for better optimization
- Mark functions that cannot panic as `#[inline]` candidates

### Async Code

- Use `tokio` as the primary async runtime (workspace standard)
- Prefer `async`/`await` over manual `Future` implementations
- Use `rayon` for CPU-parallel data processing, `tokio` for I/O-bound async

### API Design

- Use enums instead of bool parameters when the meaning isn't clear at call sites
- Initialize all struct fields explicitly; derive `Default` when zero-initialization is appropriate
- Use the builder pattern (via `derive_builder`) for structs with many optional fields
- Prefer `impl Into<T>` or `impl AsRef<T>` for flexible parameter types

### Module Organization

- Keep implementations in the same file as type definitions (unlike C++ header/source split)
- Use `pub(crate)` for internal APIs that shouldn't be exposed publicly
- Avoid `use` statements that pull entire namespaces into scope in library code

### Concurrency

- Avoid global mutable state; if necessary, use `once_cell::sync::Lazy` or `std::sync::OnceLock`
- Prefer message passing (channels) over shared state when possible
- Use `Arc<T>` for shared ownership across threads, `Rc<T>` only in single-threaded contexts

## Code Style

- Most crates use Edition 2024; procedural macro crate uses Edition 2021
- Python files use flake8 with max-line-length = 120
- Error messages should be specific, actionable, and include relevant values (see `contributing/ErrorMessageBestPractices.md`)

## Branching

**Never work directly on `main`.** All work happens on a feature or release branch:

- `feature/<short-description>` for changes, fixes, and new work
- `release/<version>` for release preparation

Before making any edit, check the current branch (`git branch --show-current`). If it is `main`, create and switch to an appropriate branch first. Changes reach `main` only through a reviewed pull request. This is enforced by a `PreToolUse` hook in `.claude/settings.json`, which blocks file edits while the default branch is checked out.

## Session Completion

When ending a work session, work is not complete until it has been pushed. Before finishing:

1. **File follow-up issues** in Linear for anything that still needs doing.
2. **Run quality gates** if code changed: tests, linters, builds.
3. **Update issue status** in Linear: close finished work, update in-progress items.
4. **Push to the remote:**
   ```bash
   git pull --rebase
   git push
   git status  # must show "up to date with origin"
   ```
5. **Verify** that all changes are committed and pushed, then hand off with enough context for the next session.

- Never stop before pushing; that leaves work stranded locally.
- Don't end with "ready to push when you are": push it yourself.
- If the push fails, resolve the problem and retry until it succeeds.

## Contributing

Contributions require a signed CLA. All contributions need an issue and a pull request with appropriate reviewers.

## Key reference material

- This code uses a pre-installed version of the rust compiler (the source code can be found in ../rust)/
- During development you can compile and install the compiler using the rust bootstrap script `../rust/x.py install`. The installation will be into a directory that this project is aware of (via environment variables).
