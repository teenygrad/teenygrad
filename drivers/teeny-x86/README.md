# teeny-x86

The x86_64 CPU backend for [teenygrad](https://teenygrad.org): Target/Capability types for the
`mlir`/Triton compiler backend's x86_64 path, a device that runs kernels natively over every core,
and a `libloading`-based runtime for loading a compiled kernel's shared library.

## Status

Kernels compile through the `teeny` compiler fork's x86 backend for `x86_64-unknown-linux-gnu`:
their Triton bodies are lowered through TritonCPU to LLVM IR, compiled with LLVM's x86
`TargetMachine` for the requested cpu, and linked into an ELF shared library with `ld.lld`. Built
for an `x86_64` host, `X86Device` loads that library and runs the kernel in-process, spreading its
program ids over a pool of threads (`TEENY_X86_THREADS`, default one per core). Built for another
host it can still compile kernels; launching one panics.

Linux only: kernels are ELF shared objects called with the System V calling convention.

## Vector support

The cpu, `Capability`, decides the vector instructions. The compiler expands it into every
feature it implies and picks its lowerings from them:

| `Capability` | Vectors | Notes |
|---|---|---|
| `x86-64-v2` | SSE4.2, 128-bit | Any x86_64 CPU from the last fifteen years |
| `x86-64-v3` | AVX2 + FMA, 256-bit | Haswell, Zen 1 and later; the portable choice |
| `x86-64-v4` | AVX-512, 512-bit | Skylake-SP, Zen 4 and later; AVX-512 FMA for `tt.dot` |
| `native` | Whatever this CPU has | The default at run time; cached per machine |
| `host` | Whatever this CPU has | `native`, but refused on a CPU without AVX2 and FMA |
| any LLVM cpu name | That cpu's | e.g. `znver4`, or `sapphirerapids` for AMX `tt.dot` |

Vector math (`exp`, `log`, `sin`, ...) calls SLEEF, which the compiler links into each kernel, so
kernels need nothing installed. AMX needs the kernel's permission on Linux, which the device asks
for on every thread before it runs a kernel.

This crate's tests compile a real kernel and check the output is a well-formed x86_64 ELF shared
object, that each cpu level gets its vector width (`test_compile_x86.rs`), and run it at every
level this host supports (`test_x86_relu.rs`). `teeny-kernels`' snapshot and execution tests
(features `x86`, plus `hardware` to execute) cover the full kernel set.

## Ahead-of-time compilation

`compiler::aot::compile_graph` lowers a traced `teeny-core` graph and compiles each op's forward
kernel into a cache directory, keyed by kernel id and cpu. Options are parsed by
`compiler::options::Options::parse` from strings like `"capability=x86-64-v3,log-level=debug"`.
This is what `teeny-cli`'s `--device x86` backend (feature `x86`) calls.

## Prerequisites

Kernel compilation shells out to the `teenyc` compiler at runtime -- see `teeny-compiler`'s docs
for `TEENYC_PATH`/`cargo-teeny` setup. Building this crate needs nothing else.
