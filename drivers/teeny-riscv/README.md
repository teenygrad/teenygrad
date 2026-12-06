# teeny-riscv

The RISC-V device backend for [teenygrad](https://teenygrad.org) — Target/Capability types for
the `mlir`/Triton compiler backend's `riscv64-generic` path, and a `libloading`-based runtime for
loading a compiled kernel's shared library and calling its exported symbol. Its x86_64
counterpart is [teeny-x86](../teeny-x86), which shares this crate's design.

## Status

Kernels compile through the `teeny` compiler fork's RISC-V backend: their Triton bodies are
lowered to LLVM IR, compiled with LLVM's RISC-V `TargetMachine` and linked into an ELF shared
library with `ld.lld`. Built for a `riscv64` host, `RiscvDevice` loads that library and runs the
kernel natively; on any other host it runs it under `qemu-riscv64` with the `qemu` feature.

Each `Capability` maps to the LLVM target features of its chip's cores (`target_features`): the
RVA22 or RVA23 profile, the vector width (`zvl256b`, `zvl1024b`), half and bfloat16 support, and a
matrix extension where every core has the same one. The chip name is also passed as the target
cpu, but `teenyc` compiles every chip for LLVM's generic RV64 cpu, so there is no chip-specific
scheduling yet.

The SpacemiT K3 has two capabilities. `spacemit-k3` is what its X100 and A100 cores share
(256-bit vectors, no matrix extension), so its kernels run on any core. `spacemit-k3-ai` is the
A100 "AI" cores alone (1024-bit vectors, IME2); its kernels give wrong results on an X100, so a
process using it must run on the A100 cores only.

On a riscv64 host, `host::detect` (and the capability name `host`) finds the chip it runs on:
it requires the V extension (`AT_HWCAP`), picks `spacemit-k3` for X100/A100 cores and
`spacemit-k1` for X60 cores from `/proc/cpuinfo` (never `spacemit-k3-ai`), `generic-rvv1.0` for
anything else, and refuses
a CPU whose vectors (`vlenb`) are narrower than that choice assumes. teeny-runtime's `host`
backend uses it.

This crate's tests compile a real kernel and check the output is a well-formed RISC-V ELF shared
object exporting its entry point (`test_compile_riscv.rs`), and, with the `qemu` feature, run it
under `qemu-riscv64` and check its results (`test_qemu_relu.rs`). `teeny-kernels`' snapshot and
execution tests (features `riscv`, plus `qemu,hardware` to execute) cover the full kernel set.

## Ahead-of-time compilation

`compiler::aot::compile_graph` lowers a traced `teeny-core` graph and compiles each op's forward
kernel into a cache directory, keyed by kernel id and capability. Options are parsed by
`compiler::options::Options::parse` from strings like `"capability=spacemit-k3,log-level=debug"`.
This is what `teeny-cli`'s `--device riscv` backend (feature `riscv`) calls.

## Prerequisites

Like `teeny-cuda`, kernel compilation shells out to the `teenyc` compiler at runtime — see
`teeny-compiler`'s docs for `TEENYC_PATH`/`cargo-teeny` setup. No additional system dependency is
required to build this crate itself (unlike `teeny-cuda`, there's no CUDA toolkit equivalent).
