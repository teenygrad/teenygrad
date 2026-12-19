# teeny-elf

The code [teenygrad](https://teenygrad.org)'s CPU drivers share. `teenyc` compiles a CPU
kernel into an ELF shared library, which a driver runs in-process over a pool of threads.
[teeny-x86](https://crates.io/crates/teeny-x86) and
[teeny-riscv](https://crates.io/crates/teeny-riscv) each describe their architecture with the
`CpuArch` trait, and build on what is here:

- `compiler`: `compile_kernel`, a graph compiler and AOT `compile_graph`, generic over the
  architecture, plus the `--options` parser the AOT CLI uses;
- `program::ElfProgram`: a compiled kernel, its entry point read from the library's symbol
  table without loading it, so it can be opened on any host;
- `buffer::HostBuffer`: host memory a kernel reads and writes in place, optionally kept in a
  `BufferRegistry` (teeny-riscv's QEMU launcher maps pointers back to buffers through it);
- `launcher`: the native launcher, on x86_64 and riscv64 hosts. It lays a kernel's arguments
  out in the host's calling convention (System V on x86_64, `lp64d` on RISC-V) and spreads its
  program ids over a spinning thread pool;
- `library::KernelLibrary`: a `dlopen`ed kernel library.

An architecture supplies its name, target triple, capability type and LLVM target features,
the prefix of its launcher's environment variables (`<PREFIX>_THREADS`, `<PREFIX>_SPIN_US`),
and hooks that run on each launcher thread and before each launch:

```rust
use teeny_elf::CpuArch;

struct MyArch;

impl CpuArch for MyArch {
    const NAME: &'static str = "x86_64";
    const TARGET_TRIPLE: &'static str = "x86_64-unknown-linux-gnu";
    const ENV_PREFIX: &'static str = "TEENY_MY";
    const THREAD_NAME: &'static str = "teeny-my";
    const EXAMPLE_CAPABILITY: &'static str = "x86-64-v3";
    type Capability = MyCapability; // Display + FromStr<Err = String> + ...

    fn target_features(_: &MyCapability) -> Vec<&'static str> {
        Vec::new()
    }
}
```

Use the drivers rather than this crate directly; it is published so they can depend on it.

## License

Apache-2.0. See [LICENSE](https://github.com/teenygrad/teenygrad/blob/main/LICENSE).
