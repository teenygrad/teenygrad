# teeny-wasm-web

The browser runtime for teenygrad WebAssembly kernels, in Rust, for NSH (or any wasm-bindgen) apps.
Kernels are compiled ahead of time by `teeny-wasm` and embedded as bytes; the app needs no teenygrad
code at run time.

- `Runtime`: owns the `WebAssembly.Memory` the kernels import, loads kernels, uploads and reads
  tensors, and launches a kernel's program ids on the calling thread.
- `Pool`: runs launches on Web Workers sharing that memory, for kernels compiled with
  `Capability::Threads`. Needs a cross-origin isolated page (COOP `same-origin`, COEP `require-corp`).

The crate is empty on non-wasm targets. See `drivers/teeny-wasm/demo` for an app using it.
