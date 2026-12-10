# teeny-wasm

WebAssembly kernels for [teenygrad](https://teenygrad.org): the browser/Node counterpart of
the native drivers (`teeny-cuda`, `teeny-riscv`).

Kernels are compiled by `teenyc` for the `wasm32-teeny-kernel` target (Triton → TritonCPU →
LLVM IR → wasm32 + `simd128` → `wasm-ld`). Each kernel becomes a small standalone `.wasm` module
that:

- **imports its memory** (`env.memory`), so one `WebAssembly.Memory` holds every tensor and every
  kernel works on it in place; pointer arguments are byte offsets into that memory;
- **exports its entry point** `<kernel>_entry_point(args..., pid_x, pid_y, pid_z, grid_x, grid_y,
  grid_z)`, TritonCPU's signature, which the host calls once per program id;
- **imports scalar math** (`expf`, `tanhf`, ...) from `env`; the runtime provides them from `Math`;
- keeps a 1 MiB shadow stack at address 0 and any constant data right after it (`__data_end`,
  `__heap_base` are exported). The runtime keeps tensors above 4 MiB and restores a module's data
  before launching it, since every module puts its data at the same address.

## Using it

```rust
let path = teeny_wasm::compiler::compile_kernel(&kernel, &Target::new(Capability::Simd128), false, false)?;
let run = teeny_wasm::runtime::launch(path.as_ref(), &kernel.entry_point_name(), grid, &args, 1)?;
```

`runtime::launch` runs one launch under Node (`$TEENY_NODE` or `node` on PATH) through
`js/run-node.mjs`. In a browser, load `js/teeny-wasm.mjs`:

```js
import { TeenyWasm } from './teeny-wasm.mjs';
const rt = new TeenyWasm();
const k = await rt.load(await (await fetch('elemwise_add.wasm')).arrayBuffer());
const a = rt.upload(new Float32Array([...])), b = rt.upload(...), out = rt.alloc(n * 4);
rt.launch(k, 'elemwise_add_forward_entry_point', [a, b, out, n], [Math.ceil(n / 128), 1, 1]);
const y = rt.view(Float32Array, out, n);
```

## Tests

Need a `teenyc` built with the wasm backend (`$TEENYC_PATH`) and Node 18+:

```sh
TEENYC_PATH=.../stage1/bin/teenyc ./scripts/test.sh -p teeny-wasm
```

- `test_elemwise_add_wasm`: elementwise add on wasm32 under Node, bit-identical to the host's
  own addition.
- `test_mlp_wasm`: a 3→48→48→48→1 tanh MLP (`linear_forward` + `tanh_forward`) against an f64
  reference.

## Threads

Compile with `Capability::Threads` (`simd128` + `atomics` + `bulk-memory`): the kernel then
imports a *shared* memory and `TeenyWasmPool` runs its program ids on workers:

```js
import { TeenyWasmPool } from './teeny-wasm.mjs';
const pool = await TeenyWasmPool.create({ workers: navigator.hardwareConcurrency });
const k = await pool.load(bytes);
await pool.launch(k, entry, args, grid);
```

Each worker instantiates the kernel on the shared memory with its own stack (the exported
`__stack_pointer`) and claims chunks of program ids from an atomic counter. Browsers only allow
shared memory on cross-origin isolated pages (`Cross-Origin-Opener-Policy: same-origin`,
`Cross-Origin-Embedder-Policy: require-corp`). In Node, `runtime::launch_threaded` uses the same
pool on worker threads. A runtime refuses a kernel whose memory sharing does not match its own.

- `test_threads_wasm`: the fused MLP on 64k points, 4 workers vs one thread, bit-identical.

## Not yet

- No graph/model runtime: kernels are launched one at a time by the host.

## Rust in the browser

`drivers/teeny-wasm-web` is the same runtime in Rust (`Runtime`, and `Pool` on Web Workers), for
browser apps written in Rust with wasm-bindgen. The JS runtime in `js/` remains for the Node test
harness and for JS pages.
