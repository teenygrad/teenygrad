// Copyright (c) 2026 teenygrad (https://teenygrad.org).
// Licensed under the Apache License, Version 2.0.
//
// Minimal runtime for teenygrad WebAssembly kernels (the `wasm32-teeny-kernel` target). Works in
// browsers and Node: no imports, no DOM.
//
// Every kernel module imports its linear memory (`env.memory`), so all kernels run on one
// `WebAssembly.Memory` that also holds the tensors, and pointer arguments are byte offsets into
// it. A module's layout (see teenyc's WasmBackend) is a 1 MiB shadow stack at address 0, then its
// constant data up to `__data_end`. The runtime keeps tensors above RESERVED_BYTES, and because
// every module puts its data at the same address, it snapshots each module's data at load and
// restores it before launching a different module.
//
// Entry points keep TritonCPU's signature: the kernel's arguments, then pid_x, pid_y, pid_z,
// grid_x, grid_y, grid_z. `launch` calls it once per program id, on the calling thread.

const PAGE = 65536;
/** Bytes below which kernel modules keep their stack and constant data. */
export const RESERVED_BYTES = 4 * 1024 * 1024;
const STACK_BYTES = 1024 * 1024;

/** Scalar libm calls the kernels import from `env`, provided from `Math`. */
const erf = (x) => {
  // Abramowitz & Stegun 7.1.26 is too coarse for gelu; use a series/continued-fraction split.
  const ax = Math.abs(x);
  if (ax < 2.5) {
    // Maclaurin series converges quickly here.
    let sum = x, term = x, x2 = x * x;
    for (let n = 1; n < 60; n++) {
      term *= -x2 / n;
      const t = term / (2 * n + 1);
      sum += t;
      if (Math.abs(t) < 1e-17 * Math.abs(sum)) break;
    }
    return (2 / Math.sqrt(Math.PI)) * sum;
  }
  // erfc continued fraction (Lentz), accurate for |x| >= 2.5.
  let f = ax, c = ax, d = 0;
  for (let n = 1; n < 100; n++) {
    const a = n / 2;
    d = ax + a * d; d = d === 0 ? 1e-300 : 1 / d;
    c = ax + a / c; if (c === 0) c = 1e-300;
    f *= c * d;
  }
  const erfc = Math.exp(-ax * ax) / (f * Math.sqrt(Math.PI));
  return Math.sign(x) * (1 - erfc);
};

const MATH = {
  exp: Math.exp, exp2: (x) => Math.pow(2, x), expm1: Math.expm1,
  log: Math.log, log2: Math.log2, log10: Math.log10, log1p: Math.log1p,
  sin: Math.sin, cos: Math.cos, tan: Math.tan,
  asin: Math.asin, acos: Math.acos, atan: Math.atan, atan2: Math.atan2,
  sinh: Math.sinh, cosh: Math.cosh, tanh: Math.tanh,
  asinh: Math.asinh, acosh: Math.acosh, atanh: Math.atanh,
  sqrt: Math.sqrt, cbrt: Math.cbrt, pow: Math.pow, hypot: Math.hypot,
  floor: Math.floor, ceil: Math.ceil, trunc: Math.trunc, round: Math.round,
  fabs: Math.abs, fmod: (a, b) => a % b, erf, erfc: (x) => 1 - erf(x),
  fmin: Math.min, fmax: Math.max,
};

/** The `env` function import `name` (`expf`, `tanh`, ...), or undefined. */
export function mathImport(name) {
  if (name in MATH) return MATH[name];
  // The f32 variants (`expf`) compute in f64 and let the wasm side round on return.
  if (name.endsWith('f') && name.slice(0, -1) in MATH) {
    const f = MATH[name.slice(0, -1)];
    return (...a) => Math.fround(f(...a));
  }
  return undefined;
}

export class TeenyWasm {
  /**
   * @param {object} [opts]
   * @param {number} [opts.initialBytes] initial memory size (rounded up to 64 KiB pages)
   * @param {number} [opts.maximumBytes] maximum memory size
   * @param {boolean} [opts.shared] create a shared memory (for Web Workers; needs COOP/COEP)
   */
  constructor({ initialBytes = 16 * 1024 * 1024, maximumBytes = 1024 * 1024 * 1024, shared = false } = {}) {
    this.memory = new WebAssembly.Memory({
      initial: Math.ceil(initialBytes / PAGE),
      maximum: Math.ceil(maximumBytes / PAGE),
      shared,
    });
    this.top = RESERVED_BYTES;
    this.resident = null; // kernel whose data segment is in memory
  }

  /** Compiles and instantiates a kernel module from its bytes. */
  async load(bytes) {
    const module = await WebAssembly.compile(bytes);
    const env = { memory: this.memory };
    for (const imp of WebAssembly.Module.imports(module)) {
      if (imp.module !== 'env' || imp.kind !== 'function') continue;
      const f = mathImport(imp.name);
      if (!f) throw new Error(`kernel imports unknown function env.${imp.name}`);
      env[imp.name] = f;
    }
    const instance = await WebAssembly.instantiate(module, { env });
    const ex = instance.exports;
    const dataEnd = ex.__data_end ? ex.__data_end.value : STACK_BYTES;
    const heapBase = ex.__heap_base ? ex.__heap_base.value : dataEnd;
    if (heapBase > RESERVED_BYTES) {
      throw new Error(`kernel needs ${heapBase} bytes of stack/data, more than ${RESERVED_BYTES}`);
    }
    const kernel = {
      instance,
      exports: ex,
      data: new Uint8Array(this.memory.buffer, STACK_BYTES, Math.max(0, dataEnd - STACK_BYTES)).slice(),
    };
    this.resident = kernel;
    return kernel;
  }

  /** Allocates `bytes` (64-byte aligned) and returns the offset. Grows memory as needed. */
  alloc(bytes, align = 64) {
    const ptr = Math.ceil(this.top / align) * align;
    const end = ptr + bytes;
    if (end > this.memory.buffer.byteLength) {
      this.memory.grow(Math.ceil((end - this.memory.buffer.byteLength) / PAGE));
    }
    this.top = end;
    return ptr;
  }

  /** Frees every allocation. */
  reset() {
    this.top = RESERVED_BYTES;
  }

  /** A typed view of `length` elements at `ptr` (re-create after memory growth). */
  view(Type, ptr, length) {
    return new Type(this.memory.buffer, ptr, length);
  }

  /** Allocates a buffer holding a copy of the typed array `data`; returns its offset. */
  upload(data) {
    const ptr = this.alloc(data.byteLength);
    new Uint8Array(this.memory.buffer, ptr, data.byteLength).set(
      new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    return ptr;
  }

  /**
   * Runs `entry` of `kernel` once per program id in `grid` ([x, y, z]), x fastest. `args` are
   * the kernel's arguments: buffer offsets and scalars as numbers (BigInt for 64-bit ints).
   */
  launch(kernel, entry, args, grid) {
    const fn = kernel.exports[entry];
    if (typeof fn !== 'function') throw new Error(`kernel does not export ${entry}`);
    if (this.resident !== kernel) {
      new Uint8Array(this.memory.buffer, STACK_BYTES, kernel.data.length).set(kernel.data);
      this.resident = kernel;
    }
    const [gx = 1, gy = 1, gz = 1] = grid;
    for (let z = 0; z < gz; z++)
      for (let y = 0; y < gy; y++)
        for (let x = 0; x < gx; x++)
          fn(...args, x, y, z, gx, gy, gz);
  }
}
