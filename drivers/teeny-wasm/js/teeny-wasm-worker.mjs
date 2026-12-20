// Copyright (c) 2026 teenygrad (https://teenygrad.org).
// Licensed under the Apache License, Version 2.0.
//
// A TeenyWasmPool worker (browser module worker or Node worker thread). Messages:
//   { type: 'init', memory, stackTop }  the shared memory and this worker's stack
//   { type: 'load', id, module }        instantiate a kernel module on that memory
//   { type: 'launch', id, entry, args, grid, chunk, counter }
//       claim `chunk` program ids at a time from the i32 at `counter` until all are done
// Each is answered with { type: 'ok' } or { type: 'error', message }.

import { mathImport } from './teeny-wasm.mjs';

let memory = null;
let stackTop = 0;
const kernels = new Map();

function handle(m) {
  switch (m.type) {
    case 'init':
      memory = m.memory;
      stackTop = m.stackTop;
      return;
    case 'load': {
      const env = { memory };
      for (const imp of WebAssembly.Module.imports(m.module)) {
        if (imp.module !== 'env' || imp.kind !== 'function') continue;
        const f = mathImport(imp.name);
        if (!f) throw new Error(`kernel imports unknown function env.${imp.name}`);
        env[imp.name] = f;
      }
      const instance = new WebAssembly.Instance(m.module, { env });
      if (!instance.exports.__stack_pointer) {
        throw new Error('kernel does not export __stack_pointer; rebuild it with a current teenyc');
      }
      kernels.set(m.id, instance.exports);
      return;
    }
    case 'launch': {
      const ex = kernels.get(m.id);
      const fn = ex[m.entry];
      ex.__stack_pointer.value = stackTop;
      const [gx, gy, gz] = m.grid;
      const total = gx * gy * gz;
      const counter = new Int32Array(memory.buffer);
      const slot = m.counter >> 2;
      const args = m.args;
      for (;;) {
        const start = Atomics.add(counter, slot, m.chunk);
        if (start >= total) return;
        const end = Math.min(total, start + m.chunk);
        for (let id = start; id < end; id++) {
          const x = id % gx, y = ((id / gx) | 0) % gy, z = (id / (gx * gy)) | 0;
          fn(...args, x, y, z, gx, gy, gz);
        }
      }
    }
    default:
      throw new Error(`unknown message ${m.type}`);
  }
}

function reply(post, m) {
  try {
    handle(m);
    post({ type: 'ok' });
  } catch (e) {
    post({ type: 'error', message: String(e && e.stack || e) });
  }
}

if (typeof WorkerGlobalScope !== 'undefined' && globalThis instanceof WorkerGlobalScope) {
  globalThis.onmessage = (e) => reply((r) => globalThis.postMessage(r), e.data);
} else {
  const { parentPort } = await import('node:worker_threads');
  parentPort.on('message', (m) => reply((r) => parentPort.postMessage(r), m));
}
