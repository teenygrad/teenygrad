#!/usr/bin/env node
// Copyright (c) 2026 teenygrad (https://teenygrad.org).
// Licensed under the Apache License, Version 2.0.
//
// Runs one teenygrad wasm kernel launch under Node, for teeny-wasm's Rust tests.
//
//   node run-node.mjs <spec.json>
//
// spec = { module: "k.wasm", entry: "..._entry_point", grid: [x, y, z],
//          args: [ { buffer: "in.bin" }, { buffer: "out.bin", output: true },
//                  { i32: 5 }, { f32: 1.5 }, { i64: "7" } ],
//          repeat?: n }
// Buffers are raw little-endian bytes; output buffers are written back to their files after the
// launch. With `repeat`, prints the mean launch time in ms as JSON on stdout.

import { readFileSync, writeFileSync } from 'node:fs';
import { TeenyWasm } from './teeny-wasm.mjs';

const spec = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const rt = new TeenyWasm();
const kernel = await rt.load(readFileSync(spec.module));

const buffers = [];
const args = spec.args.map((a) => {
  if ('buffer' in a) {
    const bytes = readFileSync(a.buffer);
    const ptr = rt.upload(bytes);
    buffers.push({ ...a, ptr, length: bytes.length });
    return ptr;
  }
  if ('i32' in a) return a.i32 | 0;
  if ('f32' in a) return Math.fround(a.f32);
  if ('f64' in a) return a.f64;
  if ('i64' in a) return BigInt(a.i64);
  throw new Error(`unknown argument ${JSON.stringify(a)}`);
});

const repeat = spec.repeat ?? 1;
const t0 = performance.now();
for (let i = 0; i < repeat; i++) rt.launch(kernel, spec.entry, args, spec.grid);
const ms = (performance.now() - t0) / repeat;

for (const b of buffers) {
  if (b.output) writeFileSync(b.buffer, rt.view(Uint8Array, b.ptr, b.length));
}
console.log(JSON.stringify({ ms }));
