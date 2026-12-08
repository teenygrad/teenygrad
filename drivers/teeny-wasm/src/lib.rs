/*
 * Copyright (c) 2026 teenygrad (https://teenygrad.org).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! The WebAssembly kernel backend for [teenygrad](https://teenygrad.org) -- `Target`/`Capability`
//! types for the `mlir`/Triton compiler backend's `wasm32-teeny-kernel` path ([`compiler`]), and a
//! runtime that runs a compiled kernel under Node ([`runtime`]).
//!
//! Each kernel is a small `.wasm` module that imports its linear memory from the host, so one
//! `WebAssembly.Memory` holds every tensor and kernel pointer arguments are offsets into it. The
//! JavaScript runtime that loads and launches modules, in browsers and Node alike, is
//! `js/teeny-wasm.mjs` (path: [`runtime::JS_RUNTIME_DIR`]).

#![warn(missing_docs)]

/// `Target`/`Capability` types and the `teenyc` compile path.
pub mod compiler;
/// Error types.
pub mod errors;
/// Running compiled kernels (under Node, for now).
pub mod runtime;
