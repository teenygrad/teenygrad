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

/// Why the wasm toolchain can't run kernels here, if it can't: `teenyc` (from
/// [`teeny_compiler::compiler::find_teenyc`] or `$TEENYC_PATH`) must know the
/// `wasm32-teeny-kernel` target, and Node (`$TEENY_NODE`, else `node` on PATH) must run.
///
/// Tests call this first and skip with its message when it is `Some`, so a machine (or CI
/// runner) whose `teenyc` release predates the wasm backend still passes the rest of the suite.
pub fn unavailable() -> Option<String> {
    let teenyc = match teeny_compiler::compiler::find_teenyc() {
        Ok(path) => path,
        Err(e) => return Some(format!("no teenyc found ({e}); set TEENYC_PATH")),
    };
    match std::process::Command::new(&teenyc)
        .args(["--print", "target-list"])
        .output()
    {
        Ok(out)
            if String::from_utf8_lossy(&out.stdout)
                .lines()
                .any(|l| l.trim() == "wasm32-teeny-kernel") => {}
        Ok(_) => {
            return Some(format!(
                "{} has no wasm32-teeny-kernel target; it predates teenyc's WebAssembly backend",
                teenyc.display()
            ));
        }
        Err(e) => return Some(format!("could not run {}: {e}", teenyc.display())),
    }
    match std::process::Command::new(runtime::node())
        .arg("--version")
        .output()
    {
        Ok(out) if out.status.success() => None,
        _ => Some(format!(
            "Node not found at {}; set TEENY_NODE",
            runtime::node().display()
        )),
    }
}
