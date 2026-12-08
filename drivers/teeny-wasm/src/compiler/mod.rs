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

/// Kernel compilation driver (`teenyc` / LLVM path).
pub mod driver;
/// `-C target-cpu`/feature levels and the [`teeny_core::compiler::Target`] impl for wasm32.
pub mod target;

/// Compiles a kernel to a WebAssembly module via `teenyc` (see [`driver::compile_kernel`]).
pub use driver::compile_kernel;

/// `--target` triple `teenyc` uses for the WebAssembly backend: a dedicated triple that exists
/// purely to be compiled through the `mlir` codegen backend's wasm path -- see
/// `rustc_target::spec::targets::wasm32_teeny_kernel` in the `teeny` compiler fork.
pub const TARGET_TRIPLE: &str = "wasm32-teeny-kernel";
