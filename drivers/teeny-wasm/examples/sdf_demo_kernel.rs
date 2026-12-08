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

//! Compiles the fused SDF MLP kernel used by `demo/index.html` and copies it next to the page:
//!
//!   cargo run -p teeny-wasm --example sdf_demo_kernel
//!
//! Layout the page expects: 64-wide padded input (a 33-wide sin/cos encoding fits), 64-wide
//! hidden layers (48 used), 16-wide output (1 used), 16 rows per program.

use teeny_core::device::program::Kernel;
use teeny_kernels::nn::mlp::fused_mlp::FusedMlp4TanhForward;
use teeny_wasm::compiler::compile_kernel;
use teeny_wasm::compiler::target::{Capability, Target};

fn main() -> anyhow::Result<()> {
    let kernel = FusedMlp4TanhForward::new(16, 64, 64, 16);
    let path = compile_kernel(&kernel, &Target::new(Capability::Simd128), false, false)?;
    let demo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("demo");
    std::fs::copy(&path, demo.join("fused_mlp.wasm"))?;
    std::fs::write(demo.join("fused_mlp.entry"), kernel.entry_point_name())?;
    println!("{} -> {}", path, demo.join("fused_mlp.wasm").display());
    Ok(())
}
