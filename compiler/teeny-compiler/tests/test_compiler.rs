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

use std::error::Error;

use dotenv::dotenv;
use insta::assert_snapshot;
use teeny_cuda::compiler::target::Capability;
use teeny_cuda::compiler::{compile_kernel, target::Target};
use tracing_subscriber::{EnvFilter, fmt};

#[test]
fn test_compile() -> Result<(), Box<dyn Error>> {
    dotenv().ok();

    // Initialize logging for the test - only show warnings and errors by default
    // Set RUST_LOG=debug in environment to see debug output
    let _ = fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .try_init();

    let tensor_add = &teeny_kernels::nn::tensor::elemwise_add::ElemwiseAddForward::<f32>::new(1024);
    let target = Target::new(Capability::Sm89);
    let output_file = compile_kernel(tensor_add, &target, true, false)?;

    let generated_ptx = std::fs::read_to_string(&output_file)?;
    // From its first `.file` on, PTX names its source by absolute path, then spells the path
    // out again byte by byte in its debug info: cut there, as teeny-test's asm snapshots do,
    // so the snapshot doesn't depend on where the cache is.
    let generated_ptx = generated_ptx
        .split("\t.file\t1")
        .next()
        .unwrap_or(&generated_ptx);
    assert_snapshot!("elemwise_add_forward_sm90", generated_ptx.trim());

    Ok(())
}
