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

//! Hand-written CUDA kernels, compiled to PTX by the build script from `native/*.cu`,
//! that an op can run in place of its Triton kernel
//! ([`teeny_core::model::RuntimeOp::native_library`]). Each takes the same arguments
//! as the Triton kernel it replaces, the two scratch pointers a launch appends
//! included, and runs 128 threads.

use std::path::PathBuf;

/// The PTX file of native kernel `name` (a `native/<name>.cu`), for loading as a
/// program; an error when the build had no nvcc to make it.
pub fn kernel(name: &str) -> anyhow::Result<PathBuf> {
    let path = PathBuf::from(env!("OUT_DIR")).join(format!("{name}.ptx"));
    anyhow::ensure!(
        path.exists(),
        "native CUDA kernel {name} was not built (no nvcc?)"
    );
    Ok(path)
}
