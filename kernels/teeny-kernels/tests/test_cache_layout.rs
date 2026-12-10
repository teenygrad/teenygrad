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

// Compiled kernels go in a folder per backend and target, `<cache>/<backend>/<target>/`
// (teenygrad#495). A test binary of its own: it points `TEENYC_CACHE_DIR` at an empty
// folder for the process.
//
//   cargo test -p teeny-kernels --features hardware --test test_cache_layout

#![cfg(all(
    feature = "hardware",
    any(feature = "cuda", riscv_backend, x86_backend)
))]

mod testing;

use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::model::RuntimeModel;

use crate::testing::device_and_target;

#[test]
fn test_kernels_land_in_their_backends_target_folder() {
    let cache = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("cache-layout-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache);
    // Safety: the only test in this binary, before anything reads the environment.
    unsafe { std::env::set_var("TEENYC_CACHE_DIR", &cache) };

    let mut g = Graph::new();
    let a = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(4), Some(8)]);
    let b = g.add_node(Op::Input, vec![], DtypeRepr::F32, vec![Some(4), Some(8)]);
    g.add_node(Op::Add, vec![a, b], DtypeRepr::F32, vec![Some(4), Some(8)]);
    let (device, target) = device_and_target();
    RuntimeModel::compile(
        &device,
        &g,
        &TritonLowering::new(),
        LoweringMode::Inference,
        &target,
        1,
        false,
    )
    .unwrap_or_else(|e| panic!("compiling: {e:#}"));

    let backend = if cfg!(feature = "cuda") {
        "cuda"
    } else if cfg!(x86_backend) {
        "x86"
    } else {
        "riscv"
    };
    // Nothing but the backend's folder at the root.
    let root: Vec<String> = std::fs::read_dir(&cache)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(root, [backend], "{}", cache.display());
    // One target folder under it, holding the kernel and its source.
    let targets: Vec<std::path::PathBuf> = std::fs::read_dir(cache.join(backend))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(targets.len(), 1, "{targets:?}");
    let files: Vec<String> = std::fs::read_dir(&targets[0])
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    let binary = if cfg!(feature = "cuda") { ".o" } else { ".so" };
    assert!(
        files.iter().any(|f| f.ends_with(binary)) && files.iter().any(|f| f.ends_with(".rs")),
        "{files:?}"
    );
    std::fs::remove_dir_all(&cache).unwrap();
}
