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

// ONNX's `Gelu` carries `approximate`: "none" (the default, exact GELU) or "tanh". The
// importer keeps it on `Op::Gelu` (teenygrad#157).

use std::path::PathBuf;

use teeny_core::graph::{GeluApproximate, Op};
use teeny_onnx::Onnx;

/// The `approximate` of the one `Gelu` in the ONNX backend node test `name`.
fn imported(name: &str) -> GeluApproximate {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("onnx/onnx/backend/test/data/node");
    path.push(name);
    path.push("model.onnx");
    let graph = Onnx::from_path(&path).unwrap_or_else(|e| panic!("import {path:?}: {e}"));
    let forms: Vec<GeluApproximate> = graph
        .nodes
        .iter()
        .filter_map(|n| match n.op {
            Op::Gelu { approximate } => Some(approximate),
            _ => None,
        })
        .collect();
    assert_eq!(forms.len(), 1, "{name}: expected one Gelu, got {forms:?}");
    forms[0]
}

#[test]
fn test_a_gelu_without_approximate_imports_as_exact() {
    assert_eq!(imported("test_gelu_default_1"), GeluApproximate::None);
    assert_eq!(imported("test_gelu_default_2"), GeluApproximate::None);
}

#[test]
fn test_a_tanh_gelu_imports_as_the_tanh_approximation() {
    assert_eq!(imported("test_gelu_tanh_1"), GeluApproximate::Tanh);
    assert_eq!(imported("test_gelu_tanh_2"), GeluApproximate::Tanh);
}
