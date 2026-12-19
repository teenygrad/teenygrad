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

//! The kernels a package keeps when it's built from a board's plans (`plans=`,
//! teenygrad#386): every kernel of the reference unit, and of the other units only those a
//! plan places. Plans are `teeny_runtime::place::Plan` files; this reads the part it needs.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result};

/// The binaries (kernel cache files, by their path under the cache root) the plans under `dir` place: `dir/plans/*.json`,
/// or `dir/*.json` when `dir` is the `plans/` folder itself. A `sequential` plan places
/// none. Fails naming a plan that doesn't parse.
pub fn placed_binaries(dir: &Path) -> Result<BTreeSet<String>> {
    let plans = if dir.join("plans").is_dir() {
        dir.join("plans")
    } else {
        dir.to_path_buf()
    };
    let mut placed = BTreeSet::new();
    let entries = std::fs::read_dir(&plans)
        .with_context(|| format!("reading the plans in {}", plans.display()))?;
    for entry in entries {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "json") {
            continue;
        }
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading the plan {}", path.display()))?;
        let plan: serde_json::Value = serde_json::from_str(&text)
            .with_context(|| format!("the plan {} doesn't parse", path.display()))?;
        let nodes = plan
            .pointer("/body/placed/nodes")
            .and_then(serde_json::Value::as_array);
        for node in nodes.into_iter().flatten() {
            if let Some(binary) = node.get("binary").and_then(serde_json::Value::as_str) {
                placed.insert(binary.to_string());
            }
        }
    }
    Ok(placed)
}

/// Whether a package keeps the kernel at `library`: always for the reference unit, else
/// when a plan places its file.
pub fn keep_variant(reference: bool, library: &Path, placed: &BTreeSet<String>) -> bool {
    reference || placed.contains(&teeny_compiler::compiler::cache_name(library))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_package_plan_keeps_the_reference_variant() {
        let dir = std::env::temp_dir().join(format!("teeny-elf-plans-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("plans")).unwrap();
        // A fixture plan as teeny-runtime writes it: one node on a100, one on x100.
        std::fs::write(
            dir.join("plans/0123abcd-rows=16.json"),
            r#"{"format":1,"graph":"0123abcd","bucket":"rows=16","units":["x100","a100"],
               "body":{"placed":{"nodes":[
                 {"node":3,"unit":"a100","binary":"riscv/spacemit-k3-a100/matmul_aa.so"},
                 {"node":5,"unit":"x100","binary":"riscv/spacemit-k3-x100/rms_bb.so"}],
               "expected_ns":1200}}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("plans/0123abcd-rows=1.json"),
            r#"{"format":1,"graph":"0123abcd","bucket":"rows=1","units":["x100","a100"],
               "body":"sequential"}"#,
        )
        .unwrap();
        let placed = placed_binaries(&dir).unwrap();
        assert_eq!(placed.len(), 2);
        // The reference unit's kernels stay, placed or not.
        assert!(keep_variant(
            true,
            Path::new("/c/riscv/spacemit-k3/softmax_cc.so"),
            &placed
        ));
        // Another unit's stay only when placed.
        assert!(keep_variant(
            false,
            Path::new("/c/riscv/spacemit-k3-a100/matmul_aa.so"),
            &placed
        ));
        assert!(!keep_variant(
            false,
            Path::new("/c/riscv/spacemit-k3-x100/matmul_aa.so"),
            &placed
        ));
        assert_eq!(placed_binaries(&dir.join("plans")).unwrap(), placed);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
