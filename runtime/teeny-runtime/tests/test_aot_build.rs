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

// `teeny_runtime::aot::build` sets `TEENYC_CACHE_DIR` and `TEENYC_CAPABILITY`, so its tests
// run in a binary of their own rather than beside the library's tests, which may read them,
// and one at a time.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

/// Keeps this binary's tests off the environment while another runs.
fn serial() -> MutexGuard<'static, ()> {
    static ENV: Mutex<()> = Mutex::new(());
    ENV.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[test]
fn test_build_runs_a_pass_per_capability_into_the_cache() {
    let _env = serial();
    let dir = std::env::temp_dir().join(format!("teeny-aot-build-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut seen = Vec::new();
    // SAFETY: `serial` keeps this binary's other test off the environment.
    let built = unsafe {
        teeny_runtime::aot::build("cuda", None, Some(&dir), |capability| {
            seen.push((
                capability.map(str::to_string),
                std::env::var_os("TEENYC_CACHE_DIR").map(PathBuf::from),
            ));
            Ok(7)
        })
    }
    .unwrap();
    let dir = std::fs::canonicalize(&dir).unwrap();
    assert_eq!(built.cache_dir, dir, "created, and made absolute");
    assert_eq!(
        seen,
        [(None, Some(dir.clone()))],
        "one pass, for the default"
    );
    assert_eq!(built.passes.len(), 1);
    assert_eq!(built.passes[0].output, 7);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With `plans=`, a group's pass keeps only the binaries a plan places; the first pass, the
/// reference unit's, keeps everything.
#[cfg(feature = "x86")]
#[test]
fn test_build_leaves_out_what_no_plan_places() {
    let _env = serial();
    let root = std::env::temp_dir().join(format!("teeny-aot-plans-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (plans, cache) = (root.join("tuned"), root.join("cache"));
    std::fs::create_dir_all(plans.join("plans")).unwrap();
    std::fs::write(
        plans.join("plans/0123abcd-rows=16.json"),
        r#"{"format":1,"graph":"0123abcd","bucket":"rows=16","units":["v3","v4"],
           "body":{"placed":{"nodes":[{"node":3,"unit":"v4","binary":"x86/x86-64-v4/matmul.so"}],
           "expected_ns":1200}}}"#,
    )
    .unwrap();
    let options = format!(
        "capability=x86-64-v3,units=x86-64-v4,plans={}",
        plans.display()
    );
    // Each pass "compiles" two kernels, a binary and its `.s` each, into its target's folder
    // as the compiler does.
    // SAFETY: `serial` keeps this binary's other test off the environment.
    let built = unsafe {
        teeny_runtime::aot::build("x86", Some(&options), Some(&cache), |capability| {
            let dir = PathBuf::from(std::env::var_os("TEENYC_CACHE_DIR").unwrap());
            let dir = dir.join("x86").join(capability.unwrap());
            std::fs::create_dir_all(&dir).unwrap();
            for kernel in ["matmul", "rms"] {
                for ext in ["so", "s"] {
                    std::fs::write(dir.join(format!("{kernel}.{ext}")), "").unwrap();
                }
            }
            Ok(())
        })
    }
    .unwrap();
    let left_out: Vec<usize> = built.passes.iter().map(|p| p.left_out).collect();
    assert_eq!(left_out, [0, 1], "v3 kept whole; v4's rms placed nowhere");
    let mut files: Vec<String> = ["x86-64-v3", "x86-64-v4"]
        .iter()
        .flat_map(|cpu| {
            std::fs::read_dir(built.cache_dir.join("x86").join(cpu))
                .unwrap()
                .map(move |e| format!("{cpu}/{}", e.unwrap().file_name().to_string_lossy()))
        })
        .collect();
    files.sort();
    assert_eq!(
        files,
        [
            "x86-64-v3/matmul.s",
            "x86-64-v3/matmul.so",
            "x86-64-v3/rms.s",
            "x86-64-v3/rms.so",
            "x86-64-v4/matmul.s",
            "x86-64-v4/matmul.so",
        ]
    );
    std::fs::remove_dir_all(&root).unwrap();
}
