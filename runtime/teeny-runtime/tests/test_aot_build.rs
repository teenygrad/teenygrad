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

// `teeny_runtime::aot::build` sets `TEENYC_CACHE_DIR`, so its test runs in a binary of its
// own rather than beside the library's tests, which may read it.

use std::path::PathBuf;

#[test]
fn test_build_runs_a_pass_per_capability_into_the_cache() {
    let dir = std::env::temp_dir().join(format!("teeny-aot-build-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut seen = Vec::new();
    // SAFETY: this binary's only test; nothing else touches the environment.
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
