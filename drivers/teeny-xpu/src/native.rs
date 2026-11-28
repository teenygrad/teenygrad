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

//! Hand-written SYCL kernels for the hot ops, in place of their Triton kernels.
//!
//! Each `sycl/<name>.cpp` is a SYCL free-function kernel taking exactly the parameters of
//! the Triton kernel it replaces, so the op's argument packing and grid are unchanged; it
//! is compiled to SPIR-V and launched through Level Zero like a Triton kernel, on the same
//! command list. `sycl/<name>.json` gives its work-group size and parameter types. An op
//! opts in through `RuntimeOp::native_library` with the directory [`kernel`] returns.
//!
//! Compiling needs the intel/llvm SYCL compiler: `TEENY_XPU_SYCL_BIN` (default
//! `~/sycl/nightly-2026-11-19/bin`), with its `clang++` and `llvm-spirv`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use anyhow::{Context as _, Result, bail};

fn sycl_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("sycl")
}

fn bin() -> PathBuf {
    std::env::var("TEENY_XPU_SYCL_BIN").map_or_else(
        |_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("sycl/nightly-2026-11-19/bin"),
        PathBuf::from,
    )
}

/// The program directory (`kernel.spv`, `kernel.json`) for the SYCL kernel `name`,
/// compiling it on first use. Cached under the kernel cache by the source's hash.
pub fn kernel(name: &str) -> Result<PathBuf> {
    static BUILDING: Mutex<()> = Mutex::new(());
    let _one = BUILDING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let src = sycl_dir().join(format!("{name}.cpp"));
    let spec = sycl_dir().join(format!("{name}.json"));
    let source = std::fs::read(&src).with_context(|| format!("reading {src:?}"))?;
    let spec_text = std::fs::read(&spec).with_context(|| format!("reading {spec:?}"))?;
    let hash = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (&source, &spec_text).hash(&mut h);
        h.finish()
    };
    let cache = PathBuf::from(
        std::env::var("TEENYC_CACHE_DIR").unwrap_or_else(|_| std::env::temp_dir().to_string_lossy().into_owned()),
    )
    .join("sycl");
    let out = cache.join(format!("{name}_{hash:016x}"));
    if out.join("kernel.spv").exists() && out.join("kernel.json").exists() {
        return Ok(out);
    }
    std::fs::create_dir_all(&out)?;
    let bc = out.join("kernel.bc");
    let spv = out.join("kernel.spv");
    run(
        Command::new(bin().join("clang++"))
            .args(["-fsycl", "-fsycl-device-only", "-fsycl-targets=spir64", "-O3", "-std=c++17"])
            .arg(&src)
            .arg("-o")
            .arg(&bc),
        "compiling",
        &src,
    )?;
    run(Command::new(bin().join("llvm-spirv")).arg(&bc).arg("-o").arg(&spv), "translating", &src)?;
    let text = Command::new(bin().join("llvm-spirv")).arg("-to-text").arg(&spv).arg("-o").arg("-").output()?;
    let text = String::from_utf8_lossy(&text.stdout);
    let wanted = format!("__sycl_kernel_{name}");
    let entry = text
        .lines()
        .filter(|l| l.contains("EntryPoint"))
        .find_map(|l| l.split('"').nth(1).filter(|n| n.contains(&wanted)).map(str::to_string))
        .with_context(|| format!("{spv:?} has no entry point for {name}"))?;
    let mut meta: serde_json::Value = serde_json::from_slice(&spec_text)?;
    meta["name"] = entry.into();
    meta["scratch"] = false.into();
    meta["shared"] = 0.into();
    std::fs::write(out.join("kernel.json"), serde_json::to_vec_pretty(&meta)?)?;
    Ok(out)
}

fn run(cmd: &mut Command, what: &str, src: &Path) -> Result<()> {
    let output = cmd.output().with_context(|| format!("{what} {src:?} (is TEENY_XPU_SYCL_BIN right?)"))?;
    if !output.status.success() {
        bail!("{what} {src:?} failed:\n{}", String::from_utf8_lossy(&output.stderr));
    }
    Ok(())
}
