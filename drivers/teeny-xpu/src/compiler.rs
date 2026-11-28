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

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context as _, Result, bail};
use teeny_core::device::program::Kernel;

/// The compile target. Kernels reach TTIR through teenyc's x86 path (TTIR does not depend
/// on the target), so this is the x86 target, pinned to `x86-64-v3` so the TTIR never
/// depends on the build machine.
pub type Target = teeny_x86::compiler::target::Target;

/// The target kernels are compiled with.
pub fn target() -> Target {
    Target::new(teeny_x86::compiler::target::Capability::X86_64V3)
}

/// Compiles `kernel` for the GPU and returns the directory holding `kernel.spv` and
/// `kernel.json` (see [`crate::device::program::XpuProgram`]).
///
/// teenyc compiles the kernel along its x86 path, which leaves the TTIR beside the x86
/// library (`<lib>.so.tmp.ttir`); Intel's Triton then compiles that TTIR to SPIR-V, into
/// `<lib>.xpu/`. Both steps are cached.
pub fn compile_kernel(kernel: &impl Kernel, _target: &Target, force: bool, debug: bool) -> Result<String> {
    let so = teeny_x86::compiler::compile_kernel(kernel, &target(), force, debug)?;
    let ttir = PathBuf::from(format!("{so}.tmp.ttir"));
    if !ttir.exists() {
        bail!("teenyc left no TTIR at {ttir:?}");
    }
    let out = PathBuf::from(format!("{}.xpu", so.trim_end_matches(".so")));
    if force || !out.join("kernel.spv").exists() || !out.join("kernel.json").exists() {
        intel_triton(&ttir, &out)?;
    }
    Ok(out.to_string_lossy().into_owned())
}

fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_default())
}

/// Runs Intel's Triton on `ttir`, writing the SPIR-V and launch metadata into `out`.
fn intel_triton(ttir: &Path, out: &Path) -> Result<()> {
    let python = std::env::var("TEENY_XPU_TRITON").map_or_else(|_| home().join("xpu/.venv/bin/python"), PathBuf::from);
    let tools = Path::new(env!("CARGO_MANIFEST_DIR")).join("tools");
    let script = std::env::var("TEENY_XPU_COMPILE").map_or_else(|_| tools.join("ttir_compile.py"), PathBuf::from);
    let stub = script.parent().map(|d| d.join("stub")).unwrap_or_default();
    let tmp = out.with_extension("xpu.tmp");
    let output = Command::new(&python)
        .arg(&script)
        .arg(ttir)
        .arg(&tmp)
        // Intel's Triton imports torch only to ask whether a GPU is present; the stub
        // says no, which is all compiling needs.
        .env("PYTHONPATH", &stub)
        .output()
        .with_context(|| format!("running Intel's Triton ({python:?} {script:?})"))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        let tail: Vec<&str> = err.lines().rev().take(12).collect();
        bail!(
            "Intel's Triton could not compile {ttir:?}:\n{}",
            tail.into_iter().rev().collect::<Vec<_>>().join("\n")
        );
    }
    let _ = std::fs::remove_dir_all(out);
    std::fs::rename(&tmp, out).with_context(|| format!("moving {tmp:?} to {out:?}"))?;
    Ok(())
}
