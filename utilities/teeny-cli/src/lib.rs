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

//! Shared `--device`/`--options` CLI configuration for ahead-of-time kernel
//! compilation, meant to be `#[command(flatten)]`-ed into a downstream
//! project's own binary (e.g. a `vision-rs` demo) and driven end-to-end by
//! `cargo teeny aot` in `cargo-teeny`.
//!
//! `--device` selects a backend; everything after that (including
//! `--options`) is opaque here and handed to that backend's own parser —
//! `teeny_cuda::compiler::options::Options::parse` for `--device cuda` and
//! `teeny_riscv::compiler::options::Options::parse` for `--device riscv`. Adding a new backend means adding a match arm in
//! [`aot_compile`], not touching [`AotArgs`].

#![warn(missing_docs)]

use std::path::PathBuf;

use anyhow::{Result, anyhow};
use teeny_core::graph::{DtypeRepr, Shape, SymTensor};
use teeny_core::model::{Lowering, LoweringMode};
use teeny_core::nn::Layer;

/// Default fallback cache directory when neither `--cache-dir` nor
/// `$TEENYC_CACHE_DIR` is set. Matches the default used by the runtime JIT
/// compile path (`teeny_cuda::compiler::compile_kernel`).
const DEFAULT_CACHE_DIR: &str = "/tmp/teenyc_cache";

/// Shared AOT-compile CLI arguments. Flatten this into your own `clap`
/// struct: `#[command(flatten)] aot: teeny_cli::AotArgs`.
#[derive(clap::Args, Clone, Debug)]
pub struct AotArgs {
    /// Target backend to compile for (e.g. `cuda`, `riscv`).
    #[arg(long)]
    pub device: String,

    /// Backend-specific compiler options as comma-separated `key=value`
    /// pairs (e.g. `"capability=sm_90,maxnreg=16"`). Parsed by whichever
    /// backend `--device` selects.
    #[arg(long)]
    pub options: Option<String>,

    /// Directory to write/read compiled kernels. Falls back to
    /// `$TEENYC_CACHE_DIR`, then `/tmp/teenyc_cache` if neither is set.
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,

    /// Recompile even if a cached artifact already exists.
    #[arg(long)]
    pub force: bool,
}

impl AotArgs {
    /// Resolve the effective cache directory: `--cache-dir` > `$TEENYC_CACHE_DIR` > default.
    pub fn resolve_cache_dir(&self) -> PathBuf {
        self.cache_dir
            .clone()
            .or_else(|| std::env::var_os("TEENYC_CACHE_DIR").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from(DEFAULT_CACHE_DIR))
    }
}

/// Trace `model` with a symbolic sample input of `input_dtype`/`input_shape`,
/// then ahead-of-time compile every kernel the traced graph references for
/// the backend/config selected by `args`.
///
/// The compiled artifacts are written to `args.resolve_cache_dir()` as a
/// side effect; this returns `()` rather than a backend-specific model type
/// so that callers (and `--device` dispatch here) don't need to unify return
/// types across backends. Callers that need the compiled model in-process
/// (e.g. to immediately `.load()` it onto a live device) should call the
/// backend's own compile entry point directly instead.
#[cfg_attr(
    not(any(feature = "cuda", feature = "riscv", feature = "x86", feature = "host")),
    allow(unused_variables)
)]
pub fn aot_compile<'a, M, L>(
    model: &M,
    input_dtype: DtypeRepr,
    input_shape: Shape,
    lowering: &L,
    mode: LoweringMode,
    args: &AotArgs,
) -> Result<()>
where
    M: Layer<SymTensor>,
    L: Lowering<'a>,
{
    let options = args.options.as_deref().unwrap_or("");
    match args.device.as_str() {
        #[cfg(feature = "cuda")]
        "cuda" => {
            let (input, graph) = SymTensor::input(input_dtype, input_shape);
            let _ = model.call(input);
            // Match the runtime inference path (e.g. `build_infer_fn` in vision-rs's
            // parking-garage demo, and examples/yolo26.rs). Anduin is the Triton graph
            // optimizer hook (currently identity until native fusion lands).
            use teeny_kernels::graph::{Anduin, GraphOptimizer};
            let graph = Anduin.optimize(&graph.borrow())?;

            let options = teeny_cuda::compiler::options::Options::parse(options)?;

            let cache_dir = args.resolve_cache_dir();
            std::fs::create_dir_all(&cache_dir)?;

            teeny_cuda::compiler::aot::compile_graph(
                &graph,
                lowering,
                mode,
                &options,
                cache_dir.to_string_lossy().as_ref(),
                args.force,
            )?;

            Ok(())
        }
        #[cfg(feature = "riscv")]
        "riscv" => aot_riscv(
            model,
            input_dtype,
            input_shape,
            lowering,
            mode,
            args,
            options,
        ),
        #[cfg(feature = "x86")]
        "x86" => aot_x86(
            model,
            input_dtype,
            input_shape,
            lowering,
            mode,
            args,
            options,
        ),
        // This machine's CPU, as the `host` capability detects it -- unless the options name
        // a capability themselves.
        #[cfg(feature = "host")]
        "host" => {
            let options = host_options(options);
            match std::env::consts::ARCH {
                "x86_64" => aot_x86(
                    model,
                    input_dtype,
                    input_shape,
                    lowering,
                    mode,
                    args,
                    &options,
                ),
                "riscv64" => aot_riscv(
                    model,
                    input_dtype,
                    input_shape,
                    lowering,
                    mode,
                    args,
                    &options,
                ),
                other => Err(anyhow!(
                    "--device host compiles for this machine's CPU, which must be x86_64 or \
                     riscv64; this one is {other} (pick --device cuda, riscv or x86 instead)"
                )),
            }
        }
        other => Err(anyhow!(
            "unsupported --device '{other}'; supported backends: {}",
            supported_backends()
        )),
    }
}

/// [`aot_compile`] for the RISC-V backend, with `options` in place of `args.options`.
#[cfg(any(feature = "riscv", feature = "host"))]
fn aot_riscv<'a, M, L>(
    model: &M,
    input_dtype: DtypeRepr,
    input_shape: Shape,
    lowering: &L,
    mode: LoweringMode,
    args: &AotArgs,
    options: &str,
) -> Result<()>
where
    M: Layer<SymTensor>,
    L: Lowering<'a>,
{
    let (input, graph) = SymTensor::input(input_dtype, input_shape);
    let _ = model.call(input);
    // Same graph optimization as the cuda arm, so both backends compile the same kernels.
    use teeny_kernels::graph::{Anduin, GraphOptimizer};
    let graph = Anduin.optimize(&graph.borrow())?;

    let options = teeny_riscv::compiler::options::Options::parse(options)?;

    let cache_dir = args.resolve_cache_dir();
    std::fs::create_dir_all(&cache_dir)?;

    teeny_riscv::compiler::aot::compile_graph(
        &graph,
        lowering,
        mode,
        &options,
        cache_dir.to_string_lossy().as_ref(),
        args.force,
    )?;

    Ok(())
}

/// [`aot_compile`] for the x86_64 backend, with `options` in place of `args.options`.
#[cfg(any(feature = "x86", feature = "host"))]
fn aot_x86<'a, M, L>(
    model: &M,
    input_dtype: DtypeRepr,
    input_shape: Shape,
    lowering: &L,
    mode: LoweringMode,
    args: &AotArgs,
    options: &str,
) -> Result<()>
where
    M: Layer<SymTensor>,
    L: Lowering<'a>,
{
    let (input, graph) = SymTensor::input(input_dtype, input_shape);
    let _ = model.call(input);
    // Same graph optimization as the cuda arm, so every backend compiles the same kernels.
    use teeny_kernels::graph::{Anduin, GraphOptimizer};
    let graph = Anduin.optimize(&graph.borrow())?;

    let options = teeny_x86::compiler::options::Options::parse(options)?;

    let cache_dir = args.resolve_cache_dir();
    std::fs::create_dir_all(&cache_dir)?;

    teeny_x86::compiler::aot::compile_graph(
        &graph,
        lowering,
        mode,
        &options,
        cache_dir.to_string_lossy().as_ref(),
        args.force,
    )?;

    Ok(())
}

/// `options` for `--device host`: `capability=host` unless they name a capability already.
#[cfg(any(feature = "host", test))]
fn host_options(options: &str) -> String {
    let named = options
        .split(',')
        .any(|kv| kv.trim().starts_with("capability="));
    if named {
        options.to_string()
    } else if options.trim().is_empty() {
        "capability=host".to_string()
    } else {
        format!("capability=host,{options}")
    }
}

fn supported_backends() -> String {
    let backends: &[&str] = &[
        #[cfg(feature = "cuda")]
        "cuda",
        #[cfg(feature = "riscv")]
        "riscv",
        #[cfg(feature = "x86")]
        "x86",
        #[cfg(feature = "host")]
        "host",
    ];
    if backends.is_empty() {
        "(none enabled; rebuild teeny-cli with --features cuda, riscv, x86 or host)".to_string()
    } else {
        backends.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::host_options;

    #[test]
    fn test_host_device_asks_for_the_host_capability_unless_one_is_named() {
        assert_eq!(host_options(""), "capability=host");
        assert_eq!(
            host_options("log-level=debug"),
            "capability=host,log-level=debug"
        );
        assert_eq!(host_options("capability=x86-64-v3"), "capability=x86-64-v3");
        assert_eq!(
            host_options("log-level=debug, capability=znver4"),
            "log-level=debug, capability=znver4"
        );
    }
}
