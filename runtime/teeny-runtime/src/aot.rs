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

//! Ahead-of-time compiling for a device named at run time (`cuda`, `riscv`, `x86` or `host`),
//! among the backends this build enables, so only this crate names the backends and their
//! option parsers:
//!
//! - [`compile_graph`] compiles a graph's kernels (teeny-cli's `--device`).
//! - [`build`] compiles a model's kernels once per capability an `--options` string names,
//!   into one cache, for any binary that packages them; [`parse`] says what the options ask
//!   for, as the backends' own parsers read them.
//!
//! cargo-teeny's `package` runs a binary with `--device`, `--options` and `--cache-dir` (and
//! `--force`); a binary that hands those to [`build`] handles them the way every other does
//! (teeny-llm's chat example is one).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow};
use teeny_core::graph::Graph;
use teeny_core::model::{Lowering, LoweringMode};

use crate::memory::MemoryLimits;

/// One capability's pass of [`build`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pass<T> {
    /// The capability compiled for; `None` for the backend's default.
    pub capability: Option<String>,
    /// What the pass's precompile returned.
    pub output: T,
    /// How long the precompile took.
    pub elapsed: Duration,
    /// With `plans=`, the kernels this pass compiled that no plan places, left out of the
    /// cache. Always 0 for the first pass, the reference unit's, which is kept whole.
    pub left_out: usize,
}

/// What [`build`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Build<T> {
    /// The kernel cache it compiled into.
    pub cache_dir: PathBuf,
    /// One pass per capability, the device's first.
    pub passes: Vec<Pass<T>>,
}

/// What an `--options` string asks an ahead-of-time build for, by [`parse`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AotOptions {
    /// The capabilities to compile for, each once: see [`capabilities`].
    pub capabilities: Vec<Option<String>>,
    /// `plans=<dir>`: a kernel cache (or its `plans/`) holding a board's plans, which limit
    /// the groups' kernels to those they place. CPU backends only.
    pub plans: Option<PathBuf>,
    /// `memory=<domain>:<size>`, once per domain (`memory=host:12GiB,memory=cuda:0:8GiB`):
    /// the target's memory limits ([`crate::memory`]), which the build's models are
    /// compiled and placed under, as `TEENY_MEMORY` sets them at run time. None: unlimited.
    pub memory: MemoryLimits,
}

/// Compiles a model's kernels for `device` once per capability `options` names
/// ([`capabilities`]), into `cache_dir` (default: `TEENYC_CACHE_DIR`, else
/// `/tmp/teenyc_cache`). `precompile` compiles them, given the pass's capability; it reads
/// the target and cache from `TEENYC_CAPABILITY` and `TEENYC_CACHE_DIR`, which this sets for
/// each pass, as the runtime's compile does.
///
/// With `plans=<dir>` in `options`, a board's plans ([`crate::place::placed_binaries`]): after
/// each pass but the first (the reference unit's, kept whole), the kernel binaries it added
/// to the cache that no plan places are deleted, with their `.s`. A pass's kernels are told
/// by the files it adds, so the cache should start empty.
///
/// # Safety
/// It sets environment variables: no other thread may read or write the environment while
/// it runs (call it before starting any), and threads `precompile` starts mustn't either.
pub unsafe fn build<T>(
    device: &str,
    options: Option<&str>,
    cache_dir: Option<&Path>,
    mut precompile: impl FnMut(Option<&str>) -> Result<T>,
) -> Result<Build<T>> {
    let AotOptions {
        capabilities,
        plans,
        memory,
    } = parse(device, options)?;
    if !memory.is_empty() {
        // SAFETY: the caller keeps every other thread off the environment.
        unsafe { std::env::set_var("TEENY_MEMORY", memory.to_string()) };
    }
    let placed = plans
        .as_deref()
        .map(crate::place::placed_binaries)
        .transpose()?;
    let cache_dir = match cache_dir {
        Some(dir) => {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("creating the kernel cache {}", dir.display()))?;
            let dir = std::fs::canonicalize(dir)?;
            // SAFETY: the caller keeps every other thread off the environment.
            unsafe { std::env::set_var("TEENYC_CACHE_DIR", &dir) };
            dir
        }
        None => std::env::var_os("TEENYC_CACHE_DIR")
            .map_or_else(|| PathBuf::from("/tmp/teenyc_cache"), PathBuf::from),
    };
    let mut passes = Vec::with_capacity(capabilities.len());
    for (i, capability) in capabilities.into_iter().enumerate() {
        if let Some(capability) = &capability {
            // SAFETY: as above; each pass's compiles finish before the next sets it.
            unsafe { std::env::set_var("TEENYC_CAPABILITY", capability) };
        }
        let before = cache_files(&cache_dir);
        let t0 = Instant::now();
        let output = precompile(capability.as_deref()).with_context(|| {
            format!(
                "compiling for {}",
                capability.as_deref().unwrap_or("the default capability")
            )
        })?;
        let elapsed = t0.elapsed();
        let mut left_out = 0;
        if let Some(placed) = placed.as_ref().filter(|_| i > 0) {
            for name in cache_files(&cache_dir).difference(&before) {
                let path = cache_dir.join(name);
                // A kernel binary: the file teeny-runtime loads, and a plan names; its `.s`
                // sits next to it.
                let binary = matches!(path.extension().and_then(|e| e.to_str()), Some("so" | "o"));
                if binary && !placed.contains(name) {
                    std::fs::remove_file(&path)
                        .with_context(|| format!("leaving out {}", path.display()))?;
                    let _ = std::fs::remove_file(path.with_extension("s"));
                    left_out += 1;
                }
            }
        }
        passes.push(Pass {
            capability,
            output,
            elapsed,
            left_out,
        });
    }
    Ok(Build { cache_dir, passes })
}

/// The files under `dir`, each kernel's target folder included, by their path under
/// `dir` with `/` separators: the names plans give binaries. The tune DB and plans are
/// left out.
fn cache_files(dir: &Path) -> std::collections::BTreeSet<String> {
    fn walk(dir: &Path, prefix: &str, out: &mut std::collections::BTreeSet<String>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let rel = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}/{name}")
            };
            match entry.file_type() {
                Ok(t) if t.is_dir() => {
                    if !(prefix.is_empty() && matches!(name.as_str(), "tune" | "plans")) {
                        walk(&entry.path(), &rel, out);
                    }
                }
                Ok(_) => {
                    out.insert(rel);
                }
                Err(_) => {}
            }
        }
    }
    let mut out = std::collections::BTreeSet::new();
    walk(dir, "", &mut out);
    out
}

/// The capabilities `options` compiles for on `device` (`cuda`, `riscv`, `x86` or `host`),
/// each once: the device's, then each `units=` capability. `options` is parsed by the
/// backend's own parser, as teeny-cli's AOT compile parses it, so the keys and errors are
/// the same. No `options` gives `[None]`, the backend's default, except on `host`, which
/// defaults to `capability=host` ([`host_options`]).
pub fn capabilities(device: &str, options: Option<&str>) -> Result<Vec<Option<String>>> {
    Ok(parse(device, options)?.capabilities)
}

/// `options` for an ahead-of-time build on `device`, parsed by the backend's own parser:
/// the capabilities, as [`capabilities`] gives them, `plans=`, and `memory=`, which is the
/// runtime's own and taken out before the backend parses the rest.
pub fn parse(device: &str, options: Option<&str>) -> Result<AotOptions> {
    // `memory=` is the runtime's, not a backend's: take it out before the backend parses
    // the rest.
    let mut memory = Vec::new();
    let rest: Option<String> = options.map(|options| {
        options
            .split(',')
            .filter(|item| match item.trim().strip_prefix("memory=") {
                Some(limit) => {
                    memory.push(limit.trim().to_string());
                    false
                }
                None => true,
            })
            .collect::<Vec<_>>()
            .join(",")
    });
    let memory = MemoryLimits::parse(&memory.join(","))
        .context("the `memory=` option, as `memory=host:12GiB`")?;
    let options = rest.as_deref().map(str::trim).filter(|o| !o.is_empty());
    let options = match (device, options) {
        ("host", options) => host_options(options.unwrap_or_default()),
        (_, None) => {
            return Ok(AotOptions {
                capabilities: vec![None],
                plans: None,
                memory,
            });
        }
        (_, Some(options)) => options.to_string(),
    };
    let options = options.as_str();
    let (named, plans): (Vec<String>, Option<PathBuf>) = match device {
        #[cfg(feature = "cuda")]
        "cuda" => (
            vec![
                teeny_cuda::compiler::options::Options::parse(options)?
                    .gpu_name
                    .to_string(),
            ],
            None,
        ),
        #[cfg(feature = "riscv")]
        "riscv" => riscv_capabilities(options)?,
        #[cfg(feature = "x86")]
        "x86" => x86_capabilities(options)?,
        #[cfg(feature = "host")]
        "host" => match std::env::consts::ARCH {
            "x86_64" => x86_capabilities(options)?,
            "riscv64" => riscv_capabilities(options)?,
            other => {
                return Err(anyhow!(
                    "--device host compiles for this machine's CPU, which must be x86_64 or \
                     riscv64; this one is {other}"
                ));
            }
        },
        other => {
            return Err(anyhow!(
                "--options for --device {other}: this build compiles for {}",
                devices().join(", ")
            ));
        }
    };
    Ok(AotOptions {
        capabilities: named.into_iter().map(Some).collect(),
        plans,
        memory,
    })
}

/// The devices [`compile_graph`] and [`parse`] take in this build.
pub fn devices() -> &'static [&'static str] {
    &[
        #[cfg(feature = "cuda")]
        "cuda",
        #[cfg(feature = "riscv")]
        "riscv",
        #[cfg(feature = "x86")]
        "x86",
        #[cfg(feature = "host")]
        "host",
    ]
}

#[cfg(any(feature = "riscv", feature = "host"))]
fn riscv_capabilities(options: &str) -> Result<(Vec<String>, Option<PathBuf>)> {
    let options = teeny_riscv::compiler::options::Options::parse(options)?;
    let capabilities = options
        .capabilities()
        .iter()
        .map(ToString::to_string)
        .collect();
    Ok((capabilities, options.plans))
}

#[cfg(any(feature = "x86", feature = "host"))]
fn x86_capabilities(options: &str) -> Result<(Vec<String>, Option<PathBuf>)> {
    let options = teeny_x86::compiler::options::Options::parse(options)?;
    let capabilities = options
        .capabilities()
        .iter()
        .map(ToString::to_string)
        .collect();
    Ok((capabilities, options.plans))
}

/// Compiles every kernel `graph` lowers to with `lowering` for `device` into `cache_dir`,
/// with `options` in that backend's `key=value,...` form. `force` recompiles what the cache
/// already holds. `host` means this machine's CPU, x86_64 or riscv64, with
/// `capability=host` unless `options` name a capability.
#[cfg_attr(
    not(any(feature = "cuda", feature = "riscv", feature = "x86", feature = "host")),
    allow(unused_variables)
)]
pub fn compile_graph<'a, L: Lowering<'a>>(
    device: &str,
    graph: &Graph,
    lowering: &L,
    mode: LoweringMode,
    options: &str,
    cache_dir: &str,
    force: bool,
) -> Result<()> {
    match device {
        #[cfg(feature = "cuda")]
        "cuda" => {
            let options = teeny_cuda::compiler::options::Options::parse(options)?;
            teeny_cuda::compiler::aot::compile_graph(
                graph, lowering, mode, &options, cache_dir, force,
            )?;
            Ok(())
        }
        #[cfg(feature = "riscv")]
        "riscv" => riscv(graph, lowering, mode, options, cache_dir, force),
        #[cfg(feature = "x86")]
        "x86" => x86(graph, lowering, mode, options, cache_dir, force),
        #[cfg(feature = "host")]
        "host" => {
            let options = host_options(options);
            match std::env::consts::ARCH {
                "x86_64" => x86(graph, lowering, mode, &options, cache_dir, force),
                "riscv64" => riscv(graph, lowering, mode, &options, cache_dir, force),
                other => Err(anyhow!(
                    "--device host compiles for this machine's CPU, which must be x86_64 or \
                     riscv64; this one is {other} (pick --device cuda, riscv or x86 instead)"
                )),
            }
        }
        other => Err(anyhow!(
            "unsupported --device '{other}'; supported backends: {}",
            devices().join(", ")
        )),
    }
}

/// [`compile_graph`] for the RISC-V backend.
#[cfg(any(feature = "riscv", feature = "host"))]
fn riscv<'a, L: Lowering<'a>>(
    graph: &Graph,
    lowering: &L,
    mode: LoweringMode,
    options: &str,
    cache_dir: &str,
    force: bool,
) -> Result<()> {
    let options = teeny_riscv::compiler::options::Options::parse(options)?;
    teeny_riscv::compiler::aot::compile_graph(graph, lowering, mode, &options, cache_dir, force)?;
    Ok(())
}

/// [`compile_graph`] for the x86_64 backend.
#[cfg(any(feature = "x86", feature = "host"))]
fn x86<'a, L: Lowering<'a>>(
    graph: &Graph,
    lowering: &L,
    mode: LoweringMode,
    options: &str,
    cache_dir: &str,
    force: bool,
) -> Result<()> {
    let options = teeny_x86::compiler::options::Options::parse(options)?;
    teeny_x86::compiler::aot::compile_graph(graph, lowering, mode, &options, cache_dir, force)?;
    Ok(())
}

/// `options` for `--device host`: `capability=host` unless they name a capability already.
pub fn host_options(options: &str) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn test_no_options_is_the_default_capability() {
        assert_eq!(capabilities("cuda", None).unwrap(), [None]);
        assert_eq!(capabilities("riscv", Some(" ")).unwrap(), [None]);
    }

    #[test]
    fn test_build_stops_at_a_failed_pass() {
        // SAFETY: as above.
        let err =
            unsafe { build::<()>("cuda", None, None, |_| Err(anyhow!("no teenyc"))) }.unwrap_err();
        assert!(format!("{err:#}").contains("no teenyc"), "{err:#}");
    }

    #[test]
    fn test_unknown_device_lists_the_enabled_ones() {
        let err = capabilities("tpu", Some("capability=x"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("this build compiles for"), "{err}");
    }

    #[cfg(feature = "riscv")]
    #[test]
    fn test_riscv_units_add_each_group_capability_once() {
        let caps = capabilities(
            "riscv",
            Some("capability=spacemit-k3,units=spacemit-k3-x100,spacemit-k3-a100,spacemit-k3-x100"),
        )
        .unwrap();
        assert_eq!(
            caps,
            [
                Some("spacemit-k3".to_string()),
                Some("spacemit-k3-x100".to_string()),
                Some("spacemit-k3-a100".to_string()),
            ]
        );
        // The backend's own errors: the old group-name form, and an unknown key.
        assert!(
            capabilities(
                "riscv",
                Some("capability=spacemit-k3,units=x100:spacemit-k3-x100")
            )
            .is_err()
        );
        assert!(capabilities("riscv", Some("capability=spacemit-k3,maxnreg=16")).is_err());
    }

    #[cfg(feature = "x86")]
    #[test]
    fn test_plans_comes_from_the_backend_options() {
        let parsed = parse(
            "x86",
            Some("capability=x86-64-v3,units=x86-64-v4,plans=/tmp/k"),
        )
        .unwrap();
        assert_eq!(parsed.plans, Some(PathBuf::from("/tmp/k")));
        assert_eq!(parsed.capabilities.len(), 2);
        assert_eq!(
            parse("x86", Some("capability=x86-64-v3")).unwrap().plans,
            None
        );
    }

    #[cfg(feature = "x86")]
    #[test]
    fn test_x86_units_add_a_capability() {
        assert_eq!(
            capabilities("x86", Some("capability=x86-64-v3,units=x86-64-v4")).unwrap(),
            [Some("x86-64-v3".to_string()), Some("x86-64-v4".to_string())]
        );
    }

    #[test]
    fn test_memory_limits_are_taken_out_before_the_backend_parses() {
        let parsed = parse("riscv", Some("memory=host:12GiB")).unwrap();
        assert_eq!(parsed.capabilities, [None]);
        assert_eq!(parsed.memory.limit("host"), Some(12 << 30));
        assert!(parse("riscv", None).unwrap().memory.is_empty());
        let err = parse("riscv", Some("memory=host")).unwrap_err();
        assert!(format!("{err:#}").contains("memory="), "{err:#}");
        // What a build sets `TEENY_MEMORY` to parses back to the same limits.
        let again = MemoryLimits::parse(&parsed.memory.to_string()).unwrap();
        assert_eq!(again, parsed.memory);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_cuda_memory_limits_sit_beside_the_capability() {
        let parsed = parse(
            "cuda",
            Some("capability=sm_90,memory=cuda:0:8GiB,memory=host:12GiB"),
        )
        .unwrap();
        assert_eq!(parsed.capabilities, [Some("sm_90".to_string())]);
        assert_eq!(parsed.memory.limit("cuda:0"), Some(8 << 30));
        assert_eq!(parsed.memory.limit("host"), Some(12 << 30));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_cuda_capability_is_the_gpu_name() {
        assert_eq!(
            capabilities("cuda", Some("capability=sm_90,maxnreg=16")).unwrap(),
            [Some("sm_90".to_string())]
        );
    }

    #[test]
    fn test_compile_graph_refuses_an_unknown_device() {
        let err = super::compile_graph(
            "tpu",
            &teeny_core::graph::Graph::new(),
            &NoLowering,
            teeny_core::model::LoweringMode::Inference,
            "",
            "/nonexistent",
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unsupported --device 'tpu'"), "{err}");
        for device in super::devices() {
            assert!(err.contains(device), "{err}");
        }
    }

    /// A lowering the unknown-device test never reaches.
    struct NoLowering;

    impl<'a> teeny_core::model::Lowering<'a> for NoLowering {
        fn lower(
            &self,
            _graph: &teeny_core::graph::Graph,
            _mode: teeny_core::model::LoweringMode,
        ) -> anyhow::Result<teeny_core::utils::dag::Dag<Box<dyn teeny_core::model::ExecutableOp>>>
        {
            unreachable!("an unknown device fails before lowering")
        }
    }
}
