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

//! Ahead-of-time builds for any binary that packages a model's kernels: [`build`] compiles
//! them once per capability an `--options` string names, into one cache, and
//! [`capabilities`] says which those are, as the backends' own parsers read the options.
//!
//! cargo-teeny's `package` runs a binary with `--device`, `--options` and `--cache-dir` (and
//! `--force`); a binary that hands those to [`build`] handles them the way every other does
//! (teeny-llm's chat example is one).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow};

/// One capability's pass of [`build`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pass<T> {
    /// The capability compiled for; `None` for the backend's default.
    pub capability: Option<String>,
    /// What the pass's precompile returned.
    pub output: T,
    /// How long the precompile took.
    pub elapsed: Duration,
}

/// What [`build`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Build<T> {
    /// The kernel cache it compiled into.
    pub cache_dir: PathBuf,
    /// One pass per capability, the device's first.
    pub passes: Vec<Pass<T>>,
}

/// Compiles a model's kernels for `device` once per capability `options` names
/// ([`capabilities`]), into `cache_dir` (default: `TEENYC_CACHE_DIR`, else
/// `/tmp/teenyc_cache`). `precompile` compiles them, given the pass's capability; it reads
/// the target and cache from `TEENYC_CAPABILITY` and `TEENYC_CACHE_DIR`, which this sets for
/// each pass, as the runtime's compile does.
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
    let capabilities = capabilities(device, options)?;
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
    for capability in capabilities {
        if let Some(capability) = &capability {
            // SAFETY: as above; each pass's compiles finish before the next sets it.
            unsafe { std::env::set_var("TEENYC_CAPABILITY", capability) };
        }
        let t0 = Instant::now();
        let output = precompile(capability.as_deref()).with_context(|| {
            format!(
                "compiling for {}",
                capability.as_deref().unwrap_or("the default capability")
            )
        })?;
        passes.push(Pass {
            capability,
            output,
            elapsed: t0.elapsed(),
        });
    }
    Ok(Build { cache_dir, passes })
}

/// The capabilities `options` compiles for on `device` (`cuda`, `riscv`, `x86` or `host`),
/// each once: the device's, then each `units=` capability. `options` is parsed by the
/// backend's own parser, as teeny-cli's AOT compile parses it, so the keys and errors are
/// the same. No `options` gives `[None]`, the backend's default, except on `host`, which
/// defaults to `capability=host` ([`host_options`]).
pub fn capabilities(device: &str, options: Option<&str>) -> Result<Vec<Option<String>>> {
    let options = options.map(str::trim).filter(|o| !o.is_empty());
    let options = match (device, options) {
        ("host", options) => host_options(options.unwrap_or_default()),
        (_, None) => return Ok(vec![None]),
        (_, Some(options)) => options.to_string(),
    };
    let options = options.as_str();
    let named: Vec<String> = match device {
        #[cfg(feature = "cuda")]
        "cuda" => vec![
            teeny_cuda::compiler::options::Options::parse(options)?
                .gpu_name
                .to_string(),
        ],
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
    Ok(named.into_iter().map(Some).collect())
}

/// The devices this build can compile for, as [`capabilities`] names them.
pub fn devices() -> Vec<&'static str> {
    [
        #[cfg(feature = "cuda")]
        "cuda",
        #[cfg(feature = "riscv")]
        "riscv",
        #[cfg(feature = "x86")]
        "x86",
        #[cfg(feature = "host")]
        "host",
    ]
    .to_vec()
}

#[cfg(any(feature = "riscv", feature = "host"))]
fn riscv_capabilities(options: &str) -> Result<Vec<String>> {
    let options = teeny_riscv::compiler::options::Options::parse(options)?;
    Ok(options
        .capabilities()
        .iter()
        .map(ToString::to_string)
        .collect())
}

#[cfg(any(feature = "x86", feature = "host"))]
fn x86_capabilities(options: &str) -> Result<Vec<String>> {
    let options = teeny_x86::compiler::options::Options::parse(options)?;
    Ok(options
        .capabilities()
        .iter()
        .map(ToString::to_string)
        .collect())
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
    fn test_x86_units_add_a_capability() {
        assert_eq!(
            capabilities("x86", Some("capability=x86-64-v3,units=x86-64-v4")).unwrap(),
            [Some("x86-64-v3".to_string()), Some("x86-64-v4".to_string())]
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_cuda_capability_is_the_gpu_name() {
        assert_eq!(
            capabilities("cuda", Some("capability=sm_90,maxnreg=16")).unwrap(),
            [Some("sm_90".to_string())]
        );
    }
}
