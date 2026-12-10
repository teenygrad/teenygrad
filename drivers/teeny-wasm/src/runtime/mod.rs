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

//! Launching compiled kernels. Kernels run inside a JavaScript engine; for now that is Node,
//! driven through `js/run-node.mjs` one launch at a time (inputs and outputs passed as files).
//! Browsers load the same modules with `js/teeny-wasm.mjs`.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::errors::{Error, Result};

/// Directory holding the JavaScript runtime (`teeny-wasm.mjs`) and the Node runner.
pub const JS_RUNTIME_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/js");

/// One kernel argument, in signature order.
#[derive(Debug, Clone)]
pub enum Arg {
    /// A buffer the kernel reads (and may write); passed as an offset into wasm memory.
    Input(Vec<u8>),
    /// A buffer of `n` zeroed bytes whose final contents [`launch`] returns.
    Output(usize),
    /// An `i32` scalar.
    I32(i32),
    /// An `f32` scalar.
    F32(f32),
}

impl Arg {
    /// An input buffer holding `data`'s `f32`s.
    pub fn f32s(data: &[f32]) -> Self {
        Self::Input(data.iter().flat_map(|v| v.to_le_bytes()).collect())
    }

    /// An output buffer for `n` `f32`s.
    pub fn f32_out(n: usize) -> Self {
        Self::Output(n * 4)
    }
}

/// Decodes little-endian `f32`s from a buffer [`launch`] returned.
pub fn to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// The result of a [`launch`].
#[derive(Debug, Clone)]
pub struct Launch {
    /// The contents of each [`Arg::Output`] after the launch, in argument order.
    pub outputs: Vec<Vec<u8>>,
    /// Mean wall time of one launch over all program ids, in milliseconds.
    pub millis: f64,
}

/// `$TEENY_NODE`, else `node` on PATH.
pub(crate) fn node() -> PathBuf {
    std::env::var_os("TEENY_NODE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("node"))
}

/// Runs `entry` of the kernel module at `module` once per program id in `grid` under Node, with
/// `args` (the kernel's own arguments; the runtime appends program ids and grid sizes), `repeat`
/// times, on the calling thread. Returns the output buffers and the mean launch time.
pub fn launch(
    module: &Path,
    entry: &str,
    grid: [u32; 3],
    args: &[Arg],
    repeat: u32,
) -> Result<Launch> {
    launch_on(module, entry, grid, args, repeat, None)
}

/// [`launch`] on a `TeenyWasmPool` of `workers` Node worker threads sharing the memory. The
/// kernel must be compiled with [`crate::compiler::target::Capability::Threads`].
pub fn launch_threaded(
    module: &Path,
    entry: &str,
    grid: [u32; 3],
    args: &[Arg],
    repeat: u32,
    workers: usize,
) -> Result<Launch> {
    launch_on(module, entry, grid, args, repeat, Some(workers))
}

fn launch_on(
    module: &Path,
    entry: &str,
    grid: [u32; 3],
    args: &[Arg],
    repeat: u32,
    workers: Option<usize>,
) -> Result<Launch> {
    let dir = scratch_dir()?;
    let mut json_args = Vec::new();
    let mut outputs = Vec::new();
    for (i, arg) in args.iter().enumerate() {
        json_args.push(match arg {
            Arg::Input(_) | Arg::Output(_) => {
                let path = dir.join(format!("arg{i}.bin"));
                let output = match arg {
                    Arg::Input(bytes) => {
                        std::fs::write(&path, bytes)?;
                        false
                    }
                    Arg::Output(n) => {
                        std::fs::write(&path, vec![0u8; *n])?;
                        outputs.push(path.clone());
                        true
                    }
                    _ => unreachable!(),
                };
                serde_json::json!({ "buffer": path, "output": output })
            }
            Arg::I32(v) => serde_json::json!({ "i32": v }),
            Arg::F32(v) => serde_json::json!({ "f32": v }),
        });
    }
    let spec = serde_json::json!({
        "module": module,
        "entry": entry,
        "grid": grid,
        "args": json_args,
        "repeat": repeat.max(1),
        "workers": workers,
    });
    let spec_path = dir.join("spec.json");
    std::fs::write(&spec_path, serde_json::to_vec(&spec)?)?;

    let out = Command::new(node())
        .arg(Path::new(JS_RUNTIME_DIR).join("run-node.mjs"))
        .arg(&spec_path)
        .output()?;
    if !out.status.success() {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(Error::NodeFailed {
            status: out.status.to_string(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
        .into());
    }
    let report: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let outputs = outputs
        .iter()
        .map(std::fs::read)
        .collect::<std::io::Result<Vec<_>>>()?;
    let _ = std::fs::remove_dir_all(&dir);
    Ok(Launch {
        outputs,
        millis: report["ms"].as_f64().unwrap_or(f64::NAN),
    })
}

/// A fresh per-launch directory under the system temp dir.
fn scratch_dir() -> Result<PathBuf> {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!(
        "teeny-wasm-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}
