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

//! A converted Piper voice on disk: `<voice>.safetensors` (float32, PyTorch module names)
//! and `<voice>.json` (Piper's config).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

/// How a checkpoint tensor is laid out, and how the kernels want it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layout {
    /// As stored.
    AsIs,
    /// A convolution `[C_out, C_in, K]`, given to the kernels as `[K, C_in, C_out]`.
    Conv,
    /// A transposed convolution `[C_in, C_out, K]`, given as `[K, C_in, C_out]`.
    ConvTranspose,
}

/// Parameters a builder rearranged (fused, sliced or permuted), by graph parameter name.
pub type Prepared = HashMap<String, Vec<f32>>;

/// An open voice.
pub struct Voice {
    pub name: String,
    pub dir: PathBuf,
    /// Piper's JSON config.
    pub config: serde_json::Value,
    mmap: Mmap,
}

impl Voice {
    /// Opens `<dir>/<name>.safetensors` and `<dir>/<name>.json`.
    pub fn open(dir: &Path, name: &str) -> Result<Self> {
        let weights = dir.join(format!("{name}.safetensors"));
        let file = File::open(&weights).with_context(|| {
            format!(
                "opening {} (convert the voice with scripts/piper-convert.py)",
                weights.display()
            )
        })?;
        // SAFETY: read-only, and the file is not modified while the voice is open.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mapping {}", weights.display()))?;
        SafeTensors::deserialize(&mmap)
            .with_context(|| format!("reading {}", weights.display()))?;
        let config_path = dir.join(format!("{name}.json"));
        let config = serde_json::from_str(
            &std::fs::read_to_string(&config_path)
                .with_context(|| format!("reading {}", config_path.display()))?,
        )
        .with_context(|| format!("parsing {}", config_path.display()))?;
        Ok(Self {
            name: name.to_string(),
            dir: dir.to_path_buf(),
            config,
            mmap,
        })
    }

    fn tensors(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.mmap).expect("checked in open")
    }

    /// The shape of `name`.
    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self
            .tensors()
            .tensor(name)
            .with_context(|| format!("voice {}: no tensor {name}", self.name))?
            .shape()
            .to_vec())
    }

    /// Whether the checkpoint has `name`.
    pub fn has(&self, name: &str) -> bool {
        self.tensors().tensor(name).is_ok()
    }

    /// `name` as float32, rearranged to `layout`.
    pub fn tensor(&self, name: &str, layout: Layout) -> Result<Vec<f32>> {
        let tensors = self.tensors();
        let view = tensors
            .tensor(name)
            .with_context(|| format!("voice {}: no tensor {name}", self.name))?;
        if view.dtype() != Dtype::F32 {
            bail!(
                "voice {}: {name} is {:?}, expected F32",
                self.name,
                view.dtype()
            );
        }
        let data: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let shape = view.shape();
        match layout {
            Layout::AsIs => Ok(data),
            Layout::Conv | Layout::ConvTranspose => {
                ensure!(
                    shape.len() == 3,
                    "voice {}: {name} is {shape:?}, not a 1-D conv weight",
                    self.name
                );
                let (a, b, k) = (shape[0], shape[1], shape[2]);
                // Conv: [a = C_out, b = C_in, K]; transposed: [a = C_in, b = C_out, K].
                let (c_in, c_out) = if layout == Layout::Conv {
                    (b, a)
                } else {
                    (a, b)
                };
                let mut out = vec![0.0f32; data.len()];
                for ai in 0..a {
                    for bi in 0..b {
                        for ki in 0..k {
                            let (ci, co) = if layout == Layout::Conv {
                                (bi, ai)
                            } else {
                                (ai, bi)
                            };
                            out[(ki * c_in + ci) * c_out + co] = data[(ai * b + bi) * k + ki];
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    /// A graph parameter (`{node}.{slot}`): from `prepared` if a builder made it, else the
    /// checkpoint tensor of that name, convolution weights rearranged to `[K, C_in, C_out]`.
    pub fn param(&self, name: &str, prepared: &Prepared) -> Result<Vec<f32>> {
        if let Some(data) = prepared.get(name) {
            return Ok(data.clone());
        }
        let layout = if !name.ends_with(".weight") || self.shape(name)?.len() != 3 {
            Layout::AsIs
        } else if name.starts_with("dec.ups.") {
            Layout::ConvTranspose
        } else {
            Layout::Conv
        };
        self.tensor(name, layout)
    }

    /// A convolution weight as PyTorch stores it, `[C_out, C_in, K]`, with its shape.
    pub fn conv_raw(&self, name: &str) -> Result<(Vec<f32>, [usize; 3])> {
        let s = self.shape(name)?;
        ensure!(
            s.len() == 3,
            "voice {}: {name} is {s:?}, not a 1-D conv weight",
            self.name
        );
        Ok((self.tensor(name, Layout::AsIs)?, [s[0], s[1], s[2]]))
    }
}

/// Builds a kernel weight `[K, C_in, C_out]` from `f(k, ci, co)`.
pub fn pack_conv(
    k: usize,
    c_in: usize,
    c_out: usize,
    f: impl Fn(usize, usize, usize) -> f32,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(k * c_in * c_out);
    for kk in 0..k {
        for ci in 0..c_in {
            for co in 0..c_out {
                out.push(f(kk, ci, co));
            }
        }
    }
    out
}
