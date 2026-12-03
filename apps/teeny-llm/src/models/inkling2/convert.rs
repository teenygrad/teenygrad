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

//! Converting the shipped checkpoint into the form the engine loads, once, so every later
//! load is a read rather than a conversion: [`Inkling2Converter`], which
//! [`Model::prepare`](crate::models::Model::prepare) runs through teeny-data and caches.
//!
//! Loading the original does three expensive things on every start: it widens bf16 to
//! f32, repacks the quantised tensors four bytes to an f32 container (row-interleaved
//! for the rows-as-lanes expert projections), and folds NVFP4's E4M3 block scale
//! together with its per-expert `amax / denominator`. The converter does all of that
//! ahead of time, and also writes what the loader would otherwise compute at every
//! start from those results:
//!
//! - every non-expert linear quantised to int8 lanes ([`int8_name`]);
//! - every NVFP4 projection's E4M3 scale bytes, interleaved by rows with the outer scale
//!   halved ([`byte_scale_name`]);
//! - the token embedding packed as bf16 pairs ([`bf16_name`]).
//!
//! Every one of those is a function of one tensor, plus the small per-expert `_amax`
//! and `_outer_scale_denominator` tensors, so it runs per tensor: from a folder, or
//! streamed from the hub without the 20 GB original reaching the disk. Only the text
//! model's tensors (`model.llm.*`) are kept; the vision tower and the multi-token
//! prediction head are dropped.

use anyhow::Context;
use teeny_data::convert::{
    Converter, SideInputs, SourceInfo, Tensor, TensorConverter, TensorJob, TensorRef,
};

use super::Inkling2TextConfig;
use super::config::Inkling2Config;
use super::kernels::expert_gemv_mxfp8;
use super::kernels::expert_gemv_nvfp4::{self, QBLOCK, byte_scale_rows};
use super::load::{bf16_name, byte_scale_name};
use super::runner::{Quant, quant_of};
use super::weights::{
    CONVERTED_FORMAT, CONVERTED_MARKER, Encoding, decode, e4m3_to_f32, expert_scale2, pack_rows,
};
use crate::kernels::linear::{I8_LANES, int8_name, pack_bf16_halves, quantize_lanes_i8};

/// The token embedding's tensor name.
const EMBED: &str = "model.llm.embed.weight";

/// Converts an Inkling-2 checkpoint into the engine's load-time form; see the module
/// docs. Its version is [`CONVERTED_FORMAT`], and its id names the int8 lane width, so a
/// build reading another width converts its own copy.
pub struct Inkling2Converter {
    id: String,
}

impl Inkling2Converter {
    /// The converter for this build.
    pub fn new() -> Self {
        Self {
            id: format!("inkling2-i8x{I8_LANES}"),
        }
    }
}

impl Default for Inkling2Converter {
    fn default() -> Self {
        Self::new()
    }
}

impl Converter for Inkling2Converter {
    fn id(&self) -> &str {
        &self.id
    }

    fn version(&self) -> u32 {
        CONVERTED_FORMAT
    }

    fn tensors(&self) -> Option<&dyn TensorConverter> {
        Some(self)
    }

    /// A folder converted already (it carries the [`CONVERTED_MARKER`]) loads as it is;
    /// the loader checks its format.
    fn is_converted(&self, src: &std::path::Path) -> bool {
        std::fs::read(src.join(teeny_data::convert::tensor::INDEX))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .is_some_and(|idx| idx["weight_map"].get(CONVERTED_MARKER).is_some())
    }
}

impl TensorConverter for Inkling2Converter {
    fn begin(&self, source: &SourceInfo<'_>) -> anyhow::Result<Box<dyn TensorJob>> {
        let path = source.dir.join("config.json");
        let cfg = Inkling2Config::load(&path)
            .with_context(|| format!("reading {}", path.display()))?
            .text_config;
        let side = source
            .tensors
            .keys()
            .filter(|n| n.starts_with("model.llm.layers.") && n.contains(".mlp.experts."))
            .filter(|n| n.ends_with("_amax") || n.ends_with("_outer_scale_denominator"))
            .cloned()
            .collect();
        Ok(Box::new(Job { cfg, side }))
    }
}

/// One conversion: the text configuration, for each layer's quantisation, and the
/// per-expert scale tensors to read up front.
struct Job {
    cfg: Inkling2TextConfig,
    side: Vec<String>,
}

/// The layer a tensor belongs to, from `model.llm.layers.<n>.`.
fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("model.llm.layers.")
        .and_then(|r| r.split('.').next())
        .and_then(|d| d.parse().ok())
}

/// A side input, decoded.
fn side_values(side: &SideInputs, name: &str) -> anyhow::Result<Vec<f32>> {
    let t = side.require(name)?;
    Ok(decode(name, t.dtype, t.data)?.0)
}

impl Job {
    /// NVFP4's per-expert scale for the projection `prefix`, from the side inputs.
    fn scale2(&self, side: &SideInputs, prefix: &str) -> anyhow::Result<Vec<f32>> {
        expert_scale2(
            prefix,
            &side_values(side, &format!("{prefix}_amax"))?,
            &side_values(side, &format!("{prefix}_outer_scale_denominator"))?,
        )
    }
}

impl TensorJob for Job {
    fn side_inputs(&self) -> Vec<String> {
        self.side.clone()
    }

    fn convert(&mut self, t: TensorRef<'_>, side: &SideInputs) -> anyhow::Result<Vec<Tensor>> {
        let name = t.name;
        if !name.starts_with("model.llm.") {
            return Ok(Vec::new());
        }
        let quant = layer_of(name).map(|l| quant_of(&self.cfg, l));
        let is_expert = name.contains(".mlp.experts.");
        let is_expert_weight =
            is_expert && (name.ends_with("w13_weight") || name.ends_with("w2_weight"));
        let is_expert_scale = is_expert && name.ends_with("_weight_scale");
        let (values, enc) = decode(name, t.dtype, t.data)?;
        let shape = t.shape.to_vec();
        let quantised = enc == Encoding::Bytes;
        // [experts, rows, ...]: the rows-as-lanes projections interleave by rows.
        let (experts, rows) = (
            shape.first().copied().unwrap_or(1),
            shape.get(1).copied().unwrap_or(1),
        );
        let row_len = *shape.last().unwrap_or(&values.len());

        let mut out = Vec::with_capacity(2);
        match quant {
            // NVFP4: folded, halved scales, row-interleaved as ExpertGemvNvfp4Op reads
            // them; and the raw scale bytes in the compact layout.
            Some(Quant::Nvfp4) if is_expert_scale => {
                let prefix = name.trim_end_matches("_scale");
                let s2 = self.scale2(side, prefix)?;
                anyhow::ensure!(
                    !s2.is_empty() && values.len().is_multiple_of(s2.len()),
                    "{name} has {} entries, which {} experts do not divide",
                    values.len(),
                    s2.len()
                );
                let per = values.len() / s2.len();
                let folded: Vec<f32> = values
                    .iter()
                    .enumerate()
                    .map(|(i, b)| e4m3_to_f32(*b as u8) * s2[i / per] * 0.5)
                    .collect();
                let folded = expert_gemv_nvfp4::interleave_rows(
                    &folded,
                    experts,
                    rows,
                    row_len,
                    expert_gemv_nvfp4::ROWS,
                );
                out.push(Tensor::f32(name, vec![folded.len()], &folded));
                let [e, n, blocks] = shape[..] else {
                    anyhow::bail!("{name} is {shape:?}, expected [experts, rows, blocks]")
                };
                let bytes = byte_scale_rows(&values, &s2, e, n, blocks * QBLOCK);
                out.push(Tensor::f32(
                    byte_scale_name(prefix),
                    vec![bytes.len()],
                    &bytes,
                ));
            }
            Some(Quant::Nvfp4) if is_expert_weight => {
                let words = expert_gemv_nvfp4::interleave_row_bytes(
                    &pack_rows(&values, row_len),
                    experts,
                    rows,
                    row_len,
                    expert_gemv_nvfp4::ROWS,
                );
                out.push(Tensor::f32(name, vec![words.len()], &words));
            }
            // MXFP8: weight and E8M0 scale bytes alike, byte-interleaved for
            // ExpertGemvMxfp8Op.
            Some(Quant::Mxfp8) if is_expert_weight || is_expert_scale => {
                let words = expert_gemv_nvfp4::interleave_row_bytes(
                    &pack_rows(&values, row_len),
                    experts,
                    rows,
                    row_len,
                    expert_gemv_mxfp8::ROWS,
                );
                out.push(Tensor::f32(name, vec![words.len()], &words));
            }
            // Any other quantised tensor is repacked four bytes to an element.
            _ if quantised => {
                let words = pack_rows(&values, row_len);
                out.push(Tensor::f32(name, vec![words.len()], &words));
            }
            _ => {
                // The linears the int8 lanes kernel can take, quantised ahead of time.
                if let [n, k] = shape[..]
                    && name.ends_with(".weight")
                    && !name.contains(".mlp.experts")
                    && name != EMBED
                    && n.is_multiple_of(I8_LANES)
                    && k.is_multiple_of(4)
                {
                    let buf = quantize_lanes_i8(&values, n, k)
                        .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
                    out.push(Tensor::f32(int8_name(name), vec![buf.len()], &buf));
                }
                // The token embedding as bf16 pairs, half its f32 bytes.
                if name == EMBED {
                    let [vocab, hidden] = shape[..] else {
                        anyhow::bail!("{name} is {shape:?}, expected [vocab, hidden]")
                    };
                    let packed = pack_bf16_halves(&values, vocab, hidden)
                        .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
                    out.push(Tensor::f32(
                        bf16_name(name),
                        vec![vocab, hidden / 2],
                        &packed,
                    ));
                }
                out.push(Tensor::f32(name, shape, &values));
            }
        }
        Ok(out)
    }

    /// The marker tells the loader not to pack, fold or widen again, and which format it
    /// was written in, so a later change to any of that is an error rather than silently
    /// wrong output.
    fn finish(&mut self, _: &SideInputs) -> anyhow::Result<Vec<Tensor>> {
        Ok(vec![Tensor::f32(
            CONVERTED_MARKER,
            vec![1],
            &[CONVERTED_FORMAT as f32],
        )])
    }
}
