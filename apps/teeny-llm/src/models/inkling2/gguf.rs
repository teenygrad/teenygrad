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

//! Reading an `inkling2_loop` GGUF (llama.cpp's form of Inkling-2-Mini and its
//! fine-tunes, such as Caveling-2-Mini) as if it were the original checkpoint.
//!
//! llama.cpp's converter (`conversion/inkling2.py`) renames every tensor and reshapes
//! a few. This undoes each step, so [`super::weights::Checkpoint`] can serve the
//! original names, shapes and encodings, and everything after it (the converter,
//! the loader) needs no GGUF of its own:
//!
//! - NVFP4 experts: llama.cpp keeps the nibbles and E4M3 block scales, but in blocks
//!   of 64 (four scales, then 32 bytes holding elements `j` and `j + 8` of each 16),
//!   with the gate rows before the up rows rather than interleaved, and the
//!   per-expert `amax / denominator` as one `.scale`. All of it goes back exactly.
//! - MXFP8 experts (Inkling-2-Mini's layers 20-23) are stored as Q8_0. Their values
//!   are rounded back to E4M3 under each 32-block's power-of-two scale, as the
//!   original was made; Q8_0's error is far below E4M3's spacing, so this recovers
//!   the original bytes nearly everywhere.
//! - Q8_0 and BF16 matrices are widened to f32. Q8_0 ones (the embedding, the head
//!   and the dynamic convolutions' projections in llama.cpp's NVFP4 files) differ
//!   from the original by that quantisation.
//! - The convolutions, `rel_logits_proj`, the attention-residual queries and the
//!   loop's cross-pass queries are put back in their original shapes and order.

use std::collections::HashMap;
use std::path::Path;

use memmap2::Mmap;

use super::weights::Encoding;

/// GGML's tensor types this reader decodes.
const GGML_F32: u32 = 0;
const GGML_F16: u32 = 1;
const GGML_Q8_0: u32 = 8;
const GGML_BF16: u32 = 30;
const GGML_NVFP4: u32 = 40;

/// llama.cpp's NVFP4 block: 64 values, four E4M3 scales and 32 bytes of nibbles.
const NVFP4_BLOCK: usize = 64;
const NVFP4_BLOCK_BYTES: usize = 36;
const Q8_BLOCK: usize = 32;
const Q8_BLOCK_BYTES: usize = 34;

/// The loop core, whose layers each hold four of the cross-pass queries.
const LOOP_START: usize = 6;

/// One tensor's place in the file.
#[derive(Debug, Clone)]
struct Info {
    /// Numpy order (outermost first): GGML's `ne` reversed.
    shape: Vec<usize>,
    kind: u32,
    /// From the start of the data section.
    offset: usize,
}

/// A mapped GGUF file and its tensor table.
pub struct Gguf {
    map: Mmap,
    data: usize,
    tensors: HashMap<String, Info>,
}

/// A little-endian cursor over the header.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> anyhow::Result<&[u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or_else(|| anyhow::anyhow!("the GGUF header ends early"))?;
        let s = &self.bytes[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> anyhow::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> anyhow::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn len(&mut self) -> anyhow::Result<usize> {
        Ok(usize::try_from(self.u64()?)?)
    }
    fn string(&mut self) -> anyhow::Result<String> {
        let n = self.len()?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    /// Skips a metadata value of type `kind`, returning it when it is a `u32`.
    fn value(&mut self, kind: u32) -> anyhow::Result<Option<u32>> {
        match kind {
            0 | 1 | 7 => drop(self.take(1)?),
            2 | 3 => drop(self.take(2)?),
            4 | 5 => return Ok(Some(self.u32()?)),
            6 => drop(self.take(4)?),
            8 => drop(self.string()?),
            9 => {
                let inner = self.u32()?;
                for _ in 0..self.len()? {
                    self.value(inner)?;
                }
            }
            10..=12 => drop(self.take(8)?),
            other => anyhow::bail!("unknown GGUF metadata type {other}"),
        }
        Ok(None)
    }
}

impl Gguf {
    /// The model GGUF in `dir`, if there is one: a `.gguf` file that is not a
    /// projector (`mmproj-*`), a draft model (`dspark-*`) or an importance matrix.
    pub fn find(dir: &Path) -> Option<std::path::PathBuf> {
        let mut found: Vec<_> = std::fs::read_dir(dir)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
            .filter(|p| {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                !["mmproj", "dspark", "imatrix"]
                    .iter()
                    .any(|s| name.starts_with(s))
            })
            .collect();
        found.sort();
        found.into_iter().next()
    }

    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let f = std::fs::File::open(path)
            .map_err(|e| anyhow::anyhow!("opening {}: {e}", path.display()))?;
        // Safety: the file is read-only for the life of the process, as for the
        // safetensors shards.
        let map = unsafe { Mmap::map(&f) }
            .map_err(|e| anyhow::anyhow!("mapping {}: {e}", path.display()))?;
        let mut c = Cursor { bytes: &map, at: 0 };
        anyhow::ensure!(
            c.take(4)? == b"GGUF",
            "{} is not a GGUF file",
            path.display()
        );
        let version = c.u32()?;
        anyhow::ensure!(version >= 2, "GGUF version {version} is too old");
        let count = c.len()?;
        let keys = c.len()?;
        let mut align = 32usize;
        let mut arch = String::new();
        for _ in 0..keys {
            let key = c.string()?;
            let kind = c.u32()?;
            if key == "general.architecture" && kind == 8 {
                arch = c.string()?;
                continue;
            }
            if let Some(v) = c.value(kind)?
                && key == "general.alignment"
            {
                align = v as usize;
            }
        }
        anyhow::ensure!(
            arch == "inkling2_loop",
            "{} is a GGUF of `{arch}`, not inkling2_loop",
            path.display()
        );
        let mut tensors = HashMap::with_capacity(count);
        for _ in 0..count {
            let name = c.string()?;
            let dims = c.u32()? as usize;
            let mut shape = (0..dims)
                .map(|_| c.len())
                .collect::<anyhow::Result<Vec<_>>>()?;
            shape.reverse();
            let kind = c.u32()?;
            let offset = c.len()?;
            tensors.insert(
                name,
                Info {
                    shape,
                    kind,
                    offset,
                },
            );
        }
        let data = c.at.div_ceil(align) * align;
        let g = Self { map, data, tensors };
        for (name, info) in &g.tensors {
            let end = g.data + info.offset + g.byte_len(info)?;
            anyhow::ensure!(end <= g.map.len(), "{name} runs past the end of the file");
        }
        Ok(g)
    }

    fn byte_len(&self, info: &Info) -> anyhow::Result<usize> {
        let n: usize = info.shape.iter().product();
        let row = *info.shape.last().unwrap_or(&1);
        Ok(match info.kind {
            GGML_F32 => n * 4,
            GGML_F16 | GGML_BF16 => n * 2,
            GGML_Q8_0 => {
                anyhow::ensure!(row % Q8_BLOCK == 0, "a Q8_0 row of {row}");
                n / Q8_BLOCK * Q8_BLOCK_BYTES
            }
            GGML_NVFP4 => {
                anyhow::ensure!(row % NVFP4_BLOCK == 0, "an NVFP4 row of {row}");
                n / NVFP4_BLOCK * NVFP4_BLOCK_BYTES
            }
            other => anyhow::bail!("GGML type {other} is not supported"),
        })
    }

    fn info(&self, name: &str) -> anyhow::Result<&Info> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("no tensor {name} in the GGUF"))
    }

    fn raw(&self, info: &Info) -> anyhow::Result<&[u8]> {
        let start = self.data + info.offset;
        Ok(&self.map[start..start + self.byte_len(info)?])
    }

    /// A float tensor widened to f32, with its numpy shape.
    fn floats(&self, name: &str) -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
        let info = self.info(name)?;
        let raw = self.raw(info)?;
        let v = match info.kind {
            GGML_F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            GGML_F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes(*c).to_f32())
                .collect(),
            GGML_BF16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_le_bytes(*c).to_f32())
                .collect(),
            // The original was bf16, and code downstream (the embedding's bf16
            // packing) relies on that; bf16 rounding is finer than Q8_0's step.
            GGML_Q8_0 => dequant_q8_0(raw)
                .into_iter()
                .map(|v| half::bf16::from_f32(v).to_f32())
                .collect(),
            other => anyhow::bail!("{name}: GGML type {other} is not a float type"),
        };
        Ok((v, info.shape.clone()))
    }

    /// The original checkpoint's tensor names this file can serve.
    pub fn names(&self) -> Vec<String> {
        let mut out = Vec::new();
        for g in self.tensors.keys() {
            out.extend(original_names(g, self));
        }
        out.sort();
        out.dedup();
        out
    }

    /// Reads the original checkpoint's `name`, as `Checkpoint::tensor` would from
    /// the safetensors.
    pub fn tensor(&self, name: &str) -> anyhow::Result<(Vec<f32>, Vec<usize>, Encoding)> {
        let float = |(v, s): (Vec<f32>, Vec<usize>)| (v, s, Encoding::Float);
        let rest = name
            .strip_prefix("model.llm.")
            .ok_or_else(|| anyhow::anyhow!("no tensor {name} in the GGUF"))?;
        match rest {
            "embed.weight" => return self.floats("token_embd.weight").map(float),
            "unembed.weight" => return self.floats("output.weight").map(float),
            "embed_norm.weight" => return self.floats("token_embd_norm.weight").map(float),
            "norm.weight" => return self.floats("output_norm.weight").map(float),
            "attn_res.output_query" => return self.floats("output_res_query.weight").map(float),
            "middle_cycle_cross_pass_queries" => return self.cross_pass(false).map(float),
            "middle_cycle_cross_pass_kv_queries" => return self.cross_pass(true).map(float),
            _ => {}
        }
        if let Some(i) = rest.strip_prefix("attn_res.attn_queries.") {
            let layer: usize = i.parse()?;
            return self
                .floats(&format!("blk.{}.attn_res_query.weight", layer + 1))
                .map(float);
        }
        if let Some(i) = rest.strip_prefix("attn_res.mlp_queries.") {
            return self
                .floats(&format!("blk.{i}.ffn_res_query.weight"))
                .map(float);
        }
        let (layer, part) = rest
            .strip_prefix("layers.")
            .and_then(|r| r.split_once('.'))
            .ok_or_else(|| anyhow::anyhow!("no tensor {name} in the GGUF"))?;
        let b = |s: &str| format!("blk.{layer}.{s}");
        if let Some(t) = part.strip_prefix("mlp.experts.") {
            return self.expert(&b(""), t);
        }
        let simple = match part {
            "attn.attn_sink_proj.weight" => "attn_sink_proj.weight",
            "attn.gate_attn.weight" => "attn_gate.weight",
            "attn.wq_du.weight" => "attn_q.weight",
            "attn.wk_dv.weight" => "attn_k.weight",
            "attn.wv_dv.weight" => "attn_v.weight",
            "attn.wo_ud.weight" => "attn_output.weight",
            "attn.wr_du.weight" => "attn_rel.weight",
            "attn.q_l2_clip.scale" => "attn_q_clip.weight",
            "attn.rel_l2_clip.scale" => "attn_rel_clip.weight",
            "attn.k_sconv.weight_proj" => "attn_k_conv_proj.weight",
            "attn.v_sconv.weight_proj" => "attn_v_conv_proj.weight",
            "attn_norm.weight" => "attn_norm.weight",
            "mlp_norm.weight" => "ffn_norm.weight",
            "q_input_norm.weight" => "attn_q_inp_norm.weight",
            "k_input_norm.weight" => "attn_k_inp_norm.weight",
            "v_input_norm.weight" => "attn_v_inp_norm.weight",
            "mlp.gate.weight" => "ffn_gate_inp.weight",
            "mlp.gate.bias" => "exp_probs_b.bias",
            _ => "",
        };
        if !simple.is_empty() {
            return self.floats(&b(simple)).map(float);
        }
        if let Some(c) = part.strip_prefix("controllers.") {
            let (which, w) = c.split_once('.').unwrap_or((c, ""));
            let which = match which {
                "attn" => "q",
                "mlp" => "ffn",
                other => other,
            };
            let w = w.strip_suffix("_weight").unwrap_or(w);
            return self
                .floats(&b(&format!("loop_{which}_ctrl_{w}.weight")))
                .map(float);
        }
        // The convolutions: [channels, 1, taps] as llama.cpp's [channels, taps]; the
        // dynamic ones' `static_w` is [taps, channels], which llama.cpp flips and
        // transposes.
        let conv = match part {
            "attn.k_sconv.weight" | "attn.k_sconv.static_w" => "attn_k_conv.weight",
            "attn.v_sconv.weight" | "attn.v_sconv.static_w" => "attn_v_conv.weight",
            "attn_sconv.weight" => "attn_post_conv.weight",
            "mlp_sconv.weight" => "ffn_post_conv.weight",
            _ => "",
        };
        if !conv.is_empty() {
            let (v, s) = self.floats(&b(conv))?;
            let [ch, taps] = s[..] else {
                anyhow::bail!("{conv} is {s:?}")
            };
            if part.ends_with("static_w") {
                let mut out = vec![0.0; v.len()];
                for c in 0..ch {
                    for t in 0..taps {
                        out[t * ch + c] = v[c * taps + (taps - 1 - t)];
                    }
                }
                return Ok((out, vec![taps, ch], Encoding::Float));
            }
            return Ok((v, vec![ch, 1, taps], Encoding::Float));
        }
        if part == "attn.rel_logits_proj.proj" {
            let (v, s) = self.floats(&b("attn_rel_bias.weight"))?;
            let [rows, cols] = s[..] else {
                anyhow::bail!("attn_rel_bias is {s:?}")
            };
            let mut out = vec![0.0; v.len()];
            for r in 0..rows {
                for c in 0..cols {
                    out[c * rows + r] = v[r * cols + c];
                }
            }
            return Ok((out, vec![cols, rows], Encoding::Float));
        }
        anyhow::bail!("no tensor {name} in the GGUF")
    }

    /// The loop's cross-pass queries, `[2 * core layers, hidden]`, from each core
    /// layer's `loop_msg_query`: llama.cpp stacks `q[2i], kv[2i], kv[2i + 1],
    /// q[2i + 1]` for layer `LOOP_START + i`.
    fn cross_pass(&self, kv: bool) -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for layer in LOOP_START.. {
            let name = format!("blk.{layer}.loop_msg_query.weight");
            if !self.tensors.contains_key(&name) {
                break;
            }
            let (v, s) = self.floats(&name)?;
            let [4, hidden] = s[..] else {
                anyhow::bail!("{name} is {s:?}")
            };
            let row = |i: usize| v[i * hidden..(i + 1) * hidden].to_vec();
            if kv {
                rows.extend([row(1), row(2)]);
            } else {
                rows.extend([row(0), row(3)]);
            }
        }
        anyhow::ensure!(!rows.is_empty(), "the GGUF has no loop_msg_query tensors");
        let hidden = rows[0].len();
        Ok((rows.concat(), vec![rows.len(), hidden]))
    }

    /// One of an expert block's tensors, `w13_weight`, `w2_weight` or their
    /// companions, in the original checkpoint's encoding.
    fn expert(&self, blk: &str, t: &str) -> anyhow::Result<(Vec<f32>, Vec<usize>, Encoding)> {
        let (proj, comp) = match t.split_once("_weight") {
            Some((p, c)) => (p, c),
            None => anyhow::bail!("no tensor {blk}{t} in the GGUF"),
        };
        let w13 = match proj {
            "w13" => true,
            "w2" => false,
            _ => anyhow::bail!("no tensor {blk}{t} in the GGUF"),
        };
        let gname = format!(
            "{blk}{}.weight",
            if w13 {
                "ffn_gate_up_exps"
            } else {
                "ffn_down_exps"
            }
        );
        let info = self.info(&gname)?;
        let [experts, rows, cols] = info.shape[..] else {
            anyhow::bail!("{gname} is {:?}", info.shape)
        };
        let raw = self.raw(info)?;
        // The original's row `r`: w13 interleaves gate (even) and up (odd) rows.
        let src_row = |r: usize| {
            if w13 {
                if r % 2 == 0 { r / 2 } else { rows / 2 + r / 2 }
            } else {
                r
            }
        };
        match (info.kind, comp) {
            (GGML_NVFP4, "") | (GGML_NVFP4, "_scale") => {
                let scales = comp == "_scale";
                let row_bytes = cols / NVFP4_BLOCK * NVFP4_BLOCK_BYTES;
                let width = if scales { cols / 16 } else { cols / 2 };
                let mut out = Vec::with_capacity(experts * rows * width);
                for e in 0..experts {
                    for r in 0..rows {
                        let at = (e * rows + src_row(r)) * row_bytes;
                        nvfp4_row(&raw[at..at + row_bytes], scales, &mut out);
                    }
                }
                Ok((out, vec![experts, rows, width], Encoding::Bytes))
            }
            (GGML_NVFP4, "_amax") => {
                let (v, _) =
                    self.floats(&format!("{}.scale", gname.trim_end_matches(".weight")))?;
                Ok((v, vec![experts], Encoding::Float))
            }
            (GGML_NVFP4, "_outer_scale_denominator") => Ok((vec![1.0], vec![1], Encoding::Float)),
            (GGML_Q8_0, "") | (GGML_Q8_0, "_scale") => {
                let scales = comp == "_scale";
                let row_bytes = cols / Q8_BLOCK * Q8_BLOCK_BYTES;
                let width = if scales { cols / Q8_BLOCK } else { cols };
                let mut out = Vec::with_capacity(experts * rows * width);
                for e in 0..experts {
                    for r in 0..rows {
                        let at = (e * rows + src_row(r)) * row_bytes;
                        mxfp8_row(&raw[at..at + row_bytes], scales, &mut out);
                    }
                }
                Ok((out, vec![experts, rows, width], Encoding::Bytes))
            }
            (kind, _) => anyhow::bail!("{gname}: experts of GGML type {kind} are not supported"),
        }
    }
}

/// The original names a GGUF tensor stands for.
fn original_names(g: &str, gguf: &Gguf) -> Vec<String> {
    let p = |s: &str| format!("model.llm.{s}");
    match g {
        "token_embd.weight" => return vec![p("embed.weight")],
        "output.weight" => return vec![p("unembed.weight")],
        "token_embd_norm.weight" => return vec![p("embed_norm.weight")],
        "output_norm.weight" => return vec![p("norm.weight")],
        "output_res_query.weight" => return vec![p("attn_res.output_query")],
        _ => {}
    }
    let Some((layer, part)) = g.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return Vec::new();
    };
    let Ok(l) = layer.parse::<usize>() else {
        return Vec::new();
    };
    let dynamic = |kv: &str| {
        gguf.tensors
            .contains_key(&format!("blk.{l}.attn_{kv}_conv_proj.weight"))
    };
    let lp = |s: &str| p(&format!("layers.{l}.{s}"));
    let one = match part {
        "attn_res_query.weight" => {
            return l
                .checked_sub(1)
                .map(|i| p(&format!("attn_res.attn_queries.{i}")))
                .into_iter()
                .collect();
        }
        "ffn_res_query.weight" => return vec![p(&format!("attn_res.mlp_queries.{l}"))],
        "loop_msg_query.weight" => {
            return vec![
                p("middle_cycle_cross_pass_queries"),
                p("middle_cycle_cross_pass_kv_queries"),
            ];
        }
        "ffn_gate_up_exps.weight" | "ffn_down_exps.weight" => {
            let w = if part.starts_with("ffn_gate_up") {
                "w13"
            } else {
                "w2"
            };
            let nvfp4 = gguf.tensors.get(g).is_some_and(|i| i.kind == GGML_NVFP4);
            let mut v = vec![
                lp(&format!("mlp.experts.{w}_weight")),
                lp(&format!("mlp.experts.{w}_weight_scale")),
            ];
            if nvfp4 {
                v.push(lp(&format!("mlp.experts.{w}_weight_amax")));
                v.push(lp(&format!(
                    "mlp.experts.{w}_weight_outer_scale_denominator"
                )));
            }
            return v;
        }
        "attn_k_conv.weight" if dynamic("k") => "attn.k_sconv.static_w",
        "attn_v_conv.weight" if dynamic("v") => "attn.v_sconv.static_w",
        "attn_k_conv.weight" => "attn.k_sconv.weight",
        "attn_v_conv.weight" => "attn.v_sconv.weight",
        "attn_post_conv.weight" => "attn_sconv.weight",
        "ffn_post_conv.weight" => "mlp_sconv.weight",
        "attn_rel_bias.weight" => "attn.rel_logits_proj.proj",
        "attn_sink_proj.weight" => "attn.attn_sink_proj.weight",
        "attn_gate.weight" => "attn.gate_attn.weight",
        "attn_q.weight" => "attn.wq_du.weight",
        "attn_k.weight" => "attn.wk_dv.weight",
        "attn_v.weight" => "attn.wv_dv.weight",
        "attn_output.weight" => "attn.wo_ud.weight",
        "attn_rel.weight" => "attn.wr_du.weight",
        "attn_q_clip.weight" => "attn.q_l2_clip.scale",
        "attn_rel_clip.weight" => "attn.rel_l2_clip.scale",
        "attn_k_conv_proj.weight" => "attn.k_sconv.weight_proj",
        "attn_v_conv_proj.weight" => "attn.v_sconv.weight_proj",
        "attn_norm.weight" => "attn_norm.weight",
        "ffn_norm.weight" => "mlp_norm.weight",
        "attn_q_inp_norm.weight" => "q_input_norm.weight",
        "attn_k_inp_norm.weight" => "k_input_norm.weight",
        "attn_v_inp_norm.weight" => "v_input_norm.weight",
        "ffn_gate_inp.weight" => "mlp.gate.weight",
        "exp_probs_b.bias" => "mlp.gate.bias",
        _ => {
            // loop_{q,k,v,ffn}_ctrl_{down,gain,forget}.weight
            if let Some(c) = part
                .strip_prefix("loop_")
                .and_then(|c| c.strip_suffix(".weight"))
                && let Some((which, w)) = c.split_once("_ctrl_")
            {
                let which = match which {
                    "q" => "attn",
                    "ffn" => "mlp",
                    other => other,
                };
                return vec![lp(&format!("controllers.{which}.{w}_weight"))];
            }
            return Vec::new();
        }
    };
    vec![lp(one)]
}

/// Q8_0 blocks (an f16 scale, then 32 int8 values) widened to f32.
fn dequant_q8_0(raw: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(raw.len() / Q8_BLOCK_BYTES * Q8_BLOCK);
    for b in raw.chunks_exact(Q8_BLOCK_BYTES) {
        let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
        out.extend(b[2..].iter().map(|&q| f32::from(q as i8) * d));
    }
    out
}

/// One row of llama.cpp NVFP4 blocks, as the original checkpoint stores it: the
/// packed nibbles (element `2j` low, `2j + 1` high) or the E4M3 block scales, each
/// byte as one f32 value, appended to `out`.
fn nvfp4_row(row: &[u8], scales: bool, out: &mut Vec<f32>) {
    for b in row.chunks_exact(NVFP4_BLOCK_BYTES) {
        let (d, qs) = b.split_at(4);
        if scales {
            out.extend(d.iter().map(|&s| f32::from(s)));
            continue;
        }
        for sub in qs.chunks_exact(8) {
            // Byte j holds elements j (low) and j + 8 (high) of this 16.
            let nib = |k: usize| if k < 8 { sub[k] & 15 } else { sub[k - 8] >> 4 };
            for j in 0..8 {
                out.push(f32::from(nib(2 * j) | (nib(2 * j + 1) << 4)));
            }
        }
    }
}

/// One row of Q8_0 blocks as MXFP8: each 32's E4M3 values (or its UE8M0 scale
/// byte, when `scales`), appended to `out` one byte per f32 value.
fn mxfp8_row(row: &[u8], scales: bool, out: &mut Vec<f32>) {
    for b in row.chunks_exact(Q8_BLOCK_BYTES) {
        let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
        let vals: Vec<f32> = b[2..].iter().map(|&q| f32::from(q as i8) * d).collect();
        let (exp, codes) = mxfp8_block(&vals);
        if scales {
            out.push(f32::from(exp));
        } else {
            out.extend(codes.iter().map(|&c| f32::from(c)));
        }
    }
}

/// A block's MXFP8 encoding: the UE8M0 exponent byte the OCP rule picks for its
/// largest value (`floor(log2(amax)) - 8`, E4M3's largest exponent being 8), and
/// each value rounded to E4M3 under it.
pub fn mxfp8_block(vals: &[f32]) -> (u8, Vec<u8>) {
    let amax = vals.iter().fold(0f32, |m, v| m.max(v.abs()));
    let shared = if amax > 0.0 {
        amax.log2().floor() as i32 - 8
    } else {
        -127
    };
    let shared = shared.clamp(-127, 127);
    let scale = (shared as f32).exp2();
    let codes = vals.iter().map(|&v| e4m3_code(v / scale)).collect();
    ((shared + 127) as u8, codes)
}

/// `x` as the nearest E4M3FN byte, ties to even, saturating at 448.
pub fn e4m3_code(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let a = x.abs();
    if a.is_nan() {
        return 0x7F;
    }
    if a >= 448.0 {
        return sign | 0x7E;
    }
    let e = a.log2().floor() as i32;
    if e < -6 {
        // Subnormal: multiples of 2^-9.
        let m = (a * 512.0).round_ties_even() as u8;
        return sign | m.min(8);
    }
    let mut e = e;
    let mut m = ((a / (e as f32).exp2() - 1.0) * 8.0).round_ties_even() as i32;
    if m == 8 {
        m = 0;
        e += 1;
    }
    let field = e + 7;
    if field > 15 || (field == 15 && m == 7) {
        return sign | 0x7E;
    }
    sign | ((field as u8) << 3) | m as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::inkling2::weights::e4m3_to_f32;

    #[test]
    fn e4m3_codes_round_trip_every_finite_value() {
        for c in 0u8..=255 {
            if c & 0x7F == 0x7F {
                continue;
            }
            let v = e4m3_to_f32(c);
            let back = e4m3_code(v);
            // +0 and -0 both stand for zero.
            if v == 0.0 {
                assert_eq!(back & 0x7F, 0, "{c:#x}");
            } else {
                assert_eq!(back, c, "{c:#x} = {v}");
            }
        }
        assert_eq!(e4m3_code(1000.0), 0x7E);
        assert_eq!(e4m3_to_f32(e4m3_code(1.06)), 1.0);
        assert_eq!(e4m3_to_f32(e4m3_code(1.07)), 1.125);
    }

    /// llama.cpp's `_repack_nvfp4_rows`, for one row: the inverse must undo it.
    fn llama_repack(packed: &[u8], scales: &[u8]) -> Vec<u8> {
        let nib: Vec<u8> = packed.iter().flat_map(|b| [b & 15, b >> 4]).collect();
        let mut out = Vec::new();
        for (sup, sc) in nib.chunks(64).zip(scales.chunks(4)) {
            out.extend_from_slice(sc);
            for blk in sup.chunks(16) {
                for j in 0..8 {
                    out.push(blk[j] | (blk[j + 8] << 4));
                }
            }
        }
        out
    }

    #[test]
    fn nvfp4_rows_undo_llamas_repacking() {
        let packed: Vec<u8> = (0..64u32).map(|i| (i * 37 + 11) as u8).collect();
        let scales: Vec<u8> = (0..8u8).map(|i| 0x30 + i).collect();
        let row = llama_repack(&packed, &scales);
        let (mut bytes, mut sc) = (Vec::new(), Vec::new());
        nvfp4_row(&row, false, &mut bytes);
        nvfp4_row(&row, true, &mut sc);
        assert_eq!(
            bytes,
            packed.iter().map(|&b| f32::from(b)).collect::<Vec<_>>()
        );
        assert_eq!(sc, scales.iter().map(|&b| f32::from(b)).collect::<Vec<_>>());
    }

    #[test]
    fn mxfp8_blocks_come_back_from_q8_0() {
        // An MXFP8 block, made into Q8_0 as llama.cpp does (its absmax / 127 scale in
        // f16), comes back to the same bytes.
        let shared = 120u8;
        let scale = (f32::from(shared) - 127.0).exp2();
        let codes: Vec<u8> = (0..32u8)
            .map(|i| [0x7E, 0x66, 0x41, 0x38, 0x2F, 0xC4, 0x00, 0xB9][i as usize % 8] ^ (i & 0x01))
            .collect();
        let vals: Vec<f32> = codes.iter().map(|&c| e4m3_to_f32(c) * scale).collect();
        let amax = vals.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = half::f16::from_f32(amax / 127.0);
        let q: Vec<f32> = vals
            .iter()
            .map(|v| (v / d.to_f32()).round() * d.to_f32())
            .collect();
        let (exp, back) = mxfp8_block(&q);
        assert_eq!(exp, shared);
        // Q8_0's step is the block's largest value / 127, about 3.5 in E4M3 units:
        // values of 32 and up (where E4M3's half-step is wider) come back exactly;
        // smaller ones Q8_0 already lost, and come back as Q8_0's value, rounded to
        // E4M3 (within its half-step).
        for (i, ((&c, &b), &qv)) in codes.iter().zip(&back).zip(&q).enumerate() {
            let (orig, got, gguf) = (e4m3_to_f32(c), e4m3_to_f32(b), qv / scale);
            if orig.abs() >= 32.0 {
                assert_eq!(c, b, "{i}: {orig} vs {got}");
            }
            assert!(
                (got - gguf).abs() <= gguf.abs() / 16.0 + 2f32.powi(-10),
                "{i}: {gguf} vs {got}"
            );
        }
    }

    #[test]
    fn q8_0_widens_with_its_block_scale() {
        let mut raw = half::f16::from_f32(0.5).to_le_bytes().to_vec();
        raw.extend((0..32i8).map(|i| (i - 16) as u8));
        let v = dequant_q8_0(&raw);
        assert_eq!(v[0], -8.0);
        assert_eq!(v[31], 7.5);
    }
}
