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

//! ruBert-base as Vosk exports it (10 of its 12 layers), on teenygrad: WordPiece ids to one
//! 768-d vector per token.
//!
//! ```text
//! x = LayerNorm(word[id] + position[t] + token_type[0])          gathered on the host, normed on the device
//! for each layer:
//!     x = LayerNorm(x + dense(attention(query, key, value of x)))  12 heads of 64, no mask (one sentence)
//!     x = LayerNorm(x + dense_2(gelu(dense_1(x))))                 768 -> 3072 -> 768, exact GELU
//! ```
//!
//! Every linear layer is a width-1 [`Conv1d`] (the checkpoint stores them `[in, out]`, which is
//! the convolution's `[1, in, out]` as is); query, key and value run as one 768 -> 2304
//! projection, and each residual add runs inside the projection before it. The attention is
//! Piper's relative-position kernel with window 0 and zero tables: plain softmax attention.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use teeny_core::graph::{CustomData, DtypeRepr, Graph, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use {teeny_runtime as runtime, teeny_runtime::model::RuntimeModel};

use crate::speech::piper::kernels::{Conv1d, Conv1dOp, Pre, RelAttentionOp, RowNormOp};

/// BERT's LayerNorm epsilon.
const EPS: f32 = 1e-12;

/// The checkpoint `vosk-convert.py` wrote: `<model>.bert.safetensors`.
pub struct BertWeights {
    mmap: Mmap,
    pub hidden: usize,
    pub heads: usize,
    pub layers: usize,
    pub intermediate: usize,
    pub max_positions: usize,
}

impl BertWeights {
    pub fn open(dir: &Path, name: &str) -> Result<Self> {
        let path = dir.join(format!("{name}.bert.safetensors"));
        let file = File::open(&path).with_context(|| {
            format!(
                "opening {} (convert the model with scripts/vosk-convert.py)",
                path.display()
            )
        })?;
        // SAFETY: read-only, and the file is not modified while it is open.
        let mmap =
            unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
        let (hidden, layers, intermediate, max_positions) = {
            let t = SafeTensors::deserialize(&mmap)
                .with_context(|| format!("reading {}", path.display()))?;
            let shape = |n: &str| -> Result<Vec<usize>> {
                Ok(t.tensor(n)
                    .with_context(|| format!("{}: no {n}", path.display()))?
                    .shape()
                    .to_vec())
            };
            let pos = shape("embeddings.position_embeddings.weight")?;
            let inter = shape("encoder.layer.0.intermediate.dense.weight")?;
            let mut layers = 0;
            while t
                .tensor(&format!("encoder.layer.{layers}.output.dense.weight"))
                .is_ok()
            {
                layers += 1;
            }
            (pos[1], layers, inter[1], pos[0])
        };
        ensure!(
            layers > 0 && hidden % 64 == 0,
            "{}: not a BERT checkpoint",
            path.display()
        );
        Ok(Self {
            mmap,
            hidden,
            heads: hidden / 64,
            layers,
            intermediate,
            max_positions,
        })
    }

    fn tensors(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.mmap).expect("checked in open")
    }

    /// `name` as float32, as stored.
    pub fn tensor(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensors();
        let view = t
            .tensor(name)
            .with_context(|| format!("ruBert: no tensor {name}"))?;
        if view.dtype() != Dtype::F32 {
            bail!("ruBert: {name} is {:?}, expected F32", view.dtype());
        }
        Ok(view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    /// Row `row` of a `[N, hidden]` table, added into `out`.
    fn add_row(&self, name: &str, row: usize, out: &mut [f32]) -> Result<()> {
        let t = self.tensors();
        let view = t
            .tensor(name)
            .with_context(|| format!("ruBert: no tensor {name}"))?;
        let n = view.shape()[0];
        ensure!(row < n, "ruBert: row {row} of {name} (it has {n})");
        let bytes = &view.data()[row * self.hidden * 4..(row + 1) * self.hidden * 4];
        for (o, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *o += f32::from_le_bytes(*b);
        }
        Ok(())
    }

    /// The embeddings before their LayerNorm, `[T, hidden]`: word + position + token type 0.
    pub fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(
            tokens.len() <= self.max_positions,
            "{} tokens; ruBert takes at most {}",
            tokens.len(),
            self.max_positions
        );
        let h = self.hidden;
        let mut x = vec![0.0f32; tokens.len() * h];
        for (t, &id) in tokens.iter().enumerate() {
            let row = &mut x[t * h..(t + 1) * h];
            self.add_row("embeddings.word_embeddings.weight", id as usize, row)?;
            self.add_row("embeddings.position_embeddings.weight", t, row)?;
            self.add_row("embeddings.token_type_embeddings.weight", 0, row)?;
        }
        Ok(x)
    }

    /// A graph parameter by its node's name and slot: prepared ones first, LayerNorm's
    /// `gamma`/`beta` from `weight`/`bias`, the rest as stored.
    fn param(&self, name: &str, prepared: &HashMap<String, Vec<f32>>) -> Result<Vec<f32>> {
        if let Some(v) = prepared.get(name) {
            return Ok(v.clone());
        }
        if let Some(base) = name.strip_suffix(".gamma") {
            return self.tensor(&format!("{base}.weight"));
        }
        if let Some(base) = name.strip_suffix(".beta") {
            return self.tensor(&format!("{base}.bias"));
        }
        self.tensor(name)
    }
}

fn record(x: &SymTensor, op: CustomData, others: &[&SymTensor], name: &str) -> SymTensor {
    x.record_custom(op, others, None).named(name.to_string())
}

fn linear(
    x: &SymTensor,
    c_in: usize,
    c_out: usize,
    pre: Pre,
    add: Option<&SymTensor>,
    name: &str,
) -> SymTensor {
    let mut c = Conv1d::new(c_in, c_out, 1, 1).pre(pre);
    let others: Vec<&SymTensor> = add.into_iter().collect();
    if add.is_some() {
        c = c.add();
    }
    record(x, CustomData::new(Conv1dOp::<f32>::new(c)), &others, name)
}

fn layer_norm(x: &SymTensor, h: usize, name: &str) -> SymTensor {
    record(x, CustomData::new(RowNormOp::<f32>::new(h, EPS)), &[], name)
}

/// Records ruBert on its summed embeddings (`[T, hidden]`), with the weights it fused. Returns
/// the embeddings' LayerNorm output and each layer's.
#[allow(clippy::type_complexity)]
pub fn build_bert(
    w: &BertWeights,
    input: &SymTensor,
) -> Result<(Vec<SymTensor>, HashMap<String, Vec<f32>>)> {
    let h = w.hidden;
    let mut prepared = HashMap::new();
    let mut x = layer_norm(input, h, "embeddings.LayerNorm");
    let mut outs = vec![x.clone()];
    for i in 0..w.layers {
        let l = format!("encoder.layer.{i}");
        // q, k, v as one projection: [in, q | k | v].
        let parts: Vec<Vec<f32>> = ["query", "key", "value"]
            .iter()
            .map(|p| w.tensor(&format!("{l}.attention.self.{p}.weight")))
            .collect::<Result<_>>()?;
        let mut qkv = Vec::with_capacity(3 * h * h);
        for ci in 0..h {
            for p in &parts {
                qkv.extend_from_slice(&p[ci * h..(ci + 1) * h]);
            }
        }
        prepared.insert(format!("{l}.qkv.weight"), qkv);
        let mut bias = Vec::with_capacity(3 * h);
        for p in ["query", "key", "value"] {
            bias.extend(w.tensor(&format!("{l}.attention.self.{p}.bias"))?);
        }
        prepared.insert(format!("{l}.qkv.bias"), bias);
        prepared.insert(format!("{l}.attention.self.emb_rel_k"), vec![0.0; 64]);
        prepared.insert(format!("{l}.attention.self.emb_rel_v"), vec![0.0; 64]);

        let qkv = linear(&x, h, 3 * h, Pre::None, None, &format!("{l}.qkv"));
        let att = record(
            &qkv,
            CustomData::new(RelAttentionOp::<f32>::new(w.heads, 64, 0)),
            &[],
            &format!("{l}.attention.self"),
        );
        let y = linear(
            &att,
            h,
            h,
            Pre::None,
            Some(&x),
            &format!("{l}.attention.output.dense"),
        );
        x = layer_norm(&y, h, &format!("{l}.attention.output.LayerNorm"));
        let mid = linear(
            &x,
            h,
            w.intermediate,
            Pre::None,
            None,
            &format!("{l}.intermediate.dense"),
        );
        let y = linear(
            &mid,
            w.intermediate,
            h,
            Pre::Gelu,
            Some(&x),
            &format!("{l}.output.dense"),
        );
        x = layer_norm(&y, h, &format!("{l}.output.LayerNorm"));
        outs.push(x.clone());
    }
    Ok((outs, prepared))
}

/// ruBert compiled on a device, for sentences of up to `max_tokens` tokens.
pub struct Bert<'d> {
    pub weights: BertWeights,
    model: RuntimeModel<'d>,
    /// The DAG nodes of the embeddings' LayerNorm and each layer.
    outputs: Vec<usize>,
    pub max_tokens: usize,
}

impl<'d> Bert<'d> {
    pub fn open(
        device: &runtime::Device<'d>,
        dir: &Path,
        name: &str,
        max_tokens: usize,
    ) -> Result<Self> {
        let weights = BertWeights::open(dir, name)?;
        let max_tokens = max_tokens.min(weights.max_positions);
        let (input, graph): (SymTensor, Rc<RefCell<Graph>>) =
            SymTensor::input(DtypeRepr::F32, vec![None, Some(weights.hidden)]);
        let (outs, prepared) = build_bert(&weights, &input)?;
        let graph: &Graph = &graph.borrow();
        let lowering = TritonLowering::new();
        let (_, graph_to_dag) = lowering
            .lower_with_mapping(graph, LoweringMode::Inference)
            .context("lowering ruBert")?;
        let target = runtime::default_target(device)?;
        let mut model = RuntimeModel::compile(
            device,
            graph,
            &lowering,
            LoweringMode::Inference,
            &target,
            max_tokens,
            false,
        )
        .context("compiling ruBert")?;
        model.set_trace(std::env::var_os("PIPER_TRACE").is_some_and(|v| v != "0"));
        let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
        for (name, node, idx) in &slots {
            let data = weights
                .param(name, &prepared)
                .with_context(|| format!("ruBert's parameter {name}"))?;
            model
                .load_param_f32(*node, *idx, &data)
                .with_context(|| format!("loading {name}"))?;
        }
        let outputs = outs.iter().map(|n| graph_to_dag[n.node_id]).collect();
        Ok(Self {
            weights,
            model,
            outputs,
            max_tokens,
        })
    }

    /// Every stage's output for `tokens`: the embeddings', then each layer's, `[T, hidden]` each.
    pub fn run_all(
        &mut self,
        device: &runtime::Device<'d>,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(
            !tokens.is_empty() && tokens.len() <= self.max_tokens,
            "{} tokens; ruBert was compiled for 1 to {}",
            tokens.len(),
            self.max_tokens
        );
        let x = self.weights.embed(tokens)?;
        self.model.set_rows(tokens.len())?;
        self.model.run(device, &[&x], &self.outputs)
    }

    /// The last layer's output for `tokens`, `[T, hidden]`: one vector per token.
    pub fn run(&mut self, device: &runtime::Device<'d>, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(
            !tokens.is_empty() && tokens.len() <= self.max_tokens,
            "{} tokens; ruBert was compiled for 1 to {}",
            tokens.len(),
            self.max_tokens
        );
        let last = *self.outputs.last().expect("at least one layer");
        let x = self.weights.embed(tokens)?;
        self.model.set_rows(tokens.len())?;
        Ok(self.model.run(device, &[&x], &[last])?.remove(0))
    }
}
